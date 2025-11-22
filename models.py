import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple
from collections import OrderedDict

# Try to import timm, fallback to simple conv encoder if unavailable
try:
    import timm

    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class ConvBlock(nn.Module):
    """Simple convolutional block with ReLU activation."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SimpleConvEncoder(nn.Module):
    """Fallback encoder using stacked convolutions when timm is unavailable."""

    def __init__(self, in_ch: int = 3, out_ch: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(in_ch, 64),
            nn.MaxPool2d(2, 2),
            ConvBlock(64, 128),
            nn.MaxPool2d(2, 2),
            ConvBlock(128, 256),
            nn.MaxPool2d(2, 2),
            ConvBlock(256, out_ch),
        )
        self.output_channels = out_ch

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Returns:
            - patch_map: encoded features (B, C, H, W)
            - intermediates: empty list (for compatibility)
        """
        features = self.net(x)
        return features, []


class ViTEncoder(nn.Module):
    """Vision Transformer encoder with optional intermediate feature extraction."""

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        dino_checkpoint: Optional[str] = None,
        use_intermediate: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.use_intermediate = use_intermediate
        self.timm = TIMM_AVAILABLE

        if self.timm:
            self.vit = timm.create_model(model_name, pretrained=pretrained)
            self.output_channels = self.vit.embed_dim

            if dino_checkpoint:
                state_dict = torch.load(dino_checkpoint, map_location="cpu")
                self.vit.load_state_dict(state_dict)
        else:
            # Fallback to simple conv encoder
            self.vit = SimpleConvEncoder(in_ch=3, out_ch=256)
            self.output_channels = 256

        self.intermediates = []

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: input image (B, 3, H, W)

        Returns:
            - patch_map: (B, C, H_patch, W_patch) encoded representation
            - intermediates: list of intermediate features for skip connections
        """
        self.intermediates = []

        if self.timm:
            # ViT returns (B, N, C) where N = num_patches + 1 (class token)
            B, C, H, W = x.shape
            patch_size = 16  # For vit_base_patch16_224

            # Forward through ViT to get patch tokens
            x = self.vit._pos_embed(x)  # Add positional embedding
            x = self.vit._patch_embed(x)  # Patch embedding
            x = self.vit._prepare_tokens(x)  # Prepare tokens (add class token)

            # Forward through transformer blocks
            for blk in self.vit.blocks:
                x = blk(x)

            x = self.vit.norm(x)

            # Reshape from (B, N, C) to (B, C, H_patch, W_patch)
            # Remove class token and reshape
            x = x[:, 1:, :]  # (B, N-1, C)
            num_patches_side = int((x.shape[1]) ** 0.5)
            x = x.reshape(B, num_patches_side, num_patches_side, self.output_channels)
            x = x.permute(0, 3, 1, 2)  # (B, C, H_patch, W_patch)
            patch_map = x
        else:
            # Use fallback conv encoder
            patch_map, self.intermediates = self.vit(x)

        return patch_map, self.intermediates


class UNetDecoder(nn.Module):
    """UNet-style decoder with upsampling blocks."""

    def __init__(
        self,
        in_ch: int = 768,
        base_ch: int = 256,
        out_ch: int = 3,
        num_upsamples: int = 3,
        final_upsample: int = 1,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.base_ch = base_ch
        self.out_ch = out_ch
        self.num_upsamples = num_upsamples
        self.final_upsample = final_upsample

        # Initial convolution to reduce channels
        self.conv_in = ConvBlock(in_ch, base_ch)

        # Upsampling blocks
        self.ups = nn.ModuleList()
        ch = base_ch
        for i in range(num_upsamples):
            ch_out = ch // 2
            self.ups.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    ConvBlock(ch, ch_out),
                    ConvBlock(ch_out, ch_out),
                )
            )
            ch = ch_out  # Update ch for next iteration

        # Final upsampling if needed (for SR)
        if final_upsample > 1:
            self.final_up = nn.Sequential(
                nn.Upsample(
                    scale_factor=final_upsample, mode="bilinear", align_corners=False
                ),
                ConvBlock(ch, ch),
            )
        else:
            self.final_up = None

        # Output layer
        self.conv_out = nn.Conv2d(ch, out_ch, kernel_size=3, padding=1)

    def forward(
        self,
        patch_map: torch.Tensor,
        encoder_intermediates: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Args:
            patch_map: (B, C_patch, H_patch, W_patch) from encoder
            encoder_intermediates: list of intermediate features (not used yet)

        Returns:
            reconstructed image (B, out_ch, H_out, W_out)
        """
        x = self.conv_in(patch_map)

        for up in self.ups:
            x = up(x)

        if self.final_up is not None:
            x = self.final_up(x)

        x = self.conv_out(x)
        return x


class DenoiseNet(nn.Module):
    """Complete denoising network combining encoder and decoder."""

    def __init__(self, encoder: ViTEncoder, decoder: UNetDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: noisy input image (B, 3, H, W)

        Returns:
            denoised image (B, 3, H, W)
        """
        patch_map, intermediates = self.encoder(x)
        out = self.decoder(patch_map, intermediates)
        # Ensure same spatial size as input
        out = F.interpolate(
            out, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return out


class SRNet(nn.Module):
    """Super-resolution network combining encoder and decoder."""

    def __init__(self, encoder: ViTEncoder, decoder: UNetDecoder, sr_scale: int = 2):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sr_scale = sr_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: low-resolution input image (B, 3, H, W)

        Returns:
            super-resolved image (B, 3, H*sr_scale, W*sr_scale)
        """
        patch_map, intermediates = self.encoder(x)
        out = self.decoder(patch_map, intermediates)
        # Ensure correct output size: H*sr_scale, W*sr_scale
        target_size = (x.shape[2] * self.sr_scale, x.shape[3] * self.sr_scale)
        out = F.interpolate(out, size=target_size, mode="bilinear", align_corners=False)
        return out


def build_models(
    vit_model_name: str = "vit_base_patch16_224",
    pretrained: bool = True,
    dino_checkpoint_path: Optional[str] = None,
    vit_patch_channels: int = None,
    decoder_base_ch: int = 256,
    decoder_num_upsamples: int = 3,
    sr_scale: int = 2,
    use_separate_encoders: bool = True,
) -> Tuple[DenoiseNet, SRNet]:
    """
    Build denoising and super-resolution models.

    Args:
        vit_model_name: ViT model name (e.g., 'vit_base_patch16_224')
        pretrained: whether to use pretrained weights
        dino_checkpoint_path: path to DINO checkpoint (optional)
        vit_patch_channels: encoder output channels (auto-detected if None)
        decoder_base_ch: base channels for decoder
        decoder_num_upsamples: number of upsampling stages
        sr_scale: super-resolution scale factor
        use_separate_encoders: if False, encoders share weights

    Returns:
        (denoise_model, sr_model)
    """
    # Create denoise encoder
    enc_d = ViTEncoder(
        model_name=vit_model_name,
        pretrained=pretrained,
        dino_checkpoint=dino_checkpoint_path,
        use_intermediate=True,
    )

    # Use actual encoder output channels if not specified
    if vit_patch_channels is None:
        vit_patch_channels = enc_d.output_channels

    # Create SR encoder (separate or shared)
    if use_separate_encoders:
        enc_s = ViTEncoder(
            model_name=vit_model_name,
            pretrained=pretrained,
            dino_checkpoint=dino_checkpoint_path,
            use_intermediate=True,
        )
    else:
        enc_s = enc_d

    # Create decoders
    deno_decoder = UNetDecoder(
        in_ch=vit_patch_channels,
        base_ch=decoder_base_ch,
        out_ch=3,
        num_upsamples=decoder_num_upsamples,
        final_upsample=1,
    )

    sr_decoder = UNetDecoder(
        in_ch=vit_patch_channels,
        base_ch=decoder_base_ch,
        out_ch=3,
        num_upsamples=decoder_num_upsamples,
        final_upsample=sr_scale,
    )

    # Create complete models
    denoise_model = DenoiseNet(enc_d, deno_decoder)
    sr_model = SRNet(enc_s, sr_decoder, sr_scale=sr_scale)

    return denoise_model, sr_model
