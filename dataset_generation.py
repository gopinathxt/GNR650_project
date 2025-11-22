# dataset_generation.py
"""
Master dataset creation from COCO images (5000 diverse samples).
Produces HR/LR image pairs and noisy variants for SR and denoising tasks.
"""

import os
import random
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple

from PIL import Image
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

# ---------- CONFIG ----------
COCO_ROOT = Path("./data/coco")
OUT_ROOT = Path("master_dataset")
SAMPLE_COUNT = 5000
SEED = 42

SR_SCALE = 2
MIN_SIDE_FOR_HR = 128

GAUSSIAN_SIGMAS = [10, 15, 25]
SALT_PEPPER_PS = [0.01, 0.03, 0.05]

K_CLUSTERS = 100
FEATURE_SIZE = (64, 64)

random.seed(SEED)
np.random.seed(SEED)

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")


def find_images(root: Path) -> List[Path]:
    """Find all supported image files in directory."""
    return [p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS]


def ensure_dirs():
    """Create all necessary output directories."""
    (OUT_ROOT / "sr" / "hr").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "sr" / "lr").mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "denoise" / "clean").mkdir(parents=True, exist_ok=True)
    for sigma in GAUSSIAN_SIGMAS:
        (OUT_ROOT / "denoise" / f"noisy_gaussian_sigma{sigma}").mkdir(
            parents=True, exist_ok=True
        )
    for p in SALT_PEPPER_PS:
        (OUT_ROOT / "denoise" / f"noisy_saltpepper_p{p}").mkdir(
            parents=True, exist_ok=True
        )


def bicubic_downsample_pil(img: Image.Image, scale: int) -> Image.Image:
    """Downsample image using bicubic interpolation."""
    w, h = img.size
    new_w = (w // scale) * scale
    new_h = (h // scale) * scale
    if new_w == 0 or new_h == 0:
        raise ValueError(f"Image too small for downsampling with scale {scale}")
    if new_w != w or new_h != h:
        img = img.crop((0, 0, new_w, new_h))
    lr = img.resize((new_w // scale, new_h // scale), resample=Image.BICUBIC)
    return lr


def add_gaussian_noise_np(img_np: np.ndarray, sigma: float) -> np.ndarray:
    """Add Gaussian noise to image (0-255 range)."""
    img_f = img_np.astype(np.float32)
    noise = np.random.normal(0, sigma, img_f.shape).astype(np.float32)
    noisy = img_f + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy


def add_salt_pepper_np(img_np: np.ndarray, prob: float) -> np.ndarray:
    """Add salt-and-pepper noise to image."""
    noisy = img_np.copy()
    H, W, C = noisy.shape
    n = int(prob * H * W)
    ys = np.random.randint(0, H, size=n)
    xs = np.random.randint(0, W, size=n)
    for y, x in zip(ys, xs):
        noisy[y, x, :] = 0 if np.random.rand() < 0.5 else 255
    return noisy


def save_png(pil_img: Image.Image, path: Path):
    """Save PIL image as PNG."""
    pil_img.save(path, format="PNG")


def image_feature_histogram(
    path: Path, resize=FEATURE_SIZE, bins_per_channel=16
) -> np.ndarray:
    """Extract normalized color histogram features for clustering."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB").resize(resize, resample=Image.BILINEAR)
            arr = np.asarray(im)
    except Exception as e:
        print("Failed to open for feature:", path, e)
        return np.zeros(3 * bins_per_channel, dtype=np.float32)

    feats = []
    for ch in range(3):
        hist, _ = np.histogram(arr[..., ch], bins=bins_per_channel, range=(0, 255))
        feats.append(hist.astype(np.float32))
    vec = np.concatenate(feats)
    s = vec.sum()
    if s > 0:
        vec = vec / s
    return vec


def select_diverse_images(all_images: List[Path], sample_count: int) -> List[Path]:
    """Select diverse images using KMeans clustering on color histograms."""
    print("Computing color-histogram features for clustering...")
    features = []
    paths_ok = []
    for p in tqdm(all_images, desc="features"):
        f = image_feature_histogram(p)
        features.append(f)
        paths_ok.append(p)
    features = np.stack(features, axis=0)
    print("Feature matrix shape:", features.shape)

    n_images = features.shape[0]
    k = min(K_CLUSTERS, n_images)
    print(f"Running KMeans with k={k} clusters...")

    with threadpool_limits(limits=1, user_api="blas"):
        kmeans = KMeans(
            n_clusters=k, random_state=SEED, n_init="auto", algorithm="lloyd"
        )
        labels = kmeans.fit_predict(features)

    clusters = defaultdict(list)
    for idx, lbl in enumerate(labels):
        clusters[lbl].append(idx)

    selected_indices = []
    per_cluster = sample_count // k
    remainder = sample_count - per_cluster * k

    for lbl in range(k):
        members = clusters[lbl]
        if len(members) == 0:
            continue
        picks = random.sample(members, min(len(members), per_cluster))
        selected_indices.extend(picks)

    if remainder > 0:
        spare_pool = []
        for lbl in range(k):
            members = clusters[lbl]
            spare_pool.extend(list(set(members) - set(selected_indices)))
        extra = random.sample(spare_pool, min(len(spare_pool), remainder))
        selected_indices.extend(extra)

    if len(selected_indices) < sample_count:
        all_idxs = set(range(n_images))
        used = set(selected_indices)
        pool = list(all_idxs - used)
        need = sample_count - len(selected_indices)
        selected_indices.extend(random.sample(pool, min(len(pool), need)))

    selected_indices = selected_indices[:sample_count]
    random.shuffle(selected_indices)

    selected_paths = [paths_ok[i] for i in selected_indices]
    return selected_paths


def generate_dataset():
    """Main dataset generation pipeline."""
    if not COCO_ROOT.exists():
        raise FileNotFoundError(f"COCO folder not found: {COCO_ROOT.resolve()}")

    print("COCO root:", COCO_ROOT.resolve())
    print("Output root:", OUT_ROOT.resolve())
    print("Sample count:", SAMPLE_COUNT)

    # Discover and select diverse images
    all_images = sorted(find_images(COCO_ROOT))
    print(f"Found {len(all_images)} images in {COCO_ROOT}")

    if len(all_images) == 0:
        raise RuntimeError("No images found in COCO_ROOT")

    sample_count = min(SAMPLE_COUNT, len(all_images))
    selected_paths = select_diverse_images(all_images, sample_count)
    print("Selected", len(selected_paths), "images for the master dataset.")

    list_file = OUT_ROOT / "selected_coco_paths.txt"
    with open(list_file, "w") as f:
        for p in selected_paths:
            f.write(str(p) + "\n")
    print("Saved selection list to", list_file)

    # Create directories and copy HR images
    ensure_dirs()
    print("Copying selected HR images...")
    copied = 0
    for idx, src in enumerate(tqdm(selected_paths, desc="Copy HR")):
        try:
            with Image.open(src) as im:
                im = im.convert("RGB")
                w, h = im.size
                if min(w, h) < MIN_SIDE_FOR_HR:
                    continue
                dst = OUT_ROOT / "sr" / "hr" / f"{idx:05d}.png"
                save_png(im, dst)
                copied += 1
        except Exception as e:
            print("Skipping", src, ":", e)

    print("HR images copied:", copied)

    # Create LR images from HR
    hr_paths = sorted((OUT_ROOT / "sr" / "hr").glob("*.png"))
    print("Creating LR images from HR...")
    created_lr = 0
    for p in tqdm(hr_paths, desc="Downsample HR->LR"):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                try:
                    lr = bicubic_downsample_pil(im, SR_SCALE)
                except ValueError:
                    continue
                idx = p.stem
                lr_path = OUT_ROOT / "sr" / "lr" / f"{idx}.png"
                save_png(lr, lr_path)
                clean_path = OUT_ROOT / "denoise" / "clean" / f"{idx}.png"
                save_png(lr, clean_path)
                created_lr += 1
        except Exception as e:
            print("Error:", p, e)

    print("LR images created:", created_lr)

    # Create noisy variants
    lr_paths = sorted((OUT_ROOT / "sr" / "lr").glob("*.png"))
    print("Creating noisy variants...")

    for sigma in GAUSSIAN_SIGMAS:
        out_dir = OUT_ROOT / "denoise" / f"noisy_gaussian_sigma{sigma}"
        print(f"-> Gaussian sigma {sigma}")
        for p in tqdm(lr_paths, desc=f"gauss_{sigma}", leave=False):
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    arr = np.array(im)
                    noisy = add_gaussian_noise_np(arr, sigma)
                    save_png(Image.fromarray(noisy), out_dir / p.name)
            except Exception as e:
                print("Err:", p, e)

    for prob in SALT_PEPPER_PS:
        out_dir = OUT_ROOT / "denoise" / f"noisy_saltpepper_p{prob}"
        print(f"-> Salt-pepper p {prob}")
        for p in tqdm(lr_paths, desc=f"sp_{prob}", leave=False):
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    arr = np.array(im)
                    noisy = add_salt_pepper_np(arr, prob)
                    save_png(Image.fromarray(noisy), out_dir / p.name)
            except Exception as e:
                print("Err:", p, e)

    # Print summary
    def count_png(folder: Path):
        return len(list(folder.glob("*.png")))

    print("\n=== Dataset Summary ===")
    print(" HR (sr/hr):", count_png(OUT_ROOT / "sr" / "hr"))
    print(" LR (sr/lr):", count_png(OUT_ROOT / "sr" / "lr"))
    print(" denoise clean:", count_png(OUT_ROOT / "denoise" / "clean"))
    for sigma in GAUSSIAN_SIGMAS:
        print(
            f" denoise noisy_gaussian_sigma{sigma}:",
            count_png(OUT_ROOT / "denoise" / f"noisy_gaussian_sigma{sigma}"),
        )
    for p in SALT_PEPPER_PS:
        print(
            f" denoise noisy_saltpepper_p{p}:",
            count_png(OUT_ROOT / "denoise" / f"noisy_saltpepper_p{p}"),
        )


if __name__ == "__main__":
    generate_dataset()
