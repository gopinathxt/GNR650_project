import kagglehub
import shutil
import os

# Download to kagglehub cache
path = kagglehub.dataset_download("sabahesaraki/2017-2017")

# Your desired folder
target = "/home/chaitanya.katti/GNR650_project/data/"

# Create folder if not exists
os.makedirs(target, exist_ok=True)

# Copy downloaded files to new location
for item in os.listdir(path):
    src = os.path.join(path, item)
    dst = os.path.join(target, item)
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)

print("Dataset moved to:", target)

