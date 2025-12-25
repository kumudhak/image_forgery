import os
import random
import shutil

SOURCE_REAL = "../dataset/real"
SOURCE_FAKE = "../dataset/fake"

BASE_DIR = "../dataset"
SPLITS = ["train", "val", "test"]
RATIO = [0.7, 0.15, 0.15]

def split_and_copy(files, label):
    random.shuffle(files)
    total = len(files)
    
    train_end = int(RATIO[0] * total)
    val_end = train_end + int(RATIO[1] * total)

    split_files = {
        "train": files[:train_end],
        "val": files[train_end:val_end],
        "test": files[val_end:]
    }

    for split in SPLITS:
        os.makedirs(f"{BASE_DIR}/{split}/{label}", exist_ok=True)
        for f in split_files[split]:
            shutil.copy(
                os.path.join(SOURCE_REAL if label=="real" else SOURCE_FAKE, f),
                f"{BASE_DIR}/{split}/{label}/{f}"
            )

split_and_copy(os.listdir(SOURCE_REAL), "real")
split_and_copy(os.listdir(SOURCE_FAKE), "fake")

print("✅ Dataset split completed")
