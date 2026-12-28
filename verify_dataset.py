
import os
from collections import defaultdict

dataset_path = "dataset"

results = defaultdict(lambda: {"videos": 0, "images": 0})

for root, dirs, files in os.walk(dataset_path):
    relative = os.path.relpath(root, dataset_path)
    parts = relative.split(os.sep)

    if len(parts) == 3:
        split, label, video_id = parts

        if split in ["train", "val", "test"] and label in ["PD", "Healthy"]:
            images = [
                f for f in files
                if f.lower().endswith(".jpg")
            ]

            if images:
                results[(split, label)]["videos"] += 1
                results[(split, label)]["images"] += len(images)

print("\nDATASET SUMMARY")
print("-" * 45)

for key, value in sorted(results.items()):
    print(
        f"{key[0]:<8} {key[1]:<10} "
        f"Videos: {value['videos']:<4} "
        f"Images: {value['images']}"
    )

print("-" * 45)
