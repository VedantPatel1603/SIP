import os
import glob

# ── Config ──────────────────────────────────────────
DATASET_DIR = "learning_dataset"
letter = input("Enter the letter to rename (e.g., A): ").strip().upper()

folder = os.path.join(DATASET_DIR, letter)

if not os.path.exists(folder):
    print(f"[ERROR] Folder not found: {folder}")
    exit()

# Get all PNG files sorted by modification time
files = sorted(glob.glob(os.path.join(folder, "*.png")), key=os.path.getmtime)

if not files:
    print(f"[ERROR] No PNG files found in {folder}")
    exit()

print(f"\nFound {len(files)} images in '{folder}'")
print("Renaming sequentially...\n")

# Pass 1: rename to temp names to avoid collisions (e.g. A_1 already exists)
temp_files = []
for i, old_path in enumerate(files):
    temp_path = os.path.join(folder, f"__temp_{i}.png")
    os.rename(old_path, temp_path)
    temp_files.append(temp_path)

# Pass 2: rename from temp to final sequential names
for i, temp_path in enumerate(temp_files, start=1):
    new_name = f"{letter}_{i}.png"
    new_path = os.path.join(folder, new_name)
    os.rename(temp_path, new_path)
    print(f"  -> {new_name}")

print(f"\nDone! Renamed {len(temp_files)} files to {letter}_1.png ... {letter}_{len(temp_files)}.png")
