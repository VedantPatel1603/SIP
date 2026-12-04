import cv2
import os
import glob

# ── Config ──────────────────────────────────────────
DATASET_DIR = "learning_dataset"
letter = input("Enter the letter to flip (e.g., A): ").strip().upper()

folder = os.path.join(DATASET_DIR, letter)

if not os.path.exists(folder):
    print(f"[ERROR] Folder not found: {folder}")
    exit()

# Get all original PNG files (skip any already-flipped ones)
files = sorted(
    [f for f in glob.glob(os.path.join(folder, "*.png")) if "_flip" not in os.path.basename(f)],
    key=os.path.getmtime
)

if not files:
    print(f"[ERROR] No PNG files found in {folder}")
    exit()

print(f"\nFound {len(files)} original images in '{folder}'")
print("Flipping horizontally (left-hand augmentation)...\n")

saved = 0
for path in files:
    img = cv2.imread(path)
    if img is None:
        print(f"  [SKIP] Could not read {path}")
        continue

    flipped = cv2.flip(img, 1)  # 1 = horizontal flip

    # Build output filename:  A_1.png  ->  A_1_flip.png
    base = os.path.splitext(os.path.basename(path))[0]
    out_name = f"{base}_flip.png"
    out_path = os.path.join(folder, out_name)

    cv2.imwrite(out_path, flipped)
    print(f"  -> {out_name}")
    saved += 1

print(f"\nDone! {saved} flipped images saved to '{folder}'")
print(f"Total images in folder: {len(files) + saved}")
