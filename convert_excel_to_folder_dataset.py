import os
import shutil
import pandas as pd

# Load CSV
df = pd.read_csv('_classes.csv')
df.columns = df.columns.str.strip()  # Removes any leading/trailing spaces

# Folder paths
source_img_dir = 'train'             # Folder where all raw images are present
dest_base_dir = 'dataset'            # Output dataset folder

# Get class names dynamically (excluding 'filename' column)
classes = df.columns.tolist()[1:]

print("✔ Excel Columns After Stripping:")
print(df.columns.tolist())

# Create target class folders
for cls in classes:
    os.makedirs(os.path.join(dest_base_dir, cls), exist_ok=True)

# Copy files
missing_images = 0
copied = 0

for _, row in df.iterrows():
    filename = row['filename']
    src_path = os.path.join(source_img_dir, filename)

    if not os.path.exists(src_path):
        print(f"⚠ Missing image: {src_path}")
        missing_images += 1
        continue

    for cls in classes:
        if row[cls] == 1:
            dst_path = os.path.join(dest_base_dir, cls, filename)
            shutil.copy(src_path, dst_path)
            copied += 1
            break  # if only one class per image

print(f"\n✅ Done! {copied} images copied.")
if missing_images > 0:
    print(f"⚠ {missing_images} images were missing in the 'train/' folder.")
