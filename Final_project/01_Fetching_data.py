from glob import glob
import os
import cv2
import numpy as np

class_lists = [("Daisy", 0),("Sunflower", 1),("Tulip", 2)]

data_root = os.path.join("archive", "flowers")
cache_dir = "cache"
os.makedirs(cache_dir, exist_ok=True)

im_flower_size = (128, 128)
CENTER_CROP = True  # crop a square from the middle first, so resize doesn't squash the flower
raw_X = []
raw_Y = []

for flower_name, flower_label in class_lists:
  flower_folder = os.path.join(data_root, flower_name.lower())
  image_paths = glob(os.path.join(flower_folder, "*"))

  for img_path in image_paths:
    img = cv2.imread(img_path)
    if img is None:
      continue

    if CENTER_CROP:
      h, w = img.shape[:2]
      s = min(h, w)  
      y0, x0 = (h - s) // 2, (w - s) // 2
      img = img[y0:y0 + s, x0:x0 + s]

    img_resized = cv2.resize(img, im_flower_size)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    raw_X.append(img_rgb)
    raw_Y.append(flower_label)

raw_X = np.array(raw_X, dtype=np.uint8)
raw_Y = np.array(raw_Y, dtype=np.int64)

np.save(os.path.join(cache_dir, "raw_X.npy"), raw_X)
np.save(os.path.join(cache_dir, "raw_Y.npy"), raw_Y)

print(f"Fetched & resized -> raw_X: {raw_X.shape} | raw_Y: {raw_Y.shape}")