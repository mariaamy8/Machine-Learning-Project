import gc
import os

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

cache_dir = "cache"

USE_ROTATION_AUG = True  
USE_GRID_COLOR = True     
USE_COLOR_MOMENTS = True  
N_COMPONENTS = 200        



def to_uint8(batch):
    return np.rint(batch * 255).astype(np.uint8)


def hsv_hist(hsv, bins):
    h = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    h = h.flatten()
    h = h / (h.sum() + 1e-8)
    return np.sqrt(h) 


def hsv_hist_grid(hsv, grid=2, bins=(6, 4, 4)):
    H, W = hsv.shape[:2]
    out = []
    for i in range(grid):
        for j in range(grid):
            block = hsv[i * H // grid:(i + 1) * H // grid,
                        j * W // grid:(j + 1) * W // grid]
            out.append(hsv_hist(np.ascontiguousarray(block), list(bins)))
    return np.concatenate(out)


def color_moments(hsv):
    px = hsv.reshape(-1, 3).astype(np.float32)
    return np.concatenate([px.mean(axis=0), px.std(axis=0)])


def lbp_hist_grid(gray, grid=2):
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")  # values 0..9
    H, W = gray.shape
    out = []
    for i in range(grid):
        for j in range(grid):
            block = lbp[i * H // grid:(i + 1) * H // grid,
                        j * W // grid:(j + 1) * W // grid]
            hist, _ = np.histogram(block, bins=10, range=(0, 10))
            out.append(hist / (hist.sum() + 1e-8))
    return np.concatenate(out)


def rotate_batch(batch, angle):
    out = []
    for img in to_uint8(batch):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out.append(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT))
    return np.array(out).astype(np.float32) / 255.0  


def extract_features(batch):
    feats = []
    for img_rgb in to_uint8(batch):
        img_rgb = np.ascontiguousarray(img_rgb)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

        parts = [
            hog(gray, orientations=9, pixels_per_cell=(16, 16),
                cells_per_block=(2, 2), block_norm="L2-Hys"),
            hsv_hist(hsv, [12, 6, 6]),
            hsv_hist(np.ascontiguousarray(hsv[32:96, 32:96]), [8, 4, 4]),
            lbp_hist_grid(gray, grid=2),
        ]
        if USE_GRID_COLOR:
            parts.append(hsv_hist_grid(hsv, grid=2))
        if USE_COLOR_MOMENTS:
            parts.append(color_moments(hsv))

        feats.append(np.concatenate(parts))
    return np.array(feats, dtype=np.float32)


X_train = np.load(os.path.join(cache_dir, "X_train.npy"))
y_train = np.load(os.path.join(cache_dir, "y_train.npy"))

F_list = [
    extract_features(X_train),
    extract_features(np.ascontiguousarray(X_train[:, :, ::-1, :])),  # horizontal flip
]
if USE_ROTATION_AUG:
    for angle in (-15, 15):
        X_rot = rotate_batch(X_train, angle)
        F_list.append(extract_features(X_rot))
        del X_rot
        gc.collect()

F_train = np.vstack(F_list)
y_train_aug = np.concatenate([y_train] * len(F_list))
del X_train, F_list
gc.collect()

F_valid = extract_features(np.load(os.path.join(cache_dir, "X_valid.npy")))
F_test = extract_features(np.load(os.path.join(cache_dir, "X_test.npy")))
print(f"Raw features: {F_train.shape}")

scaler = StandardScaler()
F_train = scaler.fit_transform(F_train)
F_valid = scaler.transform(F_valid)
F_test = scaler.transform(F_test)

np.save(os.path.join(cache_dir, "X_train_full.npy"), F_train)
np.save(os.path.join(cache_dir, "X_valid_full.npy"), F_valid)
np.save(os.path.join(cache_dir, "X_test_full.npy"), F_test)

pca = PCA(n_components=N_COMPONENTS, random_state=42)
P_train = pca.fit_transform(F_train)
P_valid = pca.transform(F_valid)
P_test = pca.transform(F_test)

np.save(os.path.join(cache_dir, "X_train_fpca.npy"), P_train)
np.save(os.path.join(cache_dir, "X_valid_fpca.npy"), P_valid)
np.save(os.path.join(cache_dir, "X_test_fpca.npy"), P_test)
np.save(os.path.join(cache_dir, "y_train_fpca.npy"), y_train_aug)
np.save(os.path.join(cache_dir, "y_valid_fpca.npy"), np.load(os.path.join(cache_dir, "y_valid.npy")))
np.save(os.path.join(cache_dir, "y_test_fpca.npy"), np.load(os.path.join(cache_dir, "y_test.npy")))

print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")
print(f"Saved -> Train {P_train.shape} | Valid {P_valid.shape} | Test {P_test.shape}")