import os
import numpy as np

cache_dir = "cache"
raw_X = np.load(os.path.join(cache_dir, "raw_X.npy"))
raw_Y = np.load(os.path.join(cache_dir, "raw_Y.npy"))

# Normalize pixel values to [0, 1]
X = raw_X.astype(np.float32) / 255.0
Y = raw_Y

x_out = os.path.join(cache_dir, "X_proc.npy")
y_out = os.path.join(cache_dir, "Y_proc.npy")

np.save(x_out, X)
np.save(y_out, Y)

print(f"Preprocessed -> X: {X.shape} | Y: {Y.shape}")
print(f"Saved to: {x_out} and {y_out}")