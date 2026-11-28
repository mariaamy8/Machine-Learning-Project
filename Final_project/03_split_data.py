import gc
import os
import numpy as np
from sklearn.model_selection import train_test_split

cache_dir = "cache"

X = np.load(os.path.join(cache_dir, "X_proc.npy"))
y = np.load(os.path.join(cache_dir, "Y_proc.npy"))

print(f"Loaded X: {X.shape} | y: {y.shape}")

X_train_full, X_test, y_train_full, y_test = train_test_split(X,y,train_size=0.85,random_state=42,stratify=y,)


del X
gc.collect()

X_train, X_valid, y_train, y_valid = train_test_split(X_train_full,y_train_full,test_size=0.15 / 0.85, random_state=42,stratify=y_train_full,)

del X_train_full, y_train_full
gc.collect()

np.save(os.path.join(cache_dir, "y_train.npy"), y_train)
np.save(os.path.join(cache_dir, "y_valid.npy"), y_valid)
np.save(os.path.join(cache_dir, "y_test.npy"), y_test)

np.save(os.path.join(cache_dir, "X_train.npy"), X_train)
del X_train
gc.collect()

np.save(os.path.join(cache_dir, "X_valid.npy"), X_valid)
del X_valid
gc.collect()

np.save(os.path.join(cache_dir, "X_test.npy"), X_test)
del X_test
gc.collect()

print(
    f"Saved splits -> Train: {len(y_train)} | Valid: {len(y_valid)} | Test:"
    f" {len(y_test)}"
)