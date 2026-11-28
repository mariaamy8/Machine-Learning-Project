import os
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report)


cache_dir = "cache"

names = ["Daisy","Sunflower","Tulip"]

X_train = np.load(os.path.join(cache_dir, "X_train_fpca.npy"))
y_train = np.load(os.path.join(cache_dir, "y_train_fpca.npy"))

X_valid = np.load(os.path.join(cache_dir, "X_valid_fpca.npy"))
y_valid = np.load(os.path.join(cache_dir, "y_valid_fpca.npy"))

top3 = [
    (0, 2, 4),  # Daisy + Sunflower + Tulip
    (1, 2, 3),  # Rose + Sunflower + Dandelion
    (2, 3, 4)   # Sunflower + Dandelion + Tulip
]

for combination in top3:

    selected_names = [names[i] for i in combination]

    train_mask = np.isin(y_train, combination)
    valid_mask = np.isin(y_valid, combination)

    Xtr = X_train[train_mask]
    Xva = X_valid[valid_mask]

    # Convert labels to 0, 1, 2
    mapping = {
        old_label: new_label
        for new_label, old_label in enumerate(combination)
    }

    ytr = np.array([mapping[x] for x in y_train[train_mask]])
    yva = np.array([mapping[x] for x in y_valid[valid_mask]])

    model = LogisticRegression(
        C=0.01,
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    )

    model.fit(Xtr, ytr)
    pred = model.predict(Xva)

    print("\n" + "=" * 55)
    print("CLASSES:", selected_names)
    print("Accuracy:", accuracy_score(yva, pred))

    print("\nClassification Report:")
    print(classification_report(
        yva,
        pred,
        target_names=selected_names,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(yva, pred))