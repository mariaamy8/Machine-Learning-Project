import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report)

cache_dir = "cache"

names = ["Daisy","Sunflower","Tulip"]


n_classes = len(names)

raw_X = np.load(os.path.join(cache_dir, "raw_X.npy"))
raw_Y = np.load(os.path.join(cache_dir, "raw_Y.npy"))

X_train = np.load(os.path.join(cache_dir, "X_train_fpca.npy"))
y_train = np.load(os.path.join(cache_dir, "y_train_fpca.npy"))

X_valid = np.load(os.path.join(cache_dir, "X_valid_fpca.npy"))
y_valid = np.load(os.path.join(cache_dir, "y_valid_fpca.npy"))

X_train_full = np.load(os.path.join(cache_dir, "X_train_full.npy"))
X_valid_full = np.load(os.path.join(cache_dir, "X_valid_full.npy"))

print("Data loaded successfully")
print("Raw images:", raw_X.shape)
print("Train features:", X_train.shape)
print("Validation features:", X_valid.shape)



counts = np.bincount(raw_Y, minlength=n_classes)

print("\nCLASS DISTRIBUTION :")

for i, name in enumerate(names):
    print(f"{name}: {counts[i]} images")

plt.figure(figsize=(9, 5))

bars = plt.bar(names, counts)

plt.title("Number of Images per Class")
plt.xlabel("Flower Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=20)

for bar, count in zip(bars, counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        str(count),
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()



samples_per_class = 5

fig, axes = plt.subplots(n_classes,samples_per_class,figsize=(15, 12))

for class_id, class_name in enumerate(names):

    indices = np.where(raw_Y == class_id)[0]

    # Select up to 5 images from this class
    selected = np.random.default_rng(42).choice(indices,size=min(samples_per_class, len(indices)),replace=False)

    for j in range(samples_per_class):

        ax = axes[class_id, j]
        ax.axis("off")

        if j < len(selected):
            image = raw_X[selected[j]]
            ax.imshow(image)

        if j == 0:
            ax.set_ylabel(class_name,fontsize=12,rotation=0, labelpad=55)

plt.suptitle("Sample Images from Each Flower Class", fontsize=16)
plt.tight_layout()
plt.show()


baseline = LogisticRegression(
    C=0.01,
    class_weight="balanced",
    max_iter=3000,
    random_state=42
)

baseline.fit(X_train, y_train)

valid_pred = baseline.predict(X_valid)

valid_accuracy = accuracy_score(y_valid, valid_pred)

print("\n===== BASELINE VALIDATION RESULTS =====")
print(f"Validation Accuracy: {valid_accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_valid,valid_pred,labels=np.arange(n_classes),target_names=names,zero_division=0))

cm = confusion_matrix(y_valid,valid_pred,labels=np.arange(n_classes))

plt.figure(figsize=(8, 6))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.colorbar()
plt.xticks(np.arange(n_classes), names, rotation=20)
plt.yticks(np.arange(n_classes), names)

threshold = cm.max() / 2 if cm.size else 0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j,i,str(cm[i, j]),ha="center",va="center",color="white" if cm[i, j] > threshold else "black")

plt.title("Validation Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.show()


pca_2d = PCA(n_components=2)

train_2d = pca_2d.fit_transform(X_train_full)
valid_2d = pca_2d.transform(X_valid_full)

print("\nPCA 2D INFo:")
print("Explained variance by first 2 components:",pca_2d.explained_variance_ratio_.sum())

plt.figure(figsize=(10, 7))

for class_id, class_name in enumerate(names):

    indices = np.where(y_valid == class_id)[0]

    plt.scatter(valid_2d[indices, 0],valid_2d[indices, 1],label=class_name,alpha=0.65,s=25)

plt.title("PCA 2D Visualization - Validation Data")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.tight_layout()
plt.show()