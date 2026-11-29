import os

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, silhouette_score)
from sklearn.neighbors import KNeighborsClassifier

cache_dir = "cache"
names = ["Daisy","Sunflower","Tulip"]

LOGREG_FEATURES = "fpca"            
REFIT_ON_TRAIN_PLUS_VALID = True    


def load(split, kind="fpca"):
    X = np.load(os.path.join(cache_dir, f"X_{split}_{kind}.npy"))
    y = np.load(os.path.join(cache_dir, f"y_{split}_fpca.npy"))
    return X, y


X_train, y_train = load("train")
X_valid, y_valid = load("valid")
X_test, y_test = load("test")


def report(title, y_true, y_pred):
    print(f"\n===== {title} (TEST) =====")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=names, digits=3, zero_division=0))


def final_fit_data(Xtr, ytr, Xva, yva):
    if REFIT_ON_TRAIN_PLUS_VALID:
        return np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    return Xtr, ytr


# ---------------- KNN: tune on VALIDATION ----------------
best = (0.0, None)
for k in [3, 5, 7, 9, 11, 15, 21, 31]:
    for metric in ["euclidean", "cosine", "manhattan"]:
        for weights in ["uniform", "distance"]:
            model1 = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
            model1.fit(X_train, y_train)
            acc = accuracy_score(y_valid, model1.predict(X_valid))
            if acc > best[0]:
                best = (acc, dict(n_neighbors=k, metric=metric, weights=weights))
print(f"Best KNN params: {best[1]} | valid acc = {best[0]:.4f}")
X_fit, y_fit = final_fit_data(X_train, y_train, X_valid, y_valid)
knn = KNeighborsClassifier(**best[1]).fit(X_fit, y_fit)
report("KNN", y_test, knn.predict(X_test))

# ---------------- Logistic Regression: tune on VALIDATION ----------------
Xl_train, yl_train = load("train", LOGREG_FEATURES)
Xl_valid, yl_valid = load("valid", LOGREG_FEATURES)
Xl_test, yl_test = load("test", LOGREG_FEATURES)

best = (0.0, None)
for C in [0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1]:
    for cw in [None, "balanced"]:
        model2 = LogisticRegression(C=C, class_weight=cw, max_iter=3000, random_state=42)
        model2.fit(Xl_train, yl_train)
        acc = accuracy_score(yl_valid, model2.predict(Xl_valid))
        print(f"LogReg C={C} class_weight={cw}: valid acc = {acc:.4f}")
        if acc > best[0]:
            best = (acc, dict(C=C, class_weight=cw))
print(f"Best LogReg params: {best[1]} | valid acc = {best[0]:.4f}")
X_fit, y_fit = final_fit_data(Xl_train, yl_train, Xl_valid, yl_valid)
log_reg = LogisticRegression(max_iter=3000, random_state=42, **best[1])
log_reg.fit(X_fit, y_fit)
report("Logistic Regression", yl_test, log_reg.predict(Xl_test))

# ---------------- K-Means (unsupervised) ----------------
N_KM = 30  # use only the first 30 PCA components (try 10 / 20 / 30 / 50)
km = KMeans(n_clusters=5, n_init=10, random_state=42)
km.fit(X_train[:, :N_KM])  # note: no labels are given to K-Means

# name each cluster by the most frequent TRUE label inside it (train set)
mapping = {}
for c in range(5):
    labels_in_cluster = y_train[km.labels_ == c]
    mapping[c] = np.bincount(labels_in_cluster).argmax()
print("Cluster -> label mapping:", mapping)

# predict clusters for the test images, then translate them to labels
test_clusters = km.predict(X_test[:, :N_KM])
km_pred = np.array([mapping[c] for c in test_clusters])
report("K-Means (cluster -> majority label)", y_test, km_pred)
print(f"Silhouette score (test): {silhouette_score(X_test[:, :N_KM], test_clusters):.4f}")
knn_acc = accuracy_score(y_test, knn.predict(X_test))
logreg_acc = accuracy_score(yl_test, log_reg.predict(Xl_test))
kmeans_acc = accuracy_score(y_test, km_pred)

print(f"\nSummary (Test Accuracy) -> KNN: {knn_acc:.4f} ({knn_acc*100:.2f}%) | Logistic Regression: {logreg_acc:.4f} ({logreg_acc*100:.2f}%) | K-Means: {kmeans_acc:.4f} ({kmeans_acc*100:.2f}%)")