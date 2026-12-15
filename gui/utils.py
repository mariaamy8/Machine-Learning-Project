import json
import joblib
import numpy as np
from pathlib import Path
from PIL import Image
from matplotlib.colors import rgb_to_hsv
from skimage.feature import hog

BASE_DIR = Path(__file__).resolve().parent.parent
PART_B_MODELS = BASE_DIR / "part_b_images" / "models"


def load_part_b():
    with open(PART_B_MODELS / "metadata.json", "r") as f:
        meta = json.load(f)

    return {
        "meta": meta,
        "scaler": joblib.load(PART_B_MODELS / "scaler.pkl"),
        "weights": np.load(PART_B_MODELS / "feature_weights.npy"),
        "pca": joblib.load(PART_B_MODELS / "pca.pkl"),
        "logreg": joblib.load(PART_B_MODELS / "logreg_model.pkl"),
        "knn": joblib.load(PART_B_MODELS / "knn_model.pkl"),
        "kmeans": joblib.load(PART_B_MODELS / "kmeans_model.pkl"),
        "ensemble": joblib.load(PART_B_MODELS / "ensemble_model.pkl"),
    }


def square_crop(img):
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))


def hsv_hist(patch, bins):
    hist, _ = np.histogramdd(patch.reshape(-1, 3), bins=bins, range=[(0, 1)] * 3)
    return np.sqrt(hist.ravel() / (hist.sum() + 1e-8))


def extract_image_features(img, img_size):
    img = square_crop(img.convert("RGB")).resize(tuple(img_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0

    hog_feats = hog(
        gray, orientations=9, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), block_norm="L2-Hys"
    )

    hsv = rgb_to_hsv(arr)
    H, W, _ = hsv.shape
    color_feats = np.concatenate([
        hsv_hist(hsv[H//4:3*H//4, W//4:3*W//4], (8, 4, 4)),
        hsv_hist(hsv[:H//2, :W//2], (6, 4, 4)),
        hsv_hist(hsv[:H//2, W//2:], (6, 4, 4)),
        hsv_hist(hsv[H//2:, :W//2], (6, 4, 4)),
        hsv_hist(hsv[H//2:, W//2:], (6, 4, 4)),
    ])
    return np.concatenate([hog_feats, color_feats]).reshape(1, -1)


def get_n_pca(pkg):
    if "n_pca" in pkg:
        return pkg["n_pca"]
    feat = pkg.get("params", {}).get("features", "")
    if feat.startswith("PCA-") and feat != "PCA-All":
        return int(feat.split("-")[1])
    return None


def predict_image(img, model_name, b):
    classes = b["meta"]["selected_classes"]
    raw = extract_image_features(img, b["meta"]["img_size"])
    scaled = b["scaler"].transform(raw) * b["weights"]
    x_pca = b["pca"].transform(scaled)

    if model_name in ("Logistic Regression", "KNN"):
        pkg = b["logreg"] if model_name == "Logistic Regression" else b["knn"]
        n = get_n_pca(pkg)
        use_raw = pkg.get("params", {}).get("features") == "No-PCA"
        x_in = scaled if use_raw else (x_pca[:, :n] if n else x_pca)
        probs = pkg["model"].predict_proba(x_in)[0]
        pred = classes[int(np.argmax(probs))]
        return pred, dict(zip(classes, probs.tolist())), None

    if model_name == "K-Means":
        pkg = b["kmeans"]
        cluster = int(pkg["model"].predict(x_pca[:, :pkg["n_pca"]])[0])
        mapping = {int(k): int(v) for k, v in pkg["mapping"].items()}
        pred = classes[mapping[cluster]]
        return pred, None, f"Cluster {cluster} -> {pred}"

    # Ensemble (supports both dict-based Voting/Stacking and sklearn estimator)
    ens = b["ensemble"]
    if "model" in ens:
        probs = ens["model"].predict_proba(x_pca)[0]
    else:
        p_lr = b["logreg"]["model"].predict_proba(x_pca[:, :ens["lr_n_pca"]])
        p_knn = b["knn"]["model"].predict_proba(x_pca[:, :ens["knn_n_pca"]])
        if ens["type"] == "voting":
            w = ens["w_lr"]
            probs = (w * p_lr + (1 - w) * p_knn)[0]
        else:
            probs = ens["meta_model"].predict_proba(np.hstack([p_lr, p_knn]))[0]

    pred = classes[int(np.argmax(probs))]
    return pred, dict(zip(classes, probs.tolist())), None