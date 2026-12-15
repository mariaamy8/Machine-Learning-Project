import re, json, joblib, unicodedata
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import rgb_to_hsv
from skimage.feature import hog
import nltk
from nltk import pos_tag
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet, stopwords

B_DIR = "part_b_images/models"
C_DIR = "Arabic_Text_Classification_ML/models"

ARABIC_CLASSES = ["Culture", "Finance", "Medical", "Politics", "Religion", "Sports", "Tech"]
ALEF_MAP = str.maketrans({'أ': 'ا', 'إ': 'ا', 'آ': 'ا'})
DIGIT_MAP = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')
url_pattern = re.compile(r'https?://\S+|www\.\S+')


@st.cache_resource
def load_part_b():
    with open(f"{B_DIR}/metadata.json") as f:
        meta = json.load(f)
    return {
        "meta": meta,
        "scaler": joblib.load(f"{B_DIR}/scaler.pkl"),
        "weights": np.load(f"{B_DIR}/feature_weights.npy"),
        "pca": joblib.load(f"{B_DIR}/pca.pkl"),
        "logreg": joblib.load(f"{B_DIR}/logreg_model.pkl"),
        "knn": joblib.load(f"{B_DIR}/knn_model.pkl"),
        "kmeans": joblib.load(f"{B_DIR}/kmeans_model.pkl"),
        "ensemble": joblib.load(f"{B_DIR}/ensemble_model.pkl"),
    }


def extract_features(img, img_size):
    w, h = img.size
    s = min(w, h)
    img = img.convert("RGB").crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize(tuple(img_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0

    hog_f = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")

    hsv = rgb_to_hsv(arr)
    H, W, _ = hsv.shape
    patches = [
        (hsv[H//4:3*H//4, W//4:3*W//4], (8, 4, 4)),
        (hsv[:H//2, :W//2], (6, 4, 4)), (hsv[:H//2, W//2:], (6, 4, 4)),
        (hsv[H//2:, :W//2], (6, 4, 4)), (hsv[H//2:, W//2:], (6, 4, 4)),
    ]
    color_f = []
    for p, bins in patches:
        hist, _ = np.histogramdd(p.reshape(-1, 3), bins=bins, range=[(0, 1)] * 3)
        color_f.append(np.sqrt(hist.ravel() / (hist.sum() + 1e-8)))

    return np.concatenate([hog_f] + color_f).reshape(1, -1)


def predict_image(img, model_name, b):
    classes = b["meta"]["selected_classes"]
    x_pca = b["pca"].transform(b["scaler"].transform(extract_features(img, b["meta"]["img_size"])) * b["weights"])

    if model_name in ("Logistic Regression", "KNN"):
        pkg = b["logreg"] if model_name == "Logistic Regression" else b["knn"]
        n = int(pkg["params"]["features"].split("-")[1])
        probs = pkg["model"].predict_proba(x_pca[:, :n])[0]
        return classes[np.argmax(probs)], dict(zip(classes, probs))

    if model_name == "K-Means":
        pkg = b["kmeans"]
        c = pkg["model"].predict(x_pca[:, :pkg["n_pca"]])[0]
        return f"{classes[pkg['mapping'][c]]} (Cluster {c})", None

    ens = b["ensemble"]
    p_lr = b["logreg"]["model"].predict_proba(x_pca[:, :ens["lr_n_pca"]])
    p_knn = b["knn"]["model"].predict_proba(x_pca[:, :ens["knn_n_pca"]])
    probs = (ens["w_lr"] * p_lr + (1 - ens["w_lr"]) * p_knn)[0] if ens["type"] == "voting" else ens["meta_model"].predict_proba(np.hstack([p_lr, p_knn]))[0]
    return classes[np.argmax(probs)], dict(zip(classes, probs))


def clean_arabic_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = url_pattern.sub(' ', text).translate(ALEF_MAP).translate(DIGIT_MAP).replace('ى', 'ي').replace('ة', 'ه')
    chars = [
        ' ' if unicodedata.category(ch).startswith('P') else ch
        for ch in text
        if not ((unicodedata.category(ch) == 'Mn' and 'ARABIC' in unicodedata.name(ch, '')) or ch == 'ـ')
    ]
    return ' '.join(''.join(chars).split())


@st.cache_resource
def load_part_c():
    return {
        "tfidf": joblib.load(f"{C_DIR}/arabic_tfidf_vectorizer.pkl"),
        "logreg": joblib.load(f"{C_DIR}/arabic_logistic_regression_model.pkl")["model"],
        "svm": joblib.load(f"{C_DIR}/arabic_svm_model.pkl")["model"],
    }


def predict_text(text, model_name, c):
    vec = c["tfidf"].transform([clean_arabic_text(text)])
    model = c["logreg"] if model_name == "Logistic Regression" else c["svm"]
    pred = model.predict(vec)[0]
    probs = dict(zip(model.classes_, model.predict_proba(vec)[0])) if model_name == "Logistic Regression" else None

    return pred, probs

def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


@st.cache_resource
def load_part_c_en():
    for pkg in ["punkt_tab", "averaged_perceptron_tagger_eng", "wordnet", "omw-1.4", "stopwords"]:
        nltk.download(pkg, quiet=True)

    stop_words = set(stopwords.words("english"))
    stop_words.difference_update({"not", "no", "nor"})

    return {
        "logreg": joblib.load("part_c_text/Models2/eng_logreg.pkl"),
        "svm": joblib.load("part_c_text/Models2/eng_svm.pkl"),
        "lemmatizer": WordNetLemmatizer(),
        "stop_words": stop_words,
    }


def clean_english_text(text, lemmatizer, stop_words):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    words = word_tokenize(text)
    lemmas = [lemmatizer.lemmatize(w, pos=get_wordnet_pos(t)) for w, t in pos_tag(words)]
    return " ".join(w for w in lemmas if w not in stop_words)


def predict_english(text, model_name, en):
    clean = clean_english_text(text, en["lemmatizer"], en["stop_words"])
    model = en["logreg"] if model_name == "Logistic Regression" else en["svm"]
    pred = model.predict([clean])[0]
    probs = dict(zip(model.classes_, model.predict_proba([clean])[0])) if model_name == "Logistic Regression" else None
    return pred, probs



A_DIR = "part_a_numerical/models"
A_DATA = "part_a_numerical/Car_details_v3.csv"
A_MODELS = ["Linear Regression", "KNN (sklearn)", "KNN (from scratch)"]


@st.cache_resource
def load_part_a():
    return {
        "meta": joblib.load(f"{A_DIR}/gui_metadata.pkl"),
        "latest_year": int(pd.read_csv(A_DATA, usecols=["year"])["year"].max()),
        "preprocessor": joblib.load(f"{A_DIR}/preprocessor.pkl"),
        "lr": joblib.load(f"{A_DIR}/linear_regression_sklearn.pkl"),
        "knn_sk": joblib.load(f"{A_DIR}/knn_regressor_sklearn.pkl"),
        "knn_scratch": joblib.load(f"{A_DIR}/knn_regressor_scratch.pkl"),
    }


def knn_predict_scratch(X_train, y_train, X_query, k, weights="distance", p=1):
    preds = []
    for x in X_query:
        if p == 1:
            dists = np.sum(np.abs(X_train - x), axis=1)
        elif p == 2:
            dists = np.sqrt(np.sum((X_train - x) ** 2, axis=1))
        else:
            dists = np.sum(np.abs(X_train - x) ** p, axis=1) ** (1 / p)

        nn_idx = np.argsort(dists)[:k]
        nn_dists = dists[nn_idx]
        nn_y = y_train[nn_idx]

        if weights == "uniform":
            preds.append(np.mean(nn_y))
        else:
            if np.any(nn_dists == 0):
                preds.append(np.mean(nn_y[nn_dists == 0]))
            else:
                w = 1.0 / nn_dists
                preds.append(np.sum(w * nn_y) / np.sum(w))
    return np.array(preds)


def predict_price(car, model_name, a):
    features = dict(car)
    features["car_age"] = a["latest_year"] - features.pop("year")
    row = pd.DataFrame([features])[a["meta"]["feature_cols"]]

    if model_name == "Linear Regression":
        pkg = a["lr"]
        pred = pkg["pipeline"].predict(row)[0]
        if pkg["use_log_target"]:
            pred = np.expm1(pred)
    elif model_name == "KNN (sklearn)":
        pred = a["knn_sk"]["pipeline"].predict(row)[0]
    else:
        pkg = a["knn_scratch"]
        X_query = np.array(a["preprocessor"].transform(row), dtype=float)
        pred = knn_predict_scratch(pkg["X_train"], pkg["y_train"], X_query, **pkg["best_params"])[0]

    return float(max(pred, 0))
