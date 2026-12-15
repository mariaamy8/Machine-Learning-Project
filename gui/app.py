
import streamlit as st
from PIL import Image
from utils import (
    load_part_b,
    predict_image,
    load_part_c,
    predict_text,
    load_part_c_en,
    predict_english
)
st.title("ML Project")

tab1, tab2, tab3, tab4 = st.tabs([
    "Part A: Cars",
    "Part B: Flowers",
    "Part C: Arabic Text",
    "NLP.Text (ENG)"
])
with tab1:
    st.header("Car Price Prediction")
    st.write("Part A will be added once the models are ready.")
with tab2:
    st.header("Flower Classification")
    b = load_part_b()
    choice = st.selectbox(
        "Model",
        ["Ensemble", "KNN", "Logistic Regression", "K-Means"]
    )
    file = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png"]
    )
    if file is not None:
        img = Image.open(file)
        st.image(img, width=250)
        if st.button("Predict", key="b_btn"):
            pred, probs = predict_image(img, choice, b)
            st.success(f"Prediction: {pred}")
            if probs:
                for cls, p in probs.items():
                    st.write(f"{cls}: {p * 100:.1f}%")
                    st.progress(float(p))

with tab3:
    st.header("Arabic Text Classification")

    c = load_part_c()

    choice = st.selectbox(
        "Model",
        ["Logistic Regression", "Linear SVM"],
        key="c_model"
    )

    text = st.text_area(
        "Write Arabic text here",
        height=150
    )

    if st.button("Predict", key="c_btn") and text.strip():
        pred, probs = predict_text(text, choice, c)

        st.success(f"Category: {pred}")

        if probs:
            for cls, p in probs.items():
                st.write(f"{cls}: {p * 100:.1f}%")
                st.progress(float(p))

with tab4:
    st.header("English Text Classification")

    en = load_part_c_en()

    choice = st.selectbox(
        "Model",
        ["Logistic Regression", "Linear SVM"],
        key="en_model"
    )

    text = st.text_area(
        "Write English text here",
        height=150,
        placeholder="Enter your English text..."
    )

    if st.button("Predict", key="en_btn"):
        if text.strip():
            pred, probs = predict_english(text, choice, en)

            st.success(f"Category: {pred}")

            if probs:
                st.subheader("Class Probabilities")

                for cls, p in sorted(
                    probs.items(),
                    key=lambda x: x[1],
                    reverse=True
                ):
                    st.write(f"{cls}: {p * 100:.1f}%")
                    st.progress(float(p))

        else:
            st.warning("Please enter some English text.")
