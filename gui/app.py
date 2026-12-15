import streamlit as st
from PIL import Image
from utils import load_part_b, predict_image

st.set_page_config(page_title="ML Project GUI", layout="centered")
st.title("Machine Learning Project")
st.write("Predict car prices, classify flower images, and classify text using our saved models.")


@st.cache_resource
def get_part_b_models():
    return load_part_b()


tab_a, tab_b, tab_c = st.tabs([
    "Part A: Numerical (Regression)",
    "Part B: Images (Classification)",
    "Part C: Text (Classification)",
])

with tab_a:
    st.subheader("Car Price Prediction")
    st.info("Part A tab will be connected once Part A preprocessing and saved models are finalized.")

with tab_b:
    st.subheader("Flower Image Classification (daisy, rose, tulip)")
    b_models = get_part_b_models()

    model_choice = st.selectbox(
        "Choose Model",
        ["Ensemble", "KNN", "Logistic Regression", "K-Means"]
    )
    uploaded = st.file_uploader("Upload a flower image", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded Image", width=280)

        if st.button("Predict Flower", key="btn_b"):
            pred, probs, note = predict_image(img, model_choice, b_models)
            st.success(f"Predicted Class: **{pred}**")

            if note:
                st.caption(note)
            if probs:
                st.write("Class Probabilities:")
                for cls, p in probs.items():
                    st.write(f"{cls}: {p * 100:.1f}%")
                    st.progress(float(p))

with tab_c:
    st.subheader("Text Classification")
    st.info("Part C tab will be connected once Part C preprocessing and saved models are finalized.")