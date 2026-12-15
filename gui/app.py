
import streamlit as st
from PIL import Image
from utils import (
    load_part_a,
    predict_price,
    A_MODELS,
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
    a = load_part_a()
    cats = a["meta"]["categories"]
    d = a["meta"]["numeric_defaults"]

    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Brand", cats["brand"], key="a_brand")
        year = st.number_input("Year of manufacture", min_value=1983, max_value=a["latest_year"],
                               value=a["latest_year"] - int(d["car_age"]), step=1, key="a_year")
        km_driven = st.number_input("Kilometers driven", min_value=0, value=int(d["km_driven"]), step=1000, key="a_km")
        fuel = st.selectbox("Fuel type", cats["fuel"], key="a_fuel")
        seller_type = st.selectbox("Seller type", cats["seller_type"], key="a_seller")
        transmission = st.selectbox("Transmission", cats["transmission"], key="a_transmission")
        owner = st.selectbox("Owner", cats["owner"], key="a_owner")
    with col2:
        engine = st.number_input("Engine (CC)", min_value=0.0, value=d["engine"], step=10.0, key="a_engine")
        max_power = st.number_input("Max power (bhp)", min_value=0.0, value=d["max_power"], step=1.0, key="a_power")
        mileage_value = st.number_input("Mileage", min_value=0.0, value=d["mileage_value"], step=0.1, key="a_mileage")
        mileage_unit = st.radio("Mileage unit", ["kmpl", "km/kg"], horizontal=True, key="a_unit")
        torque_nm = st.number_input("Torque (Nm)", min_value=0.0, value=d["torque_nm"], step=1.0, key="a_torque")
        torque_rpm = st.number_input("Torque (rpm)", min_value=0.0, value=d["torque_rpm"], step=100.0, key="a_rpm")
        seats = st.number_input("Seats", min_value=2, max_value=14, value=int(d["seats"]), step=1, key="a_seats")

    choice_a = st.selectbox("Model", A_MODELS, key="a_model")

    if st.button("Predict", key="a_btn"):
        car = {
            "year": int(year),
            "brand": brand,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "km_driven": float(km_driven),
            "engine": float(engine),
            "max_power": float(max_power),
            "seats": float(seats),
            "mileage_value": float(mileage_value),
            "is_km_per_kg": int(mileage_unit == "km/kg"),
            "torque_nm": float(torque_nm),
            "torque_rpm": float(torque_rpm),
        }
        price = predict_price(car, choice_a, a)
        st.success(f"Estimated selling price: ₹{price:,.0f}")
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
