
import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model_breast_cancer.pkl")

st.set_page_config(page_title="Prediksi Breast Cancer")

st.title("🩺 Breast Cancer Prediction")
st.write("Aplikasi Prediksi Tumor Payudara")
st.write("Masukkan nilai fitur sel untuk melakukan prediksi.")

fitur = [
    "clump_thickness",
    "uniformity_cell_size",
    "uniformity_cell_shape",
    "marginal_adhesion",
    "single_epithelial_cell_size",
    "bare_nuclei",
    "bland_chromatin",
    "normal_nucleoli",
    "mitoses"
]

with st.form("form_prediksi"):
    nilai = {}

    for kolom in fitur:
        nilai[kolom] = st.number_input(
            kolom.replace("_", " ").title(),
            min_value=1,
            max_value=10,
            value=5,
            step=1
        )

    tombol = st.form_submit_button("Prediksi")

if tombol:
    data = pd.DataFrame([nilai], columns=fitur)

    probabilitas = model.predict_proba(data)[0, 1]

    st.subheader("Hasil Prediksi")

    if probabilitas >= 0.5:
        st.error("Prediksi Model: Malignant (Ganas)")
    else:
        st.success("Prediksi Model: Benign (Jinak)")

    st.write(f"Probabilitas ganas: {probabilitas:.2%}")

st.caption("Demo edukasi Machine Learning, bukan alat diagnosis medis.")
