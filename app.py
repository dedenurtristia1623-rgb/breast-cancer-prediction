
import streamlit as st
import pandas as pd
import joblib

# =========================
# CONFIGURATION
# =========================
st.set_page_config(
    page_title="Breast Cancer AI Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model():
    return joblib.load("model_breast_cancer.pkl")

model = load_model()

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}
[data-testid="stSidebar"] {
    background-color: #10243A;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #10243A;
}
.subtitle {
    color: #64748B;
    font-size: 15px;
}
.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
}
.metric-label {
    color: #64748B;
    font-size: 13px;
}
.metric-value {
    color: #10243A;
    font-size: 27px;
    font-weight: 800;
}
.section-title {
    color: #10243A;
    font-size: 22px;
    font-weight: 700;
}
div.stButton > button {
    background-color: #087E8B;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}
div.stButton > button:hover {
    background-color: #06636D;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# =========================
# DATA
# =========================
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

nama_fitur = {
    "clump_thickness": "Clump Thickness",
    "uniformity_cell_size": "Uniformity of Cell Size",
    "uniformity_cell_shape": "Uniformity of Cell Shape",
    "marginal_adhesion": "Marginal Adhesion",
    "single_epithelial_cell_size": "Single Epithelial Cell Size",
    "bare_nuclei": "Bare Nuclei",
    "bland_chromatin": "Bland Chromatin",
    "normal_nucleoli": "Normal Nucleoli",
    "mitoses": "Mitoses"
}

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown("# 🩺 Breast Cancer AI")
    st.caption("Machine Learning Application")
    st.divider()

    menu = st.radio(
        "NAVIGATION",
        ["Dashboard", "Prediksi", "Dataset & Model", "Tentang"]
    )

    st.divider()
    st.caption("UAS Machine Learning")
    st.caption("Breast Cancer Wisconsin (Original)")

# =========================
# DASHBOARD
# =========================
if menu == "Dashboard":

    st.markdown(
        '<div class="main-title">Breast Cancer Prediction</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Dashboard klasifikasi tumor payudara menggunakan Machine Learning.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "TOTAL DATASET", "699"),
        (c2, "JUMLAH FITUR", "9"),
        (c3, "JUMLAH KELAS", "2"),
        (c4, "MODEL TERBAIK", "Logistic Regression")
    ]

    for col, label, value in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.markdown(
        '<div class="section-title">Dataset Overview</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:
        st.markdown("#### Distribusi Kelas")
        distribusi = pd.DataFrame({
            "Kelas": ["Benign (Jinak)", "Malignant (Ganas)"],
            "Jumlah": [458, 241]
        }).set_index("Kelas")
        st.bar_chart(distribusi)

    with right:
        st.markdown("#### Informasi Dataset")
        st.write("""
        - Dataset: Breast Cancer Wisconsin (Original)
        - Total observasi: 699
        - Fitur karakteristik sel: 9
        - Kategori prediksi: 2 kelas
        - Missing value ditemukan pada fitur Bare Nuclei.
        """)

    st.info(
        "Gunakan menu Prediksi untuk mencoba klasifikasi tumor berdasarkan sembilan fitur sel."
    )

# =========================
# PREDICTION
# =========================
elif menu == "Prediksi":

    st.markdown(
        '<div class="main-title">Prediksi Tumor</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Masukkan nilai karakteristik sel untuk mendapatkan hasil prediksi.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    with st.form("form_prediksi"):

        st.markdown("### Input Karakteristik Sel")
        st.caption("Masukkan nilai pada rentang 1 sampai 10.")

        col1, col2, col3 = st.columns(3)

        nilai = {}

        for i, kolom in enumerate(fitur):
            target_col = [col1, col2, col3][i % 3]

            with target_col:
                nilai[kolom] = st.slider(
                    nama_fitur[kolom],
                    min_value=1,
                    max_value=10,
                    value=5,
                    key=kolom
                )

        st.write("")
        submit = st.form_submit_button(
            "🔍 ANALISIS PREDIKSI",
            use_container_width=True
        )

    if submit:
        data = pd.DataFrame([nilai], columns=fitur)

        probabilitas = model.predict_proba(data)[0, 1]
        hasil = model.predict(data)[0]

        st.divider()
        st.markdown("### Hasil Analisis")

        result_col, probability_col = st.columns(2)

        with result_col:
            if hasil == 1:
                st.error("MALIGNANT — GANAS")
                st.write("Model mengklasifikasikan sampel sebagai malignant.")
            else:
                st.success("BENIGN — JINAK")
                st.write("Model mengklasifikasikan sampel sebagai benign.")

        with probability_col:
            st.metric(
                "Probabilitas Kelas Malignant",
                f"{probabilitas:.2%}"
            )
            st.progress(float(probabilitas))

        st.markdown("#### Data Input")
        st.dataframe(data, use_container_width=True)

        st.caption(
            "Hasil merupakan prediksi model untuk keperluan edukasi, "
            "bukan diagnosis medis."
        )

# =========================
# DATASET & MODEL
# =========================
elif menu == "Dataset & Model":

    st.markdown(
        '<div class="main-title">Dataset & Model</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Informasi Dataset")

    st.write("""
    Dataset Breast Cancer Wisconsin (Original) digunakan untuk
    klasifikasi tumor payudara berdasarkan karakteristik sel.
    """)

    dataset_info = pd.DataFrame({
        "Informasi": [
            "Nama Dataset",
            "Jumlah Data",
            "Jumlah Fitur",
            "Jumlah Kelas",
            "Missing Value"
        ],
        "Keterangan": [
            "Breast Cancer Wisconsin (Original)",
            "699",
            "9",
            "2",
            "16 pada Bare Nuclei"
        ]
    })

    st.dataframe(dataset_info, hide_index=True, use_container_width=True)

    st.markdown("### Perbandingan Performa Model")

    hasil_model = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "K-NN",
            "Decision Tree"
        ],
        "Accuracy": [0.9571, 0.9357, 0.9214],
        "Precision": [0.9375, 0.9149, 0.8627],
        "Recall": [0.9375, 0.8958, 0.9167],
        "F1-Score": [0.9375, 0.9053, 0.8889],
        "ROC-AUC": [0.9946, 0.9474, 0.9324]
    })

    st.dataframe(
        hasil_model.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "ROC-AUC": "{:.2%}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.markdown("#### Perbandingan Accuracy")
    st.bar_chart(
        hasil_model.set_index("Model")[["Accuracy"]]
    )

    st.info(
        "Logistic Regression memperoleh accuracy tertinggi pada evaluasi data uji."
    )

# =========================
# ABOUT
# =========================

elif menu == "Tentang":

    st.markdown(
        '<div class="main-title">Tentang Aplikasi</div>',
        unsafe_allow_html=True
    )

    st.write("""
    Aplikasi Breast Cancer Prediction merupakan implementasi
    Machine Learning untuk mengklasifikasikan tumor payudara
    berdasarkan sembilan karakteristik sel.

    **Teknologi yang digunakan:**
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    - Joblib

    **Model:** Logistic Regression

    **Dataset:** Breast Cancer Wisconsin (Original)
    """)

    st.divider()
    st.markdown("### 👩‍💻 Tim Pengembang")

    st.markdown("""
    **Dede Nurtristia**  
    NIM: 241011402660

    **Nurul Safitri**  
    NIM: 241011400750

    Program Studi Informatika  
    Universitas Pamulang
    """)

    st.markdown("### Alur Sistem")

    st.write("""
    1. Pengguna memasukkan sembilan nilai fitur.
    2. Data diproses oleh model Machine Learning.
    3. Model menghasilkan klasifikasi.
    4. Aplikasi menampilkan hasil dan probabilitas.
    """)

    st.warning(
        "Aplikasi ini hanya untuk pembelajaran dan penelitian. "
        "Hasil prediksi bukan pengganti pemeriksaan tenaga medis."
    )


# =========================
# FOOTER
# =========================
st.divider()
st.caption(
    "Breast Cancer Prediction | UAS Machine Learning | 2026"
)
