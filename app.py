import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Heart Disease Classification",
    page_icon="❤️",
    layout="wide"
)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("heart.csv")

data = load_data()

# Untuk visualisasi
data["Disease"] = data["target"].map({
    0: "No Disease",
    1: "Disease"
})

data["Gender"] = data["sex"].map({
    0: "Female",
    1: "Male"
})

# =========================
# LOAD MODEL
# =========================
model = joblib.load("heart_disease_model.pkl")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("❤️ Heart Disease Project")

menu = st.sidebar.radio(
    "Pilih Menu",
    [
        "Home",
        "Visualisasi EDA",
        "Prediksi",
        "Tentang Project"
    ]
)

# =========================
# HOME
# =========================
if menu == "Home":

    st.title("❤️ Heart Disease Classification")

    st.markdown("""
    ### Project UAS Data Science

    Project ini merupakan pengembangan dari project UTS yang sebelumnya
    berfokus pada Exploratory Data Analysis (EDA).

    Pada tahap UAS dilakukan pengembangan menggunakan:

    - Decision Tree Classifier
    - Hyperparameter Tuning (GridSearchCV)
    - Accuracy Evaluation
    - Precision Evaluation
    - Recall Evaluation
    - Confusion Matrix
    """)

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Jumlah Data", "303")

    with col2:
        st.metric("Jumlah Fitur", "13")

    with col3:
        st.metric("Accuracy", "78.69%")

    with col4:
        st.metric("Best CV Score", "80.15%")

    st.divider()

    st.subheader("Metode")

    st.info("""
    Algoritma yang digunakan adalah Decision Tree
    dengan Hyperparameter Tuning menggunakan GridSearchCV.
    """)

# =========================
# VISUALISASI EDA
# =========================
elif menu == "Visualisasi EDA":

    st.title("📊 Exploratory Data Analysis")

    tab1, tab2 = st.tabs([
        "Distribusi Target",
        "Heatmap Korelasi"
    ])

    with tab1:

        st.subheader("Distribusi Penyakit Jantung")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.countplot(
            data=data,
            x="Disease",
            ax=ax
        )

        ax.set_title("Distribusi Penyakit Jantung")

        st.pyplot(fig)

    with tab2:

        st.subheader("Heatmap Korelasi")

        fig, ax = plt.subplots(figsize=(12, 8))

        sns.heatmap(
            data.corr(numeric_only=True),
            cmap="coolwarm",
            ax=ax
        )

        st.pyplot(fig)

# =========================
# PREDIKSI
# =========================
elif menu == "Prediksi":

    st.title("🔍 Prediksi Penyakit Jantung")

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider("Usia", 20, 100, 50)

        sex = st.selectbox(
            "Jenis Kelamin",
            ["Laki-laki", "Perempuan"]
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [0, 1, 2, 3]
        )

        trestbps = st.number_input(
            "Tekanan Darah",
            80,
            250,
            120
        )

        chol = st.number_input(
            "Kolesterol",
            100,
            600,
            200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120",
            [0, 1]
        )

        restecg = st.selectbox(
            "Rest ECG",
            [0, 1, 2]
        )

    with col2:

        thalach = st.number_input(
            "Maximum Heart Rate",
            60,
            250,
            150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1]
        )

        oldpeak = st.number_input(
            "Old Peak",
            0.0,
            10.0,
            1.0
        )

        slope = st.selectbox(
            "Slope",
            [0, 1, 2]
        )

        ca = st.selectbox(
            "CA",
            [0, 1, 2, 3, 4]
        )

        thal = st.selectbox(
            "Thal",
            [0, 1, 2, 3]
        )

    if st.button("Prediksi"):

        sex_value = 1 if sex == "Laki-laki" else 0

        input_data = pd.DataFrame(
            [[
                age,
                sex_value,
                cp,
                trestbps,
                chol,
                fbs,
                restecg,
                thalach,
                exang,
                oldpeak,
                slope,
                ca,
                thal
            ]],
            columns=[
                "age",
                "sex",
                "cp",
                "trestbps",
                "chol",
                "fbs",
                "restecg",
                "thalach",
                "exang",
                "oldpeak",
                "slope",
                "ca",
                "thal"
            ]
        )

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠️ Terindikasi Penyakit Jantung")
        else:
            st.success("✅ Tidak Terindikasi Penyakit Jantung")

# =========================
# ABOUT
# =========================
elif menu == "Tentang Project":

    st.title("📚 Tentang Project")

    st.subheader("Dataset")

    st.write("""
    Dataset : Heart Disease Dataset

    Jumlah Data : 303

    Jumlah Fitur : 13
    """)

    st.subheader("Best Parameter")

    st.code("""
criterion = entropy
max_depth = 3
min_samples_split = 2
min_samples_leaf = 1
""")

    st.subheader("Hasil Evaluasi")

    st.write("""
Accuracy : 78.69%

Precision:
- No Disease : 83%
- Disease : 76%

Recall:
- No Disease : 68%
- Disease : 88%

Best CV Score : 80.15%
""")

    st.subheader("Pengembangan UTS → UAS")

    st.success("""
UTS:
- Data Understanding
- Exploratory Data Analysis

UAS:
- Decision Tree Classification
- Hyperparameter Tuning
- Accuracy Evaluation
- Precision Evaluation
- Recall Evaluation
- Confusion Matrix
""")