
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Identifikasi Mata Uang ASEAN",
    page_icon="💵",
    layout="wide"
)

MODEL_PATH = "models/mobilenetv3_finetuned_best.keras"
METADATA_PATH = "metadata_dataset.csv"

IMG_SIZE = (224, 224)

COUNTRY_LABELS = [
    "Brunei",
    "Cambodia",
    "Indonesia",
    "Laos",
    "Malaysia",
    "Myanmar",
    "Philippines",
    "Singapore",
    "Thailand",
    "Vietnam"
]

# ==========================================
# CSS TAMPILAN
# ==========================================

st.markdown("""
<style>
.nominal-box {
    font-size: 30px;
    font-weight: 600;
    line-height: 1.4;
    white-space: normal;
    overflow-wrap: anywhere;
    word-break: break-word;
    margin-top: 5px;
    margin-bottom: 15px;
}

.result-label {
    font-size: 16px;
    color: #b8b8b8;
    margin-bottom: 5px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )
    return model


# ==========================================
# LOAD LABEL NOMINAL
# ==========================================

@st.cache_data
def load_nominal_labels():

    metadata_file = Path(METADATA_PATH)

    if not metadata_file.exists():
        return None

    df = pd.read_csv(metadata_file)

    required_columns = ["label_nominal", "kelas"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Kolom '{col}' tidak ditemukan pada metadata."
            )

    nominal_df = (
        df[["label_nominal", "kelas"]]
        .drop_duplicates()
        .sort_values("label_nominal")
        .reset_index(drop=True)
    )

    return nominal_df["kelas"].astype(str).tolist()


# ==========================================
# PREPROCESSING GAMBAR
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# PREDIKSI MODEL
# ==========================================

def predict_image(model, image_array):

    predictions = model.predict(
        image_array,
        verbose=0
    )

    # Model memiliki dua output:
    # Output pertama = negara
    # Output kedua = nominal

    if isinstance(predictions, (list, tuple)):

        if len(predictions) != 2:
            raise ValueError(
                "Model harus menghasilkan dua output."
            )

        country_prediction = predictions[0]
        nominal_prediction = predictions[1]

    elif isinstance(predictions, dict):

        output_names = model.output_names

        if len(output_names) != 2:
            raise ValueError(
                "Nama output model tidak sesuai."
            )

        country_prediction = predictions[output_names[0]]
        nominal_prediction = predictions[output_names[1]]

    else:
        raise ValueError(
            "Format output model tidak dikenali."
        )

    country_prediction = np.asarray(
        country_prediction
    ).reshape(-1)

    nominal_prediction = np.asarray(
        nominal_prediction
    ).reshape(-1)

    return country_prediction, nominal_prediction


# ==========================================
# TAMPILAN DETAIL TOP 5
# ==========================================

def show_top_predictions(title, probabilities, labels):

    st.subheader(title)

    top_indices = np.argsort(
        probabilities
    )[::-1][:5]

    for index in top_indices:

        confidence = float(
            probabilities[index] * 100
        )

        st.write(
            f"**{labels[index]} — {confidence:.2f}%**"
        )

        st.progress(
            min(max(confidence / 100, 0.0), 1.0)
        )


# ==========================================
# JUDUL APLIKASI
# ==========================================

st.title("💵 Identifikasi Mata Uang ASEAN")

st.write(
    "Unggah gambar uang untuk mengidentifikasi "
    "negara asal dan nominal mata uang menggunakan "
    "model MobileNetV3Large."
)

st.divider()


# ==========================================
# UPLOAD GAMBAR
# ==========================================

uploaded_file = st.file_uploader(
    "Upload gambar uang",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])

    with col1:

        st.subheader("Gambar yang Diunggah")

        st.image(
            image,
            caption="Gambar mata uang",
            use_container_width=True
        )

    with col2:

        st.subheader("Proses Identifikasi")

        if st.button(
            "Identifikasi Mata Uang",
            type="primary",
            use_container_width=True
        ):

            try:

                # Load model dan label
                model = load_model()
                nominal_labels = load_nominal_labels()

                if nominal_labels is None:
                    st.error(
                        "File metadata_dataset.csv tidak ditemukan. "
                        "Masukkan file tersebut ke folder utama repository."
                    )
                    st.stop()

                # Preprocessing
                image_array = preprocess_image(image)

                # Prediksi
                country_probs, nominal_probs = predict_image(
                    model,
                    image_array
                )

                # Validasi jumlah kelas
                if len(country_probs) != len(COUNTRY_LABELS):
                    raise ValueError(
                        "Jumlah output negara tidak sesuai dengan label."
                    )

                if len(nominal_probs) != len(nominal_labels):
                    raise ValueError(
                        "Jumlah output nominal tidak sesuai dengan "
                        "jumlah kelas pada metadata_dataset.csv."
                    )

                # Ambil hasil prediksi tertinggi
                country_index = int(
                    np.argmax(country_probs)
                )

                nominal_index = int(
                    np.argmax(nominal_probs)
                )

                country_pred = COUNTRY_LABELS[country_index]
                nominal_pred = nominal_labels[nominal_index]

                country_conf = float(
                    country_probs[country_index] * 100
                )

                nominal_conf = float(
                    nominal_probs[nominal_index] * 100
                )

                st.success("Identifikasi selesai!")

                st.divider()

                # ==================================
                # HASIL IDENTIFIKASI
                # ==================================

                st.header("Hasil Identifikasi")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.markdown(
                        '<div class="result-label">Negara Asal</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(f"## {country_pred}")

                    st.markdown(
                        '<div class="result-label">Keyakinan Negara</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"### {country_conf:.2f}%"
                    )

                with result_col2:

                    st.markdown(
                        '<div class="result-label">Nominal Mata Uang</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="nominal-box">{nominal_pred}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        '<div class="result-label">Keyakinan Nominal</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f"### {nominal_conf:.2f}%"
                    )

                st.divider()

                # ==================================
                # DETAIL PREDIKSI
                # ==================================

                detail_col1, detail_col2 = st.columns(2)

                with detail_col1:

                    show_top_predictions(
                        "Detail Prediksi Negara",
                        country_probs,
                        COUNTRY_LABELS
                    )

                with detail_col2:

                    show_top_predictions(
                        "Detail Prediksi Nominal",
                        nominal_probs,
                        nominal_labels
                    )

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat identifikasi: {e}"
                )

