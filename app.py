
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import csv
from pathlib import Path
from PIL import Image

# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "mobilenetv3_finetuned_best.keras"

COUNTRY_NAMES = [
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

IMAGE_SIZE = (224, 224)

st.set_page_config(
    page_title="Klasifikasi Mata Uang ASEAN",
    page_icon="💵",
    layout="centered"
)


# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==========================================
# MEMUAT LABEL NOMINAL
# ==========================================

def load_nominal_labels():

    # Pilihan pertama: JSON
    json_path = BASE_DIR / "nominal_labels.json"

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            labels = json.load(f)

        if len(labels) == 89:
            return labels

    # Pilihan kedua: CSV metadata dari dataset
    csv_path = BASE_DIR / "metadata_dataset.csv"

    if csv_path.exists():

        mapping = {}

        with open(
            csv_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:
                label = int(row["label_nominal"])
                nama = row["kelas"]

                if label not in mapping:
                    mapping[label] = nama

        if len(mapping) == 89:
            return [
                mapping[i] for i in range(89)
            ]

    # Fallback jika metadata belum tersedia
    return [
        f"Kelas nominal ke-{i}"
        for i in range(89)
    ]


# ==========================================
# PREPROCESSING GAMBAR
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        resample=Image.Resampling.BILINEAR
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
# MEMBACA DUA OUTPUT MODEL
# ==========================================

def get_predictions(raw_prediction, model):

    if isinstance(raw_prediction, dict):

        keys = list(raw_prediction.keys())

        country_key = next(
            (
                k for k in keys
                if "country" in k.lower()
                or "negara" in k.lower()
            ),
            None
        )

        nominal_key = next(
            (
                k for k in keys
                if "denomination" in k.lower()
                or "nominal" in k.lower()
            ),
            None
        )

        # Jika nama output tidak dikenali,
        # gunakan urutan output model.
        if country_key is None or nominal_key is None:

            output_names = list(model.output_names)

            if len(output_names) == 2:
                country_key = output_names[0]
                nominal_key = output_names[1]

        if (
            country_key not in raw_prediction
            or nominal_key not in raw_prediction
        ):
            raise ValueError(
                "Tidak dapat menemukan kedua output model."
            )

        country_probs = raw_prediction[country_key]
        nominal_probs = raw_prediction[nominal_key]

    elif isinstance(raw_prediction, (list, tuple)):

        if len(raw_prediction) != 2:
            raise ValueError(
                f"Model menghasilkan {len(raw_prediction)} output, "
                "seharusnya 2 output."
            )

        # Mengikuti urutan pada notebook Colab
        country_probs = raw_prediction[0]
        nominal_probs = raw_prediction[1]

    else:
        raise ValueError(
            "Format output model tidak dikenali."
        )

    country_probs = np.asarray(country_probs)
    nominal_probs = np.asarray(nominal_probs)

    # Mengambil hasil untuk satu gambar
    country_probs = country_probs.reshape(-1, 10)[0]
    nominal_probs = nominal_probs.reshape(-1, 89)[0]

    return country_probs, nominal_probs


# ==========================================
# TAMPILAN APLIKASI
# ==========================================

st.title("💵 Klasifikasi Mata Uang ASEAN")

st.write(
    "Unggah gambar uang untuk mengetahui "
    "negara asal dan nominal mata uang."
)

st.divider()

if not MODEL_PATH.exists():

    st.error(
        "File model tidak ditemukan. "
        "Periksa folder models."
    )

    st.stop()


uploaded_file = st.file_uploader(
    "Upload gambar mata uang",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Gambar mata uang yang diunggah",
            use_container_width=True
        )

        if st.button(
            "Identifikasi Mata Uang",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Sedang melakukan klasifikasi..."):

                model = load_model()

                input_image = preprocess_image(image)

                raw_prediction = model.predict(
                    input_image,
                    verbose=0
                )

                # Mengambil kedua hasil prediksi
                country_probs, nominal_probs = get_predictions(
                    raw_prediction,
                    model
                )

                # Mengambil indeks probabilitas tertinggi
                country_index = int(
                    np.argmax(country_probs)
                )

                nominal_index = int(
                    np.argmax(nominal_probs)
                )

                # Mengambil nama kelas nominal
                nominal_names = load_nominal_labels()

                country_result = COUNTRY_NAMES[country_index]

                nominal_result = nominal_names[nominal_index]

                country_confidence = float(
                    country_probs[country_index] * 100
                )

                nominal_confidence = float(
                    nominal_probs[nominal_index] * 100
                )

            # ==================================
            # HASIL KLASIFIKASI
            # ==================================

            st.success("Identifikasi selesai!")

            st.subheader("Hasil Identifikasi")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Negara Asal",
                    country_result
                )

                st.metric(
                    "Keyakinan Negara",
                    f"{country_confidence:.2f}%"
                )

            with col2:

                st.metric(
                    "Nominal Mata Uang",
                    nominal_result
                )

                st.metric(
                    "Keyakinan Nominal",
                    f"{nominal_confidence:.2f}%"
                )

            st.divider()

            # ==================================
            # TOP 5 PREDIKSI NEGARA
            # ==================================

            st.subheader("Detail Prediksi Negara")

            top_country = np.argsort(
                country_probs
            )[::-1][:5]

            for idx in top_country:

                score = float(country_probs[idx])

                st.write(
                    f"{COUNTRY_NAMES[idx]} — {score * 100:.2f}%"
                )

                st.progress(
                    min(max(score, 0), 1)
                )

            # ==================================
            # TOP 5 PREDIKSI NOMINAL
            # ==================================

            st.divider()

            st.subheader("Detail Prediksi Nominal")

            top_nominal = np.argsort(
                nominal_probs
            )[::-1][:5]

            for idx in top_nominal:

                score = float(nominal_probs[idx])

                st.write(
                    f"{nominal_names[idx]} — {score * 100:.2f}%"
                )

                st.progress(
                    min(max(score, 0), 1)
                )

            st.caption(
                "Hasil klasifikasi merupakan prediksi model "
                "berdasarkan gambar yang diunggah."
            )

    except Exception as e:

        st.error(
            f"Terjadi kesalahan saat klasifikasi: {e}"
        )
