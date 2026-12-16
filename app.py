import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "mobilenetv3_finetuned_best.keras"
LABELS_PATH = APP_DIR / "nominal_labels.json"

COUNTRY_LABELS = [
    "Brunei", "Cambodia", "Indonesia", "Laos", "Malaysia",
    "Myanmar", "Philippines", "Singapore", "Thailand", "Vietnam"
]
IMAGE_SIZE = (224, 224)


st.set_page_config(
    page_title="Klasifikasi Mata Uang ASEAN",
    page_icon="💵",
    layout="centered"
)


@st.cache_resource(show_spinner="Memuat model MobileNetV3Large...")
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def load_nominal_labels():
    """File opsional berisi list 89 nama kelas sesuai urutan label_nominal."""
    if LABELS_PATH.exists():
        try:
            data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) == 89:
                return [str(x) for x in data]
        except (json.JSONDecodeError, OSError):
            pass
    return [f"Kelas nominal ke-{i}" for i in range(89)]


def preprocess_image(image: Image.Image) -> np.ndarray:
    # Disamakan dengan notebook evaluasi: RGB, resize BILINEAR,
    # float32, tanpa normalisasi tambahan (rentang piksel 0-255).
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE, resample=Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def unpack_predictions(prediction):
    # Urutan output mengikuti notebook: [country_output, denomination_output].
    if isinstance(prediction, dict):
        country = prediction.get("country_output")
        denomination = prediction.get("denomination_output")
    elif isinstance(prediction, (list, tuple)) and len(prediction) >= 2:
        country, denomination = prediction[0], prediction[1]
    else:
        raise ValueError(
            "Output model tidak sesuai. Model diharapkan memiliki dua output: "
            "country_output dan denomination_output."
        )
    if country is None or denomination is None:
        raise ValueError("Output klasifikasi negara atau nominal tidak ditemukan.")
    return np.asarray(country)[0], np.asarray(denomination)[0]


def show_top_predictions(probabilities, labels, title, top_k=5):
    top_indices = np.argsort(probabilities)[::-1][:top_k]
    st.markdown(f"**{title}**")
    for idx in top_indices:
        score = float(probabilities[idx])
        st.write(f"{labels[int(idx)]} — {score * 100:.2f}%")
        st.progress(min(max(score, 0.0), 1.0))


st.title("Klasifikasi Mata Uang ASEAN")
st.caption(
    "Prediksi negara dan kelas nominal menggunakan model "
    "MobileNetV3Large hasil fine-tuning."
)

if not MODEL_PATH.exists():
    st.error(
        "File model tidak ditemukan. Pastikan "
        "`mobilenetv3_finetuned_best.keras` berada di folder `models/`."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Unggah gambar mata uang",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        left, right = st.columns([1, 1])
        with left:
            st.image(image, caption="Gambar yang diunggah", use_container_width=True)
        with right:
            st.write("**Informasi gambar**")
            st.write(f"Ukuran asli: {image.width} × {image.height}")
            st.write("Input model: 224 × 224 piksel (RGB)")

        if st.button("Klasifikasikan gambar", type="primary", use_container_width=True):
            try:
                model = load_model()
                input_array = preprocess_image(image)
                with st.spinner("Model sedang melakukan prediksi..."):
                    raw_prediction = model.predict(input_array, verbose=0)
                country_probs, nominal_probs = unpack_predictions(raw_prediction)

                if len(country_probs) != 10 or len(nominal_probs) != 89:
                    st.error(
                        "Dimensi output model tidak sesuai dengan notebook "
                        f"(negara={len(country_probs)}, nominal={len(nominal_probs)})."
                    )
                    st.stop()

                country_idx = int(np.argmax(country_probs))
                nominal_idx = int(np.argmax(nominal_probs))
                nominal_labels = load_nominal_labels()

                st.success("Prediksi selesai.")
                result1, result2 = st.columns(2)
                with result1:
                    st.metric("Prediksi negara", COUNTRY_LABELS[country_idx])
                    st.metric("Keyakinan negara", f"{country_probs[country_idx] * 100:.2f}%")
                with result2:
                    st.metric("Prediksi nominal", nominal_labels[nominal_idx])
                    st.metric("Keyakinan nominal", f"{nominal_probs[nominal_idx] * 100:.2f}%")

                st.divider()
                st.subheader("Lima prediksi teratas")
                c1, c2 = st.columns(2)
                with c1:
                    show_top_predictions(country_probs, COUNTRY_LABELS, "Negara")
                with c2:
                    show_top_predictions(nominal_probs, nominal_labels, "Nominal")

                st.info(
                    "Persentase merupakan probabilitas keluaran model, bukan jaminan "
                    "bahwa prediksi benar. Pastikan gambar cukup jelas dan mata uang "
                    "terlihat utuh."
                )
            except Exception as exc:
                st.error(f"Prediksi gagal: {exc}")
    except Exception as exc:
        st.error(f"Gambar tidak dapat dibaca: {exc}")
else:
    st.info("Unggah gambar untuk memulai klasifikasi.")
