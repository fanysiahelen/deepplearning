# Deploy Klasifikasi Mata Uang ASEAN (MobileNetV3Large)

Paket ini berisi aplikasi Streamlit dan model Keras terbaik yang diberikan (`mobilenetv3_finetuned_best.keras`).

## Isi paket

- `app.py` — antarmuka dan proses prediksi.
- `models/mobilenetv3_finetuned_best.keras` — model hasil fine-tuning.
- `requirements.txt` — dependensi aplikasi.
- `.python-version` — versi Python yang disarankan untuk Streamlit Community Cloud.

## Cara menjalankan secara lokal

Disarankan menggunakan Python 3.11.

```bash
python -m venv .venv
```

Aktifkan environment, lalu jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka alamat lokal yang ditampilkan oleh Streamlit.

## Cara deploy melalui GitHub dan Streamlit Community Cloud

1. Ekstrak ZIP ini.
2. Buat repository baru di GitHub.
3. Unggah seluruh isi folder hasil ekstrak ke root repository (pastikan `app.py` berada di root).
4. Buka https://share.streamlit.io/ dan masuk menggunakan akun GitHub.
5. Pilih **Create app**, lalu pilih repository, branch, dan file utama `app.py`.
6. Deploy. Tunggu proses instalasi dependensi dan pemuatan model selesai.

Jangan mengubah struktur folder `models/` karena aplikasi membaca model dari lokasi tersebut.

## Catatan penting tentang label nominal

Notebook evaluasi yang diberikan menunjukkan bahwa model mempunyai dua output:
- `country_output`: 10 kelas negara.
- `denomination_output`: 89 kelas nominal.

Notebook memuat nama 10 negara, tetapi nama/urutan 89 kelas nominal berasal dari `metadata_dataset.csv` dan file metadata tersebut tidak disertakan. Karena itu, aplikasi saat ini menampilkan indeks seperti **Kelas nominal ke-0** untuk output nominal.

Agar aplikasi menampilkan nama nominal sebenarnya:
1. Ambil kolom `kelas` dari `metadata_dataset.csv`, hilangkan duplikasi berdasarkan `label_nominal`, lalu urutkan berdasarkan `label_nominal` secara menaik.
2. Simpan 89 nama kelas dalam file `nominal_labels.json` di root proyek sebagai JSON array, dengan urutan indeks label 0 sampai 88.

Contoh format (isi dengan 89 nama kelas sebenarnya, jangan gunakan contoh ini sebagai label final):

```json
[
  "Nama kelas untuk label 0",
  "Nama kelas untuk label 1"
]
```

Aplikasi hanya menggunakan file tersebut jika berisi tepat 89 nama kelas.

## Preprocessing

Aplikasi mengikuti langkah evaluasi di notebook:
- Membaca gambar sebagai RGB.
- Resize menjadi 224 × 224 menggunakan BILINEAR.
- Mengubah array menjadi `float32`.
- Tidak melakukan normalisasi tambahan; nilai piksel tetap pada rentang 0–255.

Model menghasilkan prediksi negara dan nominal sekaligus. Urutan output mengikuti notebook: output pertama negara dan output kedua nominal.

## Catatan deployment

File model berukuran sekitar 13 MB. Jika Streamlit Community Cloud gagal memasang TensorFlow atau kehabisan resource, periksa log deployment dan sesuaikan versi Python/dependensi dengan runtime yang tersedia.
