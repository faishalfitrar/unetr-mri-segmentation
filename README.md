# 🧠 2D Medical Image Segmentation with UNETR

> Tugas Akhir — Implementasi arsitektur **UNETR (UNEt TRansformer)** untuk segmentasi citra medis 2D menggunakan TensorFlow/Keras.

---

## 📌 Deskripsi Proyek

Proyek ini mengimplementasikan model **UNETR 2D** (*UNEt TRansformer*) untuk melakukan segmentasi semantik pada citra medis multi-kelas. Model menggabungkan kekuatan **Vision Transformer** sebagai encoder dengan arsitektur **U-Net** sebagai decoder untuk menghasilkan prediksi segmentasi yang akurat.

Model ini menerima dua input:
1. **Patch sequences** — gambar yang dipecah menjadi patch 16×16 dan diproses oleh Transformer
2. **Raw image** — gambar asli yang digunakan oleh decoder berbasis CNN

---

## 🏗️ Arsitektur Model

```
Input Image (H × W × C)
       │
       ├──► Patch Extraction (16×16) ──► Transformer Encoder (12 layers) ──┐
       │                                                                     │
       └──► CNN Skip Connections ──────────────────────────────────────────► Decoder (Conv + Upsample)
                                                                             │
                                                                             ▼
                                                                    Segmentation Mask
```

**Komponen utama:**
- **Transformer Encoder**: Multi-Head Self-Attention + MLP + LayerNorm
- **Decoder**: Conv Block + Batch Normalization + ReLU + Upsampling
- **Output**: Softmax multi-kelas (categorical segmentation)

---

## 📊 Metrik Evaluasi

Model dievaluasi menggunakan berbagai metrik:

| Metrik | Deskripsi |
|---|---|
| **Accuracy** | Akurasi keseluruhan pixel |
| **Precision** | Presisi prediksi positif |
| **Recall (Sensitivity)** | Sensitivitas terhadap kelas target |
| **Specificity** | Kemampuan mengenali kelas negatif |
| **Dice Score** | Overlap antara prediksi dan ground truth |
| **IoU (Jaccard)** | Intersection over Union |
| **G-Mean** | Geometric Mean of Sensitivity & Specificity |
| **Cohen's Kappa** | Kesepakatan prediksi vs ground truth |

---

## 📁 Struktur Direktori

```
unetr-2d-segmentation/
│
├── notebooks/
│   └── Segmentation_2D.ipynb       # Notebook utama (training & evaluasi)
│
├── src/
│   ├── model.py                     # Definisi arsitektur UNETR 2D
│   ├── data_loader.py               # Data generator & augmentasi
│   ├── metrics.py                   # Custom metrics
│   └── train.py                     # Script training
│
├── results/
│   └── .gitkeep                     # Folder untuk menyimpan model & log
│
├── dataset_sample/
│   └── .gitkeep                     # Contoh struktur dataset
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📂 Format Dataset

Dataset harus disusun dengan struktur berikut:

```
Dataset/
└── Split/
    ├── train/
    │   ├── images/        # File .npy (H × W × C)
    │   └── masks/         # File .npy (H × W × num_classes), one-hot encoded
    ├── val/
    │   ├── images/
    │   └── masks/
    └── test/
        ├── images/
        └── masks/
```

Setiap file adalah array NumPy (`.npy`) dengan format:
- **Image**: `(H, W, channels)` — float32, normalized [0, 1]
- **Mask**: `(H, W, num_classes)` — one-hot encoded

---

## ⚙️ Konfigurasi Model

```python
config = {
    "patch_size": 16,
    "hidden_dim": 768,
    "mlp_dim": 3072,
    "num_heads": 12,
    "num_layers": 12,
    "dropout_rate": 0.1,
    "num_channels": 4,      # Jumlah kelas segmentasi
    "num_patches": 256,     # Bergantung pada ukuran input
}
```

---

## 🚀 Cara Menjalankan

### 1. Clone repo

```bash
git clone https://github.com/<username>/unetr-2d-segmentation.git
cd unetr-2d-segmentation
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Siapkan dataset

Susun dataset sesuai struktur di atas, lalu sesuaikan path di notebook atau `src/train.py`.

### 4. Jalankan training

**Via Notebook:**
```bash
jupyter notebook notebooks/Segmentation_2D.ipynb
```

**Via Script:**
```bash
python src/train.py
```

### 5. Evaluasi & Prediksi

Jalankan sel evaluasi di notebook untuk melihat hasil prediksi pada data test beserta visualisasi.

---

## 📦 Dependencies

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Matplotlib
- scikit-learn

Lihat `requirements.txt` untuk versi lengkap.

---

## 🎓 Informasi Tugas Akhir

Proyek ini dikerjakan sebagai bagian dari **Tugas Akhir (Skripsi)** dengan topik segmentasi citra medis menggunakan arsitektur berbasis Transformer.

**Referensi utama:**
- Hatamizadeh et al., *"UNETR: Transformers for 3D Medical Image Segmentation"*, WACV 2022
- Dosovitskiy et al., *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan akademik. Silakan gunakan dan modifikasi dengan mencantumkan sumber.
