# 🎮 Sentiment Analysis — Google Play Store Reviews (LSTM)

Analisis sentimen pada review aplikasi **Genshin Impact** di Google Play Store menggunakan model **LSTM (Long Short-Term Memory)**.

## 📋 Deskripsi

Project ini melakukan klasifikasi sentimen (Positif / Negatif) terhadap review pengguna yang di-scrape langsung dari Google Play Store. Model deep learning LSTM digunakan untuk memahami konteks dan urutan kata dalam review berbahasa Indonesia.

## 🔄 Alur Kerja

```
Scraping Review → EDA & Visualisasi → Text Preprocessing → Tokenisasi & Padding → Training LSTM → Evaluasi & Prediksi
```

| Tahap | Deskripsi |
|---|---|
| **Scraping** | Mengambil 3.000 review terbaru Genshin Impact (bahasa Indonesia) via `google-play-scraper` |
| **Labeling** | Skor 4–5 → Positif (1), Skor 1–2 → Negatif (0), Skor 3 → dihapus |
| **Preprocessing** | Lowercase, hapus karakter spesial, hapus spasi berlebih |
| **Tokenisasi** | Top 5.000 kata, sequence length 100 |
| **Split Data** | 80% training, 20% testing (stratified) |
| **Model** | `Embedding → LSTM(64) → Dropout(0.3) → Dense(sigmoid)` |
| **Training** | 10 epochs, batch size 32, optimizer Adam, loss binary crossentropy |

## 🛠️ Tech Stack

| Kategori | Library |
|---|---|
| Scraping | `google-play-scraper` |
| Data Processing | `pandas`, `numpy` |
| Visualisasi | `matplotlib`, `seaborn`, `wordcloud` |
| Machine Learning | `scikit-learn` |
| Deep Learning | `TensorFlow / Keras` |

## 🚀 Cara Menjalankan

### Prasyarat

- Python 3.8+
- GPU (opsional, direkomendasikan untuk training lebih cepat)

### Instalasi

```bash
pip install google-play-scraper wordcloud pandas numpy matplotlib seaborn scikit-learn tensorflow
```

### Jalankan Notebook

1. Buka notebook di **Google Colab** atau **Jupyter Notebook**
2. Jalankan semua cell secara berurutan
3. Notebook akan otomatis:
   - Scrape review dari Google Play Store
   - Melatih model LSTM
   - Menampilkan hasil evaluasi

```bash
jupyter notebook sentiment-analysis-google-play-reviews-lstm.ipynb
```

## 📊 Fitur Visualisasi

- **Distribusi Skor** — Bar chart distribusi rating 1–5
- **Word Cloud** — Kata-kata yang paling sering muncul pada review positif & negatif
- **Training History** — Grafik accuracy dan loss per epoch
- **Confusion Matrix** — Evaluasi performa model

## 🔮 Prediksi Review Baru

Setelah model dilatih, kamu bisa langsung prediksi sentimen dari teks apapun:

```python
review = 'aplikasi ini sangat membantu dan mudah digunakan'
hasil, skor = prediksi_sentimen(review)

print(f'Sentimen: {hasil}')   # Positif
print(f'Skor: {skor:.4f}')    # 0.95xx
```

## 📁 Struktur Project

```
sentiment-analysis/
├── sentiment-analysis-google-play-reviews-lstm.ipynb   # Notebook utama
└── README.md                                           # Dokumentasi
```

## 🔧 Pengembangan Selanjutnya

- [ ] Bidirectional LSTM atau GRU
- [ ] Pre-trained word embedding (FastText bahasa Indonesia)
- [ ] Stopword removal
- [ ] Hyperparameter tuning
- [ ] Deploy sebagai REST API

## 📄 Lisensi

Project ini dibuat untuk keperluan pembelajaran dan riset.
