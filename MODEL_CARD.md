# Model Card — RPS Gesture Classifier (`rps-classifier`)

Model klasifikasi gestur tangan **Batu–Gunting–Kertas** (`paper`, `rock`, `scissors`) untuk proyek akhir mata kuliah **Machine Learning Operations (MLOps) — Kelompok 6, Sains Data ITERA**.

---

## 1. Informasi Model

| Atribut | Nilai |
|---|---|
| **Nama di MLflow Registry** | `rps-classifier` |
| **Versi aktif (`@champion`)** | **v2** — run `a57bdae2de984db7b8a81439f705f43d` |
| **Versi sebelumnya (`@previous`)** | **v1** — run `3000a16da8f247d18d02281cd80460ff` |
| **Arsitektur** | MobileNetV2 (pretrained ImageNet, fine-tuned full backbone) |
| **Framework** | PyTorch `2.6.0` (training CUDA RTX 2050, serving CPU) |
| **Input** | Citra RGB `160×160` (API menerima Base64 JPG/PNG maks. 8 MB, dikonversi ke RGB) |
| **Output** | 3 kelas (`paper`, `rock`, `scissors`) beserta probabilitas softmax |
| **Konfigurasi v1** | `lr=8.01e-4`, `weight_decay=3.61e-6`, `dropout=0.217`, `freeze_backbone=false`, `epochs=5`, `augment=false` |
| **Konfigurasi v2 (retrain)** | Fine-tuning dari bobot v1, `lr=2.0e-4`, `epochs=5`, `new_repeat=5`, `augment=true` |
| **Lisensi / Konteks** | Proyek akademik non-komersial (Prodi Sains Data, ITERA) |

---

## 2. Tujuan & Batas Penggunaan

### Tujuan Penggunaan
- Mengklasifikasikan satu foto gestur tangan (`rock`, `paper`, `scissors`) dari aplikasi web **Streamlit** (kamera snapshot atau unggah gambar) untuk permainan Batu–Gunting–Kertas melawan komputer.
- Menjadi studi kasus siklus MLOps end-to-end: versioning data (DVC), tracking eksperimen & registry (MLflow + Optuna), serving API (FastAPI + Docker), CI/CD (GitHub Actions), monitoring data drift & degradasi performa (PSI, KS-test, Evidently), serta retraining dan promosi model berbasis kriteria terukur.

### Di Luar Cakupan / Tidak Disarankan
- **Bukan** untuk aplikasi keamanan, kontrol akses, biometrik, atau perangkat medis/kritis.
- Tidak dirancang untuk mendeteksi gestur lain di luar tiga kelas target atau gambar tanpa tangan (meskipun antarmuka Streamlit menahan ronde jika confidence di bawah 60%, sistem belum memiliki kelas khusus `unknown`/`background`).
- Tidak diuji pada video real-time berkecepatan tinggi, foto jarak jauh, banyak tangan sekaligus, atau kondisi sangat gelap.

---

## 3. Data Latih, Validasi, & Uji

### Sumber & Lisensi
1. **Dataset publik sintetis (`data/raw/`, 2.892 gambar):**
   - Sumber: *Rock-Paper-Scissors* oleh Laurence Moroney via [Roboflow Public Datasets (`raw-300x300`)](https://public.roboflow.ai/classification/rock-paper-scissors).
   - Lisensi: **CC BY 4.0** di halaman Roboflow (turunan dari dataset asli Laurence Moroney yang berlisensi **CC BY 2.0**).
   - Karakteristik: citra CGI berlatar putih bersih (`300×300`), rata-rata kecerahan `209.3` dan saturasi `24.7`.
2. **Dataset foto asli kelompok (`data/new/`, 300 gambar):**
   - Sumber: foto tangan asli 4 anggota Kelompok 6 di ruangan dan pencahayaan sehari-hari (sesi 1–5).
   - Lisensi: data internal milik Kelompok 6 untuk keperluan akademik.
   - Karakteristik: rata-rata kecerahan `125.8` (jauh lebih gelap) dan saturasi `48.8` (hampir 2× lebih tinggi).

### Pembagian Data (Split Tetap, `seed=42`)
| Split | Jumlah | Per Kelas (`paper`/`rock`/`scissors`) | Pemakaian |
|---|---:|---|---|
| `v1_train` | 2.160 | 720 / 720 / 720 | Latih v1 & v2 (split per grup tangan agar tidak bocor) |
| `v1_val` | 360 | 120 / 120 / 120 | Validasi v1 & v2 |
| `v1_test` | 372 | 124 / 124 / 124 | Uji v1 & cek regresi v2 |
| `new_train` (sesi 1–2) | 120 | 40 / 40 / 40 | Latih v2 (diulang 5× per epoch → 600 sampel/epoch) |
| `new_val` (sesi 3) | 60 | 20 / 20 / 20 | Validasi pemilihan epoch v2 |
| `new_test` (sesi 4–5) | 120 | 40 / 40 / 40 | **Uji akhir foto asli untuk v1 vs v2** (tidak pernah dipakai melatih/memilih epoch) |

> **Catatan metodologis penting:** Evaluasi dan klaim performa **v2** pada foto asli **hanya** menggunakan `new_test` (sesi 4–5, 120 foto). Jangan mengevaluasi/memonitor v2 menggunakan seluruh 300 foto di `data/new/`, karena sesi 1–3 sudah dipakai untuk melatih dan memilih epoch v2 sehingga skor akan menggembung (data leakage).

---

## 4. Evaluasi & Perbandingan `v1` vs `v2`

### Ringkasan Metrik Utama (`F1-macro` & Akurasi)
| Metrik | v1 (`@previous`) | v2 (`@champion`) | Selisih |
|---|---:|---:|---:|
| **F1-macro foto kelompok (`new_test`, n=120)** | `0.2153` | **`0.7091`** | **+49.4 poin** |
| Akurasi foto kelompok (`new_test`, n=120) | `0.3083` | **`0.7000`** | **+39.2 poin** |
| **F1-macro uji v1 (data publik, n=372)** | `1.0000` | **`1.0000`** | **+0.0 poin** |
| Akurasi uji v1 (data publik, n=372) | `1.0000` | **`1.0000`** | **+0.0 poin** |
| F1-macro gabungan (info, n=492) | `0.8342` | **`0.9280`** | **+9.4 poin** |

- **Status kriteria promosi:** **LOLOS & DIPROMOSIKAN**
  - Kenaikan F1-macro pada `new_test`: `+49.4 poin` (syarat `≥ +5.0 poin`) → **LOLOS**
  - Penurunan F1-macro pada `v1_test`: `0.0 poin` (syarat `≤ 1.0 poin`) → **LOLOS**

### Metrik per Kelas & Confusion Matrix pada `new_test` (Sesi 4–5, n=120)

Baris = label sebenarnya (`true`), kolom = prediksi model (`[paper, rock, scissors]`).

#### Model v1 (`3000a16da8f247d18d02281cd80460ff`)
- **F1 per kelas:** `paper = 0.1967`, `rock = 0.4493`, **`scissors = 0.0000`**
- **Confusion Matrix** ([confusion_matrix_v1_new_test.png](reports/confusion_matrix_v1_new_test.png)):
  | Aktual \ Prediksi | `paper` | `rock` | `scissors` |
  |---|---:|---:|---:|
  | **`paper`** | 6 | 33 | 1 |
  | **`rock`** | 9 | 31 | 0 |
  | **`scissors`** | 6 | 34 | 0 |

#### Model v2 (`a57bdae2de984db7b8a81439f705f43d`)
- **F1 per kelas:** `paper = 0.6857`, `rock = 0.7879`, **`scissors = 0.6538`** (+65.4 poin)
- **Confusion Matrix** ([confusion_matrix_v2_new_test.png](reports/confusion_matrix_v2_new_test.png), artefak MLflow: `confusion_matrix_new_test.png` & `new_test_report.json`):
  | Aktual \ Prediksi | `paper` | `rock` | `scissors` |
  |---|---:|---:|---:|
  | **`paper`** | 24 | 0 | 16 |
  | **`rock`** | 0 | 26 | 14 |
  | **`scissors`** | 6 | 0 | 34 |

---

## 5. Temuan Penting & Deteksi Data Drift (K6)

1. **Drift nyata 100% fitur (6/6 fitur PSI > 0.2):**
   - Pengiriman 300 foto asli ke API yang menjalankan v1 menghasilkan PSI sangat tinggi pada seluruh fitur warna/pencahayaan: `brightness`/`mean_r`/`mean_g`/`mean_b` (`PSI = 8.283`, `KS ≈ 1.0`), `saturation` (`PSI = 4.165`), dan `contrast` (`PSI = 3.255`).
   - F1-macro v1 anjlok **74.2 poin** (dari `1.000` di data publik menjadi `0.258` pada 300 foto kelompok; akurasi `0.353`).
2. **Temuan `scissors` 0 dari 100 pada v1:**
   - Pada monitoring 300 foto kelompok, model **v1** gagal mengenali **seluruh 100 foto gunting (0/100 benar)**: **78** ditebak sebagai `rock` dan **22** sebagai `paper`. Pola serupa terlihat pada `new_test` (`0/40` benar: `34 rock`, `6 paper`).
   - Hal ini menunjukkan gestur gunting asli (dua jari pada latar ruangan) sangat berbeda secara visual dari gestur gunting CGI berlatar putih bersih pada data sintetis, sehingga v1 mengalami bias prediksi kuat ke kelas `rock` (98/120 prediksi di `new_test`).
3. **Pergeseran pola kesalahan di v2:**
   - Setelah retraining v2 dengan augmentasi dan data foto kelompok, **0 kesalahan** terjadi antara `paper` ↔ `rock`, dan recall `scissors` melonjak dari `0%` menjadi `85%` (`34/40`).
   - Kesalahan tersisa didominasi oleh prediksi berlebih ke kelas `scissors` (16 `paper` dan 14 `rock` terprediksi `scissors`), yang wajar mengingat jumlah sampel nyata per kelas masih kecil.

---

## 6. Keterbatasan & Risiko Bias

- **Ukuran & keragaman subjek terbatas:** Foto nyata hanya berasal dari **4 anggota kelompok** di beberapa ruangan dan kondisi pencahayaan tertentu. Generalisasi ke pengguna baru, variasi warna kulit yang lebih luas, sudut ekstrem, latar ramai, atau kamera berkualitas rendah **belum teruji**.
- **F1 foto asli v2 = `0.7091` (belum mendekati sempurna):** Nilai ini dilaporkan apa adanya sebagai hasil jujur dari data terbatas; fokus utama proyek adalah siklus MLOps yang reproducible, teruji, dan terpantau — bukan mengejar skor tertinggi dengan data leakage.
- **Bias latar/pencahayaan:** Model v1 sangat rapuh terhadap pergeseran distribusi cahaya dan latar belakang; v2 jauh lebih tahan namun tetap berpotensi mengalami drift baru saat dipakai di luar ruangan atau dengan pencahayaan berwarna ekstrem.
- **Pergeseran bias kelas dari `rock` (v1) ke `scissors` (v2):** Pada `new_test` (n=120), v1 cenderung menebak **`rock`** (98/120 prediksi), sedangkan v2 berbalik cenderung menebak **`scissors`** (**64/120 prediksi**: 16 dari 40 `paper` dan 14 dari 40 `rock` ditebak sebagai `scissors`), sementara `paper` dan `rock` tidak pernah tertukar satu sama lain (`0` kesalahan). *Sebagai hipotesis (bukan fakta yang sudah dibuktikan)*, hal ini mungkin dipengaruhi oleh pemisahan/kontras jari yang kurang jelas pada sebagian foto asli atau kompensasi gradien saat fine-tuning dari bobot v1 yang sebelumnya memiliki `scissors` = `0/100`.
- **Tidak ada kelas `non-hand`/`unknown`:** API selalu mengeluarkan probabilitas yang berjumlah 1 di antara 3 kelas; objek bukan tangan tetap akan dipetakan ke salah satu gestur. Mitigasi sementara diterapkan di UI Streamlit dengan ambang keyakinan minimal `60%`.

---

## 7. Rekomendasi Pengembangan Lanjutan

1. Tambah variasi subjek (minimal 15–20 orang baru), latar belakang, orientasi tangan, dan pencahayaan luar ruangan, lalu simpan sesi evaluasi baru yang sepenuhnya terpisah untuk monitoring v2.
2. Evaluasi strategi penyeimbangan kelas/bobot loss atau pengurangan `new_repeat` / tambahan augmentasi untuk menekan over-prediction ke kelas `scissors` di v2.
3. Perkecil ukuran foto pada dataset masa depan (mis. maks. 1080 px menggunakan `scripts/organize_photos.py`) sejak awal agar ukuran penyimpanan remote tetap ringan.
4. Tambahkan deteksi *out-of-distribution* atau kelas `background`/`unknown` bila model akan digunakan di luar skenario game terkontrol.
