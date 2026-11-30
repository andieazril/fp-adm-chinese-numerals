# Pengenalan Angka Tiongkok Lintas Gaya Tulisan

Final project mata kuliah Analisis Data Multivariat (ADM): klasifikasi gambar angka Tiongkok tulisan tangan untuk kompetisi di Codabench.

Setiap gambar berukuran 64×64 dan berisi satu karakter angka. Tugasnya menebak karakter itu ke salah satu dari 15 kelas:

| Label | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Karakter | 零 | 一 | 二 | 三 | 四 | 五 | 六 | 七 | 八 | 九 | 十 | 百 | 千 | 万 (萬) | 亿 (億) |
| Nilai | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 100 | 1.000 | 10.000 | 100.000.000 |

Tantangannya ada di **perbedaan gaya tulisan**. Data latih berasal dari 70 penulis dengan gaya yang mirip-mirip (rapi, goresan tipis). Sementara data uji banyak berisi gaya lain: tulisan kuas, tulisan cepat, setengah kursif, sampai bentuk tradisional 萬 dan 億 yang tidak ada sama sekali di data latih.

## Hasil

| Fase | Skor (akurasi gaya tulisan baru, rata-rata per kelas) |
|---|---|
| Validasi, versi awal | 0,759 |
| Validasi, versi akhir | **0,966** |
| **Test akhir** | **0,860** |

![Skor Codabench](assets/skor.png)

Skor peringkat dihitung dari gambar bergaya baru saja, dengan akurasi tiap kelas dirata-rata. Artinya kelas yang gambarnya sedikit tetap punya bobot sama, jadi satu kelas yang lemah bisa menurunkan skor cukup banyak. Untuk gambar bergaya sama dengan data latih, akurasinya sekitar 99,9% sejak versi pertama.

## Pendekatan

### 1. Merapikan gambar (normalisasi)
Semua gambar (latih, sintetis, val, test) diproses dengan cara yang sama sebelum masuk model:
- **Crop dan skala:** karakter dipotong dari latarnya, sisi terpanjangnya diskalakan jadi 52 piksel, lalu diletakkan di tengah kanvas 64×64.
- **Skeleton:** goresan ditipiskan jadi kerangka 1 piksel, lalu ditebalkan lagi ke lebar yang sama. Tulisan pulpen tipis dan kuas tebal jadi setara, sehingga model fokus ke bentuk goresan.

### 2. Data sintetis dari font
Model hanya bisa mengenali bentuk yang pernah dilihat. Karena itu kami menambah sekitar 7.400 gambar buatan sendiri:

| Jenis | Isi | Dipakai |
|---|---|---|
| Font cetak | Noto Sans/Serif CJK, WenQuanYi Zen Hei, termasuk bentuk tradisional 萬/億 | ±2.700 |
| Font tulisan tangan & kaligrafi | 8 font: Ma Shan Zheng, LXGW WenKai, Long Cang, ZCOOL (3 jenis), Zhi Mang Xing, Liu Jian Mao Cao | ±3.500 |
| Varian 百 dan 四 | bentuk tulisan cepat yang tidak ada di font mana pun | ±1.250 |

![Jenis font](assets/jenis_font.png)

**Varian 百 dan 四** dibuat setelah confusion matrix validasi menunjukkan dua kesalahan terbesar: 百 sering ditebak 万, dan 四 sering ditebak 亿. Di gaya tulisan cepat, 百 ditulis seperti "丆 + 日" dan 四 seperti "丨 + 己":

![Contoh 百 dan 四](assets/contoh_bai_si.png)

Bentuk itu dibuat dari potongan huruf lain:
- 百 "丆 + 日" = huruf **石** (丆 + 口), lalu ditambah garis tengah di dalam kotaknya.
- 四 "丨 + 己" = garis tegak, lalu ditempel huruf **己 / 巳 / 已**.

Proses ini diulang untuk 38 font, dengan ukuran, ketebalan, dan kemiringan yang diacak.

### 3. Augmentasi
Saat latihan, setiap gambar diacak setiap kali dipakai: tebal tipis goresan, rotasi ±15°, kemiringan, skala, geser, distorsi elastis, blur, perubahan kecerahan, noise, dan sebagian kecil gambar ditutup kotak hitam.

### 4. Model
CNN kecil dengan sekitar 1,2 juta parameter, cukup dilatih di CPU:

```
Input 1×64×64
→ Blok 1 (2× Conv3×3 + BatchNorm + ReLU, 32 filter)  → MaxPool → 32×32
→ Blok 2 (64 filter)                                  → MaxPool → 16×16
→ Blok 3 (128 filter)                                 → MaxPool → 8×8
→ Blok 4 (256 filter)
→ Global Average Pooling → Dropout 0,3 → Linear → 15 kelas
```

Pengaturan latihan: AdamW (weight decay 5e-4), OneCycle learning rate dengan puncak 0,003, batch 128, 15 epoch, label smoothing 0,1.

Saat menebak dipakai **test-time augmentation**: setiap gambar ditebak dalam versi asli, ditebalkan, dan ditipiskan, lalu hasilnya dirata-rata.

## Perjalanan model

Arsitektur CNN sama di semua model. Yang berubah hanya data dan cara merapikan gambar:

| Model | Normalisasi | Data latihan | Epoch | Perubahan |
|---|---|---|---|---|
| m1 | skeleton | data latih asli (10.500) | 25 | model awal |
| m2 | skeleton | + font cetak | 20 | bentuk tradisional 萬/億 mulai dikenali |
| m3 | tanpa skeleton | + font cetak | 20 | menjaga kotak di 百 saat goresannya tebal |
| m4 | skeleton | + 1.997 gambar val berlabel tebakan model | 20 | self-training |
| **m5** | skeleton | + font tulisan tangan & kaligrafi + varian 百/四 | 15 | **model final** |

| Versi submit | Isi | Skor validasi |
|---|---|---|
| v1 | m1 | 0,759 |
| v3 | m1 + m2 + m3 | 0,790 |
| v4 | m1 + m2 + m3 + m4 | 0,795 |
| v5 | m5 (+ pendamping tanpa skeleton)* | 0,966 |
| test | m5 | **0,860** |

\* Di validasi, m5 digabung dengan satu model pendamping yang resepnya sama tapi tanpa skeleton. Untuk submission test hanya m5 yang dipakai.

Lompatan terbesar (0,795 ke 0,966) datang dari varian 百 dan 四, tanpa mengubah arsitektur model sama sekali.

## Kenapa skor test lebih rendah dari validasi

![Gambar test yang paling meragukan](assets/test_ragu.png)

- Model jauh lebih ragu di test: keyakinan di bawah 60% terjadi pada ±25% gambar test, dibanding ±10% di validasi.
- Data test berisi lebih banyak gaya tulisan baru yang beragam, terutama bentuk kursif seperti "ゑ" / "又" (kelas 五) yang belum punya varian khusus.
- Varian 百 dan 四 dirancang dari kesalahan yang terlihat di validasi, jadi skor validasi agak terlalu optimis.
- Validasi memakai gabungan dua model, sedangkan test hanya satu model.

## Struktur repo

```
.
├── run_all.bat          # menjalankan seluruh pipeline (Windows)
├── prep.py              # membaca data latih, val, test -> data.npz
├── norm.py              # crop, skala, skeleton
├── sysfonts.py          # mencari font CJK di Windows / Linux / macOS
├── synth.py             # data sintetis font cetak
├── collect_fonts.py     # konversi font tulisan tangan (npm, woff2 -> ttf)
├── synth_hw.py          # data sintetis font tulisan tangan & kaligrafi
├── synth_var.py         # varian 百 "丆+日" dan 四 "丨+己"
├── train.py             # augmentasi, CNN, training, prediksi + TTA
├── submit.py            # membuat predictions.csv dan zip submission
├── demo.ipynb           # notebook penjelasan dan demo
├── data/                # data kompetisi (latih, val, test)
├── data.npz             # semua gambar dalam satu file (hasil prep.py)
├── synth*.npz           # data sintetis yang dipakai melatih m5
├── m5.pt                # bobot model final
├── probs_m5.npy         # tebakan m5 untuk semua gambar val dan test
├── log_m5.txt           # log training m5
├── submission_*.zip     # file yang di-submit ke Codabench
└── assets/              # gambar untuk README
```

## Cara menjalankan

**Kebutuhan:** Python 3.10+, Node.js (untuk mengunduh font lewat npm).

```
pip install torch numpy pillow scikit-image scipy fonttools brotli matplotlib jupyter
```

**Data** sudah disertakan di folder `data/`:

```
data/
├── latih/   (train/, train_labels.csv, classes.csv)
├── val/     (test/, sample_submission.csv)
└── test/    (test/, sample_submission.csv)
```

**Cara tercepat untuk demo:** buka `demo.ipynb`. Model, data, dan hasil tebakan sudah ada, jadi tidak perlu training ulang.

**Jalankan semuanya** (Windows):
```
run_all.bat
```
Langkahnya: unduh font, baca data, buat data sintetis, latih model (30–90 menit di CPU), lalu buat `submission_validasi.zip` dan `submission_test.zip`.

Catatan: `run_all.bat` melatih ulang model dan **menimpa** `m5.pt`. Hasilnya bisa sedikit berbeda dari model yang mendapat skor 0,860 (lihat catatan font di bawah). Jalankan hanya kalau memang ingin melatih ulang.

**Hanya membuat file submission** dari model yang sudah ada:
```
python submit.py submission_test.zip test_ probs_m5.npy
```

**Catatan:** font cetak dicari otomatis dari sistem. Di Windows yang dipakai font bawaan (Microsoft YaHei, SimSun, dan lain-lain), jadi data sintetisnya sedikit berbeda dari punya kami. Untuk hasil yang sama persis, letakkan file `NotoSansCJK-*.ttc`, `NotoSerifCJK-*.ttc`, dan `wqy-zenhei.ttc` di folder `sysfonts/`.

## Keterbatasan dan pengembangan

- Model final dilatih hanya dari data latih resmi dan data buatan dari font. Gambar val dan test tidak dipakai untuk melatih m5 (self-training hanya dipakai di m4, yang tidak dipakai di submission akhir).
- Kelas 五 dalam bentuk kursif masih menjadi kelemahan utama.
- Ide pengembangan:
  - gabungan beberapa model (dengan dan tanpa skeleton, seed berbeda),
  - varian kursif untuk kelas lain, terutama 五,
  - self-training pada gambar test yang tebakannya sudah yakin.

## Kredit

- Data: Final Project ADM (berbasis dataset Chinese MNIST).
- Font: Noto CJK, WenQuanYi Zen Hei, LXGW WenKai, serta font Google Fonts (Ma Shan Zheng, Long Cang, Zhi Mang Xing, Liu Jian Mao Cao, ZCOOL KuaiLe, ZCOOL XiaoWei, ZCOOL QingKe HuangYou). Semuanya font gratis dengan lisensi terbuka dan diunduh lewat npm (Fontsource).