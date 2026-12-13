# Deteksi Anomali Serangan Siber pada Trafik Jaringan (CIC-IDS2017)

Aplikasi Streamlit untuk proyek mata kuliah Machine Learning.
Aplikasi ini mengklasifikasikan flow jaringan menjadi **BENIGN** (normal) atau salah satu dari
8 kategori serangan: Botnet, Brute Force, DDoS, DoS, Heartbleed, Infiltration, PortScan, dan
Web Attack.

**Penulis:** Reffael Evindonta Pardede (2455301165), 3 TIC, Program Studi Teknik Informatika,
Politeknik Caltex Riau

## Isi repositori

| Berkas | Keterangan |
|---|---|
| `app.py` | Kode aplikasi Streamlit |
| `model/model_xgb.ubj.gz` | Model XGBoost hasil pelatihan (Pertemuan 14) |
| `model/preprocess.json` | Daftar 45 fitur, nama kategori, dan parameter MinMaxScaler |
| `data/sampel_uji.csv` | Contoh data uji CIC-IDS2017 untuk demo |
| `requirements.txt` | Library yang dibutuhkan |
| `static/` | Font IBM Plex Sans dan IBM Plex Mono (lisensi SIL Open Font License, lihat `OFL-IBM-Plex.txt`) |
| `.streamlit/config.toml` | Tema aplikasi: warna, font, dan pengaturan server |
| `tests/test_app.py` | Cek cepat bahwa aplikasi jalan dan prediksinya benar (`pytest`) |

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model

- Dataset: CIC-IDS2017 (`MachineLearningCSV`), Canadian Institute for Cybersecurity, UNB.
  Sitasi: Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New
  Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018.
- Algoritma: XGBoost (200 pohon, max_depth 8, learning_rate 0,1), dilatih pada data yang
  dibatasi maksimal 150.000 baris per kategori.
- Hasil pada 498.767 data uji: F1 macro 0,9710, accuracy 0,9991, detection rate serangan
  99,98%, false positive rate 0,10%.

## Keterbatasan

Aplikasi ini adalah demo dengan data CIC-IDS2017, bukan sistem deteksi real-time. Data dari
jaringan lain perlu diekstrak dengan CICFlowMeter agar memiliki fitur yang sama.
