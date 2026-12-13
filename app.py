"""Deteksi serangan siber pada trafik jaringan (CIC-IDS2017) dengan model XGBoost.

Proyek Machine Learning, Reffael Evindonta Pardede (2455301165), 3 TIC,
Politeknik Caltex Riau.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

DIR = Path(__file__).parent

st.set_page_config(page_title="Deteksi Serangan Siber CIC-IDS2017", layout="wide")


@st.cache_resource
def muat_model():
    booster = xgb.Booster()
    booster.load_model(bytearray(gzip.decompress((DIR / "model/model_xgb.ubj.gz").read_bytes())))
    return booster, json.loads((DIR / "model/preprocess.json").read_text())


@st.cache_data
def muat_sampel():
    return pd.read_csv(DIR / "data/sampel_uji.csv")


def kategori(label):
    """15 label asli CIC-IDS2017 menjadi 9 kategori, sama dengan notebook."""
    if label in ("BENIGN", "DDoS", "PortScan"):
        return label
    if label.startswith("DoS"):
        return "DoS"
    if "Patator" in label:
        return "Brute Force"
    if label.startswith("Web Attack"):
        return "Web Attack"
    return "Botnet" if label == "Bot" else label


def prediksi(df, pre, booster):
    """Preprocessing sama dengan notebook, lalu prediksi. Baris berisi NaN/Infinity dilewati."""
    X = df[pre["fitur_final"]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = X.notna().all(axis=1)
    lo = np.array(pre["data_min"])
    rentang = np.array(pre["data_max"]) - lo
    rentang[rentang == 0] = 1.0  # sama dengan MinMaxScaler untuk kolom konstan
    proba = booster.predict(xgb.DMatrix(((X[valid].to_numpy("float64") - lo) / rentang).astype("float32")))
    return valid, proba


booster, pre = muat_model()
KELAS = pre["kelas"]
persen = lambda x: f"{x:.2%}".replace(".", ",")
angka = lambda x: f"{x:,}".replace(",", ".")
def angka_id(v, p=4, bulat=True):
    """Format Indonesia: koma desimal, titik ribuan mulai 10.000, bilangan bulat tanpa desimal."""
    if not isinstance(v, (int, float, np.number)) or pd.isna(v):
        return v
    teks = f"{v:,.0f}" if bulat and float(v).is_integer() else f"{v:,.{p}f}"
    if abs(v) < 10_000:
        teks = teks.replace(",", "")
    return teks.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt(d, p=4, bulat=True, desimal=()):
    """Styler berformat Indonesia; kolom di `desimal` selalu tampil dengan p angka desimal."""
    f = {c: (lambda v, b=(bulat and c not in desimal): angka_id(v, p, b)) for c in d.columns}
    if "Destination Port" in f:  # nomor port ditulis tanpa pemisah ribuan
        f["Destination Port"] = lambda v: f"{v:.0f}"
    return d.style.format(f)

# Warna kategori: (isian strip, teks di atas latar terang). Warna tidak pernah jadi satu-satunya
# penanda; setiap segmen dan label tetap menulis nama kategorinya.
WARNA = {"BENIGN": ("#A3AE9F", "#4A5546"), "Botnet": ("#2C8467", "#1F6650"),
         "Brute Force": ("#5E4A9C", "#5E4A9C"), "DDoS": ("#7A2418", "#7A2418"),
         "DoS": ("#C0452B", "#9A3320"), "Heartbleed": ("#33363B", "#33363B"),
         "Infiltration": ("#A93E78", "#8C2F62"), "PortScan": ("#D6922A", "#8A5A12"),
         "Web Attack": ("#2C78A0", "#1F5C7C")}
st.markdown("""<style>
::selection {background: #1E3A5F; color: #fff}
.stMarkdown p, .stMarkdown li, .stCaption p {max-width: 72ch; text-wrap: pretty}
.mono, .legend .n, .legend .p, .bars .v {font-family: "IBM Plex Mono", monospace;
  font-variant-numeric: tabular-nums}
.band {background: #1E3A5F; border-radius: 4px; padding: 1.4rem 1.6rem 1.25rem; margin-bottom: .75rem}
.band h1 {color: #fff; font-size: 1.75rem; font-weight: 600; letter-spacing: -.01em;
  margin: 0; padding: 0; text-wrap: balance}
.band p {color: #C5D0DC; margin: .4rem 0 0; max-width: 72ch}
.strip {display: flex; gap: 2px; height: 2.5rem; border-radius: 4px; overflow: hidden; margin: .25rem 0 .9rem}
.strip span {display: block; min-width: 5px}
.legend {display: grid; grid-template-columns: repeat(auto-fill, minmax(13rem, 1fr)); gap: 0 1.5rem;
  margin-bottom: 2rem}
.legend div {display: flex; align-items: center; gap: .55rem; padding: .3rem 0;
  border-bottom: 1px solid #D3CDBF; font-size: .92rem}
.sw {width: .75rem; height: .75rem; border-radius: 2px; flex: none}
.legend .n {margin-left: auto} .legend .p {color: #5B6470; width: 4rem; text-align: right}
.legend .nol {color: #8A8F96}
.bars {margin-top: .25rem} .bars div {display: grid; grid-template-columns: 7.5rem 1fr 4.5rem;
  align-items: center; gap: .75rem; padding: .22rem 0; font-size: .92rem}
.bars .t {height: .6rem; background: #E9E5DA; border-radius: 2px; overflow: hidden}
.bars .t span {display: block; height: 100%} .bars .v {text-align: right}
</style>""", unsafe_allow_html=True)

st.markdown("""<div class="band"><h1>Deteksi Serangan Siber pada Trafik Jaringan</h1>
<p>Memilah flow jaringan CIC-IDS2017 ke trafik normal dan delapan kategori serangan dengan model XGBoost.
Proyek Machine Learning, Reffael Evindonta Pardede (2455301165), 3 TIC, Politeknik Caltex Riau.</p></div>""",
            unsafe_allow_html=True)

tab_prediksi, tab_model = st.tabs(["Prediksi", "Tentang model"])

with tab_prediksi:
    sumber = st.radio("Data", ["Data contoh dari data uji", "Unggah file CSV"], horizontal=True)
    if sumber == "Unggah file CSV":
        berkas = st.file_uploader(
            "File CSV format MachineLearningCSV (CIC-IDS2017) atau hasil CICFlowMeter", type="csv")
        if berkas is None:
            st.write("File harus memuat 45 fitur yang tercantum di tab Tentang model. "
                     "Kolom lain diabaikan. Jika ada kolom Label, hasilnya juga dievaluasi.")
            st.stop()
        df = pd.read_csv(berkas, encoding="latin-1", low_memory=False)
    else:
        df = muat_sampel()
        st.write(f"{angka(len(df))} flow dari data uji, mencakup kesembilan kategori. "
                 "Data ini tidak dipakai saat melatih model.")

    df.columns = df.columns.str.strip()
    hilang = [c for c in pre["fitur_final"] if c not in df.columns]
    if hilang:
        st.error(f"File tidak memuat {len(hilang)} kolom yang dibutuhkan, misalnya {', '.join(hilang[:3])}. "
                 "Pastikan file berasal dari CICFlowMeter atau MachineLearningCSV.")
        st.stop()
    valid, proba = prediksi(df, pre, booster)
    if not valid.any():
        st.error("Semua baris berisi nilai kosong atau Infinity, jadi tidak ada yang bisa diprediksi.")
        st.stop()

    hasil = df[valid].reset_index(drop=True)
    hasil.insert(0, "Prediksi", np.array(KELAS)[proba.argmax(axis=1)])
    hasil.insert(1, "Keyakinan", proba.max(axis=1).round(4))
    ada_label = "Label" in hasil.columns
    if ada_label:
        label = (hasil["Label"].astype(str).str.replace("ï¿½", "-", regex=False)
                 .str.replace("�", "-", regex=False).str.replace(r"\s+", " ", regex=True).str.strip())
        hasil.insert(2, "Kategori asli", label.map(kategori))

    n = len(hasil)
    serangan = hasil["Prediksi"] != "BENIGN"
    st.subheader("Ringkasan")
    st.write(f"Dari {angka(n)} flow, **{angka(serangan.sum())} ({persen(serangan.mean())}) terdeteksi "
             f"sebagai serangan** dan {angka(n - serangan.sum())} normal.")
    if (~valid).sum():
        st.write(f"{angka((~valid).sum())} baris dilewati karena berisi nilai kosong atau Infinity.")
    jumlah = hasil["Prediksi"].value_counts().reindex(KELAS, fill_value=0)
    segmen = "".join(f'<span style="flex:{c};background:{WARNA[k][0]}" title="{k}: {angka(c)} flow"></span>'
                     for k, c in jumlah.items() if c)
    legenda = "".join(
        f'<div class="{"" if c else "nol"}"><span class="sw" style="background:{WARNA[k][0]}"></span>{k}'
        f'<span class="n">{angka(c)}</span><span class="p">{persen(c / n)}</span></div>'
        for k, c in jumlah.items())
    st.markdown(f'<div class="strip">{segmen}</div><div class="legend">{legenda}</div>', unsafe_allow_html=True)

    if ada_label:
        st.subheader("Evaluasi terhadap label asli")
        asli = hasil["Kategori asli"] != "BENIGN"
        koma = lambda x: f"{x:.4f}".replace(".", ",")
        teks = [f"Accuracy {koma(hasil['Prediksi'].eq(hasil['Kategori asli']).mean())}"]
        if asli.any():
            teks.append(f"serangan terdeteksi {koma((asli & serangan).sum() / asli.sum())}")
        if (~asli).any():
            teks.append(f"false positive rate {koma((~asli & serangan).sum() / (~asli).sum())}")
        st.write("; ".join(teks) + ".")
        st.write("Confusion matrix, baris adalah kategori asli dan kolom adalah prediksi:")
        cm = pd.crosstab(hasil["Kategori asli"], hasil["Prediksi"])
        porsi = cm.div(cm.sum(axis=1), axis=0)
        arsir = lambda v: (f"background-color: rgba(30,58,95,{0.08 + 0.8 * v:.2f}); "
                           + ("color: #fff" if v > .55 else "")) if v else "color: #A8ADB3"
        st.dataframe(fmt(cm).apply(lambda _: porsi.map(arsir), axis=None))

    st.subheader("Hasil per flow")
    tampil = hasil[serangan] if st.checkbox("Hanya flow yang terdeteksi serangan") else hasil
    kolom = ["Prediksi", "Keyakinan"] + (["Kategori asli"] if ada_label else []) + pre["fitur_final"][:6]
    gaya = fmt(tampil[kolom].head(1000), desimal=["Keyakinan"]).map(
        lambda k: f"color: {WARNA[k][1]}; font-weight: 600" if k in WARNA else "",
        subset=[c for c in ["Prediksi", "Kategori asli"] if c in kolom])
    if ada_label:
        salah = tampil["Prediksi"].head(1000) != tampil["Kategori asli"].head(1000)
        gaya = gaya.apply(lambda r: ["background-color: #F6E7CF" if salah[r.name] else ""] * len(r), axis=1)
        st.write(f"Baris berlatar kuning adalah flow yang tebakannya berbeda dari kategori asli "
                 f"({angka(int((hasil['Prediksi'] != hasil['Kategori asli']).sum()))} flow).")
    st.dataframe(gaya, height=320)
    if len(tampil) > 1000:
        st.write("Tabel menampilkan 1.000 baris pertama. Hasil lengkap ada di file unduhan.")
    st.download_button("Unduh hasil lengkap (CSV)", hasil.to_csv(index=False).encode(),
                       file_name="hasil_prediksi.csv", mime="text/csv")

    st.subheader("Detail satu flow")
    i = st.columns([1, 3])[0].number_input("Nomor baris pada tabel hasil", min_value=0, max_value=n - 1, value=0)
    st.write(f"Prediksi **{hasil['Prediksi'][i]}**"
             + (f", kategori asli {hasil['Kategori asli'][i]}." if ada_label else "."))
    kiri, kanan = st.columns(2)
    bilah = "".join(f'<div><span>{k}</span><span class="t"><span style="width:{p * 100:.1f}%;'
                    f'background:{WARNA[k][0]}"></span></span><span class="v">{angka_id(p, 4, False)}</span></div>'
                    for k, p in sorted(zip(KELAS, proba[i]), key=lambda x: -x[1]))
    kiri.markdown(f'<div class="bars">{bilah}</div>', unsafe_allow_html=True)
    nilai = hasil.loc[i, pre["fitur_final"]]
    teks_nilai = [f"{v:.0f}" if k == "Destination Port" else angka_id(v) for k, v in nilai.items()]
    kanan.dataframe(pd.DataFrame({"Nilai": teks_nilai}, index=nilai.index), height=350)

with tab_model:
    st.markdown("""
**Dataset.** CIC-IDS2017 dari Canadian Institute for Cybersecurity, University of New Brunswick,
berkas MachineLearningCSV. Isinya 2.830.743 flow hasil CICFlowMeter yang direkam pada 3 sampai 7 Juli
2017 di jaringan laboratorium (Sharafaldin, Lashkari, dan Ghorbani, ICISSP 2018).

**Alur pengolahan**

1. Baris berisi NaN, Infinity, nilai negatif yang tidak masuk akal, duplikat, dan data yang tidak
   konsisten dihapus, begitu pula kolom konstan dan kolom kembar. Tersisa 2.493.834 baris.
2. Lima belas label dikelompokkan menjadi 9 kategori, lalu data dibagi 80:20 secara stratified.
3. Fitur yang berkorelasi di atas 0,95 dibuang sehingga tersisa 45 fitur, lalu dinormalisasi
   dengan MinMaxScaler yang dihitung dari data latih.

**Model.** XGBoost dengan 200 pohon, max_depth 8, dan learning_rate 0,1, dilatih pada data latih
yang dibatasi maksimal 150.000 baris per kategori.
""")
    st.markdown("**Hasil pada 498.767 data uji**")
    st.dataframe(fmt(pd.DataFrame({
        "F1 macro": [0.9710, 0.9642, 0.7201, 0.1008],  # dari evaluasi Pertemuan 14
        "Accuracy": [0.9991, 0.9990, 0.9738, 0.8296],
        "Serangan lolos": [15, 42, 118, 84966],
        "Alarm palsu": [431, 465, 12733, 0],
    }, index=["XGBoost (dipakai di aplikasi ini)", "Random Forest", "KNN",
              "Baseline (selalu menebak BENIGN)"])).apply(
        lambda r: ["font-weight: 600" if r.name.startswith("XGBoost") else "color: #5B6470"] * len(r), axis=1),
        width=760)
    st.markdown("**Kategori:** " + ", ".join(KELAS) + ".")
    with st.expander("45 fitur yang dibutuhkan"):
        st.write(", ".join(pre["fitur_final"]))
    st.markdown("""
**Keterbatasan.** Aplikasi ini adalah demo dengan data CIC-IDS2017, bukan deteksi real-time.
Trafik dari jaringan lain harus diekstrak dengan CICFlowMeter agar fiturnya sama. Data CIC-IDS2017
berasal dari simulasi laboratorium tahun 2017, sehingga kinerja di jaringan nyata bisa lebih rendah.
Kategori Heartbleed dan Infiltration hanya punya 1 dan 7 data uji, dan precision Botnet masih 0,63.
""")
