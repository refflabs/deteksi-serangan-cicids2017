# Cek cepat: aplikasi jalan tanpa error dan model memprediksi data contoh dengan benar.
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_data_contoh():
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=120).run()
    assert not at.exception
    teks = " ".join(m.value for m in at.markdown)
    assert "terdeteksi" in teks and "Accuracy 0,99" in teks
