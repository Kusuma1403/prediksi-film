# Aplikasi Prediksi Film (Streamlit)

Memprediksi dua hal dari karakteristik pra-rilis film: peluang **sukses/gagal** (Random Forest klasifikasi, 8 fitur)
dan perkiraan **revenue** (Random Forest regresi, 20 fitur). Kedua model adalah model final dari notebook.

## Isi folder
| Berkas | Fungsi |
|---|---|
| `app.py` | Tampilan Streamlit |
| `prediksi.py` | Mengubah isian formulir menjadi fitur persis seperti notebook, lalu memprediksi |
| `sel_ekspor_notebook.py` | Sel untuk ditempel di notebook, menghasilkan `model_film.joblib` |
| `model_film.joblib` | **Belum ada.** Dihasilkan dari notebook (langkah 1) |
| `requirements.txt` | Daftar paket |

## Langkah
1. **Ekspor model dari Colab.** Buka notebook yang sudah dijalankan sampai selesai (variabel masih di memori), tempel isi
   `sel_ekspor_notebook.py` sebagai sel terakhir, jalankan. Berkas `model_film.joblib` terunduh, dan versi scikit-learn
   tercetak di layar.
2. **Letakkan** `model_film.joblib` di folder ini, sejajar dengan `app.py`.
3. **Pasang paket.** Ubah baris `scikit-learn==...` di `requirements.txt` ke versi yang tercetak di langkah 1, lalu:
   ```
   pip install -r requirements.txt
   ```
4. **Jalankan:**
   ```
   streamlit run app.py
   ```

## Dipublikasikan online (opsional)
Unggah folder ini (termasuk `model_film.joblib`) ke repositori GitHub, lalu deploy di Streamlit Community Cloud
dengan `app.py` sebagai berkas utama. Ukuran model biasanya beberapa MB.

## Cara kerja singkat
- Budget diubah ke `log1p`, lalu dipotong pada batas winsorizing dari data latih (seperti 3.14a).
- Negara dan studio dicocokkan ke kategori top-N dari notebook. Koproduksi seperti "Inggris + AS" punya kategori sendiri,
  jadi bukan "Amerika Serikat" murni.
- Revenue = `expm1` dari prediksi log (mendekati median). Rentangnya dari sebaran rasio prediksi:aktual pada data uji.
- Klasifikasi tidak memakai hasil regresi. Keduanya model terpisah.

## Batasan
Skor data uji: F1 gagal 0,391 dan R² 0,466. Pada uji ke film 2023–2024 hasil regresi menurun. Tahun rilis di luar
2015–2024 akan memunculkan peringatan karena model tidak pernah melihatnya. Anggap hasil sebagai indikasi.
