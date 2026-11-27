"""Logika prediksi aplikasi: mengubah isian formulir menjadi fitur persis seperti di notebook."""
import re
import numpy as np
import pandas as pd


def _himpunan(nilai):
    """'A, B' atau ['A', 'B'] -> himpunan nama (urutan tidak berpengaruh)."""
    if isinstance(nilai, str):
        nilai = nilai.split(',')
    return frozenset(x.strip() for x in nilai if x and x.strip())


def _kategori_top(nama_list, daftar_top):
    """Kembalikan kategori top-N yang cocok persis (sebagai himpunan), atau None bila 'Lainnya'."""
    h = _himpunan(nama_list)
    for top in daftar_top:
        if _himpunan(top) == h:
            return top
    return None


def bangun_fitur(isi, b):
    """isi: dict dengan budget (USD), durasi (menit), tanggal (date), genre (list),
    bahasa (kode), negara (list), studio (list). b: bundle dari notebook."""
    tahun, bulan = isi['tanggal'].year, isi['tanggal'].month
    budget, durasi = float(isi['budget']), float(isi['durasi'])
    genre, negara, studio = list(isi['genre']), list(isi['negara']), list(isi['studio'])

    f = {'durasi_menit': durasi, 'tahun_rilis': tahun, 'bulan_rilis': bulan}
    for g in b['genre']:
        f[f'genre_{g}'] = int(g in genre)
    f['bahasa_en'] = int(isi['bahasa'] == 'en')

    cocok_negara = _kategori_top(negara, b['negara_top'])
    f['negara_Lainnya'] = int(cocok_negara is None)
    for t in b['negara_top']:
        f[f'negara_{t}'] = int(t == cocok_negara)

    cocok_studio = _kategori_top(studio, b['studio_top'])
    f['studio_Lainnya'] = int(cocok_studio is None)
    for t in b['studio_top']:
        f[f'studio_{t}'] = int(t == cocok_studio)

    # Prioritas 1 (6.7a): dihitung per film tanpa target
    f['jumlah_genre'] = len(genre)
    f['jumlah_negara'] = len(_himpunan(negara))
    f['jumlah_studio'] = len(_himpunan(studio))
    f['era_pandemi'] = int(tahun in (2020, 2021))
    pola = '|'.join(map(re.escape, b['studio_besar']))
    f['studio_besar'] = int(bool(re.search(pola, ', '.join(studio), flags=re.IGNORECASE))) if studio else 0
    f['log_budget_per_menit'] = float(np.log(budget) - np.log(durasi))

    budget_log = float(np.log1p(budget))
    out = {}
    for tugas, kunci_fitur, kunci_batas in (('cls', 'fitur_cls', 'batas_budget_log_cls'),
                                            ('reg', 'fitur_reg', 'batas_budget_log_reg')):
        bawah, atas = b[kunci_batas]
        baris = dict(f, budget_log=float(np.clip(budget_log, bawah, atas)))   # winsorizing seperti 3.14a
        out[tugas] = pd.DataFrame([baris])[b[kunci_fitur]].astype(float)
    return out


def prediksi(isi, b, ambang=None):
    ambang = b['ambang_default'] if ambang is None else ambang
    X = bangun_fitur(isi, b)

    kelas = list(b['model_cls'].classes_)
    p_sukses = float(b['model_cls'].predict_proba(X['cls'])[0, kelas.index(1)])
    p_gagal = 1.0 - p_sukses

    log_rev = float(b['model_reg'].predict(X['reg'])[0])
    revenue = float(np.expm1(log_rev))                    # mendekati median revenue
    q10, q25, q50, q75, q90 = b['kuantil_rasio']          # rasio prediksi : aktual di data uji
    return {
        'p_gagal': p_gagal, 'p_sukses': p_sukses, 'ambang': ambang,
        'gagal': p_gagal >= ambang,
        'revenue': revenue,
        'revenue_50': (revenue / q75, revenue / q25),     # separuh film aktual jatuh di rentang ini
        'revenue_80': (revenue / q90, revenue / q10),
        'rasio_budget': revenue / float(isi['budget']),
        'fitur': X,
    }


def peringatan(isi, b):
    """Catatan bila isian di luar rentang data latih (model tidak pernah melihat nilai itu)."""
    msg = []
    r = b['rentang']
    if not r['tahun'][0] <= isi['tanggal'].year <= r['tahun'][1]:
        msg.append(f"Tahun rilis {isi['tanggal'].year} di luar rentang data latih ({r['tahun'][0]}–{r['tahun'][1]}). "
                   "Model memperlakukannya seperti tahun terdekat, jadi hasilnya kurang bisa dipercaya.")
    if not r['budget'][0] <= isi['budget'] <= r['budget'][1]:
        msg.append("Budget di luar rentang data latih "
                   f"(US$ {r['budget'][0]:,.0f} sampai US$ {r['budget'][1]:,.0f}).")
    if not r['durasi'][0] <= isi['durasi'] <= r['durasi'][1]:
        msg.append(f"Durasi di luar rentang data latih ({r['durasi'][0]}–{r['durasi'][1]} menit).")
    if not isi['genre']:
        msg.append("Belum ada genre yang dipilih.")
    return msg
