# Persiapan Data Titanic

Eksperimen dan otomatisasi pengolahan data Titanic untuk klasifikasi penumpang selamat.

## Isi

| Berkas | Keterangan |
|---|---|
| `titanic_raw.csv` | Data mentah |
| `preprocessing/Eksperimen_La-Tangke-Siwalifu.ipynb` | Notebook eksperimen |
| `preprocessing/automate_La-Tangke-Siwalifu.py` | Pengolahan data otomatis |
| `preprocessing/titanic_preprocessing.csv` | Hasil pengolahan |

## Yang dilakukan

- Mengisi data kosong dan menghapus duplikat
- Menghapus kolom yang tidak dipakai
- Mengubah data kategori menjadi angka
- Menyamakan skala usia dan tarif

GitHub Actions menjalankan ulang proses ini saat data mentah atau skrip berubah.

## Cara menjalankan

```bash
pip install pandas scikit-learn numpy
cd preprocessing
python automate_La-Tangke-Siwalifu.py
```

Tahap berikutnya: [pelatihan model](https://github.com/QQking06/Workflow-CI)
