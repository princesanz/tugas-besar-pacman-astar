# Pac-Man Multi-Modul AI — BFS, Greedy Best-First Search, A*, dan Logika Fuzzy

Proyek Tugas Besar mata kuliah **Praktikum Teknik Komputer** (Gilang Arif Afrisda — `101102400021` / `CE-07-01`) yang menerapkan **4 modul kecerdasan buatan** secara terpadu pada game **Pac-Man** berlabirin menggunakan Python dan Pygame:

1. **BFS (Breadth-First Search)** — pencarian buta (*uninformed*) berbasis antrean FIFO (`deque`) yang selalu optimal pada grid berbobot seragam.
2. **Greedy Best-First Search** — pencarian terinformasi yang hanya mempertimbangkan estimasi heuristik $h(n)$, cepat tetapi tidak menjamin rute terpendek.
3. **A\* (A-Star Search)** — pencarian terinformasi berbasis $f(n) = g(n) + h(n)$ dengan pilihan heuristik *admissible* (**Manhattan** dan **Euclidean**).
4. **Logika Fuzzy (Mamdani)** — sistem inferensi fuzzy (fuzzifikasi, 9 aturan Mamdani, agregasi min-max, dan defuzzifikasi *centroid*) untuk mengatur keputusan mode **Auto-Pilot** Pac-Man (*Collect*, *Seek Power*, *Evade*, dan *Hunt Ghost*).

![Preview Pac-Man Multi-Modul AI](results/preview_pacman.png)

---

## Fitur Utama

- **Peralihan Algoritma Pencarian Real-Time (`M` & `H`):** Ketiga hantu (*Blinky*, *Pinky*, *Inky*) dan agen Auto-Pilot dapat langsung berpindah antara **A\***, **BFS**, dan **Greedy Best-First Search**, serta mengganti heuristik **Manhattan** ↔ **Euclidean** secara langsung saat game berjalan.
- **Auto-Pilot Berbasis Logika Fuzzy Mamdani (`SPACE`):** Mengevaluasi jarak ke hantu terdekat dan jarak ke Power Pellet terdekat menjadi skor ancaman (`0–100`) untuk memilih strategi `COLLECT`, `SEEK_POWER`, `EVADE`, atau `HUNT_GHOST`.
- **Visualisasi Overlay & HUD Metrik (`V`):** Menampilkan *visited nodes* Blinky, garis rute seluruh agen, metrik pencarian (*Path Length*, *Nodes Explored*, *Compute Time*), serta output inferensi Fuzzy secara *real-time*.
- **Benchmark & Unit Test Otomatis (`benchmark.py`, `test_astar.py`):** Menguji performa BFS vs Greedy vs A\* pada 6 skenario labirin (`21×19`, rata-rata 30 eksekusi) serta 10 kasus uji Logika Fuzzy Mamdani, lalu menyimpan CSV dan grafik PNG di folder `results/`.

---

## Struktur Proyek

```text
.
├── astar.py           # Implementasi BFS, Greedy Best-First Search, dan A*
├── fuzzy_ai.py        # Sistem Inferensi Logika Fuzzy Mamdani (9 aturan + Centroid)
├── maze.py            # Peta labirin klasik Pac-Man (21x19) format ASCII
├── main.py            # Game Pac-Man Pygame + HUD Pencarian & Fuzzy + Auto-Pilot
├── benchmark.py       # Pengujian performa 4 modul & generator grafik laporan
├── test_astar.py      # 5 unit test untuk konektivitas, BFS/Greedy/A*, dan Fuzzy
├── requirements.txt   # Daftar pustaka Python
├── results/           # Output CSV, grafik benchmark, visualisasi Fuzzy, dan preview
└── README.md
```

---

## Cara Menjalankan

### 1. Siapkan Environment & Instal Pustaka
```bash
python -m venv .venv
.venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Jalankan Game Pac-Man
```bash
python main.py
```

### 3. Jalankan Unit Test & Benchmark
```bash
python -m unittest -v test_astar.py
python benchmark.py
```

---

## Kontrol Game

| Tombol | Fungsi |
| :--- | :--- |
| **Panah / `WASD`** | Menggerakkan Pac-Man secara manual |
| **`SPACE`** | Aktif/nonaktifkan mode **Auto-Pilot Fuzzy** |
| **`M`** | Ganti algoritma pencarian (**A\*** → **BFS** → **Greedy BFS**) |
| **`H`** | Ganti heuristik (**Manhattan** ↔ **Euclidean**) |
| **`V`** | Tampilkan/sembunyikan visualisasi jalur & *visited nodes* |
| **`F`** | Ubah kecepatan simulasi (**1x** / **2x**) |
| **`P`** | Jeda / lanjutkan permainan |
| **`R`** | Ulang permainan dari awal |
| **`Esc`** | Keluar dari game |

---

## Ringkasan Hasil Pengujian

### 1. Perbandingan Algoritma Pencarian (Labirin `21×19`, Rata-Rata 30 Run)

| Skenario | BFS (Steps / Nodes) | Greedy Man. (Steps / Nodes) | A\* Man. (Steps / Nodes) | A\* Euc. (Steps / Nodes) |
| :--- | :---: | :---: | :---: | :---: |
| 1. Dekat (Lorong Bawah) | 4 / 12 | 4 / 5 | **4 / 5** | 4 / 5 |
| 2. Ghost House → Pac-Man | 16 / 149 | 16 / 23 | **16 / 23** | 16 / 41 |
| 3. Tengah → Sudut Kiri Atas | 16 / 156 | 16 / 20 | **16 / 20** | 16 / 27 |
| 4. Sudut Kiri Atas → Kanan Bawah | 34 / 203 | **48** *(+14)* / 51 | **34 / 58** | 34 / 155 |
| 5. Sudut Kanan Atas → Kiri Bawah | 34 / 203 | 34 / 37 | **34 / 37** | 34 / 155 |
| 6. Pac-Man → Power Pellet Atas | 21 / 191 | **27** *(+6)* / 33 | **21 / 36** | 21 / 58 |

- **BFS** selalu optimal, tetapi mengekspansi hingga **203/203** petak lintasan (100% peta) pada lintasan jarak jauh.
- **Greedy Best-First Search** membuka sedikit simpul, namun menghasilkan rute **suboptimal** pada Skenario 4 (`48` langkah vs `34`) dan Skenario 6 (`27` langkah vs `21`).
- **A\* (Manhattan)** selalu optimal sekaligus memangkas ekspansi simpul hingga **7,80×** dibanding BFS dan **4,19×** dibanding A\* Euclidean.

### 2. Pengujian Logika Fuzzy Mamdani

| Jarak Hantu | Jarak Power | Skor Ancaman (Centroid) | Keputusan Auto-Pilot |
| :---: | :---: | :---: | :--- |
| 2 | 3 | `53.33` | `SEEK_POWER` |
| 2 | 10 | `84.70` | `EVADE` |
| 5 | 6 | `63.23` | `SEEK_POWER` *(transisi)* |
| 5 | 13 | `53.40` | `SEEK_POWER` *(transisi 3 himpunan)* |
| 11 | 4 | `36.01` | `COLLECT` *(transisi)* |
| 16 | 18 | `17.72` | `COLLECT` |

Grafik lengkap tersedia di `results/chart_astar_heuristic.png`, `results/visual_astar_paths.png`, dan `results/chart_fuzzy_system.png`.

---

## Sumber Kode, Referensi, & Deklarasi Bantuan AI

- **Repositori:** https://github.com/princesanz/tugas-besar-pacman-astar
- **Pustaka:** `pygame-ce`, `matplotlib`, `numpy`, serta Python Standard Library (`collections`, `heapq`, `dataclasses`, `time`, `csv`, `unittest`).
- **Referensi:**
  1. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). *A Formal Basis for the Heuristic Determination of Minimum Cost Paths*. IEEE Transactions on Systems Science and Cybernetics, 4(2), 100–107.
  2. Zadeh, L. A. (1965). *Fuzzy Sets*. Information and Control, 8(3), 338–353.
  3. Mamdani, E. H., & Assilian, S. (1975). *An Experiment in Linguistic Synthesis with a Fuzzy Logic Controller*. International Journal of Man-Machine Studies, 7(1), 1–13.
  4. Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
  5. Patel, A. (Red Blob Games). *Introduction to the A\* Algorithm* — https://www.redblobgames.com/pathfinding/a-star/introduction.html.
- **Bantuan AI:** Menggunakan asisten AI (**Google Antigravity / Gemini**) untuk perancangan struktur kode Python/Pygame, implementasi modul BFS, Greedy Best-First Search, A\*, dan Logika Fuzzy Mamdani, skrip benchmark/grafik, serta penyuntingan laporan. Seluruh kode dan hasil pengujian telah dijalankan, diverifikasi, dan dipahami oleh penulis.
