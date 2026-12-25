# Pac-Man AI — Pencarian Jalur Menggunakan Algoritma A*

Proyek Tugas Besar individu yang menerapkan **satu metode kecerdasan buatan**, yaitu algoritma **A\* (A-Star Search)**, pada game klasik **Pac-Man** berlabirin menggunakan Python dan Pygame.

![Preview Pac-Man A*](results/preview_pacman.png)

---

## Konsep & Fitur Utama

1. **Implementasi Algoritma A\* yang Ringkas (`astar.py`)**
   - Menggunakan fungsi evaluasi $f(n) = g(n) + h(n)$ dengan antrean prioritas (`heapq`).
   - Mendukung dua fungsi heuristik *admissible* yang dapat diganti secara langsung: **Manhattan** dan **Euclidean**.
2. **Penerapan A\* dalam Gameplay Pac-Man (`main.py`)**
   - **Pengejaran Hantu (*Ghost Chasing*):** 3 hantu (*Blinky*, *Pinky*, *Inky*) menggunakan A\* secara *real-time* untuk mengejar Pac-Man di dalam labirin.
   - **Mode Takut (*Power Pellet*):** Saat Pac-Man memakan *Power Pellet* oranye, hantu berubah biru selama 7 detik dan kabur menuju sudut terjauh menggunakan A\*.
   - **Mode Auto-Pilot A\* (`SPACE`):** Pac-Man dapat dikendalikan secara manual maupun berjalan otomatis mengumpulkan pelet terdekat sambil menghindari hantu dengan A\*.
   - **Visualisasi A\* (`V`):** Menampilkan *visited nodes* dan garis jalur terpendek langsung di atas labirin, lengkap dengan metrik *real-time* (*Path Length*, *Nodes Explored*, *Compute Time*).
3. **Skrip Pengujian Otomatis (`benchmark.py`)**
   - Menguji performa A\* (**Manhattan vs Euclidean**) pada 6 skenario jarak berbeda di labirin Pac-Man serta menyimpan tabel CSV dan grafik PNG di folder `results/`.

---

## Struktur Proyek

```text
.
├── astar.py           # Implementasi algoritma A* (Manhattan & Euclidean)
├── maze.py            # Peta labirin klasik Pac-Man (19x21) format ASCII
├── main.py            # Game Pac-Man Pygame + HUD metrik A* + Auto-Pilot
├── benchmark.py       # Pengujian performa A* & generator grafik laporan
├── test_astar.py      # Unit test konektivitas labirin & optimalitas A*
├── requirements.txt   # Daftar pustaka Python
├── results/           # Output CSV, grafik benchmark, dan preview screenshot
└── README.md
```

---

## Cara Menjalankan

### 1. Siapkan Environment & Instal Pustaka
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Jalankan Game Pac-Man
```bash
python main.py
```

### 3. Jalankan Benchmark & Unit Test
```bash
python benchmark.py
python -m unittest -v test_astar.py
```

---

## Kontrol Game

| Tombol | Fungsi |
| :--- | :--- |
| **Panah / `WASD`** | Menggerakkan Pac-Man secara manual |
| **`SPACE`** | Aktif/nonaktifkan mode **Auto-Pilot A\*** |
| **`V`** | Tampilkan/sembunyikan visualisasi jalur & *visited nodes* A\* |
| **`H`** | Ganti heuristik A\* (**Manhattan** ↔ **Euclidean**) |
| **`F`** | Ubah kecepatan simulasi (**1x** / **2x**) |
| **`P`** | Jeda / lanjutkan permainan |
| **`R`** | Ulang permainan dari awal |
| **`Esc`** | Keluar dari game |

---

## Ringkasan Hasil Pengujian A*

Pengujian pada 6 skenario labirin Pac-Man (`21×19`, rata-rata 30 kali eksekusi):

| Skenario | Heuristik | Panjang Jalur | Node Dieksplorasi | Waktu Rata-Rata (ms) |
| :--- | :--- | :---: | :---: | :---: |
| 1. Dekat (Lorong Bawah) | Manhattan / Euclidean | 4 / 4 | 5 / 5 | 0.0217 / 0.0222 |
| 2. Ghost House → Pac-Man | Manhattan / Euclidean | 16 / 16 | **23** / 41 | **0.0948** / 0.1747 |
| 3. Tengah → Sudut Kiri Atas | Manhattan / Euclidean | 16 / 16 | **20** / 27 | **0.0858** / 0.1199 |
| 4. Sudut Kiri Atas → Kanan Bawah | Manhattan / Euclidean | 34 / 34 | **58** / 155 | **0.3430** / 0.6593 |
| 5. Sudut Kanan Atas → Kiri Bawah | Manhattan / Euclidean | 34 / 34 | **37** / 155 | **0.1693** / 0.6350 |
| 6. Pac-Man → Power Pellet Atas | Manhattan / Euclidean | 21 / 21 | **36** / 58 | **0.1517** / 0.2475 |

> Kedua heuristik selalu menghasilkan panjang jalur optimal yang sama, namun **Manhattan** mengeksplorasi jauh lebih sedikit *node* (hingga **4,2× lebih hemat**) dibandingkan Euclidean karena lebih ketat untuk pergerakan grid 4 arah. Grafik lengkap tersedia di `results/chart_astar_heuristic.png` dan `results/visual_astar_paths.png`.

---

## Sumber Kode, Referensi, & Deklarasi Bantuan AI

### Pustaka (*Libraries*)
- **Pygame Community Edition (`pygame-ce`)** — Rendering 2D dan kontrol permainan ([pyga.me](https://pyga.me/)).
- **Matplotlib** & **NumPy** — Visualisasi grafik pengujian performa A\* ([matplotlib.org](https://matplotlib.org/)).
- **Python Standard Library** (`heapq`, `dataclasses`, `time`, `csv`, `unittest`).

### Referensi
1. Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson. (Bab 3: *Informed Search Strategies — A\* Search*).
2. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). *A Formal Basis for the Heuristic Determination of Minimum Cost Paths*. IEEE Transactions on Systems Science and Cybernetics, 4(2), 100–107.
3. Patel, A. (Red Blob Games). *Introduction to the A\* Algorithm* — [redblobgames.com/pathfinding/a-star/introduction.html](https://www.redblobgames.com/pathfinding/a-star/introduction.html).

### Deklarasi Penggunaan Bantuan AI
- Seluruh kode sumber ditulis dari awal dengan bantuan asisten AI (**Google Antigravity / Gemini**) untuk perancangan struktur program, implementasi game Pac-Man dengan A\*, pembuatan skrip pengujian/grafik, dan verifikasi kode.
