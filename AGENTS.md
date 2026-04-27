# AGENTS.md — Panduan untuk AI Coding Agent

> File ini ditujukan untuk AI coding agent yang bekerja pada repository ini. Bacalah seluruh isi file ini sebelum melakukan perubahan apa pun pada codebase.

---

## Project Overview

Repository ini adalah **kurikulum pembelajaran C/C++ untuk Machine Learning** yang terstruktur dalam 9 fase (00–08) plus direktori `projects/`. Setiap fase berisi file `.c` atau `.cpp` yang mandiri dan dapat dikompilasi secara standalone. Tidak ada sistem build terpusat seperti Makefile atau CMakeLists.txt; setiap file dikompilasi manual sesuai instruksi di header komentarnya masing-masing.

Target pembaca kode ini adalah seseorang dengan background S2 Teknik Elektro dan Backend Developer yang ingin memahami ML dari level byte (memory layout, pointer arithmetic, cache optimization) sampai production inference system.

Seluruh komentar, dokumentasi, dan instruksi dalam codebase menggunakan **Bahasa Indonesia**.

---

## Struktur Direktori

```
.
├── 00-setup/                    # Verifikasi environment compiler & toolchain
│   └── 01_setup_check.c
├── 01-fondasi-c/               # Pointer, array, struct, function pointers
│   ├── 01_pointers_arrays.c
│   └── 02_strings_fileio.c
├── 02-memory-dan-data/         # Memory management, data structures, custom allocator
│   ├── 01_memory_management.c
│   └── 02_data_structures.c
├── 03-matematika-ml/           # Linear algebra, statistics, calculus, probability, optimization, information theory
│   ├── 01_linear_algebra.c
│   ├── 02_statistics_calculus.c
│   ├── 03_probability_theory.c
│   ├── 04_optimization_theory.c
│   └── 05_information_theory.c
├── 04-ml-dari-nol/             # Linear regression, logistic regression, KNN, decision tree
│   ├── 01_linear_regression.c
│   ├── 02_logistic_regression.c
│   └── 03_knn_decision_tree.c
├── 05-optimasi-performa/       # SIMD, cache optimization, multithreading, profiling
│   └── 01_performance.c
├── 06-deep-learning-c/         # Neural network scratch, CNN
│   ├── 01_neural_net_scratch.c
│   └── 02_cnn.c
├── 07-ml-libraries/            # Integrasi ONNX Runtime, libtorch, C++ RAII
│   └── 01_onnx_inference.cpp
├── 08-production/              # Inference server, batching, latency profiling
│   └── 01_inference_server.cpp
├── projects/                   # Deskripsi capstone project per fase
│   └── 00_project_descriptions.c
├── README.md                   # Roadmap lengkap dan filosofi anti-tutorial-hell
├── ASSESSMENT.md               # Self-assessment level kesiapan apply kerja ML
└── AGENTS.md                   # File ini
```

### Konvensi Penamaan File

- File diurutkan berdasarkan nomor: `01_`, `02_`, dst.
- Setiap file adalah **self-contained monolith**: mengandung definisi struct, implementasi fungsi, `main()`, exercise, dan challenge dalam satu file.
- Fase 0–6 menggunakan ekstensi `.c` (C11).
- Fase 7–8 menggunakan ekstensi `.cpp` (C++17).

---

## Technology Stack

| Komponen | Versi / Detail |
|----------|----------------|
| Bahasa (Fase 0–6) | C11 (`-std=c11`) |
| Bahasa (Fase 7–8) | C++17 (`-std=c++17`) |
| Compiler | GCC 9+ atau G++ 9+ |
| Build Tool | **Manual compilation per file** (belum ada Makefile/CMake) |
| Math Library | `<math.h>` / `<cmath>`, link dengan `-lm` |
| Memory Check | Valgrind (`valgrind --leak-check=full ./program`) |
| Debug | GDB, compile dengan `-g` |
| Optimasi (opsional) | `-O2`, `-mavx2`, `-fopenmp` (Fase 5) |
| Threading (opsional) | OpenMP, POSIX threads (`-lpthread`) |
| SIMD (opsional) | AVX2 intrinsics (`<immintrin.h>`, guard dengan `#ifdef __AVX2__`) |
| Library Eksternal (opsional) | ONNX Runtime (Fase 7), libtorch (Fase 7) — belum di-link secara default |

---

## Build & Run Commands

### Kompilasi File C (Fase 0–6)

Setiap file memiliki instruksi kompilasi di header komentarnya. Pola umum:

```bash
gcc -Wall -Wextra -std=c11 -o nama_output nama_file.c -lm
```

Contoh spesifik per fase:

```bash
# Fase 0
gcc -Wall -Wextra -std=c11 -o setup_check 00-setup/01_setup_check.c -lm

# Fase 1–4 (standar)
gcc -Wall -Wextra -std=c11 -o program 01-fondasi-c/01_pointers_arrays.c -lm

# Fase 5 (dengan optimasi SIMD + OpenMP)
gcc -Wall -Wextra -std=c11 -O2 -mavx2 -fopenmp -o optimize 05-optimasi-performa/01_performance.c -lm -lpthread

# Fase 6
gcc -Wall -Wextra -std=c11 -O2 -o neural_net 06-deep-learning-c/01_neural_net_scratch.c -lm
```

### Kompilasi File C++ (Fase 7–8)

```bash
# Fase 7
g++ -Wall -Wextra -std=c++17 -O2 -o onnx_inference 07-ml-libraries/01_onnx_inference.cpp

# Fase 8
g++ -Wall -Wextra -std=c++17 -O2 -o inference_server 08-production/01_inference_server.cpp -lm -lpthread
```

### Menjalankan Program

```bash
./nama_output
```

### Memory Leak Check (WAJIB)

```bash
valgrind --leak-check=full ./nama_output
```

---

## Code Style Guidelines

### Gaya yang Digunakan di Seluruh Codebase

1. **Indentasi**: 4 spasi (bukan tab).
2. **Brace style**: K&R style — opening brace di baris yang sama.
3. **Naming convention**:
   - Struct/typedef: `PascalCase` (e.g., `Matrix`, `Tensor`, `DenseLayer`)
   - Fungsi: `snake_case` (e.g., `mat_create`, `tensor_free`, `relu_forward`)
   - Variabel lokal: `snake_case` (e.g., `n_samples`, `learning_rate`)
   - Konstanta/macro: `UPPER_SNAKE_CASE` (e.g., `MAX_LAYERS`, `HAS_AVX2`)
   - Enum: `ACT_RELU`, `ACT_SIGMOID`, dsb.
4. **Pointer cast**: Selalu cast hasil `malloc`/`calloc` ke tipe target, e.g. `(float *)malloc(n * sizeof(float))`.
5. **Error handling**: Gunakan `fprintf(stderr, ...)` lalu `exit(EXIT_FAILURE)` untuk fatal errors. Cek return value `malloc` untuk NULL.
6. **Memory pattern**: Setiap struct yang alokasi dinamis HARUS memiliki pasangan `create` dan `free`/`destroy`. Setelah `free`, set pointer ke `NULL`.
7. **Comments**:
   - Gunakan Bahasa Indonesia.
   - Header file besar dengan `/* === ... === */` untuk memisahkan section.
   - Jelaskan "mengapa" bukan hanya "apa".
   - Sering menggunakan analogi Teknik Elektro dan Backend Developer.
8. **Self-contained**: Setiap file `.c`/`.cpp` adalah program lengkap dengan `main()`. Tidak ada file header `.h` terpisah (kecuali untuk project nanti).

### Prinsip Anti-Tutorial Hell

- **Build First, Library Later**: Implementasi dari nol sebelum pakai library.
- **Think in Memory**: Pahami memory layout, cache effects, dan alignment.
- **Debug > Run**: Compiler warnings dan valgrind adalah bagian dari pembelajaran.

---

## Testing Strategy

Tidak ada unit test framework formal (seperti Unity, CMocka, atau Google Test). Testing dilakukan dengan cara berikut:

1. **Manual verification**: Setiap `main()` mencetak output numerik yang bisa dicek kebenarannya (e.g., `A * B` harus sesuai ekspektasi, loss harus turun saat training).
2. **Memory correctness**: **Wajib** diperiksa dengan Valgrind untuk setiap program. Tidak boleh ada memory leak, use-after-free, atau double-free.
3. **Compiler warnings**: Kode harus compile bersih dengan `-Wall -Wextra` (dan idealnya `-Werror`).
4. **Benchmarks**: Beberapa fase (terutama Fase 3 dan 5) memasukkan benchmark internal menggunakan `clock()` atau `clock_gettime()` untuk membandingkan algoritma.
5. **Numerical checks**: Verifikasi matematis (e.g., `A * A_inv == I`, `A*v == lambda*v`).

---

## Deployment / Runtime Architecture

- **Tidak ada deployment pipeline**: Ini adalah repo pembelajaran, bukan aplikasi production.
- **Runtime**: Setiap program adalah executable standalone yang berjalan di terminal.
- **Fase 7–8** mensimulasikan arsitektur production (inference server, batch processing, latency profiling), tetapi tetap berupa simulasi lokal tanpa networking nyata (HTTP/gRPC hanya dijelaskan dalam komentar sebagai exercise).

---

## Instruksi Khusus untuk AI Agent

### Sebelum Membuat Perubahan

1. **Baca header komentar** dari file yang akan diubah. Header tersebut berisi konteks fase, tujuan pembelajaran, dan instruksi kompilasi.
2. **Pahami Bahasa Indonesia** dalam komentar. Jangan mengubah bahasa komentar ke Inggris.
3. **Jangan buat asumsi** tentang adanya build system terpusat. Jika menambahkan file baru, sertakan instruksi kompilasi manual di header komentarnya.
4. **Jangan menambahkan dependency eksternal** tanpa alasan yang kuat dan tanpa menjelaskan cara instalasinya dalam komentar.

### Saat Menambahkan File Baru

- Ikuti struktur yang ada: `XX-nama-fase/YY_nama_modul.c` atau `.cpp`.
- File harus self-contained (memiliki `main()` sendiri).
- Sertakan section `EXERCISE` dan `CHALLENGE` di bagian bawah file.
- Tulis instruksi kompilasi di header komentar paling atas.

### Saat Memodifikasi File Existing

- Pertahankan gaya penulisan dan Bahasa Indonesia dalam komentar.
- Jika memodifikasi struct/fungsi yang ada, pastikan pasangan create/destroy tetap konsisten.
- Jangan menghapus exercise atau challenge yang sudah ada.
- Jika menambahkan fungsi baru, dokumentasikan dengan komentar yang menjelaskan "mengapa" fungsi itu penting untuk ML.

---

## Dependensi Antar File

Secara umum, **tidak ada dependensi antar file**. Setiap file adalah program mandiri. Namun ada beberapa pola yang perlu diperhatikan:

- **Fase 4+** sering menduplikasi (dengan simplifikasi) definisi struct `Mat` dari Fase 3, karena tidak ada shared library.
- **Fase 7–8** menggunakan C++ standard library (`<vector>`, `<memory>`, `<chrono>`, `<thread>`, `<mutex>`) secara intensif.
- **Fase 5** menggunakan conditional compilation (`#ifdef __AVX2__`, `#ifdef _OPENMP`) agar tetap bisa compile meski compiler tidak mendukung SIMD/multithreading.

---

## Referensi File Kunci

| File | Fungsi |
|------|--------|
| `README.md` | Roadmap, filosofi, estimasi waktu, cara penggunaan |
| `ASSESSMENT.md` | Self-assessment level kesiapan kerja (Level 1–3) |
| `00-setup/01_setup_check.c` | Verifikasi compiler, data types, math library, perceptron demo |
| `03-matematika-ml/01_linear_algebra.c` | Foundation matrix operations yang digunakan ulang di fase berikutnya |
| `06-deep-learning-c/01_neural_net_scratch.c` | Neural network lengkap: forward, backward, SGD, cross-entropy |
| `08-production/01_inference_server.cpp` | Simulasi inference server dengan batch processing dan latency metrics |
| `projects/00_project_descriptions.c` | Deskripsi capstone project yang menghubungkan semua fase |

---

*Terakhir diperbarui: sesuai eksplorasi codebase.*
