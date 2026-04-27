/*
 * ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║          PROJECTS: CAPSTONE PROJECTS UNTUK SETIAP FASE                       ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║  Compile : gcc -Wall -Wextra -std=c11 -O2 -o projects 00_project_descriptions.c ║
 * ║  Run     : ./projects                                                        ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝
 *
 * File ini berisi deskripsi dan starter code untuk project di setiap fase.
 * Setiap project menggabungkan SEMUA konsep yang dipelajari di fase tersebut.
 *
 * ATURAN PROJECT:
 *   1. Implementasi kode sendiri (ketik, bukan copy-paste)
 *   2. Project harus compilable dan runnable
 *   3. Tidak ada memory leaks (valgrind clean jika tersedia)
 *   4. Buat README.md untuk setiap project
 *   5. Commit ke git setelah selesai
 */

#include <stdio.h>

/* ───────────────────────────────────────────────────────────────────────────────
 * Helper: print boxed section header
 * ───────────────────────────────────────────────────────────────────────────── */
static void print_project_header(int num, const char *title, const char *fase) {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════════════════════╗\n");
    printf("║  PROJECT %d  —  %s\n", num, title);
    printf("║  Fase: %s\n", fase);
    printf("╚══════════════════════════════════════════════════════════════════════════════╝\n\n");
}

static void hr(void) {
    printf("─────────────────────────────────────────────────────────────────\n");
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  PROJECT 1  —  Matrix Library (Fase 1-2)                                     ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void project_matrix_library(void) {
    print_project_header(1, "Matrix Library", "Fase 1-2: Fondasi C & Memory Management");

    printf("GOAL:\n");
    printf("  Buat library matrix lengkap di C yang bisa di-link sebagai static library.\n\n");

    printf("STEP 1 — Requirements:\n");
    printf("  • Create, destroy, print matrix\n");
    printf("  • Add, subtract, multiply, transpose\n");
    printf("  • Inverse (2x2, 3x3), determinant\n");
    printf("  • Load / save dari CSV dan binary format\n");
    printf("  • Header file terpisah (.h)\n");
    printf("  • Test program yang verify SEMUA operasi\n");
    printf("  • Valgrind clean (no memory leaks)\n\n");

    printf("STEP 2 — Deliverables:\n");
    printf("  • matrix.h    — public API\n");
    printf("  • matrix.c    — implementation\n");
    printf("  • test_matrix.c — unit tests\n");
    printf("  • Makefile / CMakeLists.txt\n");
    printf("  • README.md dengan usage examples\n\n");

    printf("STEP 3 — Starter Code (matrix.h):\n");
    printf("  typedef struct {\n");
    printf("      int rows, cols;\n");
    printf("      double *data;   /* row-major, contiguous */\n");
    printf("  } Matrix;\n\n");
    printf("  Matrix* mat_create(int rows, int cols);\n");
    printf("  void    mat_free(Matrix *m);\n");
    printf("  void    mat_print(const Matrix *m);\n");
    printf("  Matrix* mat_add(const Matrix *a, const Matrix *b);\n");
    printf("  Matrix* mat_mul(const Matrix *a, const Matrix *b);\n");
    printf("  Matrix* mat_transpose(const Matrix *m);\n");
    printf("  double  mat_det(const Matrix *m);   /* square only */\n");
    printf("  int     mat_save_csv(const Matrix *m, const char *path);\n");
    printf("  Matrix* mat_load_csv(const char *path);\n\n");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Ini fondasi untuk SEMUA operasi ML berikutnya.                  │\n");
    printf("│ • Row-major layout = cache-friendly untuk loop i-k-j.             │\n");
    printf("│ • Gunakan assert() untuk validate preconditions (non-null, dims). │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Lupa free matrix → memory leak.\n");
    printf("    • mat_mul(A, B) tanpa cek A->cols == B->rows → segfault.\n");
    printf("    • Inverse matrix singular tanpa cek determinant ≈ 0 → division by zero.\n\n");

    printf("⭐ DIFFICULTY: ⭐⭐ (Medium)\n");
    printf("💡  HINT: Mulai dari create/destroy/print, baru tambah operasi satu per satu.\n");
    printf("💡💡 HINT: Untuk CSV parsing, strtok() cukup untuk format sederhana.\n\n");
    printf("⏸️  CHECKPOINT: Matrix library bisa compile, test pass, dan valgrind clean.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  PROJECT 2  —  Linear Algebra Benchmark (Fase 3)                             ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void project_linalg_benchmark(void) {
    print_project_header(2, "Linear Algebra Benchmark", "Fase 3: Matematika untuk ML");

    printf("GOAL:\n");
    printf("  Benchmark berbagai implementasi matrix multiplication\n");
    printf("  dan analisis performa secara kuantitatif.\n\n");

    printf("STEP 1 — Implementasi yang dibandingkan:\n");
    printf("  1. Naive (i-j-k loop order)\n");
    printf("  2. Cache-friendly (i-k-j loop order)\n");
    printf("  3. Loop tiling / blocking (block size: 32, 64, 128)\n");
    printf("  4. SIMD (AVX2) — jika tersedia\n\n");

    printf("STEP 2 — Ukuran matrix:\n");
    printf("  • 100x100, 250x250, 500x500, 1000x1000, 2000x2000\n\n");

    printf("STEP 3 — Deliverables:\n");
    printf("  • benchmark.c — driver program\n");
    printf("  • results.csv — raw data (size, method, time_ms, gflops)\n");
    printf("  • analysis.md — tulisan analisis:\n");
    printf("      - Mengapa blocked lebih cepat dari naive?\n");
    printf("      - Berapa cache miss rate masing-masing? (gunakan cachegrind)\n");
    printf("      - Bandingkan dengan OpenBLAS (apt install libopenblas-dev)\n");
    printf("      - Berapa %% performa BLAS yang kamu capai?\n\n");

    printf("  Formula GFLOPS:\n");
    printf("      GFLOPS = (2 * N^3) / (time_ms * 1e6)\n\n");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Benchmark mengukur wall-clock time + GFLOPS.                    │\n");
    printf("│ • Gunakan clock_gettime(CLOCK_MONOTONIC) untuk timing akurat.     │\n");
    printf("│ • Ulangi tiap test 3-5x, ambil median (bukan mean) untuk reduce   │\n");
    printf("│   noise dari OS scheduling.                                       │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Mengukur 1x saja → hasil tidak reproducible karena noise OS.\n");
    printf("    • Compiler mengoptimasi matmul dengan -O3 → hasil 'naive' tiba-tiba cepat.\n");
    printf("    • Tidak warm-up cache sebelum timing → first run selalu lambat.\n\n");

    printf("⭐ DIFFICULTY: ⭐⭐⭐ (Hard)\n");
    printf("💡  HINT: Mulai dari naive + i-k-j, baru coba blocking.\n");
    printf("💡💡 HINT: Gunakan valgrind --tool=cachegrind untuk lihat cache miss.\n\n");
    printf("⏸️  CHECKPOINT: Hasil benchmark tersimpan di CSV dan bisa di-plot.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  PROJECT 3  —  ML Library dari Nol (Fase 4)                                  ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void project_ml_library(void) {
    print_project_header(3, "ML Library dari Nol", "Fase 4: Machine Learning dari Nol");

    printf("GOAL:\n");
    printf("  Build mini scikit-learn di C dengan CLI interface.\n\n");

    printf("STEP 1 — Algoritma yang diimplementasi:\n");
    printf("  • Linear Regression (normal equation + gradient descent)\n");
    printf("  • Logistic Regression (binary classification)\n");
    printf("  • K-Nearest Neighbors (KNN)\n");
    printf("  • Decision Tree (CART dengan Gini impurity)\n\n");

    printf("STEP 2 — Utility modules:\n");
    printf("  • Data loading dari CSV\n");
    printf("  • Train / test split (stratified untuk classification)\n");
    printf("  • StandardScaler (fit → transform)\n");
    printf("  • Metrics: accuracy, precision, recall, F1, MSE, RMSE, MAE, R²\n");
    printf("  • Model save / load (binary format)\n\n");

    printf("STEP 3 — CLI Interface:\n");
    printf("  $ ./ml train --model linreg --data train.csv --output model.bin\n");
    printf("  $ ./ml predict --model model.bin --data test.csv --output predictions.csv\n");
    printf("  $ ./ml evaluate --model model.bin --data test.csv\n\n");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Library modular: dataset.h, scaler.h, linreg.h, logreg.h, dll.  │\n");
    printf("│ • Setiap model punya struct sendiri dengan fit/predict methods.   │\n");
    printf("│ • Gunakan void* atau union untuk generic model pointer (advanced).│\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Data tidak di-normalize → GD tidak converged.\n");
    printf("    • Feature leakage: normalize SEMUA data sebelum split!\n");
    printf("    • Lupa stratify saat split → class imbalance di test set.\n\n");

    printf("⭐ DIFFICULTY: ⭐⭐⭐⭐ (Very Hard)\n");
    printf("💡  HINT: Implementasi satu algoritma dulu (linreg), baru tambah yang lain.\n");
    printf("💡💡 HINT: Gunakan struct dengan function pointers untuk \"OOP-style\" di C.\n\n");
    printf("⏸️  CHECKPOINT: Semua 4 algoritma bisa train, predict, dan evaluate.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  PROJECT 4  —  Optimized Matrix Multiply (Fase 5)                            ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void project_optimized_matmul(void) {
    print_project_header(4, "Optimized Matrix Multiply", "Fase 5: Optimasi Performa");

    printf("GOAL:\n");
    printf("  Optimize matrix multiply sejauh mungkin dan bandingkan dengan BLAS.\n\n");

    printf("STEP 1 — Level Optimasi:\n");
    printf("  Level 1: Cache-friendly loop order (i-k-j)\n");
    printf("  Level 2: Loop tiling / blocking (block size optimal)\n");
    printf("  Level 3: SIMD (AVX2) — 8 doubles per instruction\n");
    printf("  Level 4: Multithreading (OpenMP)\n");
    printf("  Level 5: Kombinasi semua di atas\n\n");

    printf("STEP 2 — Target:\n");
    printf("  • Mencapai >= 50%% performa peak theoretical FLOPS\n");
    printf("  • Atau >= 50%% performa OpenBLAS (whichever is lower)\n\n");

    printf("STEP 3 — Analisis:\n");
    printf("  • Roofline model: bandwidth-bound vs compute-bound\n");
    printf("  • Cachegrind: L1/L2/L3 miss rate per level\n");
    printf("  • Perbandingan speedup: naive vs optimized vs BLAS\n\n");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Optimasi ML = optimasi matrix ops (90%% waktu di matmul/conv).   │\n");
    printf("│ • AVX2 memberikan 4x-8x speedup untuk float64/float32.            │\n");
    printf("│ • OpenMP scaling tidak linear — diminishing returns setelah ~8 core│\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • AVX2 code tidak compile di machine tanpa AVX2 → SIGILL.\n");
    printf("    • Data tidak 32-byte aligned → AVX2 load/store lambat.\n");
    printf("    • OpenMP overhead > benefit untuk matrix kecil (< 500x500).\n\n");

    printf("⭐ DIFFICULTY: ⭐⭐⭐⭐⭐ (Expert)\n");
    printf("💡  HINT: Pastikan compile dengan -mavx2 -fopenmp -O3.\n");
    printf("💡💡 HINT: Gunakan _mm256_load_pd() hanya untuk aligned memory!\n\n");
    printf("⏸️  CHECKPOINT: Optimized matmul mencapai target performa vs BLAS.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  PROJECT 5  —  Mini Deep Learning Framework (Fase 6)                         ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void project_dl_framework(void) {
    print_project_header(5, "Mini Deep Learning Framework", "Fase 6: Deep Learning");

    printf("GOAL:\n");
    printf("  Build framework neural network lengkap dari nol di C.\n\n");

    printf("STEP 1 — Komponen Framework:\n");
    printf("  • Layers: Dense/Linear, Conv2D (opsional), Flatten\n");
    printf("  • Activations: ReLU, Sigmoid, Tanh, Softmax\n");
    printf("  • Forward pass + Backward pass (automatic differentiation manual)\n");
    printf("  • Optimizers: SGD, SGD+Momentum, Adam\n");
    printf("  • Loss functions: MSE, Cross-Entropy\n");
    printf("  • Training loop dengan validation accuracy monitoring\n");
    printf("  • Model save/load (binary serialization)\n\n");

    printf("STEP 2 — Test Cases:\n");
    printf("  • XOR dataset (2-4-1, harus converged 100%%)\n");
    printf("  • Spiral dataset (2-16-8-3, non-linear decision boundary)\n");
    printf("  • MNIST subset (opsional, jika sudah implement Conv2D)\n\n");

    printf("STEP 3 — Architecture Example:\n");
    printf("  Model *m = model_create();\n");
    printf("  model_add(m, dense(2, 16, RELU));\n");
    printf("  model_add(m, dense(16, 8, RELU));\n");
    printf("  model_add(m, dense(8, 2, SOFTMAX));\n");
    printf("  model_compile(m, loss=CROSS_ENTROPY, optimizer=ADAM, lr=0.01);\n");
    printf("  model_fit(m, X_train, y_train, epochs=100, batch_size=32);\n");
    printf("  model_evaluate(m, X_test, y_test);\n");
    printf("  model_save(m, \"spiral_model.bin\");\n\n");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Backpropagation = chain rule applied layer-by-layer.            │\n");
    printf("│ • Gradient checking: numeric gradient vs analytic gradient.       │\n");
    printf("│ • Early stopping: stop training jika validation loss naik 3x.     │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Vanishing gradient dengan Sigmoid → gunakan ReLU.\n");
    printf("    • Exploding gradient → gradient clipping atau weight decay.\n");
    printf("    • Learning rate terlalu tinggi → loss NaN dalam 10 epoch pertama.\n\n");

    printf("⭐ DIFFICULTY: ⭐⭐⭐⭐⭐ (Expert)\n");
    printf("💡  HINT: Implementasi forward/backward untuk 1 layer dulu, test, baru tambah.\n");
    printf("💡💡 HINT: Gradient check: (f(x+eps) - f(x-eps)) / (2*eps) ≈ analytic gradient.\n\n");
    printf("⏸️  CHECKPOINT: Framework bisa train XOR dan spiral dataset dengan >90%% accuracy.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  PROJECT 6  —  Production Inference Engine (Fase 7-8)                        ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void project_inference_engine(void) {
    print_project_header(6, "Production Inference Engine", "Fase 7-8: ML Libraries & Production");

    printf("GOAL:\n");
    printf("  Build production-ready inference engine di C++ dengan latency minimal.\n\n");

    printf("STEP 1 — Fitur Utama:\n");
    printf("  • Load model dari binary format (custom atau ONNX)\n");
    printf("  • Accept input dari stdin (batch mode) atau file\n");
    printf("  • Optimized inference: SIMD + cache-friendly loops\n");
    printf("  • Latency profiling: p50, p95, p99 dalam microseconds\n");
    printf("  • Quantization: float32 -> int8 (opsional, advanced)\n");
    printf("  • Multi-threaded batch processing dengan thread pool\n");
    printf("  • Memory footprint minimal (pre-allocated buffers)\n\n");

    printf("STEP 2 — Benchmark:\n");
    printf("  • Bandingkan latensi dengan Python equivalent (PyTorch/TensorFlow)\n");
    printf("  • Target: C++ inference <= 10%% latensi Python\n");
    printf("  • Throughput: requests/second dengan berbagai batch sizes\n\n");

    printf("STEP 3 — Deliverables:\n");
    printf("  • inference_engine.cpp — core engine\n");
    printf("  • model_loader.h — load various formats\n");
    printf("  • benchmark.cpp — performance tests\n");
    printf("  • Dockerfile (opsional) — containerized deployment\n\n");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Production inference = latency predictability + throughput.     │\n");
    printf("│ • Pre-allocate memory → avoid malloc during inference hot path.   │\n");
    printf("│ • Quantization int8 → 4x smaller model, ~2x faster inference.     │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Allocating memory per request → GC pressure / fragmentation.\n");
    printf("    • Tidak warm-up model → first request latency tinggi (cold start).\n");
    printf("    • Batch size terlalu besar → latency p99 meningkat drastis.\n\n");

    printf("⭐ DIFFICULTY: ⭐⭐⭐⭐⭐ (Expert)\n");
    printf("💡  HINT: Gunakan RAII (std::vector, smart pointers) untuk memory safety.\n");
    printf("💡💡 HINT: Thread pool dengan work queue → reusable threads, avoid creation cost.\n\n");
    printf("⏸️  CHECKPOINT: Engine bisa load model, infer, dan report latencies.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  FINAL PROJECT  —  End-to-End ML System                                      ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

void project_final(void) {
    print_project_header(99, "End-to-End ML System", "ALL PHASES — Capstone");

    printf("GOAL:\n");
    printf("  Gabungkan SEMUA yang dipelajari menjadi sistem ML production lengkap.\n\n");

    printf("USE CASE: Sistem Prediksi Kerusakan Motor Listrik\n");
    printf("  Input : sensor data (vibration, temperature, current, noise)\n");
    printf("  Output: normal / bearing fault / overheating / misalignment\n\n");

    printf("STEP 1 — Data Pipeline (C):\n");
    printf("  • Baca data sensor dari CSV/binary\n");
    printf("  • Clean: handle missing values, outlier detection\n");
    printf("  • Feature engineering: FFT untuk vibration, rolling mean\n");
    printf("  • Normalize: StandardScaler atau MinMaxScaler\n");
    printf("  • Train/validation/test split\n\n");

    printf("STEP 2 — Training (C):\n");
    printf("  • Pilih model: Random Forest (decision tree ensemble) atau Neural Network\n");
    printf("  • Hyperparameter tuning dengan grid search atau random search\n");
    printf("  • Cross-validation (k-fold)\n");
    printf("  • Save best model + training metrics\n\n");

    printf("STEP 3 — Inference Engine (C++):\n");
    printf("  • Load model dari binary\n");
    printf("  • Pre-allocated input/output buffers\n");
    printf("  • SIMD-optimized forward pass\n");
    printf("  • Latency < 1ms per inference (target)\n\n");

    printf("STEP 4 — CLI (C):\n");
    printf("  $ ./motor_ml train --data sensor_data.csv --model rf\n");
    printf("  $ ./motor_ml predict --model best_model.bin --input realtime.csv\n");
    printf("  $ ./motor_ml benchmark --model best_model.bin --n 100000\n");
    printf("  $ ./motor_ml evaluate --model best_model.bin --test test.csv\n\n");

    printf("STEP 5 — Benchmark:\n");
    printf("  • Bandingkan performa C/C++ vs Python equivalent\n");
    printf("  • Latensi: C++ target <= 10%% Python\n");
    printf("  • Memory: C++ target <= 50%% Python\n");
    printf("  • Model size: quantize ke int8 jika memungkinkan\n\n");

    printf("┌─ 📌 SUMMARY ─┐\n");
    printf("│ • Ini adalah bukti bahwa kamu siap sebagai ML/AI Engineer         │\n");
    printf("│   yang memahami ML dari level BYTE sampai PRODUCTION SYSTEM.      │\n");
    printf("│ • Deployable di edge device (minimal dependencies, static link).  │\n");
    printf("│ • Dokumentasi lengkap: README, architecture diagram, benchmark.   │\n");
    printf("└───────────────────────────────────────────────────────────────────┘\n\n");

    printf("⚠️  COMMON PITFALLS:\n");
    printf("    • Data pipeline dan model training menggunakan random seed berbeda.\n");
    printf("    • Feature engineering di training dan inference tidak konsisten.\n");
    printf("    • Model terlalu besar untuk edge device → quantization/pruning.\n\n");

    printf("⭐ DIFFICULTY: ⭐⭐⭐⭐⭐ (Expert — Final Boss)\n");
    printf("💡  HINT: Mulai dari end-to-end flow sederhana, baru optimize tiap komponen.\n");
    printf("💡💡 HINT: Gunakan Docker untuk reproducible environment jika deploy ke server.\n\n");
    printf("⏸️  CHECKPOINT: Sistem end-to-end bisa train, infer, dan benchmark.\n");
    hr();
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║                                    MAIN                                      ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */

int main(void) {
    printf("╔══════════════════════════════════════════════════════════════════════════════╗\n");
    printf("║              CAPSTONE PROJECTS — ROADMAP PEMBELAJARAN ML DI C/C++            ║\n");
    printf("╚══════════════════════════════════════════════════════════════════════════════╝\n");
    printf("\n");
    printf("Setiap project menggabungkan konsep dari fase yang sesuai.\n");
    printf("Kerjakan secara berurutan — setiap project membangun fondasi untuk berikutnya.\n");
    printf("\n");
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    project_matrix_library();
    project_linalg_benchmark();
    project_ml_library();
    project_optimized_matmul();
    project_dl_framework();
    project_inference_engine();
    project_final();

    printf("\n");
    printf("╔══════════════════════════════════════════════════════════════════════════════╗\n");
    printf("║                    KONSISTENSI > INTENSITAS                                  ║\n");
    printf("║                                                                              ║\n");
    printf("║  1 jam per hari selama 6 bulan > 12 jam per hari selama 2 minggu            ║\n");
    printf("║                                                                              ║\n");
    printf("║  Setiap baris kode yang kamu ketik sendiri = 1xp pengalaman.                ║\n");
    printf("║  Copy-paste = 0xp. Debugging 3 jam = 10xp.                                  ║\n");
    printf("║                                                                              ║\n");
    printf("║  Selamat belajar! 🚀                                                        ║\n");
    printf("╚══════════════════════════════════════════════════════════════════════════════╝\n\n");

    return 0;
}

/* ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║                           📝 EXERCISES                                       ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║  ⭐ Exercise 1: Pilih SATU project dari daftar di atas.                      ║
 * ║                Buat direktori baru: projects/01_matrix_library/              ║
 * ║                Mulai dari header file (.h), baru implementasi (.c).          ║
 * ║                                                                              ║
 * ║  ⭐⭐ Exercise 2: Buat project roadmap pribadi dengan timeline.               ║
 * ║                   Contoh: 2 minggu per project, 12 minggu total.             ║
 * ║                   Sertakan milestone dan criteria of done.                   ║
 * ║                                                                              ║
 * ║  ⭐⭐⭐ Exercise 3: Setup CI/CD sederhana dengan GitHub Actions.              ║
 * ║                    Build dan test setiap project otomatis saat push.         ║
 * ║                    💡 HINT: Gunakan matrix build untuk GCC dan Clang.        ║
 * ║                    💡💡 HINT: Tambahkan valgrind check jika runner Linux.    ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝ */
