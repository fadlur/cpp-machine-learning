/*
 * =============================================================================
 * PROJECTS: Capstone Projects untuk Setiap Fase
 * =============================================================================
 *
 * File ini berisi deskripsi dan starter code untuk project
 * di setiap fase. Setiap project menggabungkan semua konsep
 * yang dipelajari di fase tersebut.
 *
 * ATURAN:
 * 1. Implement semua kode sendiri (ketik, bukan copy-paste)
 * 2. Project harus compilable dan runnable
 * 3. Tidak ada memory leaks (valgrind clean)
 * 4. Buat README.md untuk setiap project
 * 5. Commit ke git setelah selesai
 *
 * =============================================================================
 */

#include <stdio.h>

int main(void) {
    printf("============================================================\n");
    printf("  CAPSTONE PROJECTS\n");
    printf("============================================================\n\n");

    printf("PROJECT 1 (Fase 1-2): Matrix Library\n");
    printf("=====================================\n");
    printf("Buat library matrix lengkap di C:\n");
    printf("- Create, destroy, print matrix\n");
    printf("- Add, subtract, multiply, transpose\n");
    printf("- Inverse, determinant\n");
    printf("- Load/save dari CSV dan binary\n");
    printf("- Harus compilable sebagai .a atau .so\n");
    printf("- Header file terpisah (.h)\n");
    printf("- Test program yang verify semua operasi\n");
    printf("- Valgrind clean\n\n");

    printf("PROJECT 2 (Fase 3): Linear Algebra Benchmark\n");
    printf("==============================================\n");
    printf("Benchmark linear algebra operations kamu:\n");
    printf("- Matrix multiply berbagai ukuran (100-2000)\n");
    printf("- Bandingkan: naive, ikj, blocked, SIMD\n");
    printf("- Plot hasil menggunakan gnuplot atau export CSV\n");
    printf("- Tulis analisis: mengapa blocked lebih cepat?\n");
    printf("- Hitung GFLOPS untuk setiap versi\n\n");

    printf("PROJECT 3 (Fase 4): ML Library dari Nol\n");
    printf("=========================================\n");
    printf("Build mini scikit-learn di C:\n");
    printf("- Linear Regression (normal eq + GD)\n");
    printf("- Logistic Regression\n");
    printf("- KNN\n");
    printf("- Decision Tree\n");
    printf("- Data loading dari CSV\n");
    printf("- Train/test split\n");
    printf("- Metrics: accuracy, F1, MSE, R^2\n");
    printf("- Model save/load\n");
    printf("- CLI interface: ./ml train --model linreg --data train.csv\n");
    printf("                 ./ml predict --model model.bin --data test.csv\n\n");

    printf("PROJECT 4 (Fase 5): Optimized Matrix Multiply\n");
    printf("===============================================\n");
    printf("Optimize matrix multiply sejauh mungkin:\n");
    printf("- Level 1: Cache-friendly loop order\n");
    printf("- Level 2: Loop tiling/blocking\n");
    printf("- Level 3: SIMD (AVX2)\n");
    printf("- Level 4: Multithreading (OpenMP)\n");
    printf("- Level 5: Kombinasi semua\n");
    printf("- Bandingkan dengan BLAS (OpenBLAS)\n");
    printf("- Target: mencapai 50%%+ performa BLAS\n\n");

    printf("PROJECT 5 (Fase 6): Mini Deep Learning Framework\n");
    printf("==================================================\n");
    printf("Build framework neural network:\n");
    printf("- Dense/Linear layer\n");
    printf("- ReLU, Sigmoid, Tanh, Softmax\n");
    printf("- Forward dan backward pass\n");
    printf("- SGD dan Adam optimizer\n");
    printf("- Cross-Entropy dan MSE loss\n");
    printf("- Training loop dengan validation\n");
    printf("- Save/load model\n");
    printf("- Test: train pada XOR dan spiral dataset\n\n");

    printf("PROJECT 6 (Fase 7-8): Inference Engine\n");
    printf("========================================\n");
    printf("Build production inference engine di C++:\n");
    printf("- Load model dari binary format\n");
    printf("- Accept input dari stdin (batch mode)\n");
    printf("- Optimized inference (SIMD + cache)\n");
    printf("- Latency profiling (p50, p95, p99)\n");
    printf("- Quantization support (float32 -> int8)\n");
    printf("- Multi-threaded batch processing\n");
    printf("- Memory footprint minimal\n");
    printf("- Benchmark: compare dengan Python inference\n\n");

    printf("FINAL PROJECT: End-to-End ML System\n");
    printf("=====================================\n");
    printf("Gabungkan SEMUA yang dipelajari:\n");
    printf("1. Data pipeline (C): baca, clean, normalize data sensor\n");
    printf("2. Training (C): train model pada data sensor\n");
    printf("3. Inference (C++): high-performance inference server\n");
    printf("4. CLI (C): command-line interface untuk semua komponen\n");
    printf("5. Benchmark: performa vs Python equivalent\n");
    printf("\nUse case: Sistem prediksi kerusakan motor listrik\n");
    printf("  - Input: sensor data (vibration, temp, current, noise)\n");
    printf("  - Output: normal / bearing fault / overheating / misalignment\n");
    printf("  - Latency requirement: < 1ms per inference\n");
    printf("  - Deployable di edge device (minimal dependencies)\n");
    printf("\nIni adalah bukti bahwa kamu siap sebagai ML/AI Engineer\n");
    printf("yang memahami ML dari level byte sampai production system.\n\n");

    printf("============================================================\n");
    printf("  Selamat belajar! KONSISTENSI > INTENSITAS\n");
    printf("============================================================\n");

    return 0;
}
