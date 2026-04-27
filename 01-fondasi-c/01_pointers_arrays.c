/*
 * =============================================================================
 * FASE 1 — MODUL 1: POINTERS & ARRAYS - Fondasi Memory untuk ML
 * =============================================================================
 *
 * 🎯 TUJUAN: Memahami pointer, array, dan memory layout — fondasi dari
 *            semua struktur data di ML (matrix, tensor, dataset).
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Pointer Fundamentals .................... [~baris 70]
 *   Bagian 2: Pointer Arithmetic & Arrays ............. [~baris 160]
 *   Bagian 3: Dynamic Memory Allocation ............... [~baris 270]
 *   Bagian 4: Function Pointers ....................... [~baris 400]
 *   Bagian 5: Struct sebagai Data Container ........... [~baris 500]
 *   Exercise & Challenge .............................. [~baris 650]
 *
 * ⏱️  ESTIMASI WAKTU: 45–60 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Pointer     = KTP yang berisi ALAMAT rumah (bukan rumahnya)
 *   - Array       = deretan rumah di satu jalan (contiguous)
 *   - malloc      = membangun rumah baru di lahan kosong (heap)
 *   - Struct      = blueprint gedung: tahu ukuran, layout, dan aksesnya
 *   - free        = merobohkan rumah dan mengembalikan lahan
 *
 *   Analogi Teknik Elektro:
 *   - Pointer              = alamat register di microcontroller
 *   - Dereferencing        = membaca nilai dari alamat register
 *   - Pointer arithmetic   = incrementing address bus
 *   - malloc/free          = alloc/dealloc DMA buffer
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -o pointers 01_pointers_arrays.c -lm
 *   ./pointers
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./pointers
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* =========================================================================
 * [Bagian 1 dari 5] POINTER FUNDAMENTALS
 * =========================================================================
 * Pointer = variabel yang menyimpan ALAMAT memory, bukan nilai langsung.
 *
 * 🏠 ANALOGI:
 *   int  x  = 42;     // Seperti RUMAH di Jl. Melati No. 100, isinya 42
 *   int *p  = &x;     // Seperti KTP yang mencatat "Jl. Melati No. 100"
 *   *p      = 100;    // Seperti masuk ke alamat KTP dan GANTI isi rumah
 *
 *   PENTING: KTP bukan rumah. KTP hanya tahu DI MANA rumah itu.
 *
 * Memory Layout Visualization:
 *
 *     Stack (local variables):
 *     ┌─────────────┬─────────────┬─────────────┐
 *     │  x = 42     │  p = 0x7ff..│  pp = 0x7.. │
 *     │  (int)      │  (int*)     │  (int**)    │
 *     └──────┬──────┴─────────────┴─────────────┘
 *            │
 *            ▼
 *            [memory address 0x7ffd...]
 *            │ 42 │
 *            └────┘
 *
 * 🎯 KENAPA PENTING UNTUK ML?
 *   Dataset tidak muat di stack (terlalu besar).
 *   Kita SIMPAN alamat data di heap, lalu PASS alamatnya ke fungsi.
 *   Tanpa pointer, kita harus copy MILLIONS of data — lambat & boros.
 */

void demo_pointer_basics(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1 dari 5: Pointer Fundamentals                    ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Deklarasi variabel biasa dan pointer
     * ═══════════════════════════════════════════════════════════════════════ */
    int x = 42;
    int *p = &x;  /* & = "address-of" operator: ambil ALAMAT x */

    printf("STEP 1 — Deklarasi:\n");
    printf("  int x = 42;       → x menyimpan NILAI 42\n");
    printf("  int *p = &x;      → p menyimpan ALAMAT dari x\n\n");

    printf("  x       = %d\n", x);
    printf("  &x      = %p  ← alamat variabel x di memory\n", (void*)&x);
    printf("  p       = %p  ← isi pointer = alamat x (sama dengan &x)\n", (void*)p);
    printf("  *p      = %d  ← dereferencing: baca nilai di alamat p\n", *p);
    printf("  sizeof(p) = %zu bytes  ← ukuran pointer (8 bytes di 64-bit)\n\n",
           sizeof(p));

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Modifikasi nilai melalui pointer
     * ═══════════════════════════════════════════════════════════════════════
     * Analogi: Kamu punya KTP teman. Kamu bisa ke rumah teman dan ubah
     *          furnitur di dalamnya — meski teman tidak tahu KTP-nya dipakai.
     */
    *p = 100;
    printf("STEP 2 — Modifikasi lewat pointer (*p = 100):\n");
    printf("  *p mengubah nilai DI ALAMAT yang ditunjuk p.\n");
    printf("  Karena p menunjuk ke x, maka x juga berubah!\n");
    printf("  x = %d  ← x berubah meski tidak kita assign langsung!\n\n", x);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Double pointer (pointer ke pointer)
     * ═══════════════════════════════════════════════════════════════════════
     * Analogi: pp adalah KTP dari ORANG YANG PUNYA KTP rumah kita.
     *          Contoh: pp = alamat dompet, dompet berisi KTP rumah.
     *
     * Di ML: double pointer dipakai untuk:
     *   - Dynamic 2D arrays (array of arrays)
     *   - Pass pointer by reference (ubah pointer dari dalam fungsi)
     */
    int **pp = &p;
    printf("STEP 3 — Double Pointer (pointer ke pointer):\n");
    printf("  int **pp = &p;\n\n");
    printf("  pp        = %p  ← alamat dari pointer p (di stack)\n", (void*)pp);
    printf("  *pp       = %p  ← isi pp = alamat yang disimpan p = alamat x\n",
           (void*)*pp);
    printf("  **pp      = %d  ← double dereference: nilai x\n\n", **pp);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Pointer menyimpan ALAMAT, bukan nilai langsung.         │\n");
    printf("│  • &x = alamat x;  *p = nilai di alamat p.                 │\n");
    printf("│  • Modifikasi *p juga mengubah variabel asli.              │\n");
    printf("│  • Double pointer (**pp) = pointer yang menunjuk ke        │\n");
    printf("│    pointer lain. Dipakai untuk dynamic 2D arrays.          │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * ⚠️  COMMON PITFALLS & DEBUG TIPS
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Uninitialized pointer:  int *p; *p = 5;   → SEGFAULT!\n");
    printf("   2. NULL dereference:       int *p = NULL; *p = 5; → SEGFAULT!\n");
    printf("   3. Type mismatch:          int x; float *p = &x; → UNDEFINED!\n");
    printf("   4. Lupa ampersand:         int *p = x;  (harusnya &x)\n\n");

    printf("🐛 DEBUG TIP: Kalau program crash dengan SIGSEGV / SIGBUS,\n");
    printf("   cek semua pointer dengan debugger atau print statement:\n");
    printf("      printf(\"p = %%p\\n\", (void*)p);  // harus tidak NULL\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Compile dan jalankan bagian ini dulu.\n");
    printf("   Pastikan outputnya masuk akal sebelum lanjut.\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 5] POINTER ARITHMETIC & ARRAYS
 * =========================================================================
 * Pointer arithmetic = cara navigasi data di memory menggunakan pointer.
 *
 * 🔑 KEY INSIGHT: p + 1 BUKAN +1 byte, tapi +sizeof(*p) bytes!
 *                 Jika p adalah int* (4 bytes), maka p + 1 = p + 4 bytes.
 *
 * 🎵 ANALOGI (Teknik Elektro):
 *   Array 1D = sinyal diskrit: x[0], x[1], x[2], ...
 *   Pointer arithmetic = incrementing sample index di digital signal.
 *   Stride (q += 2) = downsampling / sub-sampling sinyal.
 *
 * Memory Layout Array:
 *
 *   data[] = {1.0, 2.0, 3.0, 4.0, 5.0}
 *
 *   Index:      [0]      [1]      [2]      [3]      [4]
 *   Alamat:   0x100    0x104    0x108    0x10C    0x110
 *   ┌────────┬────────┬────────┬────────┬────────┐
 *   │  1.0   │  2.0   │  3.0   │  4.0   │  5.0   │  (float = 4 bytes)
 *   └────────┴────────┴────────┴────────┴────────┘
 *       ↑        ↑        ↑        ↑        ↑
 *      p+0      p+1      p+2      p+3      p+4
 *
 *   p[2] == *(p + 2) == 3.0
 */

void demo_pointer_arithmetic(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2 dari 5: Pointer Arithmetic & Arrays             ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Array name = pointer ke elemen pertama
     * ═══════════════════════════════════════════════════════════════════════ */
    float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    int n = sizeof(data) / sizeof(data[0]);
    float *p = data;  /* Array name decay ke pointer ke elemen pertama */

    printf("STEP 1 — Array decay ke pointer:\n");
    printf("  float data[] = {1.0, 2.0, 3.0, 4.0, 5.0};\n");
    printf("  float *p = data;  // p menunjuk ke data[0]\n\n");

    printf("  Navigasi array dengan pointer arithmetic:\n");
    printf("  %-10s %-18s %-15s %-15s\n",
           "i", "Alamat (p+i)", "*(p+i)", "p[i]");
    printf("  %-10s %-18s %-15s %-15s\n",
           "--", "------------", "------", "----");
    for (int i = 0; i < n; i++) {
        printf("  %-10d %-18p %-15.1f %-15.1f\n",
               i, (void*)(p + i), *(p + i), p[i]);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Identitas p[i] == *(p + i)
     * ═══════════════════════════════════════════════════════════════════════
     * Compiler mengubah p[i] menjadi *(p + i) di level assembly.
     * Ini berarti array indexing TIDAK ada overhead dibanding pointer math!
     */
    printf("\nSTEP 2 — Identitas fundamental:\n");
    printf("  p[i] == *(p + i)  →  SELALU TRUE di level assembly!\n");
    printf("  p[2]  = %.1f\n", p[2]);
    printf("  *(p+2) = %.1f\n\n", *(p + 2));

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Stride — melompat setiap N elemen
     * ═══════════════════════════════════════════════════════════════════════
     * Stride digunakan untuk:
     *   - Sub-sampling data (ambil setiap ke-N)
     *   - Column access di row-major matrix (stride = cols)
     *   - Convolution stride di CNN
     */
    printf("STEP 3 — Stride (melompat setiap 2 elemen):\n");
    printf("  for (float *q = data; q < data + n; q += 2)\n\n");
    for (float *q = data; q < data + n; q += 2) {
        printf("    Alamat %p → nilai %.1f\n", (void*)q, *q);
    }
    printf("\n  Stride penting untuk:\n");
    printf("    • Sub-sampling / downsampling sinyal\n");
    printf("    • Column access di row-major matrix\n");
    printf("    • Convolution stride di CNN (q += stride)\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Array name decay ke pointer ke elemen pertama.          │\n");
    printf("│  • p + i BUKAN +i bytes, tapi +i * sizeof(*p) bytes.       │\n");
    printf("│  • p[i] dan *(p + i) IDENTIK — tidak ada overhead.         │\n");
    printf("│  • Stride (p += N) = akses setiap N elemen.                │\n");
    printf("│    Dipakai di: matrix column access, CNN stride, pooling.  │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. p + 1 bukan +1 byte! Jika p adalah int*, p+1 = +4 bytes.\n");
    printf("   2. Jangan access di luar batas: p[-1] atau p[n] = UNDEFINED!\n");
    printf("   3. Array di stack vs heap punya lifetime berbeda.\n\n");

    printf("🐛 DEBUG TIP: Kalau hasil pointer arithmetic aneh,\n");
    printf("   cek tipe datanya: sizeof(*p) harus sesuai ekspektasi.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan alamat p+i bertambah 4 setiap kali\n");
    printf("   (karena float = 4 bytes). Kalau tidak, ada yang salah!\n\n");
}

/* =========================================================================
 * [Bagian 3 dari 5] DYNAMIC MEMORY ALLOCATION
 * =========================================================================
 * Di ML, ukuran data tidak diketahui saat compile:
 *   - Dataset bisa jutaan rows
 *   - Dimensi matrix tergantung model architecture
 *   - Batch size bisa berubah-ubah
 *
 * Maka kita HARUS pakai dynamic allocation (heap).
 *
 * 🏗️ ANALOGI:
 *   Stack = rumah prefabrikasi (cepat, tapi ukuran fixed, terbatas)
 *   Heap  = tanah kosong yang bisa kita bangun sesuka hati
 *           (lambat sedikit, tapi fleksibel dan besar)
 *
 *   malloc  = beli tanah dan bangun rumah
 *   realloc = renovasi: robohkan rumah lama, bangun yang lebih besar
 *   free    = robohkan rumah dan kembalikan tanah ke kota
 *
 * ATURAN EMAS (WAJIB HAFAL):
 *   1. Setiap malloc() HARUS punya pasangan free()
 *   2. Selalu cek return value malloc (bisa NULL jika memory habis)
 *   3. Jangan akses memory setelah free (use-after-free → crash/corruption)
 *   4. Jangan free dua kali (double-free → corruption)
 *   5. Setelah free, set pointer ke NULL (prevent dangling pointer)
 */

void demo_dynamic_allocation(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3 dari 5: Dynamic Memory Allocation               ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Alokasi 1D Array (Vector) di Heap
     * ═══════════════════════════════════════════════════════════════════════ */
    int n = 5;
    float *vector = (float *)malloc(n * sizeof(float));
    if (vector == NULL) {
        fprintf(stderr, "ERROR: malloc gagal! Memory tidak cukup.\n");
        return;
    }

    printf("STEP 1 — Alokasi Vector 1D di Heap:\n");
    printf("  float *vector = malloc(%d * sizeof(float));\n", n);
    printf("  Alamat vector = %p  (di heap, BUKAN stack)\n\n", (void*)vector);

    for (int i = 0; i < n; i++) {
        vector[i] = (float)(i + 1) * 1.5f;
    }
    printf("  Isi vector: ");
    for (int i = 0; i < n; i++) printf("%.1f ", vector[i]);
    printf("\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Resize dengan realloc
     * ═══════════════════════════════════════════════════════════════════════
     * Analogi: Rumahmu sekarang 5 kamar. Kamu butuh 8 kamar.
     *          realloc = pindah ke tanah lebih besar, bawa furnitur lama.
     *          KALAU GAGAL: furnitur lama masih di rumah lama (jangan buang!)
     */
    int new_n = 8;
    float *resized = (float *)realloc(vector, new_n * sizeof(float));
    if (resized == NULL) {
        /* PENTING: vector masih valid! Jangan free di sini kalau masih dipakai. */
        fprintf(stderr, "ERROR: realloc gagal!\n");
        free(vector);  /* Baru free yang lama kalau memang sudah tidak dipakai */
        return;
    }
    vector = resized;  /* Update pointer ke alamat baru */

    printf("STEP 2 — Resize dengan realloc (5 → 8 elemen):\n");
    printf("  float *resized = realloc(vector, 8 * sizeof(float));\n");
    printf("  Alamat baru    = %p\n\n", (void*)vector);

    /* Isi elemen baru dengan 0 */
    for (int i = n; i < new_n; i++) {
        vector[i] = 0.0f;
    }
    printf("  Vector resized: ");
    for (int i = 0; i < new_n; i++) printf("%.1f ", vector[i]);
    printf("\n\n");

    free(vector);
    vector = NULL;  /* BEST PRACTICE: set ke NULL setelah free */
    printf("  ✅ free(vector); vector = NULL;  ← hindari dangling pointer\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: 2D Matrix — Cara 1: Array of Pointers (NON-CONTIGUOUS)
     * ═══════════════════════════════════════════════════════════════════════
     * Setiap row dialokasi terpisah. Row bisa di lokasi memory berbeda!
     *
     * Memory Layout:
     *   matrix (stack)        row 0 (heap)       row 1 (heap)       row 2 (heap)
     *   ┌─────────┐           ┌────┬────┐        ┌────┬────┐        ┌────┬────┐
     *   │ 0xA100  │─────→     │ 0  │ 1  │        │ 4  │ 5  │        │ 8  │ 9  │
     *   │ 0xA200  │─────→     └────┴────┘        └────┴────┘        └────┴────┘
     *   │ 0xB800  │─────→
     *   └─────────┘
     *
     *   ⚠️  Row 0 dan Row 1 mungkin TIDAK bersebelahan di memory!
     *       Ini buruk untuk cache performance (Fase 5).
     */
    printf("STEP 3a — 2D Matrix (array of pointers) — NON-CONTIGUOUS:\n\n");

    int rows = 3, cols = 4;
    float **matrix = (float **)malloc(rows * sizeof(float *));
    for (int i = 0; i < rows; i++) {
        matrix[i] = (float *)malloc(cols * sizeof(float));
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = (float)(i * cols + j);
        }
    }

    printf("  Matrix (non-contiguous):\n");
    for (int i = 0; i < rows; i++) {
        printf("    Row %d at %p: ", i, (void*)matrix[i]);
        for (int j = 0; j < cols; j++) printf("%.0f ", matrix[i][j]);
        printf("\n");
    }

    /* Free: HARUS free setiap row dulu, baru array of pointers */
    for (int i = 0; i < rows; i++) free(matrix[i]);
    free(matrix);
    printf("\n  ⚠️  Free: free tiap row → free matrix pointer. 2 loop!\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: 2D Matrix — Cara 2: Flat Array (CONTIGUOUS) ✅ RECOMMENDED
     * ═══════════════════════════════════════════════════════════════════════
     * Satu blok memory besar. Row bersebelahan — cache friendly!
     *
     * Memory Layout:
     *   flat_matrix (heap)
     *   ┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
     *   │ 0  │ 1  │ 2  │ 3  │ 4  │ 5  │ 6  │ 7  │ 8  │ 9  │ 10 │ 11 │
     *   └────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘
     *   ↑row 0   ↑row 1       ↑row 2
     *
     *   Akses: flat_matrix[i * cols + j]
     */
    printf("STEP 4 — 2D Matrix (flat array) — CONTIGUOUS ✅:\n\n");
    float *flat_matrix = (float *)malloc(rows * cols * sizeof(float));

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            flat_matrix[i * cols + j] = (float)(i * cols + j);
        }
    }

    printf("  Matrix (contiguous):\n");
    for (int i = 0; i < rows; i++) {
        printf("    Row %d: ", i);
        for (int j = 0; j < cols; j++) {
            printf("%.0f ", flat_matrix[i * cols + j]);
        }
        printf("\n");
    }

    printf("\n  ✅ Flat array lebih baik untuk ML karena:\n");
    printf("     1. Satu kali malloc, satu kali free  (lebih simple)\n");
    printf("     2. Memory contiguous → cache friendly  (Fase 5)\n");
    printf("     3. Bisa dikirim ke BLAS/LAPACK langsung\n");
    printf("     4. Lebih mudah di-serialize ke file binary\n\n");

    free(flat_matrix);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • malloc(n * sizeof(T))  → alokasi n elemen tipe T.       │\n");
    printf("│  • realloc(ptr, new_size) → resize, bawa data lama.        │\n");
    printf("│  • free(ptr); ptr = NULL; → hindari dangling pointer.      │\n");
    printf("│  • 2D matrix flat array > array of pointers untuk ML.      │\n");
    printf("│  • Flat array: akses = data[i * cols + j]                  │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Memory leak: malloc tanpa free.\n");
    printf("   2. realloc gagal → vector lama masih valid, jangan free\n");
    printf("      kecuali memang sudah tidak dipakai.\n");
    printf("   3. Use-after-free: akses data setelah free → CRASH/CORRUPT.\n");
    printf("   4. Double-free: free(ptr); free(ptr); → UNDEFINED.\n");
    printf("   5. Lupa cek NULL: kalau malloc gagal, program crash.\n\n");

    printf("🐛 DEBUG TIP: Gunakan valgrind untuk deteksi memory leak:\n");
    printf("   valgrind --leak-check=full ./program\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Cek dengan valgrind — harus 0 leak, 0 error!\n\n");
}

/* =========================================================================
 * [Bagian 4 dari 5] FUNCTION POINTERS
 * =========================================================================
 * Function pointer = variabel yang menyimpan ALAMAT fungsi.
 * Kita bisa PASS fungsi sebagai parameter ke fungsi lain.
 *
 * 🎛️ ANALOGI (Teknik Elektro):
 *   Function pointer seperti multiplexer (MUX):
 *   - Input: data array
 *   - Select: function pointer (pilih fungsi mana yang dipakai)
 *   - Output: hasil apply fungsi ke data
 *
 *   Analogi Backend:
 *   Seperti dependency injection atau strategy pattern di OOP,
 *   tapi di level fungsi (C tidak punya class/interface).
 *
 * Di ML dipakai untuk:
 *   - Activation functions yang bisa diganti-ganti (ReLU, Sigmoid, Tanh)
 *   - Loss functions yang pluggable (MSE, Cross-Entropy)
 *   - Callback patterns (custom optimizer, learning rate scheduler)
 */

/* Definisi tipe untuk activation function */
typedef float (*activation_fn)(float);

float relu(float x) {
    return x > 0 ? x : 0;
}

float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float tanh_activation(float x) {
    return tanhf(x);
}

float leaky_relu(float x) {
    return x > 0 ? x : 0.01f * x;
}

/* Fungsi generic: apply activation ke semua elemen array */
void apply_activation(float *data, int n, activation_fn fn) {
    for (int i = 0; i < n; i++) {
        data[i] = fn(data[i]);
    }
}

void demo_function_pointers(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4 dari 5: Function Pointers                       ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    float data[] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    int n = 5;
    float buffer[5];

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Daftar fungsi yang akan kita apply
     * ═══════════════════════════════════════════════════════════════════════ */
    struct {
        const char *name;
        activation_fn fn;
    } activations[] = {
        {"ReLU",       relu},
        {"Sigmoid",    sigmoid},
        {"Tanh",       tanh_activation},
        {"Leaky ReLU", leaky_relu}
    };
    int n_activations = sizeof(activations) / sizeof(activations[0]);

    printf("STEP 1 — Input data:\n");
    printf("  Input:  ");
    for (int i = 0; i < n; i++) printf("%6.2f ", data[i]);
    printf("\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Apply setiap activation function ke data yang sama
     * ═══════════════════════════════════════════════════════════════════════
     * Tanpa function pointer, kita harus tulis 4 loop terpisah.
 * Dengan function pointer, cukup 1 loop yang menerima fn sebagai argumen.
     */
    printf("STEP 2 — Apply activation functions via function pointer:\n\n");
    printf("  %-12s ", "Fungsi");
    for (int i = 0; i < n; i++) printf("%8.4f ", data[i]);
    printf("\n  %-12s ", "------------");
    for (int i = 0; i < n; i++) printf("%8s ", "--------");
    printf("\n");

    for (int a = 0; a < n_activations; a++) {
        memcpy(buffer, data, n * sizeof(float));
        apply_activation(buffer, n, activations[a].fn);

        printf("  %-12s ", activations[a].name);
        for (int i = 0; i < n; i++) printf("%8.4f ", buffer[i]);
        printf("\n");
    }

    printf("\n  ✅ Function pointer = pluggable behavior.\n");
    printf("     Nanti kita pakai ini untuk neural net layer yang flexible.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 4
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • typedef float (*fn)(float) = tipe \"function pointer\".  │\n");
    printf("│  • Function pointer = strategy pattern di C.               │\n");
    printf("│  • Di ML: activation, loss, dan callback bisa diganti-ganti│\n");
    printf("│    tanpa mengubah kode training loop.                      │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa tanda & saat assign: fn = relu;  (seharusnya &relu)\n");
    printf("      Tapi di C, nama fungsi otomatis decay ke pointer.\n");
    printf("   2. Call via pointer: (*fn)(x) atau fn(x) — keduanya valid.\n");
    printf("   3. Function pointer dan void pointer BERBEDA!\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan output ReLU benar: [-2, -1, 0, 1, 2]\n");
    printf("   harus menjadi [0, 0, 0, 1, 2].\n\n");
}

/* =========================================================================
 * [Bagian 5 dari 5] STRUCT SEBAGAI DATA CONTAINER
 * =========================================================================
 * Struct adalah cara kita organisasi data di C.
 * Di ML, setiap "objek" (model, dataset, layer) direpresentasikan sebagai struct.
 *
 * 🏢 ANALOGI:
 *   Struct = Blueprint gedung.
 *   - Blueprint menentukan: ukuran, layout ruangan, akses pintu.
 *   - Constructor (matrix_create) = membangun gedung sesuai blueprint.
 *   - Destructor (matrix_free)   = merobohkan gedung dan bersihkan tanah.
 *
 *   Analogi Backend:
 *   Struct seperti DTO (Data Transfer Object) atau Model class,
 *   tapi tanpa method — hanya data dan layout memory.
 *
 * 🎯 KENAPA PENTING?
 *   Neural network = struct NeuralNet yang berisi array of Layer.
 *   Layer         = struct Layer yang berisi weights, biases, gradients.
 *   Dataset       = struct Dataset yang berisi X, y, n_samples.
 */

typedef struct {
    float *data;     /* pointer ke data (flat array, contiguous) */
    int rows;
    int cols;
} Matrix;

/* "Constructor" — alokasi dan inisialisasi */
Matrix matrix_create(int rows, int cols) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.data = (float *)calloc(rows * cols, sizeof(float));
    if (m.data == NULL) {
        fprintf(stderr, "ERROR: Gagal alokasi matrix %dx%d\n", rows, cols);
        exit(EXIT_FAILURE);
    }
    return m;
}

/* "Destructor" — bebaskan memory dan reset state */
void matrix_free(Matrix *m) {
    free(m->data);
    m->data = NULL;   /* Hindari dangling pointer */
    m->rows = 0;
    m->cols = 0;
}

/* Akses elemen: row-major indexing */
float matrix_get(const Matrix *m, int i, int j) {
    return m->data[i * m->cols + j];
}

void matrix_set(Matrix *m, int i, int j, float val) {
    m->data[i * m->cols + j] = val;
}

/* Print matrix dengan format rapi */
void matrix_print(const Matrix *m, const char *name) {
    printf("%s (%dx%d):\n", name, m->rows, m->cols);
    for (int i = 0; i < m->rows; i++) {
        printf("  [");
        for (int j = 0; j < m->cols; j++) {
            printf(" %7.3f", matrix_get(m, i, j));
        }
        printf(" ]\n");
    }
}

/* Matrix multiply — O(n³), kita optimize nanti di Fase 5 */
Matrix matrix_multiply(const Matrix *a, const Matrix *b) {
    if (a->cols != b->rows) {
        fprintf(stderr, "ERROR: Matrix dimensions mismatch: %dx%d * %dx%d\n",
                a->rows, a->cols, b->rows, b->cols);
        exit(EXIT_FAILURE);
    }

    Matrix c = matrix_create(a->rows, b->cols);
    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < b->cols; j++) {
            float sum = 0.0f;
            for (int k = 0; k < a->cols; k++) {
                sum += matrix_get(a, i, k) * matrix_get(b, k, j);
            }
            matrix_set(&c, i, j, sum);
        }
    }
    return c;
}

void demo_matrix_struct(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 5 dari 5: Struct sebagai Data Container           ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Buat dua matrix dan isi dengan data
     * ═══════════════════════════════════════════════════════════════════════ */
    Matrix a = matrix_create(2, 3);
    Matrix b = matrix_create(3, 2);

    float a_data[] = {1, 2, 3, 4, 5, 6};
    float b_data[] = {7, 8, 9, 10, 11, 12};
    memcpy(a.data, a_data, sizeof(a_data));
    memcpy(b.data, b_data, sizeof(b_data));

    printf("STEP 1 — Buat dan isi matrix:\n");
    matrix_print(&a, "A");
    printf("\n");
    matrix_print(&b, "B");
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Kalikan matrix
     * ═══════════════════════════════════════════════════════════════════════
     * Visualisasi perkalian:
     *
     *   A (2x3)        B (3x2)        C (2x2)
     *   ┌         ┐    ┌       ┐      ┌           ┐
     *   │ 1  2  3 │    │ 7   8 │      │ 58   64   │
     *   │ 4  5  6 │ @  │ 9  10 │  =   │ 139  154  │
     *   └         ┘    │ 11 12 │      └           ┘
     *                  └       ┘
     *
     *   C[0][0] = 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
     *   C[0][1] = 1*8 + 2*10 + 3*12 = 8 + 20 + 36 = 64
     */
    printf("STEP 2 — Matrix multiplication (A @ B = C):\n");
    printf("  Dimensi: (%dx%d) @ (%dx%d) = (%dx%d)\n\n",
           a.rows, a.cols, b.rows, b.cols, a.rows, b.cols);

    Matrix c = matrix_multiply(&a, &b);
    matrix_print(&c, "A * B");
    printf("\n");

    printf("  ✅ Ini adalah fondasi dari SEMUA operasi ML.\n");
    printf("     Neural network = serangkaian matrix multiply + activation.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Bersihkan memory (WAJIB!)
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 3 — Bersihkan memory:\n");
    matrix_free(&a);
    matrix_free(&b);
    matrix_free(&c);
    printf("  matrix_free(&a); matrix_free(&b); matrix_free(&c); ✅\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 5
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Struct = blueprint data. Pasang create/destroy pairs.   │\n");
    printf("│  • Matrix flat array: data[i * cols + j]                  │\n");
    printf("│  • Matrix multiply: C[i,j] = sum_k(A[i,k] * B[k,j])       │\n");
    printf("│  • SELALU free struct yang punya pointer!                 │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa free struct → memory leak.\n");
    printf("   2. Shallow copy: Matrix d = a; → d.data dan a.data SAMA!\n");
    printf("      Kalau free(a), maka d.data jadi dangling pointer.\n");
    printf("   3. Pass by value vs pointer: matrix_print(&a) bukan print(a).\n\n");

    printf("🐛 DEBUG TIP: Setelah free, cek pointer == NULL sebelum akses.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Cek valgrind — 0 leak, 0 error.\n");
    printf("   Kalau ada leak, berarti ada matrix_free yang terlewat.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 1 — MODUL 1: Pointers & Arrays untuk ML          ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    demo_pointer_basics();
    demo_pointer_arithmetic();
    demo_dynamic_allocation();
    demo_function_pointers();
    demo_matrix_struct();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 1 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Kalau semua bagian sudah dipahami, lanjut ke:             ║\n");
    printf("║  → 02_strings_fileio.c (Fase 1, Modul 2)                   ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — EASY:
 *     Implement fungsi matrix_transpose() yang mengembalikan transpose
 *     dari sebuah Matrix.
 *
 *     💡 HINT:
 *       - Transpose: C[j][i] = A[i][j]
 *       - Gunakan matrix_create() untuk alokasi hasil.
 *       - Jangan lupa matrix_free() setelah testing!
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement fungsi matrix_add() dan matrix_subtract().
 *     Pastikan cek dimensi match sebelum operasi.
 *
 *     💡 HINT:
 *       - Dimensi mismatch = fatal error (exit atau return NULL).
 *       - Loop flat array lebih cepat: for(i=0; i<rows*cols; i++)
 *
 * ⭐⭐ Exercise 3 — MEDIUM:
 *     Implement fungsi matrix_scalar_multiply() yang mengalikan
 *     setiap elemen matrix dengan sebuah scalar.
 *
 *     💡 HINT:
 *       - Ini operasi element-wise: C[i][j] = A[i][j] * scalar.
 *       - Bisa in-place (modifikasi A langsung) atau out-of-place.
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Buat fungsi dot_product() untuk dua vector (1D arrays).
 *     Ini adalah operasi paling fundamental di ML.
 *
 *     💡 HINT:
 *       - dot(a, b) = sum(a[i] * b[i]) untuk i = 0..n-1.
 *       - Cek panjang vector sama.
 *       - Hasil dot product adalah SCALAR (float), bukan array.
 *
 * ⭐⭐⭐ Exercise 5 — HARD:
 *     Implement fungsi matrix_from_array() yang membuat Matrix
 *     dari array biasa, dan matrix_to_array() sebaliknya.
 *
 *     💡 HINT:
 *       - matrix_from_array: calloc + memcpy.
 *       - matrix_to_array: malloc + memcpy. Caller yang free hasilnya!
 *       - Dokumentasikan ownership di komentar (siapa yang free?).
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement fungsi matrix_inverse() menggunakan Gauss-Jordan elimination.
 *     Ini penting untuk linear regression closed-form solution.
 *
 *     💡 HINT:
 *       - Augment matrix [A | I] → lakukan row operations → [I | A⁻¹].
 *       - Row operations: swap rows, scale row, add row ke row lain.
 *       - Kalau pivot = 0, matrix singular (tidak punya inverse).
 *       - Verifikasi: A * A_inv harus mendekati Identity matrix.
 *
 *     📚 REFERENSI (kalau stuck):
 *       Baca kembali Bagian 5 dan perhatikan cara akses flat array.
 *       Gauss-Jordan hanya manipulasi baris — tidak ada konsep baru.
 * =============================================================================
 */
