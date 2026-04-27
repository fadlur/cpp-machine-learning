/*
 * =============================================================================
 * FASE 1 — MODUL 2: STRINGS & FILE I/O - Membaca Dataset
 * =============================================================================
 *
 * 🎯 TUJUAN: Bisa membaca, parsing, dan memproses file di C —
 *            karena tidak ada pandas.read_csv() di sini.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: String Fundamentals di C ................. [~baris 70]
 *   Bagian 2: String Tokenization — Parsing CSV ........ [~baris 180]
 *   Bagian 3: File I/O — Load Dataset dari File ........ [~baris 280]
 *   Bagian 4: Binary File I/O .......................... [~baris 480]
 *   Exercise & Challenge ............................... [~baris 600]
 *
 * ⏱️  ESTIMASI WAKTU: 60–90 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - String di C      = array karakter tanpa "safety net" (tidak ada boundary check)
 *   - strtok           = pemotong string pakai pisau — hati-hati jari!
 *   - fopen/fclose     = membuka/menutup pintu file (resource management)
 *   - CSV parsing      = parsing HTTP request body, tapi datanya adalah angka
 *   - Binary I/O       = Protocol Buffers vs JSON — binary jauh lebih cepat
 *
 *   Analogi Backend:
 *   - File I/O di C = low-level stream operations
 *   - CSV parser    = custom middleware parsing sebelum masuk ke "business logic"
 *   - Binary format = protobuf/flatbuffers — serialize/deserialize cepat
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -o strings_fileio 02_strings_fileio.c -lm
 *   ./strings_fileio
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./strings_fileio
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

/* =========================================================================
 * [Bagian 1 dari 4] STRING FUNDAMENTALS DI C
 * =========================================================================
 * String di C = array of char yang diakhiri '\0' (null terminator).
 * TIDAK ada "string type" seperti di Python/Go/Java.
 *
 * 📝 ANALOGI:
 *   String di C seperti kaset pita: kamu harus tahu DI MANA pita berakhir.
 *   '\0' adalah tanda "End of Tape". Kalau tidak ada, pemutar terus jalan
 *   sampai crash (buffer overflow / segmentation fault).
 *
 * Memory Layout String:
 *
 *   char s[] = "Hello";
 *
 *   Index:    [0]   [1]   [2]   [3]   [4]   [5]
 *   ┌─────┬─────┬─────┬─────┬─────┬─────┐
 *   │ 'H' │ 'e' │ 'l' │ 'l' │ 'o' │ '\0'│
 *   └─────┴─────┴─────┴─────┴─────┴─────┘
 *     ↑
 *     └─ s (pointer ke elemen pertama)
 *
 *   strlen(s) = 5  (tidak menghitung '\0')
 *   sizeof(s) = 6  (termasuk '\0')
 */

void demo_strings(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1 dari 4: String Fundamentals di C               ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Deklarasi string — perhatikan perbedaannya!
     * ═══════════════════════════════════════════════════════════════════════
     *   char s1[] = "Hello";       → Array di STACK, bisa dimodifikasi
     *   const char *s2 = "World";  → Pointer ke STRING LITERAL (read-only!)
     *   char s3[20] = "Machine";   → Array di STACK dengan buffer ekstra
     */
    printf("STEP 1 — Deklarasi string:\n\n");

    char s1[] = "Hello";            /* Array, bisa dimodifikasi */
    const char *s2 = "World";       /* Pointer ke string literal, read-only */
    char s3[20] = "Machine";        /* Array dengan ruang ekstra */

    printf("  char s1[] = \"Hello\";        → array di stack\n");
    printf("  const char *s2 = \"World\";   → pointer ke string literal\n");
    printf("  char s3[20] = \"Machine\";    → array dengan buffer ekstra\n\n");

    printf("  s1 = \"%s\"  (len=%zu, sizeof=%zu bytes)\n",
           s1, strlen(s1), sizeof(s1));
    printf("  s2 = \"%s\"  (len=%zu, sizeof=%zu bytes — ukuran pointer!)\n",
           s2, strlen(s2), sizeof(s2));
    printf("  s3 = \"%s\"  (len=%zu, sizeof=%zu bytes — ukuran array!)\n\n",
           s3, strlen(s3), sizeof(s3));

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: String manipulation — HATI-HATI buffer overflow!
     * ═══════════════════════════════════════════════════════════════════════
     * strcat(s3, " Learning") → kalau s3 tidak cukup besar = OVERFLOW!
     *
     * 🚨 KENAPA BERBAHAYA?
     *    C tidak cek batas array. strcat akan terus menulis sampai ketemu '\0'
     *    di source — meski sudah melewati batas destination!
     */
    printf("STEP 2 — String manipulation:\n\n");

    printf("  strcat(s3, \" Learning\");  // s3 punya 20 byte, cukup.\n");
    strcat(s3, " Learning");
    printf("  Hasil: \"%s\"\n\n", s3);

    /* Safe version: strncat — batasi jumlah karakter yang di-copy */
    printf("  Safe version pakai strncat (batasi panjang):\n");
    char buffer[50];
    strncpy(buffer, s1, sizeof(buffer) - 1);
    buffer[sizeof(buffer) - 1] = '\0';  /* WAJIB null-terminate manual! */
    strncat(buffer, " ", sizeof(buffer) - strlen(buffer) - 1);
    strncat(buffer, s2, sizeof(buffer) - strlen(buffer) - 1);
    printf("  buffer = \"%s\"\n\n", buffer);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: String comparison — jangan pakai == untuk string!
     * ═══════════════════════════════════════════════════════════════════════
     *   "abc" == "abc"  → SALAH! Ini membandingkan ALAMAT, bukan isi.
     *   strcmp(a, b)    → BENAR! Membandingkan isi karakter per karakter.
     */
    printf("STEP 3 — String comparison:\n\n");
    printf("  ⚠️  JANGAN:  if (s1 == s2)  // bandingkan ALAMAT, bukan isi!\n");
    printf("  ✅ PAKAI:    if (strcmp(s1, s2) == 0)  // bandingkan isi\n\n");

    printf("  strcmp(\"abc\", \"abd\") = %d  → negatif = pertama lebih kecil\n",
           strcmp("abc", "abd"));
    printf("  strcmp(\"abc\", \"abc\") = %d  → nol = sama persis\n",
           strcmp("abc", "abc"));
    printf("  strcmp(\"abd\", \"abc\") = %d  → positif = pertama lebih besar\n\n",
           strcmp("abd", "abc"));

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • String di C = array of char diakhiri '\\0'.             │\n");
    printf("│  • strlen() = jumlah karakter (tidak termasuk '\\0').      │\n");
    printf("│  • sizeof(array) = total bytes termasuk '\\0'.             │\n");
    printf("│  • sizeof(pointer) = 8 bytes (64-bit), BUKAN panjang str.  │\n");
    printf("│  • strcat/strcpy BERBAHAYA kalau buffer tidak cukup.       │\n");
    printf("│  • strncat/strncpy lebih aman, tapi WAJIB null-terminate.  │\n");
    printf("│  • strcmp() untuk bandingkan isi, BUKAN operator ==.       │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Buffer overflow: strcat ke array yang terlalu kecil.\n");
    printf("   2. Lupa null-terminate setelah strncpy → string tidak valid.\n");
    printf("   3. Memodifikasi string literal: s2[0] = 'w'; → CRASH!\n");
    printf("   4. Bandingkan string dengan == → membandingkan alamat.\n\n");

    printf("🐛 DEBUG TIP: Kalau string output aneh (garbage characters),\n");
    printf("   cek apakah null terminator '\\0' ada di posisi yang benar.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan sizeof(s1)=6, sizeof(s2)=8, sizeof(s3)=20.\n");
    printf("   Kalau sizeof(s2) = 8 (pointer), berarti benar!\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 4] STRING TOKENIZATION — PARSING CSV
 * =========================================================================
 * CSV parsing adalah skill krusial karena hampir semua dataset ML
 * tersedia dalam format CSV.
 *
 * 📊 FORMAT CSV SEDERHANA:
 *   sepal_length,sepal_width,petal_length,petal_width,species
 *   5.1,3.5,1.4,0.2,setosa
 *   7.0,3.2,4.7,1.4,versicolor
 *
 * 🔄 ANALOGI (Backend):
 *   CSV parsing = custom middleware yang mengubah raw text (HTTP body)
 *   menjadi structured data (struct/DTO) sebelum masuk ke business logic.
 *
 *   Analogi Teknik Elektro:
 *   strtok = demultiplexer: 1 input stream → N output channel.
 *   Setiap koma = separator yang memisahkan channel.
 */

/* Parse satu baris CSV menjadi array of doubles */
int parse_csv_line(const char *line, double *values, int max_values) {
    int count = 0;
    const char *ptr = line;

    while (*ptr && count < max_values) {
        /* Skip whitespace */
        while (*ptr == ' ' || *ptr == '\t') ptr++;

        /* Coba parse sebagai angka */
        char *end;
        double val = strtod(ptr, &end);

        if (end != ptr) {
            /* Berhasil parse sebagai angka */
            values[count++] = val;
            ptr = end;
        } else {
            /* Bukan angka, skip sampai koma berikutnya */
            while (*ptr && *ptr != ',') ptr++;
        }

        /* Skip koma */
        if (*ptr == ',') ptr++;
    }

    return count;
}

void demo_csv_parsing(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2 dari 4: String Tokenization — Parsing CSV       ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Simulasi data CSV (iris dataset)
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 1 — Simulasi data CSV (Iris Dataset):\n\n");

    const char *csv_lines[] = {
        "5.1,3.5,1.4,0.2,setosa",
        "7.0,3.2,4.7,1.4,versicolor",
        "6.3,3.3,6.0,2.5,virginica",
    };
    int n_lines = 3;

    printf("  %-8s %-40s %s\n", "Baris", "Raw CSV", "Parsed Values");
    printf("  %-8s %-40s %s\n", "-----", "-------", "-------------");

    for (int i = 0; i < n_lines; i++) {
        double values[10];
        int n_values = parse_csv_line(csv_lines[i], values, 10);

        printf("  %-8d %-40s ", i, csv_lines[i]);
        for (int j = 0; j < n_values; j++) {
            printf("%.1f ", values[j]);
        }
        printf("\n");
    }

    printf("\n  ✅ strtod() mengubah string \"5.1\" menjadi double 5.1.\n");
    printf("     strtod juga mengatur 'end' pointer ke karakter setelah angka.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • strtod(ptr, &end) = parse string jadi double.           │\n");
    printf("│  • end = pointer ke karakter SETELAH angka terakhir.       │\n");
    printf("│  • Kalau end == ptr, berarti tidak ada angka di posisi itu.│\n");
    printf("│  • CSV parser sederhana = loop: skip whitespace → parse →  │\n");
    printf("│    skip koma.                                              │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. strtod memakai LOCALE: di Indonesia, 3,14 = 3.0 (koma diabaikan).\n");
    printf("      Gunakan setlocale(LC_NUMERIC, \"C\") kalau perlu.\n");
    printf("   2. Lupa skip whitespace sebelum parse → whitespace dianggap error.\n");
    printf("   3. Buffer overflow: values[] terlalu kecil untuk banyak kolom.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan baris 0 menghasilkan 4 angka: 5.1 3.5 1.4 0.2.\n");
    printf("   Kalau tidak, cek apakah strtod berjalan dengan benar.\n\n");
}

/* =========================================================================
 * [Bagian 3 dari 4] FILE I/O — MEMBACA DATASET DARI FILE
 * =========================================================================
 * Mode file di C:
 *   "r"  = read text
 *   "w"  = write text (overwrite)
 *   "a"  = append text
 *   "rb" = read binary
 *   "wb" = write binary
 *
 * 🏗️ ANALOGI:
 *   FILE *f = fopen(...)  → Membuka pintu ke ruangan file.
 *   fclose(f)             → Menutup pintu (WAJIB, kalau tidak = resource leak).
 *   fgets/fread           → Membaca isi ruangan baris per baris.
 *   fprintf/fwrite        → Menulis ke dalam ruangan.
 *
 *   Backend analogy:
 *   fopen = open database connection
 *   fclose = close connection (jangan lupa!)
 *   fgets = read query result row by row
 */

/* Struktur untuk menyimpan dataset */
typedef struct {
    double **data;      /* 2D array of features [n_samples][n_features] */
    int *labels;        /* array of labels (integer encoded) */
    char **label_names; /* array of original label strings */
    int n_samples;
    int n_features;
    char **feature_names;
} Dataset;

/* Buat sample CSV file untuk demo */
void create_sample_csv(const char *filename) {
    FILE *f = fopen(filename, "w");
    if (!f) {
        fprintf(stderr, "ERROR: Tidak bisa membuat file %s\n", filename);
        return;
    }

    fprintf(f, "sepal_length,sepal_width,petal_length,petal_width,species\n");
    fprintf(f, "5.1,3.5,1.4,0.2,setosa\n");
    fprintf(f, "4.9,3.0,1.4,0.2,setosa\n");
    fprintf(f, "4.7,3.2,1.3,0.2,setosa\n");
    fprintf(f, "7.0,3.2,4.7,1.4,versicolor\n");
    fprintf(f, "6.4,3.2,4.5,1.5,versicolor\n");
    fprintf(f, "6.9,3.1,4.9,1.5,versicolor\n");
    fprintf(f, "6.3,3.3,6.0,2.5,virginica\n");
    fprintf(f, "5.8,2.7,5.1,1.9,virginica\n");
    fprintf(f, "7.1,3.0,5.9,2.1,virginica\n");

    fclose(f);
    printf("  ✅ Sample CSV dibuat: %s\n\n", filename);
}

/* Hitung jumlah baris di file */
int count_lines(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) return -1;

    int lines = 0;
    char buffer[1024];
    while (fgets(buffer, sizeof(buffer), f)) {
        lines++;
    }
    fclose(f);
    return lines;
}

/* Load dataset dari CSV */
Dataset load_csv(const char *filename) {
    Dataset ds = {0};  /* Zero-initialize semua field */

    FILE *f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "ERROR: Tidak bisa buka file %s\n", filename);
        return ds;
    }

    char line[1024];
    int line_num = 0;

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Hitung total baris dulu untuk alokasi memory
     * ═══════════════════════════════════════════════════════════════════════ */
    int total_lines = count_lines(filename);
    ds.n_samples = total_lines - 1;  /* minus header */
    ds.n_features = 4;  /* hardcoded untuk demo, nanti kita buat dinamis */

    printf("  STEP 1 — Analisis file:\n");
    printf("    Total baris: %d (termasuk header)\n", total_lines);
    printf("    Samples:     %d\n", ds.n_samples);
    printf("    Features:    %d\n\n", ds.n_features);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Alokasi memory untuk dataset
     * ═══════════════════════════════════════════════════════════════════════
     *   ds.data[i][j] = fitur ke-j dari sample ke-i
     *   ds.labels[i]  = label integer dari sample ke-i
     *   ds.label_names[i] = nama label asli (string)
     */
    printf("  STEP 2 — Alokasi memory:\n");

    ds.data = (double **)malloc(ds.n_samples * sizeof(double *));
    ds.labels = (int *)malloc(ds.n_samples * sizeof(int));
    ds.label_names = (char **)malloc(ds.n_samples * sizeof(char *));

    for (int i = 0; i < ds.n_samples; i++) {
        ds.data[i] = (double *)malloc(ds.n_features * sizeof(double));
        ds.label_names[i] = (char *)malloc(50 * sizeof(char));
    }
    printf("    ✅ Alokasi %d samples x %d features selesai.\n\n",
           ds.n_samples, ds.n_features);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Parse header (baris pertama)
     * ═══════════════════════════════════════════════════════════════════════ */
    if (fgets(line, sizeof(line), f)) {
        line_num++;
        line[strcspn(line, "\n\r")] = 0;  /* Remove newline */
        printf("  STEP 3 — Parse header:\n");
        printf("    %s\n\n", line);
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Parse data baris per baris
     * ═══════════════════════════════════════════════════════════════════════
     *   strtok = "string tokenizer": memotong string berdasarkan delimiter.
     *   Panggilan pertama: strtok(line, ",")
     *   Panggilan berikutnya: strtok(NULL, ",")
     */
    printf("  STEP 4 — Parse data (sample 3 baris pertama):\n");

    int sample_idx = 0;
    while (fgets(line, sizeof(line), f) && sample_idx < ds.n_samples) {
        line_num++;
        line[strcspn(line, "\n\r")] = 0;  /* Remove newline */

        /* Parse features pakai strtok */
        char *token = strtok(line, ",");
        int feat_idx = 0;

        while (token && feat_idx < ds.n_features) {
            ds.data[sample_idx][feat_idx] = atof(token);
            feat_idx++;
            token = strtok(NULL, ",");
        }

        /* Parse label (token terakhir) */
        if (token) {
            strcpy(ds.label_names[sample_idx], token);
            /* Encode label ke integer */
            if (strcmp(token, "setosa") == 0) ds.labels[sample_idx] = 0;
            else if (strcmp(token, "versicolor") == 0) ds.labels[sample_idx] = 1;
            else if (strcmp(token, "virginica") == 0) ds.labels[sample_idx] = 2;
            else ds.labels[sample_idx] = -1;
        }

        if (sample_idx < 3) {
            printf("    [%4.1f, %4.1f, %4.1f, %4.1f] → %-12s (label=%d)\n",
                   ds.data[sample_idx][0], ds.data[sample_idx][1],
                   ds.data[sample_idx][2], ds.data[sample_idx][3],
                   ds.label_names[sample_idx], ds.labels[sample_idx]);
        }

        sample_idx++;
    }
    printf("\n");

    fclose(f);
    return ds;
}

/* Print dataset summary */
void dataset_summary(const Dataset *ds) {
    printf("  Dataset Summary:\n");
    printf("    Samples:  %d\n", ds->n_samples);
    printf("    Features: %d\n", ds->n_features);

    printf("\n    First 3 rows:\n");
    for (int i = 0; i < 3 && i < ds->n_samples; i++) {
        printf("      [");
        for (int j = 0; j < ds->n_features; j++) {
            printf("%.1f", ds->data[i][j]);
            if (j < ds->n_features - 1) printf(", ");
        }
        printf("] -> %s (label=%d)\n", ds->label_names[i], ds->labels[i]);
    }

    /* Hitung statistik per feature */
    printf("\n    Feature Statistics:\n");
    printf("    %-15s %8s %8s %8s %8s\n", "Feature", "Min", "Max", "Mean", "Std");
    printf("    %-15s %8s %8s %8s %8s\n", "-------", "---", "---", "----", "---");

    for (int j = 0; j < ds->n_features; j++) {
        double min = ds->data[0][j];
        double max = ds->data[0][j];
        double sum = 0.0;

        for (int i = 0; i < ds->n_samples; i++) {
            if (ds->data[i][j] < min) min = ds->data[i][j];
            if (ds->data[i][j] > max) max = ds->data[i][j];
            sum += ds->data[i][j];
        }
        double mean = sum / ds->n_samples;

        double var_sum = 0.0;
        for (int i = 0; i < ds->n_samples; i++) {
            double diff = ds->data[i][j] - mean;
            var_sum += diff * diff;
        }
        double std = sqrt(var_sum / ds->n_samples);

        printf("    Feature_%-6d %8.2f %8.2f %8.2f %8.2f\n",
               j, min, max, mean, std);
    }
}

/* Free dataset memory — WAJIB dipanggil! */
void dataset_free(Dataset *ds) {
    if (ds->data) {
        for (int i = 0; i < ds->n_samples; i++) {
            free(ds->data[i]);
        }
        free(ds->data);
    }
    if (ds->labels) free(ds->labels);
    if (ds->label_names) {
        for (int i = 0; i < ds->n_samples; i++) {
            free(ds->label_names[i]);
        }
        free(ds->label_names);
    }
    if (ds->feature_names) free(ds->feature_names);
    memset(ds, 0, sizeof(Dataset));  /* Reset state */
}

void demo_file_io(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3 dari 4: File I/O — Load Dataset dari File       ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    const char *filename = "sample_iris.csv";

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Buat sample CSV file
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 1 — Buat sample CSV file:\n");
    create_sample_csv(filename);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Load dan tampilkan summary
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 2 — Load dataset dari file:\n\n");
    Dataset ds = load_csv(filename);

    if (ds.n_samples > 0) {
        dataset_summary(&ds);
        printf("\n  ✅ Dataset berhasil di-load dari file.\n");
        printf("     Ini fondasi untuk load dataset apapun di C.\n\n");
    } else {
        printf("  ❌ Gagal load dataset!\n\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Bersihkan memory
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 3 — Bersihkan memory:\n");
    dataset_free(&ds);
    printf("    ✅ dataset_free() selesai.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • fopen(filename, \"r\") → buka file untuk dibaca.        │\n");
    printf("│  • fgets(buffer, size, f) → baca satu baris.               │\n");
    printf("│  • strtok(line, \",\") → pecah string berdasarkan koma.    │\n");
    printf("│  • atof(token) → ubah string jadi double.                  │\n");
    printf("│  • fclose(f) → tutup file (WAJIB!).                        │\n");
    printf("│  • Dataset struct = container untuk X, y, dan metadata.    │\n");
    printf("│  • SELALU free() dataset setelah selesai dipakai.          │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa fclose(f) → file descriptor leak.\n");
    printf("   2. strtok MERUSAK string asli (modifikasi in-place).\n");
    printf("      Kalau perlu original string, copy dulu pakai strdup.\n");
    printf("   3. fgets menyertakan newline '\n' di akhir buffer.\n");
    printf("      Hapus dengan: line[strcspn(line, \"\\n\\r\")] = 0;\n");
    printf("   4. Hardcoded n_features → brittle kalau CSV berubah format.\n\n");

    printf("🐛 DEBUG TIP: Kalau parse hasilnya aneh, print raw line sebelum\n");
    printf("   strtok untuk lihat apakah newline masih ada atau delimiter salah.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Cek valgrind — pastikan 0 leak meski ada banyak malloc.\n");
    printf("   Dataset punya 3 level pointer (ds → row → cell) = tricky to free!\n\n");
}

/* =========================================================================
 * [Bagian 4 dari 4] BINARY FILE I/O
 * =========================================================================
 * Untuk dataset besar (jutaan sample), CSV terlalu lambat.
 * Binary format JAUH lebih cepat karena:
 *   1. Tidak perlu string-to-float conversion
 *   2. Fixed-size records = langsung seek ke posisi manapun
 *   3. Ukuran file lebih kecil
 *
 * 📊 PERBANDINGAN KECEPATAN (rule of thumb):
 *   CSV   : 1 juta rows ≈ 50-100 MB, load time ≈ 10-30 detik
 *   Binary: 1 juta rows ≈ 16 MB, load time ≈ 0.5-1 detik
 *   → Binary ~20-30x lebih cepat!
 *
 * 🔄 ANALOGI (Backend):
 *   CSV    = JSON / REST API — human readable, tapi verbose & lambat.
 *   Binary = Protocol Buffers / gRPC — compact & cepat, tapi tidak human readable.
 *
 *   Analogi Teknik Elektro:
 *   CSV    = transmisi data dalam format ASCII (UART/RS-232)
 *   Binary = transmisi data raw (SPI/I2C) — lebih efisien, tanpa encoding overhead.
 */

void demo_binary_io(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4 dari 4: Binary File I/O                         ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    const char *bin_file = "dataset.bin";

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Buat synthetic data di memory
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 1 — Buat synthetic data (1000 samples x 4 features):\n\n");

    int n_samples = 1000;
    int n_features = 4;

    float *data = (float *)malloc(n_samples * n_features * sizeof(float));
    for (int i = 0; i < n_samples * n_features; i++) {
        data[i] = (float)rand() / RAND_MAX;
    }
    printf("  ✅ Data generated di memory.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Write ke binary file
     * ═══════════════════════════════════════════════════════════════════════
     *   Format file binary:
     *   ┌─────────────┬─────────────┬─────────────────────────────────────┐
     *   │ n_samples   │ n_features  │ data[0] ... data[N-1]               │
     *   │ (4 bytes)   │ (4 bytes)   │ (N * 4 bytes, N = samples*features) │
     *   └─────────────┴─────────────┴─────────────────────────────────────┘
     */
    printf("STEP 2 — Write ke binary file:\n");

    FILE *f = fopen(bin_file, "wb");
    if (f) {
        /* Header: metadata untuk reconstruct saat read */
        fwrite(&n_samples, sizeof(int), 1, f);
        fwrite(&n_features, sizeof(int), 1, f);
        /* Data: flat array langsung ditulis ke disk */
        fwrite(data, sizeof(float), n_samples * n_features, f);
        fclose(f);

        printf("  ✅ Wrote %d samples to %s\n", n_samples, bin_file);
        printf("     Format: [header: n_samples, n_features] + [data]\n\n");
    }

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Read dari binary file
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("STEP 3 — Read dari binary file:\n");

    f = fopen(bin_file, "rb");
    if (f) {
        int read_samples, read_features;
        /* Baca header dulu untuk tahu ukuran data */
        fread(&read_samples, sizeof(int), 1, f);
        fread(&read_features, sizeof(int), 1, f);

        printf("  Header: %d samples x %d features\n", read_samples, read_features);

        /* Alokasi buffer dan baca data */
        float *read_data = (float *)malloc(read_samples * read_features * sizeof(float));
        fread(read_data, sizeof(float), read_samples * read_features, f);
        fclose(f);

        printf("  First sample: [%.4f, %.4f, %.4f, %.4f]\n",
               read_data[0], read_data[1], read_data[2], read_data[3]);

        /* ═══════════════════════════════════════════════════════════════════
         * STEP 4: Verifikasi integritas data
         * ═══════════════════════════════════════════════════════════════════ */
        printf("\nSTEP 4 — Verifikasi integritas data:\n");
        int match = 1;
        for (int i = 0; i < n_samples * n_features; i++) {
            if (data[i] != read_data[i]) {
                match = 0;
                break;
            }
        }
        printf("  Data integrity check: %s\n", match ? "✅ PASS" : "❌ FAIL");

        free(read_data);
    }

    free(data);

    printf("\n  💡 Binary I/O jauh lebih cepat dari CSV untuk dataset besar.\n");
    printf("     Rule of thumb: CSV untuk < 100K rows, binary untuk > 100K rows.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 4
     * ═══════════════════════════════════════════════════════════════════════ */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • fwrite(ptr, size, count, file) → tulis binary ke file.  │\n");
    printf("│  • fread(ptr, size, count, file) → baca binary dari file.  │\n");
    printf("│  • SELALU tulis header (metadata) di awal file binary.     │\n");
    printf("│    Kalau tidak, tidak tahu ukuran data saat membaca!       │\n");
    printf("│  • Binary ~20-30x lebih cepat dari CSV untuk data besar.   │\n");
    printf("│  • Binary tidak human-readable → pakai CSV untuk debugging.│\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa tulis header → tidak tahu ukuran saat read.\n");
    printf("   2. Endianness: x86 (little-endian) vs ARM (bisa big-endian).\n");
    printf("      Kalau transfer antar platform, serialize endianness secara eksplisit.\n");
    printf("   3. fread return value < count → EOF tercapai lebih awal.\n");
    printf("      SELALU cek return value fread/fwrite!\n\n");

    printf("🐛 DEBUG TIP: Kalau binary read hasilnya garbage, cek:\n");
    printf("   - Apakah header ditulis/dibaca dengan tipe data yang sama?\n");
    printf("   - Apakah file dibuka dengan mode \"rb\" / \"wb\" (binary)?\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Pastikan integritas check = PASS.\n");
    printf("   Kalau FAIL, ada yang salah di fwrite/fread (mungkin mode text?).\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 1 — MODUL 2: Strings & File I/O untuk ML         ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    demo_strings();
    demo_csv_parsing();
    demo_file_io();
    demo_binary_io();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 2 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Kalau semua bagian sudah dipahami, lanjut ke:             ║\n");
    printf("║  → ../02-memory-dan-data/01_memory_management.c            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — MEDIUM:
 *     Modifikasi load_csv() agar bisa detect jumlah kolom secara otomatis
 *     dari header, bukan hardcoded (n_features = 4).
 *
 *     💡 HINT:
 *       - Hitung jumlah koma di header baris + 1 = jumlah kolom.
 *       - Gunakan strtok di header untuk count token.
 *       - Alokasi ds.data[i] berdasarkan jumlah kolom yang terdeteksi.
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement fungsi save_csv() yang menulis Dataset ke file CSV,
 *     termasuk header dengan nama fitur.
 *
 *     💡 HINT:
 *       - fopen(filename, "w") untuk overwrite.
 *       - fprintf(f, "col1,col2,...,label\n") untuk header.
 *       - Loop per sample: fprintf tiap fitur dipisah koma.
 *
 * ⭐⭐⭐ Exercise 3 — HARD:
 *     Implement fungsi split_dataset() yang membagi Dataset menjadi
 *     train dan test set dengan ratio tertentu (misal 80/20).
 *     Pastikan data di-shuffle sebelum split.
 *
 *     💡 HINT:
 *       - Shuffle: buat array index [0, 1, 2, ...], lalu shuffle index.
 *       - Jangan shuffle data langsung (memory movement mahal).
 *       - Train = index[0..train_size-1], Test = index[train_size..].
 *       - Return dua Dataset struct yang independent.
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Buat fungsi normalize_dataset() yang menormalisasi setiap feature
 *     ke mean=0, std=1 (Z-score normalization).
 *
 *     💡 HINT:
 *       - Untuk setiap kolom j: hitung mean_j dan std_j.
 *       - data[i][j] = (data[i][j] - mean_j) / std_j.
 *       - std_j == 0? Jangan divide by zero — set ke 0 atau skip.
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Buat CSV parser yang robust — handle:
 *       - Quoted strings (e.g., "hello, world")
 *       - Missing values (e.g., 1.0,,3.0)
 *       - Different delimiters (CSV, TSV)
 *       - Lines with different number of columns
 *
 *     💡 HINT:
 *       - Jangan pakai strtok untuk parser robust — strtok tidak handle quotes.
 *       - Tulis custom parser: scan karakter per karakter.
 *       - State machine: NORMAL → IN_QUOTE → ESCAPE.
 *
 *     📚 REFERENSI:
 *       Baca RFC 4180 (CSV standard) untuk spesifikasi lengkap.
 *       Ini mirip challenge parsing HTTP request di backend development!
 * =============================================================================
 */
