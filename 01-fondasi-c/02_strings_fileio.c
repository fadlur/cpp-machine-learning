/*
 * =============================================================================
 * FASE 1 — MODUL 2: STRINGS & FILE I/O - Membaca Dataset
 * =============================================================================
 *
 * Di ML, data biasanya datang dari file:
 * - CSV (Comma Separated Values) - format paling umum
 * - Binary files - untuk dataset besar
 * - Text files - untuk NLP tasks
 *
 * Kamu HARUS bisa membaca, parsing, dan memproses file di C
 * karena tidak ada pandas.read_csv() di sini.
 *
 * Analogi Backend:
 * - Seperti parsing HTTP request body, tapi untuk dataset
 * - File I/O di C = low-level stream operations
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -o strings_fileio 02_strings_fileio.c -lm
 * ./strings_fileio
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

/* =========================================================================
 * BAGIAN 1: String Fundamentals di C
 * =========================================================================
 * String di C = array of char yang diakhiri '\0' (null terminator).
 * Tidak ada "string type" seperti di Go/Python/Java.
 *
 * "Hello" di memory:  ['H']['e']['l']['l']['o']['\0']
 *                      ^--- pointer menunjuk ke sini
 */

void demo_strings(void) {
    printf("=== BAGIAN 1: String Basics ===\n\n");

    /* Berbagai cara deklarasi string */
    char s1[] = "Hello";            /* Array, bisa dimodifikasi */
    const char *s2 = "World";       /* Pointer ke string literal, read-only */
    char s3[20] = "Machine";        /* Array dengan ruang ekstra */

    printf("s1 = \"%s\"  (len=%zu, sizeof=%zu)\n", s1, strlen(s1), sizeof(s1));
    printf("s2 = \"%s\"  (len=%zu, sizeof=%zu)\n", s2, strlen(s2), sizeof(s2));
    printf("s3 = \"%s\"  (len=%zu, sizeof=%zu)\n\n", s3, strlen(s3), sizeof(s3));

    /* String manipulation */
    strcat(s3, " Learning");  /* Append - HATI-HATI buffer overflow! */
    printf("Setelah strcat: \"%s\"\n", s3);

    /* Safe version: strncat */
    char buffer[50];
    strncpy(buffer, s1, sizeof(buffer) - 1);
    buffer[sizeof(buffer) - 1] = '\0';
    strncat(buffer, " ", sizeof(buffer) - strlen(buffer) - 1);
    strncat(buffer, s2, sizeof(buffer) - strlen(buffer) - 1);
    printf("Safe concat: \"%s\"\n\n", buffer);

    /* String comparison */
    printf("strcmp(\"abc\", \"abd\") = %d  (negatif = pertama lebih kecil)\n",
           strcmp("abc", "abd"));
    printf("strcmp(\"abc\", \"abc\") = %d  (nol = sama)\n",
           strcmp("abc", "abc"));
    printf("strcmp(\"abd\", \"abc\") = %d  (positif = pertama lebih besar)\n\n",
           strcmp("abd", "abc"));
}

/* =========================================================================
 * BAGIAN 2: String Tokenization - Parsing CSV
 * =========================================================================
 * CSV parsing adalah skill krusial karena hampir semua dataset ML
 * tersedia dalam format CSV.
 *
 * Format CSV sederhana:
 *   header1,header2,header3
 *   1.0,2.0,setosa
 *   3.0,4.0,virginica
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
    printf("=== BAGIAN 2: CSV Parsing ===\n\n");

    /* Simulasi isi CSV */
    const char *csv_lines[] = {
        "5.1,3.5,1.4,0.2,setosa",
        "7.0,3.2,4.7,1.4,versicolor",
        "6.3,3.3,6.0,2.5,virginica",
    };
    int n_lines = 3;

    printf("Data CSV (simulasi iris dataset):\n");
    for (int i = 0; i < n_lines; i++) {
        double values[10];
        int n_values = parse_csv_line(csv_lines[i], values, 10);

        printf("  Line %d: parsed %d values -> ", i, n_values);
        for (int j = 0; j < n_values; j++) {
            printf("%.1f ", values[j]);
        }
        printf("\n");
    }
    printf("\n");
}

/* =========================================================================
 * BAGIAN 3: File I/O - Membaca Dataset dari File
 * =========================================================================
 * Mode file di C:
 * - "r"  = read text
 * - "w"  = write text (overwrite)
 * - "a"  = append text
 * - "rb" = read binary
 * - "wb" = write binary
 */

/* Struktur untuk menyimpan dataset */
typedef struct {
    double **data;      /* 2D array of features */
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
    printf("Sample CSV dibuat: %s\n", filename);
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
    Dataset ds = {0};

    FILE *f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "ERROR: Tidak bisa buka file %s\n", filename);
        return ds;
    }

    char line[1024];
    int line_num = 0;

    /* Hitung total baris dulu */
    int total_lines = count_lines(filename);
    ds.n_samples = total_lines - 1;  /* minus header */
    ds.n_features = 4;  /* hardcoded untuk demo, nanti kita buat dinamis */

    /* Alokasi memory */
    ds.data = (double **)malloc(ds.n_samples * sizeof(double *));
    ds.labels = (int *)malloc(ds.n_samples * sizeof(int));
    ds.label_names = (char **)malloc(ds.n_samples * sizeof(char *));

    for (int i = 0; i < ds.n_samples; i++) {
        ds.data[i] = (double *)malloc(ds.n_features * sizeof(double));
        ds.label_names[i] = (char *)malloc(50 * sizeof(char));
    }

    /* Parse header */
    if (fgets(line, sizeof(line), f)) {
        line_num++;
        /* Skip header untuk sekarang */
    }

    /* Parse data */
    int sample_idx = 0;
    while (fgets(line, sizeof(line), f) && sample_idx < ds.n_samples) {
        line_num++;

        /* Remove newline */
        line[strcspn(line, "\n\r")] = 0;

        /* Parse features */
        char *token = strtok(line, ",");
        int feat_idx = 0;

        while (token && feat_idx < ds.n_features) {
            ds.data[sample_idx][feat_idx] = atof(token);
            feat_idx++;
            token = strtok(NULL, ",");
        }

        /* Parse label (last token) */
        if (token) {
            strcpy(ds.label_names[sample_idx], token);
            /* Encode label ke integer */
            if (strcmp(token, "setosa") == 0) ds.labels[sample_idx] = 0;
            else if (strcmp(token, "versicolor") == 0) ds.labels[sample_idx] = 1;
            else if (strcmp(token, "virginica") == 0) ds.labels[sample_idx] = 2;
            else ds.labels[sample_idx] = -1;
        }

        sample_idx++;
    }

    fclose(f);
    return ds;
}

/* Print dataset summary */
void dataset_summary(const Dataset *ds) {
    printf("\nDataset Summary:\n");
    printf("  Samples:  %d\n", ds->n_samples);
    printf("  Features: %d\n", ds->n_features);

    printf("\n  First 3 rows:\n");
    for (int i = 0; i < 3 && i < ds->n_samples; i++) {
        printf("    [");
        for (int j = 0; j < ds->n_features; j++) {
            printf("%.1f", ds->data[i][j]);
            if (j < ds->n_features - 1) printf(", ");
        }
        printf("] -> %s (label=%d)\n", ds->label_names[i], ds->labels[i]);
    }

    /* Hitung statistik per feature */
    printf("\n  Feature Statistics:\n");
    printf("  %-15s %8s %8s %8s %8s\n", "Feature", "Min", "Max", "Mean", "Std");
    printf("  %-15s %8s %8s %8s %8s\n", "-------", "---", "---", "----", "---");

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

        printf("  Feature_%-6d %8.2f %8.2f %8.2f %8.2f\n",
               j, min, max, mean, std);
    }
}

/* Free dataset memory */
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
    memset(ds, 0, sizeof(Dataset));
}

void demo_file_io(void) {
    printf("=== BAGIAN 3: File I/O ===\n\n");

    const char *filename = "/tmp/sample_iris.csv";

    /* Buat sample file */
    create_sample_csv(filename);

    /* Load dataset */
    Dataset ds = load_csv(filename);

    if (ds.n_samples > 0) {
        dataset_summary(&ds);
        printf("\n[OK] Dataset berhasil di-load.\n");
        printf("Ini fondasi untuk load dataset apapun di C.\n\n");
    }

    dataset_free(&ds);
}

/* =========================================================================
 * BAGIAN 4: Binary File I/O
 * =========================================================================
 * Untuk dataset besar (jutaan sample), CSV terlalu lambat.
 * Binary format JAUH lebih cepat karena:
 * 1. Tidak perlu string-to-float conversion
 * 2. Fixed-size records = langsung seek ke posisi manapun
 * 3. Ukuran file lebih kecil
 *
 * Analogi: CSV seperti ASCII protocol, Binary seperti protocol buffer.
 */

void demo_binary_io(void) {
    printf("=== BAGIAN 4: Binary I/O ===\n\n");

    const char *bin_file = "/tmp/dataset.bin";

    /* Buat synthetic data */
    int n_samples = 1000;
    int n_features = 4;

    float *data = (float *)malloc(n_samples * n_features * sizeof(float));
    for (int i = 0; i < n_samples * n_features; i++) {
        data[i] = (float)rand() / RAND_MAX;
    }

    /* Write binary */
    FILE *f = fopen(bin_file, "wb");
    if (f) {
        /* Header: n_samples, n_features */
        fwrite(&n_samples, sizeof(int), 1, f);
        fwrite(&n_features, sizeof(int), 1, f);
        /* Data */
        fwrite(data, sizeof(float), n_samples * n_features, f);
        fclose(f);
        printf("Wrote %d samples to binary file\n", n_samples);
    }

    /* Read binary */
    f = fopen(bin_file, "rb");
    if (f) {
        int read_samples, read_features;
        fread(&read_samples, sizeof(int), 1, f);
        fread(&read_features, sizeof(int), 1, f);

        float *read_data = (float *)malloc(read_samples * read_features * sizeof(float));
        fread(read_data, sizeof(float), read_samples * read_features, f);
        fclose(f);

        printf("Read back: %d samples x %d features\n", read_samples, read_features);
        printf("First sample: [%.4f, %.4f, %.4f, %.4f]\n",
               read_data[0], read_data[1], read_data[2], read_data[3]);

        /* Verify */
        int match = 1;
        for (int i = 0; i < n_samples * n_features; i++) {
            if (data[i] != read_data[i]) {
                match = 0;
                break;
            }
        }
        printf("Data integrity check: %s\n\n", match ? "PASS" : "FAIL");

        free(read_data);
    }

    free(data);
    printf("Binary I/O jauh lebih cepat dari CSV untuk dataset besar.\n");
    printf("Rule of thumb: CSV untuk < 100K rows, binary untuk > 100K rows.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 1 - MODUL 2: Strings & File I/O untuk ML\n");
    printf("============================================================\n\n");

    demo_strings();
    demo_csv_parsing();
    demo_file_io();
    demo_binary_io();

    printf("============================================================\n");
    printf("  MODUL 2 SELESAI\n");
    printf("============================================================\n");
    printf("Next: ../02-memory-dan-data/01_memory_management.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Modifikasi load_csv() agar bisa detect jumlah kolom
 *             secara otomatis dari header, bukan hardcoded.
 *
 * Exercise 2: Implement fungsi save_csv() yang menulis Dataset
 *             ke file CSV, termasuk header.
 *
 * Exercise 3: Implement fungsi split_dataset() yang membagi Dataset
 *             menjadi train dan test set dengan ratio tertentu (misal 80/20).
 *             Pastikan data di-shuffle sebelum split.
 *
 * Exercise 4: Buat fungsi normalize_dataset() yang menormalisasi
 *             setiap feature ke mean=0, std=1 (Z-score normalization).
 *
 * =============================================================================
 * CHALLENGE: Buat CSV parser yang robust - handle:
 *            - Quoted strings (e.g., "hello, world")
 *            - Missing values (e.g., 1.0,,3.0)
 *            - Different delimiters (CSV, TSV)
 *            - Lines with different number of columns
 *            Ini mirip challenge parsing HTTP di backend development.
 * =============================================================================
 */
