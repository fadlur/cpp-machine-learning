/*
 * =============================================================================
 * FASE 4 — MODUL 2: LOGISTIC REGRESSION & CLASSIFICATION
 * =============================================================================
 *
 * 🎯 TUJUAN: Dari regresi (predict angka) ke klasifikasi (predict kategori).
 *            Logistic Regression = Linear model + sigmoid + cross-entropy loss.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Binary Classification Dataset ........... [~baris 70]
 *   Bagian 2: Logistic Regression Model ............... [~baris 140]
 *   Bagian 3: Classification Metrics .................. [~baris 220]
 *   Bagian 4: Full Pipeline ........................... [~baris 280]
 *   Exercise & Challenge .............................. [~baris 380]
 *
 * ⏱️  ESTIMASI WAKTU: 60–90 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Logistic regression = "menggambar garis pemisah di antara dua kelompok"
 *   - Sigmoid = "mengubah skor menjadi probabilitas (0-1)"
 *   - Cross-entropy = "penalti untuk prediksi yang salah"
 *   - Threshold 0.5 = "batas keputusan: di atas = kelas 1, di bawah = kelas 0"
 *
 *   Analogi Teknik Elektro:
 *   - Sigmoid = transfer function dari op-amp (S-curve)
 *   - Threshold = komparator (high/low)
 *   - Classification = fault detection system
 *
 * 💡 KENAPA PENTING?
 *   Ini building block untuk:
 *   - Binary classification (spam/not spam, fraud/normal)
 *   - Multi-class classification (via softmax)
 *   - Neural network output layer
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o logreg 02_logistic_regression.c -lm
 *   ./logreg
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./logreg
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdbool.h>

/* =========================================================================
 * Utility
 * =========================================================================
 */

typedef struct {
    double *data;
    int rows, cols;
} Mat;

Mat mat_create(int r, int c) {
    Mat m = {(double*)calloc(r * c, sizeof(double)), r, c};
    return m;
}
void mat_free(Mat *m) { free(m->data); m->data = NULL; }

static inline double mat_at(const Mat *m, int i, int j) {
    return m->data[i * m->cols + j];
}
static inline void mat_set(Mat *m, int i, int j, double v) {
    m->data[i * m->cols + j] = v;
}

/* Sigmoid function - the heart of logistic regression */
double sigmoid(double z) {
    if (z >= 0) {
        return 1.0 / (1.0 + exp(-z));
    } else {
        double ez = exp(z);
        return ez / (1.0 + ez);
    }
}

/* =========================================================================
 * [Bagian 1 dari 4] BINARY CLASSIFICATION DATASET
 * =========================================================================
 *
 * 🔄 SIMULASI: Deteksi fault pada motor listrik
 *   Features: vibration, temperature, current, noise_level
 *   Label: 0 = normal, 1 = fault
 *
 *   Analogi: Kamu adalah teknisi pemeliharaan motor.
 *   Normal = suhu 40-60C, getaran rendah.
 *   Fault = suhu tinggi, getaran tinggi, arus tidak stabil.
 */

typedef struct {
    Mat X;
    int *y;
    int n_samples;
    int n_features;
} ClassificationDataset;

ClassificationDataset generate_fault_data(int n_samples) {
    ClassificationDataset ds;
    ds.n_samples = n_samples;
    ds.n_features = 4;
    ds.X = mat_create(n_samples, 4);
    ds.y = (int *)malloc(n_samples * sizeof(int));

    for (int i = 0; i < n_samples; i++) {
        double vibration, temperature, current, noise;

        if (i < n_samples / 2) {
            /* Normal operation */
            vibration   = 1.0 + ((double)rand() / RAND_MAX) * 2.0;
            temperature = 40.0 + ((double)rand() / RAND_MAX) * 20.0;
            current     = 8.0 + ((double)rand() / RAND_MAX) * 4.0;
            noise       = 50.0 + ((double)rand() / RAND_MAX) * 10.0;
            ds.y[i] = 0;
        } else {
            /* Fault condition */
            vibration   = 3.0 + ((double)rand() / RAND_MAX) * 5.0;
            temperature = 55.0 + ((double)rand() / RAND_MAX) * 30.0;
            current     = 10.0 + ((double)rand() / RAND_MAX) * 10.0;
            noise       = 58.0 + ((double)rand() / RAND_MAX) * 20.0;
            ds.y[i] = 1;
        }

        mat_set(&ds.X, i, 0, vibration);
        mat_set(&ds.X, i, 1, temperature);
        mat_set(&ds.X, i, 2, current);
        mat_set(&ds.X, i, 3, noise);
    }

    return ds;
}

void cls_dataset_free(ClassificationDataset *ds) {
    mat_free(&ds->X);
    free(ds->y);
}

/* =========================================================================
 * [Bagian 2 dari 4] LOGISTIC REGRESSION MODEL
 * =========================================================================
 *
 * 🔄 MODEL:
 *   P(y=1|x) = sigmoid(w^T x + b)
 *
 *   LOSS (Binary Cross-Entropy):
 *     L = -(1/n) * Σ(y*log(p) + (1-y)*log(1-p))
 *
 *   GRADIENTS:
 *     dL/dw = (1/n) * X^T * (predictions - y)
 *     dL/db = (1/n) * Σ(predictions - y)
 *
 *   Analogi: Sigmoid = "mengubah skor linear menjadi probabilitas".
 *   Seperti mengubah tegangan (-inf, +inf) menjadi level digital (0, 1).
 */

typedef struct {
    double *weights;
    double bias;
    int n_features;
    double *loss_history;
    int n_epochs;
} LogisticRegression;

LogisticRegression logreg_create(int n_features) {
    LogisticRegression lr;
    lr.n_features = n_features;
    lr.weights = (double *)calloc(n_features, sizeof(double));
    lr.bias = 0.0;
    lr.loss_history = NULL;
    lr.n_epochs = 0;
    return lr;
}

void logreg_free(LogisticRegression *lr) {
    free(lr->weights);
    free(lr->loss_history);
}

/* Predict probability */
double logreg_predict_proba(const LogisticRegression *lr, const double *x) {
    double z = lr->bias;
    for (int j = 0; j < lr->n_features; j++) {
        z += lr->weights[j] * x[j];
    }
    return sigmoid(z);
}

/* Predict class */
int logreg_predict(const LogisticRegression *lr, const double *x) {
    return logreg_predict_proba(lr, x) >= 0.5 ? 1 : 0;
}

/* Binary Cross-Entropy Loss */
double bce_loss(const double *proba, const int *y, int n) {
    double loss = 0.0;
    for (int i = 0; i < n; i++) {
        double p = proba[i];
        if (p < 1e-15) p = 1e-15;
        if (p > 1.0 - 1e-15) p = 1.0 - 1e-15;
        loss += -(y[i] * log(p) + (1 - y[i]) * log(1 - p));
    }
    return loss / n;
}

/* Training */
void logreg_fit(LogisticRegression *lr, const Mat *X, const int *y,
                double learning_rate, int n_epochs) {
    int n = X->rows;
    int d = X->cols;

    lr->loss_history = (double *)malloc(n_epochs * sizeof(double));
    lr->n_epochs = n_epochs;

    double *proba = (double *)malloc(n * sizeof(double));
    double *dw = (double *)malloc(d * sizeof(double));

    /* Xavier initialization */
    double scale = sqrt(2.0 / d);
    for (int j = 0; j < d; j++) {
        lr->weights[j] = ((double)rand() / RAND_MAX - 0.5) * 2.0 * scale;
    }

    for (int epoch = 0; epoch < n_epochs; epoch++) {
        /* Forward: compute probabilities */
        for (int i = 0; i < n; i++) {
            proba[i] = logreg_predict_proba(lr, &X->data[i * X->cols]);
        }

        /* Loss */
        lr->loss_history[epoch] = bce_loss(proba, y, n);

        /* Gradients */
        memset(dw, 0, d * sizeof(double));
        double db = 0.0;
        for (int i = 0; i < n; i++) {
            double error = proba[i] - y[i];
            for (int j = 0; j < d; j++) {
                dw[j] += error * mat_at(X, i, j) / n;
            }
            db += error / n;
        }

        /* Update */
        for (int j = 0; j < d; j++) {
            lr->weights[j] -= learning_rate * dw[j];
        }
        lr->bias -= learning_rate * db;

        if (epoch < 5 || epoch % 200 == 0 || epoch == n_epochs - 1) {
            printf("  Epoch %4d: loss=%.6f\n", epoch, lr->loss_history[epoch]);
        }
    }

    free(proba);
    free(dw);
}

/* =========================================================================
 * [Bagian 3 dari 4] CLASSIFICATION METRICS
 * =========================================================================
 *
 * 🔄 CONFUSION MATRIX:
 *                 Predicted
 *                 Neg    Pos
 *   Actual Neg  [ TN     FP ]
 *   Actual Pos  [ FN     TP ]
 *
 *   Accuracy  = (TP + TN) / total
 *   Precision = TP / (TP + FP)  — dari yang diprediksi positif, berapa benar?
 *   Recall    = TP / (TP + FN)  — dari yang sebenarnya positif, berapa terdeteksi?
 *   F1        = 2 * P * R / (P + R)  — harmonic mean
 *
 *   Analogi: Precision = "dari alarm yang bunyi, berapa beneran fault?"
 *            Recall    = "dari semua fault, berapa yang ke-deteksi?"
 *            F1        = "balance antara precision dan recall"
 */

typedef struct {
    int tp, fp, tn, fn;
    double accuracy;
    double precision;
    double recall;
    double f1;
} ClassificationMetrics;

ClassificationMetrics compute_metrics(const int *y_true, const int *y_pred, int n) {
    ClassificationMetrics m = {0};

    for (int i = 0; i < n; i++) {
        if (y_true[i] == 1 && y_pred[i] == 1) m.tp++;
        else if (y_true[i] == 0 && y_pred[i] == 1) m.fp++;
        else if (y_true[i] == 0 && y_pred[i] == 0) m.tn++;
        else if (y_true[i] == 1 && y_pred[i] == 0) m.fn++;
    }

    m.accuracy = (double)(m.tp + m.tn) / n;
    m.precision = m.tp + m.fp > 0 ? (double)m.tp / (m.tp + m.fp) : 0;
    m.recall = m.tp + m.fn > 0 ? (double)m.tp / (m.tp + m.fn) : 0;
    m.f1 = (m.precision + m.recall > 0) ?
            2.0 * m.precision * m.recall / (m.precision + m.recall) : 0;

    return m;
}

void print_confusion_matrix(const ClassificationMetrics *m) {
    printf("  Confusion Matrix:\n");
    printf("                 Predicted\n");
    printf("                 Neg    Pos\n");
    printf("  Actual Neg  [ %4d   %4d ]\n", m->tn, m->fp);
    printf("  Actual Pos  [ %4d   %4d ]\n", m->fn, m->tp);
}

void print_classification_metrics(const ClassificationMetrics *m) {
    print_confusion_matrix(m);
    printf("\n");
    printf("  Accuracy:  %.4f\n", m->accuracy);
    printf("  Precision: %.4f (of predicted positive, how many correct?)\n", m->precision);
    printf("  Recall:    %.4f (of actual positive, how many detected?)\n", m->recall);
    printf("  F1 Score:  %.4f (harmonic mean of precision & recall)\n", m->f1);
}

/* =========================================================================
 * [Bagian 4 dari 4] FULL PIPELINE
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 4 — MODUL 2: Logistic Regression                 ║\n");
    printf("║     Use case: Motor Fault Detection                       ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Generate data
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Generate Motor Fault Detection Dataset:\n\n");

    ClassificationDataset full = generate_fault_data(300);
    printf("  Total samples: %d (150 normal, 150 fault)\n\n", full.n_samples);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Shuffle
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Shuffle data:\n\n");

    for (int i = full.n_samples - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        for (int f = 0; f < full.n_features; f++) {
            double tmp = mat_at(&full.X, i, f);
            mat_set(&full.X, i, f, mat_at(&full.X, j, f));
            mat_set(&full.X, j, f, tmp);
        }
        int tmp_y = full.y[i]; full.y[i] = full.y[j]; full.y[j] = tmp_y;
    }
    printf("  ✅ Data shuffled.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Train/test split
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Train/Test Split (80/20):\n\n");

    int n_train = 240, n_test = 60;

    Mat X_train = mat_create(n_train, full.n_features);
    Mat X_test = mat_create(n_test, full.n_features);
    int *y_train = (int *)malloc(n_train * sizeof(int));
    int *y_test = (int *)malloc(n_test * sizeof(int));

    for (int i = 0; i < n_train; i++) {
        for (int j = 0; j < full.n_features; j++)
            mat_set(&X_train, i, j, mat_at(&full.X, i, j));
        y_train[i] = full.y[i];
    }
    for (int i = 0; i < n_test; i++) {
        for (int j = 0; j < full.n_features; j++)
            mat_set(&X_test, i, j, mat_at(&full.X, n_train + i, j));
        y_test[i] = full.y[n_train + i];
    }
    printf("  Train: %d, Test: %d\n\n", n_train, n_test);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 4: Normalize (fit on train)
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Feature Normalization:\n\n");

    double mean[4] = {0}, std[4] = {0};
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < n_train; i++) mean[j] += mat_at(&X_train, i, j);
        mean[j] /= n_train;
        for (int i = 0; i < n_train; i++) {
            double d = mat_at(&X_train, i, j) - mean[j];
            std[j] += d * d;
        }
        std[j] = sqrt(std[j] / n_train);
        if (std[j] < 1e-10) std[j] = 1.0;
    }
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < n_train; i++)
            mat_set(&X_train, i, j, (mat_at(&X_train, i, j) - mean[j]) / std[j]);
        for (int i = 0; i < n_test; i++)
            mat_set(&X_test, i, j, (mat_at(&X_test, i, j) - mean[j]) / std[j]);
    }
    printf("  ✅ Normalized (mean=0, std=1).\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 5: Train
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  STEP 5: Training Logistic Regression                    ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    LogisticRegression model = logreg_create(full.n_features);
    logreg_fit(&model, &X_train, y_train, 0.1, 1000);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 6: Evaluate on test set
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\n╔════════════════════════════════════════════════════════════╗\n");
    printf("║  STEP 6: Test Set Evaluation                             ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    int *y_pred = (int *)malloc(n_test * sizeof(int));
    for (int i = 0; i < n_test; i++) {
        y_pred[i] = logreg_predict(&model, &X_test.data[i * X_test.cols]);
    }

    ClassificationMetrics metrics = compute_metrics(y_test, y_pred, n_test);
    print_classification_metrics(&metrics);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 7: Feature importance
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("\n╔════════════════════════════════════════════════════════════╗\n");
    printf("║  STEP 7: Feature Importance                              ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    const char *feature_names[] = {"vibration", "temperature", "current", "noise"};
    printf("  %-12s %-12s %-12s\n", "Feature", "Weight", "|Weight|");
    printf("  %-12s %-12s %-12s\n", "-------", "------", "--------");
    for (int j = 0; j < full.n_features; j++) {
        printf("  %-12s % .4f      %.4f\n",
               feature_names[j], model.weights[j], fabs(model.weights[j]));
    }
    printf("  %-12s % .4f\n", "bias", model.bias);

    printf("\n  💡 Interpretasi: weight positif = meningkatkan P(fault)\n");
    printf("     Feature dengan |weight| terbesar = paling penting.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Logistic regression = linear model + sigmoid.           │\n");
    printf("│  • Output = probabilitas (0-1).                            │\n");
    printf("│  • Loss = binary cross-entropy.                            │\n");
    printf("│  • Threshold 0.5 = batas keputusan.                        │\n");
    printf("│  • Precision vs Recall = trade-off yang perlu di-tune.     │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Lupa normalize → weights tidak converge.\n");
    printf("   2. Threshold tetap 0.5 padahal cost FP dan FN berbeda.\n");
    printf("   3. Imbalanced data → accuracy menipu, gunakan F1.\n");
    printf("   4. Lupa clip probability → log(0) = -inf.\n\n");

    /* Cleanup */
    free(y_pred); free(y_train); free(y_test);
    mat_free(&X_train); mat_free(&X_test);
    logreg_free(&model);
    cls_dataset_free(&full);

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 2 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: 03_knn_decision_tree.c                              ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — HARD:
 *     Implement multi-class logistic regression (softmax regression)
 *     menggunakan softmax + cross-entropy loss. Test pada dataset
 *     dengan 3+ kelas (misal: normal, bearing fault, overheating, misalignment).
 *
 *     💡 HINT:
 *       - Output layer: K neurons (K = jumlah kelas).
 *       - Softmax: p_i = exp(z_i) / Σ exp(z_j).
 *       - Loss: CE = -Σ y_true_i * log(p_i).
 *       - Gradient: dL/dz = p - y_true (sama seperti binary!).
 *       - One-hot encoding untuk labels.
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement ROC curve computation:
 *       - Variasikan threshold dari 0 ke 1
 *       - Hitung TPR dan FPR di setiap threshold
 *       - Hitung AUC (Area Under Curve) menggunakan trapezoid rule
 *
 *     💡 HINT:
 *       - TPR = TP / (TP + FN), FPR = FP / (FP + TN).
 *       - Sort predictions by probability.
 *       - AUC = Σ (FPR_i - FPR_{i-1}) * (TPR_i + TPR_{i-1}) / 2.
 *       - AUC = 1 → perfect, AUC = 0.5 → random.
 *
 * ⭐⭐ Exercise 3 — MEDIUM:
 *     Implement stratified k-fold cross validation:
 *       - Pastikan setiap fold punya proporsi kelas yang sama
 *       - Report mean dan std dari accuracy/F1
 *
 *     💡 HINT:
 *       - Stratified = preserve class distribution per fold.
 *       - Sort by label, then distribute evenly.
 *       - Gunakan 5-fold atau 10-fold.
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Tambahkan L2 regularization ke logistic regression.
 *     Plot accuracy vs lambda untuk melihat efek regularization.
 *
 *     💡 HINT:
 *       - Gradient weights += 2 * lambda * w.
 *       - Lambda range: 0.001, 0.01, 0.1, 1.0, 10.0.
 *       - Plot train vs test accuracy.
 *       - Optimal lambda = test accuracy maximum.
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement sebuah anomaly detection system:
 *       1. Train hanya pada data 'normal' (unsupervised approach)
 *       2. Hitung distribusi (mean, covariance) dari normal data
 *       3. Klasifikasikan data baru sebagai anomali jika
 *          Mahalanobis distance > threshold
 *       4. Bandingkan hasilnya dengan supervised logistic regression
 *
 *     💡 HINT:
 *       - Mahalanobis distance = sqrt((x-mu)^T * Sigma^{-1} * (x-mu)).
 *       - Threshold = percentile 95 dari distances pada training data.
 *       - Relevant untuk predictive maintenance di industri.
 * =============================================================================
 */
