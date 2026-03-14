/*
 * =============================================================================
 * FASE 4 — MODUL 2: LOGISTIC REGRESSION & CLASSIFICATION
 * =============================================================================
 *
 * Dari regresi (predict angka) ke klasifikasi (predict kategori).
 *
 * Logistic Regression = Linear model + sigmoid + cross-entropy loss
 *
 * Ini adalah building block untuk:
 * - Binary classification (spam/not spam, fraud/normal)
 * - Multi-class classification (via softmax generalization)
 * - Neural network output layer
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -O2 -o logreg 02_logistic_regression.c -lm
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
    /* Numerically stable version */
    if (z >= 0) {
        return 1.0 / (1.0 + exp(-z));
    } else {
        double ez = exp(z);
        return ez / (1.0 + ez);
    }
}

/* =========================================================================
 * BAGIAN 1: Binary Classification Dataset
 * =========================================================================
 * Simulasi: Deteksi fault pada motor listrik
 * Features: vibration, temperature, current, noise_level
 * Label: 0 = normal, 1 = fault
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
            vibration   = 1.0 + ((double)rand() / RAND_MAX) * 2.0;    /* 1-3 */
            temperature = 40.0 + ((double)rand() / RAND_MAX) * 20.0;  /* 40-60 */
            current     = 8.0 + ((double)rand() / RAND_MAX) * 4.0;    /* 8-12 */
            noise       = 50.0 + ((double)rand() / RAND_MAX) * 10.0;  /* 50-60 dB */
            ds.y[i] = 0;
        } else {
            /* Fault condition */
            vibration   = 3.0 + ((double)rand() / RAND_MAX) * 5.0;    /* 3-8 */
            temperature = 55.0 + ((double)rand() / RAND_MAX) * 30.0;  /* 55-85 */
            current     = 10.0 + ((double)rand() / RAND_MAX) * 10.0;  /* 10-20 */
            noise       = 58.0 + ((double)rand() / RAND_MAX) * 20.0;  /* 58-78 dB */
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
 * BAGIAN 2: Logistic Regression Model
 * =========================================================================
 * P(y=1|x) = sigmoid(w^T x + b)
 *
 * Loss (Binary Cross-Entropy):
 * L = -(1/n) * sum(y*log(p) + (1-y)*log(1-p))
 *
 * Gradients:
 * dL/dw = (1/n) * X^T * (predictions - y)
 * dL/db = (1/n) * sum(predictions - y)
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
        /* Clip to prevent log(0) */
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
 * BAGIAN 3: Classification Metrics
 * =========================================================================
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

void print_metrics(const ClassificationMetrics *m) {
    print_confusion_matrix(m);
    printf("\n");
    printf("  Accuracy:  %.4f\n", m->accuracy);
    printf("  Precision: %.4f (of predicted positive, how many correct?)\n", m->precision);
    printf("  Recall:    %.4f (of actual positive, how many detected?)\n", m->recall);
    printf("  F1 Score:  %.4f (harmonic mean of precision & recall)\n", m->f1);
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 4 - MODUL 2: Logistic Regression\n");
    printf("  Use case: Motor Fault Detection\n");
    printf("============================================================\n\n");

    srand(42);

    /* Generate data */
    printf("=== Generating Motor Fault Detection Dataset ===\n");
    ClassificationDataset full = generate_fault_data(300);
    printf("Total samples: %d (150 normal, 150 fault)\n\n", full.n_samples);

    /* Shuffle */
    for (int i = full.n_samples - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        /* Swap row i and j */
        for (int f = 0; f < full.n_features; f++) {
            double tmp = mat_at(&full.X, i, f);
            mat_set(&full.X, i, f, mat_at(&full.X, j, f));
            mat_set(&full.X, j, f, tmp);
        }
        int tmp_y = full.y[i]; full.y[i] = full.y[j]; full.y[j] = tmp_y;
    }

    /* Train/test split */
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

    /* Normalize (fit on train) */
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

    /* Train */
    printf("=== Training Logistic Regression ===\n");
    LogisticRegression model = logreg_create(full.n_features);
    logreg_fit(&model, &X_train, y_train, 0.1, 1000);

    /* Evaluate on test set */
    printf("\n=== Test Set Evaluation ===\n");
    int *y_pred = (int *)malloc(n_test * sizeof(int));
    for (int i = 0; i < n_test; i++) {
        y_pred[i] = logreg_predict(&model, &X_test.data[i * X_test.cols]);
    }

    ClassificationMetrics metrics = compute_metrics(y_test, y_pred, n_test);
    print_metrics(&metrics);

    /* Feature importance */
    printf("\n=== Feature Importance ===\n");
    const char *feature_names[] = {"vibration", "temperature", "current", "noise"};
    for (int j = 0; j < full.n_features; j++) {
        printf("  %-12s: weight=% .4f (|w|=%.4f)\n",
               feature_names[j], model.weights[j], fabs(model.weights[j]));
    }
    printf("  bias: %.4f\n", model.bias);

    printf("\nInterpretasi: weight positif = meningkatkan P(fault)\n");
    printf("Feature dengan |weight| terbesar = paling penting.\n");

    /* Cleanup */
    free(y_pred); free(y_train); free(y_test);
    mat_free(&X_train); mat_free(&X_test);
    logreg_free(&model);
    cls_dataset_free(&full);

    printf("\n============================================================\n");
    printf("  MODUL 2 SELESAI\n");
    printf("============================================================\n");
    printf("Next: 03_knn_decision_tree.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement multi-class logistic regression (softmax regression)
 *             menggunakan softmax + cross-entropy loss. Test pada dataset
 *             dengan 3+ kelas (misal: normal, bearing fault, overheating,
 *             misalignment).
 *
 * Exercise 2: Implement ROC curve computation:
 *             - Variasikan threshold dari 0 ke 1
 *             - Hitung TPR dan FPR di setiap threshold
 *             - Hitung AUC (Area Under Curve) menggunakan trapezoid rule
 *
 * Exercise 3: Implement stratified k-fold cross validation:
 *             - Pastikan setiap fold punya proporsi kelas yang sama
 *             - Report mean dan std dari accuracy/F1
 *
 * Exercise 4: Tambahkan L2 regularization ke logistic regression.
 *             Plot accuracy vs lambda untuk melihat efek regularization.
 *
 * =============================================================================
 * CHALLENGE: Implement sebuah anomaly detection system:
 *            1. Train hanya pada data "normal" (unsupervised approach)
 *            2. Hitung distribusi (mean, covariance) dari normal data
 *            3. Klasifikasikan data baru sebagai anomali jika
 *               Mahalanobis distance > threshold
 *            4. Bandingkan hasilnya dengan supervised logistic regression
 *
 *            Ini sangat relevant untuk predictive maintenance
 *            di industri (background EE kamu).
 * =============================================================================
 */
