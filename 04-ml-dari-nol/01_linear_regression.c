/*
 * =============================================================================
 * FASE 4 — MODUL 1: LINEAR REGRESSION DARI NOL DI C
 * =============================================================================
 *
 * Ini adalah implementasi ML pertama yang LENGKAP.
 * Linear regression adalah "Hello World" dari Machine Learning.
 *
 * Kita implement:
 * 1. Data loading dan preprocessing
 * 2. Closed-form solution (Normal Equation)
 * 3. Gradient Descent solution
 * 4. Regularization (Ridge/L2)
 * 5. Model evaluation (MSE, R^2)
 * 6. Train/Test split
 *
 * Setelah modul ini, kamu punya FOUNDATIONAL understanding tentang
 * bagaimana ML library bekerja di balik layar.
 *
 * COMPILE:
 * gcc -Wall -Wextra -std=c11 -O2 -o linreg 01_linear_regression.c -lm
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <stdbool.h>

/* =========================================================================
 * Utility: Matrix operations (simplified from Fase 3)
 * =========================================================================
 */

typedef struct {
    double *data;
    int rows, cols;
} Mat;

Mat mat_create(int rows, int cols) {
    Mat m = {(double *)calloc(rows * cols, sizeof(double)), rows, cols};
    if (!m.data) { fprintf(stderr, "OOM\n"); exit(1); }
    return m;
}

void mat_free(Mat *m) { free(m->data); m->data = NULL; }

static inline double mat_at(const Mat *m, int i, int j) {
    return m->data[i * m->cols + j];
}
static inline void mat_set(Mat *m, int i, int j, double v) {
    m->data[i * m->cols + j] = v;
}

Mat mat_transpose(const Mat *a) {
    Mat t = mat_create(a->cols, a->rows);
    for (int i = 0; i < a->rows; i++)
        for (int j = 0; j < a->cols; j++)
            mat_set(&t, j, i, mat_at(a, i, j));
    return t;
}

Mat mat_multiply(const Mat *a, const Mat *b) {
    Mat c = mat_create(a->rows, b->cols);
    for (int i = 0; i < a->rows; i++)
        for (int k = 0; k < a->cols; k++) {
            double a_ik = mat_at(a, i, k);
            for (int j = 0; j < b->cols; j++)
                c.data[i * c.cols + j] += a_ik * mat_at(b, k, j);
        }
    return c;
}

/* Solve Ax=b via Gaussian elimination with partial pivoting */
int mat_solve(const Mat *A, const double *b, double *x) {
    int n = A->rows;
    Mat aug = mat_create(n, n + 1);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) mat_set(&aug, i, j, mat_at(A, i, j));
        mat_set(&aug, i, n, b[i]);
    }
    for (int col = 0; col < n; col++) {
        int max_row = col;
        double max_val = fabs(mat_at(&aug, col, col));
        for (int row = col + 1; row < n; row++) {
            double val = fabs(mat_at(&aug, row, col));
            if (val > max_val) { max_val = val; max_row = row; }
        }
        if (max_val < 1e-12) { mat_free(&aug); return -1; }
        if (max_row != col) {
            for (int j = 0; j <= n; j++) {
                double tmp = mat_at(&aug, col, j);
                mat_set(&aug, col, j, mat_at(&aug, max_row, j));
                mat_set(&aug, max_row, j, tmp);
            }
        }
        for (int row = col + 1; row < n; row++) {
            double f = mat_at(&aug, row, col) / mat_at(&aug, col, col);
            for (int j = col; j <= n; j++)
                mat_set(&aug, row, j, mat_at(&aug, row, j) - f * mat_at(&aug, col, j));
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        x[i] = mat_at(&aug, i, n);
        for (int j = i + 1; j < n; j++) x[i] -= mat_at(&aug, i, j) * x[j];
        x[i] /= mat_at(&aug, i, i);
    }
    mat_free(&aug);
    return 0;
}

/* =========================================================================
 * Data Generation
 * =========================================================================
 * Simulasi dataset sensor industri (relevant untuk background EE):
 * - feature 0: tegangan (V)
 * - feature 1: arus (A)
 * - feature 2: temperatur (C)
 * - feature 3: RPM
 * target: konsumsi daya (W)
 */

typedef struct {
    Mat X;         /* Feature matrix (n_samples x n_features) */
    double *y;     /* Target vector */
    int n_samples;
    int n_features;
} Dataset;

Dataset generate_motor_data(int n_samples) {
    Dataset ds;
    ds.n_samples = n_samples;
    ds.n_features = 4;
    ds.X = mat_create(n_samples, ds.n_features);
    ds.y = (double *)malloc(n_samples * sizeof(double));

    for (int i = 0; i < n_samples; i++) {
        /* Generate features */
        double voltage = 200.0 + ((double)rand() / RAND_MAX) * 50.0;      /* 200-250V */
        double current = 5.0 + ((double)rand() / RAND_MAX) * 15.0;        /* 5-20A */
        double temperature = 25.0 + ((double)rand() / RAND_MAX) * 50.0;   /* 25-75C */
        double rpm = 1000.0 + ((double)rand() / RAND_MAX) * 3000.0;       /* 1000-4000 */

        mat_set(&ds.X, i, 0, voltage);
        mat_set(&ds.X, i, 1, current);
        mat_set(&ds.X, i, 2, temperature);
        mat_set(&ds.X, i, 3, rpm);

        /* True relationship (yang mau kita pelajari):
         * power = 0.8*V + 50*I + 0.3*T + 0.01*RPM + 100 + noise */
        double noise = ((double)rand() / RAND_MAX - 0.5) * 20.0;
        ds.y[i] = 0.8 * voltage + 50.0 * current + 0.3 * temperature
                   + 0.01 * rpm + 100.0 + noise;
    }

    return ds;
}

void dataset_free(Dataset *ds) {
    mat_free(&ds->X);
    free(ds->y);
}

/* =========================================================================
 * BAGIAN 1: Feature Normalization
 * =========================================================================
 * WAJIB sebelum gradient descent!
 * Tanpa normalisasi, feature dengan range besar (misal RPM: 1000-4000)
 * akan mendominasi gradient, sedangkan feature kecil (misal current: 5-20)
 * hampir tidak update.
 */

typedef struct {
    double *mean;
    double *std;
    int n_features;
} Scaler;

Scaler scaler_fit(const Mat *X) {
    Scaler s;
    s.n_features = X->cols;
    s.mean = (double *)calloc(X->cols, sizeof(double));
    s.std = (double *)calloc(X->cols, sizeof(double));

    /* Compute mean */
    for (int j = 0; j < X->cols; j++) {
        for (int i = 0; i < X->rows; i++) {
            s.mean[j] += mat_at(X, i, j);
        }
        s.mean[j] /= X->rows;
    }

    /* Compute std */
    for (int j = 0; j < X->cols; j++) {
        for (int i = 0; i < X->rows; i++) {
            double diff = mat_at(X, i, j) - s.mean[j];
            s.std[j] += diff * diff;
        }
        s.std[j] = sqrt(s.std[j] / X->rows);
        if (s.std[j] < 1e-10) s.std[j] = 1.0;  /* Avoid division by zero */
    }

    return s;
}

void scaler_transform(Mat *X, const Scaler *s) {
    for (int i = 0; i < X->rows; i++) {
        for (int j = 0; j < X->cols; j++) {
            mat_set(X, i, j, (mat_at(X, i, j) - s->mean[j]) / s->std[j]);
        }
    }
}

void scaler_free(Scaler *s) {
    free(s->mean);
    free(s->std);
}

/* =========================================================================
 * BAGIAN 2: Linear Regression Model
 * =========================================================================
 */

typedef struct {
    double *weights;    /* n_features weights */
    double bias;
    int n_features;
    double *loss_history;
    int n_epochs;
} LinearRegression;

LinearRegression lr_create(int n_features) {
    LinearRegression lr;
    lr.n_features = n_features;
    lr.weights = (double *)calloc(n_features, sizeof(double));
    lr.bias = 0.0;
    lr.loss_history = NULL;
    lr.n_epochs = 0;
    return lr;
}

void lr_free(LinearRegression *lr) {
    free(lr->weights);
    free(lr->loss_history);
}

/* Predict */
double lr_predict_single(const LinearRegression *lr, const double *x) {
    double y = lr->bias;
    for (int j = 0; j < lr->n_features; j++) {
        y += lr->weights[j] * x[j];
    }
    return y;
}

void lr_predict(const LinearRegression *lr, const Mat *X, double *predictions) {
    for (int i = 0; i < X->rows; i++) {
        predictions[i] = lr_predict_single(lr, &X->data[i * X->cols]);
    }
}

/* =========================================================================
 * BAGIAN 3: Training dengan Gradient Descent
 * =========================================================================
 */

void lr_fit_gd(LinearRegression *lr, const Mat *X, const double *y,
               double learning_rate, int n_epochs, double lambda) {
    int n = X->rows;
    int d = X->cols;

    lr->loss_history = (double *)malloc(n_epochs * sizeof(double));
    lr->n_epochs = n_epochs;

    /* Initialize weights (Xavier/He initialization) */
    srand(42);
    double scale = sqrt(2.0 / d);
    for (int j = 0; j < d; j++) {
        lr->weights[j] = ((double)rand() / RAND_MAX - 0.5) * 2.0 * scale;
    }
    lr->bias = 0.0;

    double *predictions = (double *)malloc(n * sizeof(double));
    double *dw = (double *)malloc(d * sizeof(double));

    for (int epoch = 0; epoch < n_epochs; epoch++) {
        /* Forward pass */
        lr_predict(lr, X, predictions);

        /* Compute loss (MSE + L2 regularization) */
        double loss = 0.0;
        for (int i = 0; i < n; i++) {
            double error = predictions[i] - y[i];
            loss += error * error;
        }
        loss /= n;

        /* Tambah L2 penalty */
        if (lambda > 0) {
            double l2 = 0.0;
            for (int j = 0; j < d; j++) l2 += lr->weights[j] * lr->weights[j];
            loss += lambda * l2;
        }

        lr->loss_history[epoch] = loss;

        /* Compute gradients */
        memset(dw, 0, d * sizeof(double));
        double db = 0.0;

        for (int i = 0; i < n; i++) {
            double error = predictions[i] - y[i];
            for (int j = 0; j < d; j++) {
                dw[j] += (2.0 / n) * error * mat_at(X, i, j);
            }
            db += (2.0 / n) * error;
        }

        /* Add L2 gradient */
        if (lambda > 0) {
            for (int j = 0; j < d; j++) {
                dw[j] += 2.0 * lambda * lr->weights[j];
            }
        }

        /* Update weights */
        for (int j = 0; j < d; j++) {
            lr->weights[j] -= learning_rate * dw[j];
        }
        lr->bias -= learning_rate * db;

        /* Print progress */
        if (epoch < 5 || epoch % 200 == 0 || epoch == n_epochs - 1) {
            printf("  Epoch %4d: loss=%.6f\n", epoch, loss);
        }
    }

    free(predictions);
    free(dw);
}

/* =========================================================================
 * BAGIAN 4: Training dengan Normal Equation
 * =========================================================================
 * w = (X^T X)^(-1) X^T y
 * Equivalen: solve (X^T X) w = X^T y
 */

void lr_fit_normal_equation(LinearRegression *lr, const Mat *X, const double *y) {
    /* Tambahkan bias column (kolom 1s) */
    int n = X->rows;
    int d = X->cols + 1;

    Mat X_aug = mat_create(n, d);
    for (int i = 0; i < n; i++) {
        mat_set(&X_aug, i, 0, 1.0);  /* Bias column */
        for (int j = 0; j < X->cols; j++) {
            mat_set(&X_aug, i, j + 1, mat_at(X, i, j));
        }
    }

    /* X^T X */
    Mat Xt = mat_transpose(&X_aug);
    Mat XtX = mat_multiply(&Xt, &X_aug);

    /* X^T y */
    double *Xty = (double *)calloc(d, sizeof(double));
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < n; j++) {
            Xty[i] += mat_at(&Xt, i, j) * y[j];
        }
    }

    /* Solve */
    double *w = (double *)malloc(d * sizeof(double));
    if (mat_solve(&XtX, Xty, w) == 0) {
        lr->bias = w[0];
        for (int j = 0; j < X->cols; j++) {
            lr->weights[j] = w[j + 1];
        }
    }

    free(w);
    free(Xty);
    mat_free(&X_aug);
    mat_free(&Xt);
    mat_free(&XtX);
}

/* =========================================================================
 * BAGIAN 5: Evaluation Metrics
 * =========================================================================
 */

double metric_mse(const double *y_true, const double *y_pred, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double d = y_true[i] - y_pred[i];
        sum += d * d;
    }
    return sum / n;
}

double metric_rmse(const double *y_true, const double *y_pred, int n) {
    return sqrt(metric_mse(y_true, y_pred, n));
}

double metric_mae(const double *y_true, const double *y_pred, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += fabs(y_true[i] - y_pred[i]);
    }
    return sum / n;
}

double metric_r2(const double *y_true, const double *y_pred, int n) {
    double mean_y = 0.0;
    for (int i = 0; i < n; i++) mean_y += y_true[i];
    mean_y /= n;

    double ss_res = 0.0, ss_tot = 0.0;
    for (int i = 0; i < n; i++) {
        double d_res = y_true[i] - y_pred[i];
        double d_tot = y_true[i] - mean_y;
        ss_res += d_res * d_res;
        ss_tot += d_tot * d_tot;
    }

    return 1.0 - ss_res / ss_tot;
}

/* =========================================================================
 * BAGIAN 6: Train/Test Split
 * =========================================================================
 */

void shuffle_indices(int *indices, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
    }
}

/* =========================================================================
 * MAIN: Putting it all together
 * =========================================================================
 */

int main(void) {
    printf("============================================================\n");
    printf("  FASE 4 - MODUL 1: Linear Regression dari Nol\n");
    printf("============================================================\n\n");

    srand(42);

    /* Generate dataset */
    printf("=== Generating Motor Power Dataset ===\n");
    int n_total = 200;
    Dataset full = generate_motor_data(n_total);
    printf("Generated %d samples with %d features\n\n", n_total, full.n_features);

    /* Train/test split (80/20) */
    int n_train = (int)(n_total * 0.8);
    int n_test = n_total - n_train;

    int *indices = (int *)malloc(n_total * sizeof(int));
    for (int i = 0; i < n_total; i++) indices[i] = i;
    shuffle_indices(indices, n_total);

    Dataset train, test;
    train.n_samples = n_train;
    train.n_features = full.n_features;
    train.X = mat_create(n_train, full.n_features);
    train.y = (double *)malloc(n_train * sizeof(double));

    test.n_samples = n_test;
    test.n_features = full.n_features;
    test.X = mat_create(n_test, full.n_features);
    test.y = (double *)malloc(n_test * sizeof(double));

    for (int i = 0; i < n_train; i++) {
        int idx = indices[i];
        for (int j = 0; j < full.n_features; j++)
            mat_set(&train.X, i, j, mat_at(&full.X, idx, j));
        train.y[i] = full.y[idx];
    }
    for (int i = 0; i < n_test; i++) {
        int idx = indices[n_train + i];
        for (int j = 0; j < full.n_features; j++)
            mat_set(&test.X, i, j, mat_at(&full.X, idx, j));
        test.y[i] = full.y[idx];
    }
    printf("Train: %d samples, Test: %d samples\n\n", n_train, n_test);

    /* Normalize features (fit on train, transform both) */
    Scaler scaler = scaler_fit(&train.X);
    printf("Feature means: [%.1f, %.1f, %.1f, %.1f]\n",
           scaler.mean[0], scaler.mean[1], scaler.mean[2], scaler.mean[3]);
    printf("Feature stds:  [%.1f, %.1f, %.1f, %.1f]\n\n",
           scaler.std[0], scaler.std[1], scaler.std[2], scaler.std[3]);
    scaler_transform(&train.X, &scaler);
    scaler_transform(&test.X, &scaler);

    /* === Method 1: Normal Equation === */
    printf("=== Method 1: Normal Equation ===\n");
    LinearRegression model_ne = lr_create(full.n_features);
    lr_fit_normal_equation(&model_ne, &train.X, train.y);

    printf("Weights: [");
    for (int j = 0; j < full.n_features; j++) {
        printf("%.4f%s", model_ne.weights[j], j < full.n_features - 1 ? ", " : "");
    }
    printf("], Bias: %.4f\n", model_ne.bias);

    double *pred_ne = (double *)malloc(n_test * sizeof(double));
    lr_predict(&model_ne, &test.X, pred_ne);

    printf("Test Metrics:\n");
    printf("  MSE:  %.4f\n", metric_mse(test.y, pred_ne, n_test));
    printf("  RMSE: %.4f\n", metric_rmse(test.y, pred_ne, n_test));
    printf("  MAE:  %.4f\n", metric_mae(test.y, pred_ne, n_test));
    printf("  R^2:  %.4f\n\n", metric_r2(test.y, pred_ne, n_test));

    /* === Method 2: Gradient Descent === */
    printf("=== Method 2: Gradient Descent ===\n");
    LinearRegression model_gd = lr_create(full.n_features);
    lr_fit_gd(&model_gd, &train.X, train.y, 0.01, 1000, 0.0);

    printf("\nWeights: [");
    for (int j = 0; j < full.n_features; j++) {
        printf("%.4f%s", model_gd.weights[j], j < full.n_features - 1 ? ", " : "");
    }
    printf("], Bias: %.4f\n", model_gd.bias);

    double *pred_gd = (double *)malloc(n_test * sizeof(double));
    lr_predict(&model_gd, &test.X, pred_gd);

    printf("Test Metrics:\n");
    printf("  MSE:  %.4f\n", metric_mse(test.y, pred_gd, n_test));
    printf("  RMSE: %.4f\n", metric_rmse(test.y, pred_gd, n_test));
    printf("  MAE:  %.4f\n", metric_mae(test.y, pred_gd, n_test));
    printf("  R^2:  %.4f\n\n", metric_r2(test.y, pred_gd, n_test));

    /* === Method 3: Ridge Regression (L2 Regularized) === */
    printf("=== Method 3: Ridge Regression (lambda=0.01) ===\n");
    LinearRegression model_ridge = lr_create(full.n_features);
    lr_fit_gd(&model_ridge, &train.X, train.y, 0.01, 1000, 0.01);

    double *pred_ridge = (double *)malloc(n_test * sizeof(double));
    lr_predict(&model_ridge, &test.X, pred_ridge);

    printf("\nTest Metrics:\n");
    printf("  MSE:  %.4f\n", metric_mse(test.y, pred_ridge, n_test));
    printf("  R^2:  %.4f\n\n", metric_r2(test.y, pred_ridge, n_test));

    /* Sample predictions */
    printf("=== Sample Predictions (Normal Equation) ===\n");
    printf("%-12s %-12s %-12s\n", "Actual", "Predicted", "Error");
    printf("%-12s %-12s %-12s\n", "------", "---------", "-----");
    for (int i = 0; i < 10 && i < n_test; i++) {
        printf("%-12.2f %-12.2f %-12.2f\n",
               test.y[i], pred_ne[i], fabs(test.y[i] - pred_ne[i]));
    }

    /* Cleanup */
    free(indices);
    free(pred_ne); free(pred_gd); free(pred_ridge);
    lr_free(&model_ne); lr_free(&model_gd); lr_free(&model_ridge);
    scaler_free(&scaler);
    dataset_free(&full); dataset_free(&train); dataset_free(&test);

    printf("\n============================================================\n");
    printf("  MODUL 1 SELESAI\n");
    printf("============================================================\n");
    printf("Next: 02_logistic_regression.c\n");

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement Lasso regression (L1 regularization).
 *             L1 gradient: sign(w) bukan 2*w.
 *             Bandingkan sparsity (berapa weight yang ~0)
 *             antara Ridge vs Lasso.
 *
 * Exercise 2: Implement k-fold cross validation dari nol.
 *             Bagi data menjadi k folds, training pada k-1 folds,
 *             test pada 1 fold, ulangi k kali.
 *
 * Exercise 3: Implement polynomial features:
 *             Buat fungsi yang menambahkan kolom x^2, x^3, x1*x2, dll.
 *             Demonstrasikan overfitting dengan degree tinggi.
 *
 * Exercise 4: Implement early stopping:
 *             Monitor validation loss, stop training jika
 *             validation loss tidak improve selama N epoch berturut-turut.
 *
 * =============================================================================
 * CHALLENGE: Buat real prediction system:
 *            1. Buat generator data sensor motor yang realistis
 *               (dengan seasonality, drift, dan noise)
 *            2. Implement pipeline: load -> clean -> normalize ->
 *               train -> evaluate -> save model
 *            3. Implement model serialization (save/load weights ke file)
 *            4. Buat program terpisah yang LOAD model dan predict
 *               dari stdin (simulasi inference server)
 * =============================================================================
 */
