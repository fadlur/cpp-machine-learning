/*
 * =============================================================================
 * FASE 3 — MODUL 4: TEORI OPTIMISASI UNTUK ML
 * =============================================================================
 *
 * 🎯 TUJUAN: Memahami teori optimisasi yang mendasari training ML —
 *            convexity, convergence, optimizer variants, saddle points,
 *            learning rate scheduling, dan constrained optimization.
 *
 * 📋 DAFTAR ISI:
 *   Bagian 1: Convexity ............................... [~baris 80]
 *   Bagian 2: GD Convergence .......................... [~baris 160]
 *   Bagian 3: Optimizer Variants ...................... [~baris 280]
 *   Bagian 4: Saddle Points ........................... [~baris 400]
 *   Bagian 5: Learning Rate Scheduling ................ [~baris 500]
 *   Bagian 6: Constrained Optimization ................ [~baris 600]
 *   Exercise & Challenge .............................. [~baris 700]
 *
 * ⏱️  ESTIMASI WAKTU: 90–120 menit
 *
 * 🧠 ANALOGI UTAMA:
 *   - Optimization      = "mencari titik terendah di lembah"
 *   - Convex function   = mangkok (satu titik terendah)
 *   - Non-convex        = pegunungan (banyak lembah, bisa stuck)
 *   - Gradient          = "kemiringan tanah" — arah menurun tercuram
 *   - Learning rate     = "ukuran langkah"
 *   - Momentum          = "kecepatan berjalan" — meluncur melewati bump kecil
 *   - Saddle point      = "punggung kuda" — naik di satu arah, turun di arah lain
 *
 *   Analogi Teknik Elektro:
 *   - Optimization = tuning PID controller ke setpoint
 *   - Convexity    = single equilibrium point (stabil)
 *   - Non-convex   = multiple equilibria (bisa stuck di local min)
 *   - Learning rate = proportional gain
 *   - Momentum     = derivative term (anticipates future)
 *
 * 💡 KEY INSIGHT:
 *   Machine Learning = Optimization.
 *   Training model = mencari parameter yang minimize loss function.
 *
 * COMPILE:
 *   gcc -Wall -Wextra -std=c11 -O2 -o optimization 04_optimization_theory.c -lm
 *   ./optimization
 *
 * CHECK MEMORY:
 *   valgrind --leak-check=full ./optimization
 *
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * [Bagian 1 dari 6] CONVEXITY — KAPAN OPTIMIZATION "MUDAH"?
 * =========================================================================
 *
 * 🔄 DEFINISI CONVEX:
 *   Fungsi f(x) CONVEX jika:
 *     f(tx + (1-t)y) <= t*f(x) + (1-t)*f(y)  untuk semua t in [0,1]
 *
 *   Artinya: garis lurus antara dua titik selalu DI ATAS grafik fungsi.
 *   Visual: bentuk mangkok (bowl), bukan bentuk gunung.
 *
 *   Convex:           Non-convex:
 *     \     /           /\    /\
 *      \   /           /  \  /  \
 *       \_/           /    \/    \
 *     satu minimum    banyak local minima
 *
 * 💡 KENAPA PENTING?
 *   - Convex: GD PASTI menemukan global minimum
 *   - Non-convex: GD bisa stuck di local minimum atau saddle point
 *
 *   ML reality:
 *   - Linear/Logistic regression: CONVEX → GD selalu converge
 *   - Neural network: NON-CONVEX → perlu tricks (momentum, Adam, dll)
 *
 *   Analogi: Mangkok convex = bola akan selalu jatuh ke dasar.
 *            Gunung non-convex = bola bisa stuck di lembah kecil.
 */

typedef double (*fn_1d)(double);
typedef double (*fn_2d)(double, double);

/* Test convexity secara numerik */
int is_convex_1d(fn_1d f, double a, double b, int n_tests) {
    srand(42);
    for (int i = 0; i < n_tests; i++) {
        double x = a + (b - a) * ((double)rand() / RAND_MAX);
        double y = a + (b - a) * ((double)rand() / RAND_MAX);
        double t = (double)rand() / RAND_MAX;

        double lhs = f(t * x + (1 - t) * y);           /* f(tx + (1-t)y) */
        double rhs = t * f(x) + (1 - t) * f(y);         /* tf(x) + (1-t)f(y) */

        if (lhs > rhs + 1e-10) return 0;  /* Violates convexity */
    }
    return 1;
}

/* Test functions */
double f_quadratic(double x) { return x * x; }                       /* Convex */
double f_abs_val(double x) { return fabs(x); }                       /* Convex */
double f_sinusoidal(double x) { return sin(x); }                     /* Non-convex */
double f_rastrigin(double x) {                                        /* Non-convex */
    return 10.0 + x * x - 10.0 * cos(2 * M_PI * x);
}

void demo_convexity(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 1: Convexity — Kapan Optimization 'Mudah'?      ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Test convexity secara numerik
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Convexity test (numerical, range [-5, 5], 10k tests):\n\n");

    struct { const char *name; fn_1d f; int expected; } tests[] = {
        {"x^2",              f_quadratic,   1},
        {"|x|",              f_abs_val,     1},
        {"sin(x)",           f_sinusoidal,  0},
        {"rastrigin(x)",     f_rastrigin,   0},
    };

    printf("  %-18s %-12s %-15s\n", "Function", "Result", "Expected");
    printf("  %-18s %-12s %-15s\n", "--------", "------", "--------");
    for (int i = 0; i < 4; i++) {
        int result = is_convex_1d(tests[i].f, -5.0, 5.0, 10000);
        printf("  %-18s %-12s %s\n",
               tests[i].name,
               result ? "CONVEX" : "NON-CONVEX",
               result == tests[i].expected ? "✅" : "❌ UNEXPECTED!");
    }

    printf("\n  💡 ML connections:\n");
    printf("     MSE loss (linear reg)   = convex → GD always converges\n");
    printf("     Cross-entropy (log reg) = convex → GD always converges\n");
    printf("     Neural net loss         = non-convex → need Adam, lr scheduling\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 1
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Convex: garis antar dua titik di atas grafik.           │\n");
    printf("│  • Convex → GD pasti converge ke global minimum.           │\n");
    printf("│  • Non-convex → GD bisa stuck di local min / saddle.       │\n");
    printf("│  • Linear/logistic regression = convex.                    │\n");
    printf("│  • Neural networks = non-convex.                           │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Asumsikan non-convex convex → stuck di local min.\n");
    printf("   2. Convexity test numerik tidak 100%% akurat.\n");
    printf("   3. Lupa strongly convex = convergence lebih cepat.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: x^2 dan |x| harus CONVEX, sin(x) dan rastrigin NON-CONVEX.\n\n");
}

/* =========================================================================
 * [Bagian 2 dari 6] GRADIENT DESCENT CONVERGENCE
 * =========================================================================
 *
 * 🔄 CONVERGENCE RATE bergantung pada:
 *   1. Learning rate (step size)
 *   2. Condition number of the problem
 *   3. Convexity
 *
 *   Untuk convex + smooth (L-Lipschitz gradient):
 *     Rate = O(1/T) dengan lr = 1/L
 *
 *   Untuk strongly convex + smooth:
 *     Rate = O((1-mu/L)^T) = LINEAR convergence!
 *     mu = strong convexity parameter, L = smoothness
 *     Condition number kappa = L/mu (smaller = faster)
 *
 *   Analogi: Il-conditioned = lembah yang sangat panjang dan sempit.
 *            GD akan zig-zag lambat karena gradient besar di arah sempit,
 *            tapi kecil di arah panjang.
 */

typedef struct {
    double x;
    double loss;
} GDStep;

/* Visualisasi GD pada berbagai loss landscapes */
void gd_1d(fn_1d f, fn_1d grad_f, double x0, double lr,
           int max_iter, const char *name) {
    double x = x0;

    printf("--- GD on %s (lr=%.4f, x0=%.1f) ---\n", name, lr, x0);
    for (int i = 0; i < max_iter; i++) {
        double loss = f(x);
        double g = grad_f(x);
        x = x - lr * g;

        if (i < 5 || i == max_iter - 1 || (i + 1) % 10 == 0) {
            printf("  iter %3d: x=%8.4f, f(x)=%8.4f, grad=%8.4f\n",
                   i, x, loss, g);
        }

        if (fabs(g) < 1e-8) {
            printf("  ✅ CONVERGED at iter %d\n", i);
            break;
        }
        if (isnan(x) || isinf(x)) {
            printf("  ❌ DIVERGED at iter %d!\n", i);
            break;
        }
    }
    printf("  Final: x=%.6f, f(x)=%.6f\n\n", x, f(x));
}

double grad_quadratic(double x) { return 2.0 * x; }
double grad_rastrigin(double x) {
    return 2.0 * x + 10.0 * 2.0 * M_PI * sin(2.0 * M_PI * x);
}

/* Ill-conditioned: f(x) = (x-1)^2 + 100*x^2 */
double f_illcond(double x) { return (x - 1) * (x - 1) + 100 * x * x; }
double grad_illcond(double x) { return 2 * (x - 1) + 200 * x; }

void demo_convergence(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 2: Gradient Descent Convergence                  ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * Case 1: Convex, well-conditioned
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Convex, well-conditioned (x^2):\n\n");
    gd_1d(f_quadratic, grad_quadratic, 5.0, 0.1, 50, "x^2 (convex, easy)");

    /* ═══════════════════════════════════════════════════════════════════════
     * Case 2: Convex, ill-conditioned
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Convex, ill-conditioned ((x-1)^2 + 100x^2):\n\n");
    gd_1d(f_illcond, grad_illcond, 0.0, 0.001, 50,
          "(x-1)^2 + 100x^2 (convex, ill-conditioned)");

    /* ═══════════════════════════════════════════════════════════════════════
     * Case 3: Non-convex, can get stuck
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Non-convex (rastrigin):\n\n");
    gd_1d(f_rastrigin, grad_rastrigin, 3.5, 0.001, 50, "rastrigin (non-convex)");

    /* ═══════════════════════════════════════════════════════════════════════
     * Case 4: Learning rate too large
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 4 — Learning rate TOO LARGE:\n\n");
    gd_1d(f_quadratic, grad_quadratic, 5.0, 1.5, 20, "x^2 (lr TOO LARGE)");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Convex + good lr = selalu converge.                     │\n");
    printf("│  • Ill-conditioned = perlu lr kecil = lambat.              │\n");
    printf("│  • Non-convex = bisa stuck di local minimum.               │\n");
    printf("│  • lr terlalu besar = oscillate/diverge.                   │\n");
    printf("│  • Condition number kappa = L/mu (kecil = cepat).          │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. lr tetap besar di akhir training → oscillate.\n");
    printf("   2. lr terlalu kecil di awal → stuck lama.\n");
    printf("   3. Ignore condition number → blame optimizer padahal masalah landscape.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: x^2 harus converge, lr=1.5 harus diverge.\n\n");
}

/* =========================================================================
 * [Bagian 3 dari 6] OPTIMIZER VARIANTS
 * =========================================================================
 *
 * 🔄 VANILLA GD punya kelemahan. Optimizer modern memperbaiki ini:
 *
 *   Problem              → Solution
 *   ------------------    ------------------
 *   Oscillation          → Momentum (dampens oscillations)
 *   Same lr all params   → AdaGrad (adaptive per-parameter lr)
 *   AdaGrad lr shrinks   → RMSProp (moving average, tidak shrink ke 0)
 *   Best of both         → Adam (momentum + adaptive lr)
 *
 *   Analogi Control Theory:
 *   - Vanilla GD = P-controller (proportional only)
 *   - Momentum   = PD-controller (proportional + derivative)
 *   - Adam       = adaptive PID
 *
 * 💡 ROSENBROCK FUNCTION:
 *   f(x,y) = (1-x)^2 + 100*(y-x^2)^2
 *   Minimum at (1, 1), f(1,1) = 0
 *   Sangat ill-conditioned — benchmark klasik untuk optimizer.
 */

typedef struct {
    double *x;           /* Parameters */
    int n;               /* Number of parameters */
    double *m;           /* First moment (momentum) */
    double *v;           /* Second moment (adaptive lr) */
    int t;               /* Time step */
} AdamState;

AdamState adam_init(int n) {
    AdamState s;
    s.n = n;
    s.x = (double *)calloc(n, sizeof(double));
    s.m = (double *)calloc(n, sizeof(double));
    s.v = (double *)calloc(n, sizeof(double));
    s.t = 0;
    return s;
}

void adam_free(AdamState *s) {
    free(s->x); free(s->m); free(s->v);
}

void adam_step(AdamState *s, const double *grads,
              double lr, double beta1, double beta2, double eps) {
    s->t++;
    for (int i = 0; i < s->n; i++) {
        /* Update biased first moment */
        s->m[i] = beta1 * s->m[i] + (1.0 - beta1) * grads[i];
        /* Update biased second moment */
        s->v[i] = beta2 * s->v[i] + (1.0 - beta2) * grads[i] * grads[i];

        /* Bias correction */
        double m_hat = s->m[i] / (1.0 - pow(beta1, s->t));
        double v_hat = s->v[i] / (1.0 - pow(beta2, s->t));

        /* Update parameters */
        s->x[i] -= lr * m_hat / (sqrt(v_hat) + eps);
    }
}

/* Rosenbrock - sangat ill-conditioned, minimum at (1, 1) */
double rosenbrock(double x, double y) {
    return (1 - x) * (1 - x) + 100 * (y - x * x) * (y - x * x);
}

void rosenbrock_grad(double x, double y, double *dx, double *dy) {
    *dx = -2 * (1 - x) + 100 * 2 * (y - x * x) * (-2 * x);
    *dy = 100 * 2 * (y - x * x);
}

void demo_optimizers(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 3: Optimizer Variants                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    double x0 = -1.0, y0 = -1.0;
    int max_iter = 5000;

    printf("STEP 1 — Benchmark: Rosenbrock function\n\n");
    printf("  f(x,y) = (1-x)^2 + 100*(y-x^2)^2\n");
    printf("  Minimum at (1, 1), f(1,1) = 0\n");
    printf("  Start: (%.1f, %.1f), f = %.2f\n\n", x0, y0, rosenbrock(x0, y0));

    /* ═══════════════════════════════════════════════════════════════════════
     * Vanilla GD
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Compare optimizers (5000 iter):\n\n");

    {
        double x = x0, y = y0, lr = 0.001;
        for (int i = 0; i < max_iter; i++) {
            double dx, dy;
            rosenbrock_grad(x, y, &dx, &dy);
            x -= lr * dx;
            y -= lr * dy;
            if (isnan(x)) break;
        }
        printf("  Vanilla GD  (lr=0.001): (%.4f, %.4f) f=%.6f\n",
               x, y, rosenbrock(x, y));
    }

    /* Momentum */
    {
        double x = x0, y = y0, lr = 0.001, beta = 0.9;
        double vx = 0, vy = 0;
        for (int i = 0; i < max_iter; i++) {
            double dx, dy;
            rosenbrock_grad(x, y, &dx, &dy);
            vx = beta * vx + (1 - beta) * dx;
            vy = beta * vy + (1 - beta) * dy;
            x -= lr * vx;
            y -= lr * vy;
            if (isnan(x)) break;
        }
        printf("  Momentum    (lr=0.001): (%.4f, %.4f) f=%.6f\n",
               x, y, rosenbrock(x, y));
    }

    /* Adam */
    {
        AdamState s = adam_init(2);
        s.x[0] = x0;
        s.x[1] = y0;

        for (int i = 0; i < max_iter; i++) {
            double grads[2];
            rosenbrock_grad(s.x[0], s.x[1], &grads[0], &grads[1]);
            adam_step(&s, grads, 0.01, 0.9, 0.999, 1e-8);
        }
        printf("  Adam        (lr=0.01 ): (%.4f, %.4f) f=%.6f\n",
               s.x[0], s.x[1], rosenbrock(s.x[0], s.x[1]));
        adam_free(&s);
    }

    /* Adam with smaller lr */
    {
        AdamState s = adam_init(2);
        s.x[0] = x0;
        s.x[1] = y0;

        for (int i = 0; i < max_iter; i++) {
            double grads[2];
            rosenbrock_grad(s.x[0], s.x[1], &grads[0], &grads[1]);
            adam_step(&s, grads, 0.001, 0.9, 0.999, 1e-8);
        }
        printf("  Adam        (lr=0.001): (%.4f, %.4f) f=%.6f\n",
               s.x[0], s.x[1], rosenbrock(s.x[0], s.x[1]));
        adam_free(&s);
    }

    printf("\n  💡 Adam biasanya converge paling baik karena:\n");
    printf("     1. Momentum: melewati local bumps\n");
    printf("     2. Adaptive lr: setiap parameter punya lr sendiri\n");
    printf("     3. Bias correction: stabil di awal training\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 3
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Vanilla GD = simplest, tapi lambat di ill-conditioned.  │\n");
    printf("│  • Momentum = velocity accumulation, melewati bump kecil.  │\n");
    printf("│  • Adam = momentum + adaptive lr + bias correction.        │\n");
    printf("│  • Adam lr biasanya 10x lebih besar dari vanilla GD.       │\n");
    printf("│  • Default Adam: beta1=0.9, beta2=0.999, eps=1e-8.         │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Adam lr terlalu besar → diverge.\n");
    printf("   2. Lupa bias correction → unstable di awal.\n");
    printf("   3. Adam tidak selalu terbaik — SGD + momentum bisa generalize lebih baik.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Adam harus converge lebih baik dari vanilla GD.\n\n");
}

/* =========================================================================
 * [Bagian 4 dari 6] SADDLE POINTS & NON-CONVEX LANDSCAPE
 * =========================================================================
 *
 * 🔄 DI HIGH-DIMENSIONAL SPACE (neural networks punya jutaan params):
 *   - Local minima JARANG menjadi masalah (loss-nya mirip global min)
 *   - Saddle points adalah masalah UTAMA!
 *
 *   Saddle point: gradient = 0, tapi bukan minimum maupun maximum.
 *   Seperti pelana kuda (naik di satu arah, turun di arah lain).
 *
 *   f(x,y) = x^2 - y^2  => saddle point at (0,0)
 *     grad = (2x, -2y) = 0 at origin
 *     tapi bukan minimum (turun di arah y)
 *
 *   Analogi: Saddle point = puncak gunung di satu arah, dasar lembah di arah lain.
 *            GD bisa stuck karena gradient ≈ 0.
 */

void demo_saddle_points(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 4: Saddle Points & Non-Convex Landscape          ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Contoh saddle point f(x,y) = x^2 - y^2
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — Saddle point: f(x,y) = x^2 - y^2\n\n");

    printf("  Gradient = (2x, -2y)\n");
    printf("  At (0,0): grad = (0,0) → critical point!\n");
    printf("  Tapi: naik di arah x, turun di arah y → SADDLE POINT\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: GD trajectories dari berbagai starting points
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — GD trajectories (lr=0.1, 20 steps):\n\n");

    double starts[][2] = {
        { 0.01,  0.01},  /* Near saddle */
        { 0.01, -0.01},
        { 1.0,   0.5 },
        { 0.5,   1.0 },
    };
    int n_starts = 4;

    printf("  %-20s %-30s %-12s\n", "Start", "End", "f(end)");
    printf("  %-20s %-30s %-12s\n", "-----", "---", "------");

    for (int s = 0; s < n_starts; s++) {
        double x = starts[s][0], y = starts[s][1];

        for (int i = 0; i < 20; i++) {
            double dx = 2.0 * x;    /* df/dx */
            double dy = -2.0 * y;   /* df/dy */
            x -= 0.1 * dx;
            y -= 0.1 * dy;
        }

        printf("  (%.2f, %.2f)        -> (%.4f, %.4f)      %.4f\n",
               starts[s][0], starts[s][1], x, y, x*x - y*y);
    }

    printf("\n  ⚠️  Perhatikan: GD bisa stuck dekat saddle point!\n");
    printf("     y diverge (turun ke -inf) karena gradient mendorong menjauhi saddle.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 3: Hessian analysis
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 3 — Hessian Analysis:\n\n");

    printf("  Hessian H = [[d2f/dx2, d2f/dxdy],\n");
    printf("               [d2f/dydx, d2f/dy2 ]]\n\n");

    printf("  Untuk f(x,y) = x^2 - y^2:\n");
    printf("    H = [[2,  0],\n");
    printf("         [0, -2]]\n\n");
    printf("  Eigenvalues: +2, -2\n");
    printf("    Positif dan negatif → SADDLE POINT (indefinite)\n\n");

    printf("  Classification of critical points:\n");
    printf("    All eigenvalues > 0  → LOCAL MINIMUM (convex at point)\n");
    printf("    All eigenvalues < 0  → LOCAL MAXIMUM (concave at point)\n");
    printf("    Mixed signs          → SADDLE POINT\n");
    printf("    Any eigenvalue = 0   → DEGENERATE (inconclusive)\n\n");

    printf("  💡 Di neural network (jutaan params):\n");
    printf("     Ratio saddle points vs local min meningkat eksponensial\n");
    printf("     dengan dimensi. Di 1M params, hampir semua critical points\n");
    printf("     adalah saddle points, bukan local minima.\n");
    printf("     Adam/momentum membantu escape saddle points.\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 4
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Saddle point: gradient = 0, tapi bukan min/max.         │\n");
    printf("│  • High-dim: saddle points >> local minima.                │\n");
    printf("│  • Momentum/Adam membantu escape saddle points.            │\n");
    printf("│  • Hessian eigenvalues menentukan jenis critical point.    │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. GD tanpa momentum → stuck di saddle.\n");
    printf("   2. Lupa high-dim behavior berbeda dari low-dim.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Start (0.01, 0.01) harus diverge di y.\n\n");
}

/* =========================================================================
 * [Bagian 5 dari 6] LEARNING RATE SCHEDULING
 * =========================================================================
 *
 * 🔄 FIXED LEARNING RATE jarang optimal:
 *   - Awal training: lr besar → explore loss landscape
 *   - Akhir training: lr kecil → fine-tune ke minimum
 *
 *   Common schedules:
 *   1. Step decay: lr *= 0.1 setiap N epochs
 *   2. Exponential decay: lr *= decay_rate setiap step
 *   3. Cosine annealing: lr follows cosine curve
 *   4. Warm-up + decay: mulai kecil, naik, lalu turun
 *
 *   Analogi: Warm-up = mobil pelan-pelan saat start, lalu gas,
 *            lalu rem pelan-pelan saat mendekati tujuan.
 */

double lr_constant(double base_lr, int step, int total_steps) {
    (void)step; (void)total_steps;
    return base_lr;
}

double lr_step_decay(double base_lr, int step, int total_steps) {
    (void)total_steps;
    int decay_every = total_steps / 3;
    if (decay_every == 0) decay_every = 1;
    int n_decays = step / decay_every;
    return base_lr * pow(0.1, n_decays);
}

double lr_exponential(double base_lr, int step, int total_steps) {
    double decay_rate = 0.95;
    (void)total_steps;
    return base_lr * pow(decay_rate, step);
}

double lr_cosine(double base_lr, int step, int total_steps) {
    return base_lr * 0.5 * (1.0 + cos(M_PI * step / total_steps));
}

double lr_warmup_cosine(double base_lr, int step, int total_steps) {
    int warmup_steps = total_steps / 10;
    if (step < warmup_steps) {
        /* Linear warmup */
        return base_lr * ((double)step / warmup_steps);
    }
    /* Cosine decay after warmup */
    int remaining = total_steps - warmup_steps;
    int adjusted_step = step - warmup_steps;
    return base_lr * 0.5 * (1.0 + cos(M_PI * adjusted_step / remaining));
}

void demo_lr_scheduling(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 5: Learning Rate Scheduling                      ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    int total = 100;
    double base_lr = 0.01;

    struct {
        const char *name;
        double (*schedule)(double, int, int);
    } schedules[] = {
        {"Constant",       lr_constant},
        {"Step Decay",     lr_step_decay},
        {"Exponential",    lr_exponential},
        {"Cosine",         lr_cosine},
        {"Warmup+Cosine",  lr_warmup_cosine},
    };

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 1: Visualisasi LR schedules
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 1 — LR schedules (base_lr=%.3f, total_steps=%d):\n\n", base_lr, total);

    for (int s = 0; s < 5; s++) {
        printf("--- %s ---\n", schedules[s].name);
        for (int step = 0; step < total; step += total / 10) {
            double lr = schedules[s].schedule(base_lr, step, total);
            int bar_len = (int)(lr / base_lr * 40);
            if (bar_len > 40) bar_len = 40;

            printf("  step %3d: lr=%.6f  ", step, lr);
            for (int b = 0; b < bar_len; b++) printf("#");
            printf("\n");
        }
        printf("\n");
    }

    printf("  💡 Warmup+Cosine paling populer di modern deep learning karena:\n");
    printf("     - Warmup: stabilkan training di awal (weights masih random)\n");
    printf("     - Cosine decay: smooth convergence, no need to tune decay steps\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Efek pada optimization (Rosenbrock)
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Efek pada Rosenbrock optimization:\n\n");

    double x0 = -1.0, y0 = -1.0;
    int max_iter = 2000;

    printf("  %-16s %-30s %-12s\n", "Schedule", "Final (x, y)", "f(x,y)");
    printf("  %-16s %-30s %-12s\n", "--------", "------------", "------");

    for (int s = 0; s < 5; s++) {
        AdamState adam = adam_init(2);
        adam.x[0] = x0;
        adam.x[1] = y0;

        for (int i = 0; i < max_iter; i++) {
            double lr = schedules[s].schedule(base_lr, i, max_iter);
            double grads[2];
            rosenbrock_grad(adam.x[0], adam.x[1], &grads[0], &grads[1]);
            adam_step(&adam, grads, lr, 0.9, 0.999, 1e-8);
        }

        printf("  %-16s (%.4f, %.4f)      %.6f\n",
               schedules[s].name,
               adam.x[0], adam.x[1], rosenbrock(adam.x[0], adam.x[1]));
        adam_free(&adam);
    }
    printf("\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 5
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Fixed lr jarang optimal.                                │\n");
    printf("│  • Step decay: manual, perlu tune.                         │\n");
    printf("│  • Cosine: smooth, less hyperparameters.                   │\n");
    printf("│  • Warmup+Cosine: paling populer saat ini.                 │\n");
    printf("│  • LR schedule bisa membuat perbedaan besar pada hasil.    │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Warmup terlalu pendek → unstable awal training.\n");
    printf("   2. Decay terlalu cepat → stuck di suboptimal.\n");
    printf("   3. Lupa adjust schedule saat transfer learning.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: Cosine/Warmup harus converge lebih baik dari constant.\n\n");
}

/* =========================================================================
 * [Bagian 6 dari 6] CONSTRAINED OPTIMIZATION & LAGRANGE MULTIPLIERS
 * =========================================================================
 *
 * 🔄 KADANG kita ingin minimize f(x) SUBJECT TO constraint g(x) = 0.
 *
 *   Contoh di ML:
 *   - SVM: minimize ||w||^2 subject to margin constraints
 *   - Normalization: ||x|| = 1
 *   - Probabilitas: sum(p_i) = 1
 *
 *   Lagrange multiplier:
 *     L(x, lambda) = f(x) + lambda * g(x)
 *     Solve: dL/dx = 0 dan dL/dlambda = 0
 *
 *   Analogi: constraint = feedback dari sensor yang memaksa sistem
 *            tetap pada operating region tertentu.
 */

void demo_constrained(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  BAGIAN 6: Constrained Optimization                      ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    /* ═══════════════════════════════════════════════════════════════════════
     * Problem: minimize f(x,y) = x + y subject to x^2 + y^2 = 1
     * ═══════════════════════════════════════════════════════════════════════
     *
     * Lagrangian: L = x + y + lambda*(x^2 + y^2 - 1)
     *
     * dL/dx = 1 + 2*lambda*x = 0  =>  x = -1/(2*lambda)
     * dL/dy = 1 + 2*lambda*y = 0  =>  y = -1/(2*lambda)
     * dL/dlambda = x^2 + y^2 - 1 = 0
     *
     * From first two: x = y
     * Substitute: 2*x^2 = 1  =>  x = -1/sqrt(2)  (minimum)
     */

    double x_min = -1.0 / sqrt(2.0);
    double y_min = -1.0 / sqrt(2.0);

    printf("STEP 1 — Problem: minimize f(x,y) = x + y\n");
    printf("                    subject to x^2 + y^2 = 1\n\n");

    printf("  Analytical solution (Lagrange multiplier):\n");
    printf("    x* = y* = -1/sqrt(2) = %.6f\n", x_min);
    printf("    f(x*,y*) = %.6f\n", x_min + y_min);
    printf("    Constraint: x^2 + y^2 = %.6f (= 1, satisfied)\n\n",
           x_min*x_min + y_min*y_min);

    /* ═══════════════════════════════════════════════════════════════════════
     * STEP 2: Projected Gradient Descent (numerical)
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("STEP 2 — Projected Gradient Descent (numerical):\n\n");

    double x = 1.0, y = 0.0;  /* Start on constraint */
    double lr = 0.1;

    printf("  %-8s %-14s %-14s %-12s %-12s\n",
           "Iter", "x", "y", "f(x,y)", "constraint");
    printf("  %-8s %-14s %-14s %-12s %-12s\n",
           "----", "-", "-", "------", "----------");

    for (int i = 0; i < 50; i++) {
        /* Gradient of f */
        double gx = 1.0, gy = 1.0;

        /* Take gradient step */
        x -= lr * gx;
        y -= lr * gy;

        /* Project back onto constraint (normalize to unit circle) */
        double norm = sqrt(x * x + y * y);
        if (norm > 1e-10) {
            x /= norm;
            y /= norm;
        }

        if (i < 5 || i == 49) {
            printf("  %-8d %-14.6f %-14.6f %-12.6f %-12.6f\n",
                   i, x, y, x + y, x * x + y * y);
        }
    }

    printf("\n  ✅ Projected GD converged to (%.6f, %.6f), match analytical!\n\n",
           x, y);

    /* ═══════════════════════════════════════════════════════════════════════
     * 📌 SUMMARY BAGIAN 6
     * ═══════════════════════════════════════════════════════════════════════
     */
    printf("┌────────────────────────────────────────────────────────────┐\n");
    printf("│  📌 SUMMARY                                                │\n");
    printf("│  • Constrained opt = minimize f(x) s.t. g(x) = 0.          │\n");
    printf("│  • Lagrange: L(x,lambda) = f(x) + lambda*g(x).             │\n");
    printf("│  • Projected GD = gradient step + projection ke feasible.  │\n");
    printf("│  • SVM = constrained optimization (support vectors =       │\n");
    printf("│    Lagrange multipliers).                                  │\n");
    printf("└────────────────────────────────────────────────────────────┘\n\n");

    /* ⚠️ COMMON PITFALLS */
    printf("⚠️  COMMON PITFALLS:\n");
    printf("   1. Projection tidak exact → constraint violated.\n");
    printf("   2. Lagrange multiplier sulit di high-dim → gunakan augmented Lagrangian.\n\n");

    /* ⏸️ CHECKPOINT */
    printf("⏸️  CHECKPOINT: x dan y harus mendekati -1/sqrt(2) ≈ -0.707.\n\n");
}

/* =========================================================================
 * MAIN
 * =========================================================================
 */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║                                                            ║\n");
    printf("║     FASE 3 — MODUL 4: Teori Optimisasi untuk ML           ║\n");
    printf("║                                                            ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");

    srand(42);

    demo_convexity();
    demo_convergence();
    demo_optimizers();
    demo_saddle_points();
    demo_lr_scheduling();
    demo_constrained();

    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║  🎉 MODUL 4 SELESAI                                        ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  Next: 05_information_theory.c                             ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");

    return 0;
}

/*
 * =============================================================================
 * 📝 EXERCISE
 * =============================================================================
 *
 * ⭐ Exercise 1 — MEDIUM:
 *     Implement Nesterov Accelerated Gradient (NAG):
 *       v = beta * v - lr * grad(x + beta * v)
 *       x = x + v
 *     Bandingkan konvergensi dengan vanilla momentum pada Rosenbrock.
 *
 *     💡 HINT:
 *       - NAG = look ahead before computing gradient.
 *       - x_lookahead = x + beta * v.
 *       - grad = compute_gradient(x_lookahead).
 *       - v = beta * v - lr * grad.
 *       - x = x + v.
 *       - Biasanya converge lebih cepat dari vanilla momentum.
 *
 * ⭐⭐ Exercise 2 — MEDIUM:
 *     Implement line search (backtracking) untuk otomatis pilih lr:
 *       Mulai dari lr besar, kurangi sampai Armijo condition terpenuhi:
 *       f(x - lr*grad) <= f(x) - c * lr * ||grad||^2
 *       Test pada Rosenbrock function.
 *
 *     💡 HINT:
 *       - c biasanya 1e-4.
 *       - rho = 0.5 (shrink factor).
 *       - lr = lr * rho sampai condition terpenuhi.
 *       - Max 50 iterations untuk line search.
 *
 * ⭐⭐⭐ Exercise 3 — HARD:
 *     Implement L-BFGS optimizer:
 *       Approximation second-order yang efisien.
 *       Simpan m pairs dari (s_k, y_k) untuk approx inverse Hessian.
 *       Bandingkan jumlah iterasi vs GD pada quadratic function.
 *
 *     💡 HINT:
 *       - s_k = x_{k+1} - x_k.
 *       - y_k = grad_{k+1} - grad_k.
 *       - rho_k = 1 / (y_k^T s_k).
 *       - Two-loop recursion untuk compute search direction.
 *       - m biasanya 10-20.
 *
 * ⭐⭐⭐ Exercise 4 — HARD:
 *     Implement gradient descent dengan constraint:
 *       minimize x^2 + y^2 subject to x + y >= 1
 *       Gunakan projected gradient descent.
 *       Visualisasi trajectory.
 *
 *     💡 HINT:
 *       - Gradient step: x = x - lr * grad.
 *       - Projection: kalau x + y < 1, project ke garis x + y = 1.
 *       - Cara: x = x - 0.5*(x+y-1), y = y - 0.5*(x+y-1).
 *
 * =============================================================================
 * 🏆 CHALLENGE (EXPERT):
 *     Implement Bayesian Optimization:
 *       - Surrogate model: Gaussian Process
 *       - Acquisition function: Expected Improvement
 *       - Gunakan untuk tune hyperparameters (lr, regularization)
 *         dari model linear regression di Fase 4.
 *       Ini cara modern untuk hyperparameter tuning!
 *
 *     💡 HINT:
 *       - GP prior: f ~ N(0, K).
 *       - After observing (x_i, y_i), update posterior.
 *       - EI(x) = E[max(0, f(x) - f_best)].
 *       - Optimize EI untuk pilih next point.
 * =============================================================================
 */
