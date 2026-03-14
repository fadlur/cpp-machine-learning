/*
 * =============================================================================
 * FASE 7 — MODUL 1: INTEGRASI DENGAN ML LIBRARIES (C++)
 * =============================================================================
 *
 * Sekarang kamu sudah PAHAM inner workings ML dari level byte.
 * Saatnya menggunakan library production-grade:
 *
 * 1. ONNX Runtime - Inference engine universal
 * 2. libtorch (PyTorch C++) - Training & inference
 * 3. Eigen - Linear algebra library C++
 *
 * File ini menggunakan C++ karena library ML production umumnya C++.
 *
 * Mengapa ini penting?
 * - Model di-train di Python, tapi DEPLOY di C++
 * - Performance inference 10-100x lebih cepat dari Python
 * - Edge devices (IoT, embedded) butuh C/C++
 * - llama.cpp, whisper.cpp -> C/C++ inference yang populer
 *
 * COMPILE:
 * g++ -Wall -Wextra -std=c++17 -O2 -o onnx_inference 01_onnx_inference.cpp
 *
 * Catatan: File ini BISA di-compile standalone sebagai demo/tutorial.
 * Untuk benar-benar menggunakan ONNX Runtime, install library-nya dulu.
 * Lihat instruksi di bawah.
 *
 * =============================================================================
 */

#include <iostream>
#include <vector>
#include <memory>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
#include <fstream>
#include <cstring>

/* =========================================================================
 * BAGIAN 1: C++ untuk ML - Smart Pointers & RAII
 * =========================================================================
 * Di C, kita harus manual malloc/free.
 * Di C++, smart pointers mengelola memory otomatis.
 * Library ML C++ (PyTorch, ONNX) menggunakan ini secara intensif.
 */

namespace ml {

/* Matrix class dengan RAII - memory otomatis di-manage */
class Matrix {
public:
    Matrix(int rows, int cols)
        : rows_(rows), cols_(cols), data_(rows * cols, 0.0f) {}

    /* Move semantics - efficient transfer */
    Matrix(Matrix&&) = default;
    Matrix& operator=(Matrix&&) = default;

    /* Akses elemen */
    float& at(int i, int j) { return data_[i * cols_ + j]; }
    float at(int i, int j) const { return data_[i * cols_ + j]; }

    /* Data pointer (untuk interop dengan C libraries) */
    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int size() const { return rows_ * cols_; }

    /* Matrix multiply */
    Matrix matmul(const Matrix& other) const {
        Matrix result(rows_, other.cols_);
        for (int i = 0; i < rows_; i++) {
            for (int k = 0; k < cols_; k++) {
                float a_ik = at(i, k);
                for (int j = 0; j < other.cols_; j++) {
                    result.at(i, j) += a_ik * other.at(k, j);
                }
            }
        }
        return result;
    }

    /* Element-wise operations */
    Matrix apply(float (*fn)(float)) const {
        Matrix result(rows_, cols_);
        for (int i = 0; i < size(); i++) {
            result.data_[i] = fn(data_[i]);
        }
        return result;
    }

    void print(const std::string& name) const {
        std::cout << name << " (" << rows_ << "x" << cols_ << "):\n";
        for (int i = 0; i < rows_ && i < 5; i++) {
            std::cout << "  [";
            for (int j = 0; j < cols_ && j < 8; j++) {
                printf(" %7.4f", at(i, j));
            }
            if (cols_ > 8) std::cout << " ...";
            std::cout << " ]\n";
        }
        if (rows_ > 5) std::cout << "  ...\n";
    }

private:
    int rows_, cols_;
    std::vector<float> data_;
};

/* =========================================================================
 * BAGIAN 2: Tensor Class (Mini PyTorch-like)
 * =========================================================================
 */

class Tensor {
public:
    Tensor() : shape_{}, data_{} {}

    Tensor(std::vector<int> shape) : shape_(shape) {
        int total = 1;
        for (int s : shape) total *= s;
        data_.resize(total, 0.0f);
    }

    Tensor(std::vector<int> shape, float value) : Tensor(shape) {
        std::fill(data_.begin(), data_.end(), value);
    }

    /* Random initialization */
    static Tensor randn(std::vector<int> shape) {
        Tensor t(shape);
        std::mt19937 gen(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (float& v : t.data_) v = dist(gen);
        return t;
    }

    static Tensor zeros(std::vector<int> shape) {
        return Tensor(shape, 0.0f);
    }

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }
    int numel() const { return data_.size(); }
    const std::vector<int>& shape() const { return shape_; }

    void print(const std::string& name) const {
        std::cout << name << ": shape=[";
        for (size_t i = 0; i < shape_.size(); i++) {
            std::cout << shape_[i];
            if (i < shape_.size() - 1) std::cout << ", ";
        }
        std::cout << "], first 10: [";
        for (int i = 0; i < std::min(10, (int)data_.size()); i++) {
            printf("%.3f", data_[i]);
            if (i < std::min(9, (int)data_.size() - 1)) std::cout << ", ";
        }
        if ((int)data_.size() > 10) std::cout << "...";
        std::cout << "]\n";
    }

private:
    std::vector<int> shape_;
    std::vector<float> data_;
};

} // namespace ml

/* =========================================================================
 * BAGIAN 3: ONNX Format Understanding
 * =========================================================================
 * ONNX (Open Neural Network Exchange) = format model universal.
 * Model dari PyTorch/TensorFlow bisa di-export ke ONNX,
 * lalu inference di C++ menggunakan ONNX Runtime.
 *
 * Pipeline:
 *   Python (training) -> export to ONNX -> C++ (inference)
 *
 * Di sini kita simulasikan pipeline tersebut.
 */

/* Simulasi model weights yang di-save dari Python */
struct SerializedModel {
    /* Layer 1: Linear(4, 8) */
    std::vector<float> w1;  /* 8 x 4 = 32 weights */
    std::vector<float> b1;  /* 8 biases */
    /* Layer 2: Linear(8, 3) */
    std::vector<float> w2;  /* 3 x 8 = 24 weights */
    std::vector<float> b2;  /* 3 biases */
};

/* Save model ke binary file */
void save_model(const std::string& path, const SerializedModel& model) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "ERROR: Cannot create " << path << std::endl;
        return;
    }

    /* Write sizes */
    int w1_size = model.w1.size();
    int b1_size = model.b1.size();
    int w2_size = model.w2.size();
    int b2_size = model.b2.size();

    f.write(reinterpret_cast<const char*>(&w1_size), sizeof(int));
    f.write(reinterpret_cast<const char*>(model.w1.data()), w1_size * sizeof(float));
    f.write(reinterpret_cast<const char*>(&b1_size), sizeof(int));
    f.write(reinterpret_cast<const char*>(model.b1.data()), b1_size * sizeof(float));
    f.write(reinterpret_cast<const char*>(&w2_size), sizeof(int));
    f.write(reinterpret_cast<const char*>(model.w2.data()), w2_size * sizeof(float));
    f.write(reinterpret_cast<const char*>(&b2_size), sizeof(int));
    f.write(reinterpret_cast<const char*>(model.b2.data()), b2_size * sizeof(float));

    f.close();
    std::cout << "Model saved to " << path << " ("
              << (w1_size + b1_size + w2_size + b2_size) * sizeof(float) << " bytes)\n";
}

/* Load model dari binary file */
SerializedModel load_model(const std::string& path) {
    SerializedModel model;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "ERROR: Cannot open " << path << std::endl;
        return model;
    }

    int size;
    f.read(reinterpret_cast<char*>(&size), sizeof(int));
    model.w1.resize(size);
    f.read(reinterpret_cast<char*>(model.w1.data()), size * sizeof(float));

    f.read(reinterpret_cast<char*>(&size), sizeof(int));
    model.b1.resize(size);
    f.read(reinterpret_cast<char*>(model.b1.data()), size * sizeof(float));

    f.read(reinterpret_cast<char*>(&size), sizeof(int));
    model.w2.resize(size);
    f.read(reinterpret_cast<char*>(model.w2.data()), size * sizeof(float));

    f.read(reinterpret_cast<char*>(&size), sizeof(int));
    model.b2.resize(size);
    f.read(reinterpret_cast<char*>(model.b2.data()), size * sizeof(float));

    f.close();
    return model;
}

/* Simple inference engine */
class InferenceEngine {
public:
    InferenceEngine(const SerializedModel& model)
        : model_(model) {}

    std::vector<float> predict(const std::vector<float>& input) {
        /* Layer 1: z1 = W1*x + b1 */
        int h1 = model_.b1.size();  /* 8 */
        int in = input.size();       /* 4 */

        std::vector<float> z1(h1);
        for (int i = 0; i < h1; i++) {
            z1[i] = model_.b1[i];
            for (int j = 0; j < in; j++) {
                z1[i] += model_.w1[i * in + j] * input[j];
            }
            /* ReLU */
            if (z1[i] < 0) z1[i] = 0;
        }

        /* Layer 2: z2 = W2*a1 + b2 */
        int out = model_.b2.size();  /* 3 */
        std::vector<float> z2(out);
        for (int i = 0; i < out; i++) {
            z2[i] = model_.b2[i];
            for (int j = 0; j < h1; j++) {
                z2[i] += model_.w2[i * h1 + j] * z1[j];
            }
        }

        /* Softmax */
        float max_val = *std::max_element(z2.begin(), z2.end());
        float sum = 0;
        for (float& v : z2) {
            v = std::exp(v - max_val);
            sum += v;
        }
        for (float& v : z2) v /= sum;

        return z2;
    }

private:
    SerializedModel model_;
};

/* =========================================================================
 * Demo
 * =========================================================================
 */

void demo_cpp_ml() {
    std::cout << "=== BAGIAN 1: C++ Matrix & Tensor ===\n\n";

    ml::Matrix A(2, 3);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 3; j++)
            A.at(i, j) = i * 3 + j + 1;

    ml::Matrix B(3, 2);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 2; j++)
            B.at(i, j) = i * 2 + j + 7;

    A.print("A");
    B.print("B");

    auto C = A.matmul(B);
    C.print("A * B");

    std::cout << "\n";

    /* Tensor demo */
    auto t = ml::Tensor::randn({2, 3, 4});
    t.print("Random Tensor");

    std::cout << "\n=== BAGIAN 2: Model Save/Load & Inference ===\n\n";

    /* Create a "trained" model (random weights for demo) */
    SerializedModel model;
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    model.w1.resize(32);
    model.b1.resize(8);
    model.w2.resize(24);
    model.b2.resize(3);

    for (float& v : model.w1) v = dist(gen);
    for (float& v : model.b1) v = dist(gen);
    for (float& v : model.w2) v = dist(gen);
    for (float& v : model.b2) v = dist(gen);

    /* Save model */
    std::string model_path = "/tmp/demo_model.bin";
    save_model(model_path, model);

    /* Load model */
    auto loaded = load_model(model_path);
    std::cout << "Model loaded: w1=" << loaded.w1.size()
              << ", b1=" << loaded.b1.size()
              << ", w2=" << loaded.w2.size()
              << ", b2=" << loaded.b2.size() << "\n\n";

    /* Inference */
    InferenceEngine engine(loaded);

    std::vector<std::vector<float>> test_inputs = {
        {5.1f, 3.5f, 1.4f, 0.2f},   /* iris setosa-like */
        {7.0f, 3.2f, 4.7f, 1.4f},   /* iris versicolor-like */
        {6.3f, 3.3f, 6.0f, 2.5f},   /* iris virginica-like */
    };
    const char* classes[] = {"Setosa", "Versicolor", "Virginica"};

    std::cout << "Inference results:\n";
    for (size_t i = 0; i < test_inputs.size(); i++) {
        auto probs = engine.predict(test_inputs[i]);
        int pred = std::max_element(probs.begin(), probs.end()) - probs.begin();
        printf("  Input [%.1f, %.1f, %.1f, %.1f] -> %s (probs: [%.2f, %.2f, %.2f])\n",
               test_inputs[i][0], test_inputs[i][1],
               test_inputs[i][2], test_inputs[i][3],
               classes[pred], probs[0], probs[1], probs[2]);
    }

    /* Benchmark inference */
    std::cout << "\n=== Inference Benchmark ===\n";
    int n_iterations = 100000;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_iterations; i++) {
        engine.predict(test_inputs[0]);
    }
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    printf("  %d iterations in %.4f sec\n", n_iterations, elapsed);
    printf("  %.0f inferences/sec\n", n_iterations / elapsed);
    printf("  %.2f us per inference\n\n", elapsed / n_iterations * 1e6);

    std::cout << "=== ONNX Runtime Integration Guide ===\n\n";
    std::cout << "Untuk menggunakan ONNX Runtime di production:\n\n";
    std::cout << "1. Install ONNX Runtime:\n";
    std::cout << "   # Download dari https://github.com/microsoft/onnxruntime\n";
    std::cout << "   # Atau: pip install onnxruntime (Python wrapper)\n\n";
    std::cout << "2. Export model dari Python:\n";
    std::cout << "   torch.onnx.export(model, dummy_input, 'model.onnx')\n\n";
    std::cout << "3. Load di C++:\n";
    std::cout << "   Ort::Session session(env, \"model.onnx\", session_options);\n";
    std::cout << "   auto results = session.Run(...);\n\n";
    std::cout << "4. Compile:\n";
    std::cout << "   g++ -I/path/to/onnxruntime/include \\\n";
    std::cout << "       -L/path/to/onnxruntime/lib \\\n";
    std::cout << "       -lonnxruntime -o inference inference.cpp\n\n";
}

int main() {
    std::cout << "============================================================\n";
    std::cout << "  FASE 7: ML Libraries Integration (C++)\n";
    std::cout << "============================================================\n\n";

    demo_cpp_ml();

    std::cout << "============================================================\n";
    std::cout << "  FASE 7 SELESAI\n";
    std::cout << "============================================================\n";
    std::cout << "Next: ../08-production/01_inference_server.cpp\n";

    return 0;
}

/*
 * =============================================================================
 * EXERCISE
 * =============================================================================
 *
 * Exercise 1: Implement quantization: convert model weights dari float32
 *             ke int8. Implement quantized inference dan bandingkan:
 *             - Accuracy drop
 *             - Speed improvement
 *             - Memory reduction
 *
 * Exercise 2: Implement model serialization yang lebih robust:
 *             - Header dengan magic number dan version
 *             - Layer descriptions (type, sizes)
 *             - Checksum untuk verify integrity
 *             - Support untuk multiple layer types
 *
 * Exercise 3: Install ONNX Runtime dan buat program yang:
 *             a. Load model ONNX (export dari Python)
 *             b. Run inference pada batch of inputs
 *             c. Benchmark throughput (inferences/second)
 *
 * Exercise 4: Implement batched inference: process multiple inputs
 *             sekaligus (vectorized). Bandingkan throughput single vs batch.
 *
 * =============================================================================
 * CHALLENGE: Build sebuah CLI inference tool:
 *            1. Load model dari file (format binary atau ONNX)
 *            2. Accept input dari stdin (CSV format)
 *            3. Output predictions ke stdout
 *            4. Support multiple model formats
 *            5. Benchmark mode: report latency percentiles (p50, p95, p99)
 *
 *            Ini mirip dengan bagaimana inference servers
 *            bekerja di production.
 * =============================================================================
 */
