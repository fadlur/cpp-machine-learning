# Self-Assessment: Kapan Siap Apply Kerjaan ML?

## Target Role berdasarkan Background

```
Background kamu:
  S2 Teknik Elektro + Backend Developer + C/C++ ML Knowledge

         BUKAN apply sebagai:              TAPI apply sebagai:
  ┌─────────────────────────────┐  ┌──────────────────────────────────┐
  │ "ML Researcher"             │  │ "ML Engineer" (infrastructure)   │
  │ "Data Scientist"            │  │ "AI Platform Engineer"           │
  │ "AI Research Scientist"     │  │ "ML Systems Engineer"            │
  │                             │  │ "Edge AI / Embedded ML Engineer" │
  │ (butuh PhD + publications)  │  │ "MLOps Engineer"                 │
  └─────────────────────────────┘  └──────────────────────────────────┘
                                   ^ Ini sweet spot kamu
```

Role di kolom kanan **sangat dicari** dan **jarang ada kandidatnya**
karena kebanyakan orang ML tidak paham systems programming,
dan kebanyakan backend engineer tidak paham ML.
Kamu berada di irisan keduanya.

---

## Level Kesiapan

### Level 1: ML Engineer (Infrastructure/Deployment Side)

Paling cocok dengan background saat ini — backend + C/C++.
Siap apply kalau bisa jawab "ya" untuk semua ini:

- [ ] Bisa jelaskan perbedaan training vs inference tanpa googling
- [ ] Bisa deploy model (dari .onnx/.pt) ke production dengan latency requirement
- [ ] Paham mengapa inference di C++ lebih cepat dari Python (bukan cuma "karena compiled") — bisa jelaskan: memory layout, GIL, overhead interpreter, dll
- [ ] Bisa profiling dan optimize model inference (quantization, batching, caching)
- [ ] Bisa design ML pipeline: data ingestion -> preprocessing -> training -> serving
- [ ] Bisa baca paper/blog tentang model architecture dan paham garis besarnya

**Kurikulum yang harus selesai:** Fase 0-5 + Fase 7-8 dengan semua project.

### Level 2: ML/AI Developer (Full Stack ML)

Target evolusi dari backend dev.

Semua Level 1, PLUS:

- [ ] Implement linear regression, logistic regression, decision tree dari NOL dan bisa jelaskan SETIAP baris kodenya
- [ ] Paham gradient descent secara intuitif: "Kalau saya ubah learning rate jadi 10x, apa yang terjadi? Mengapa?"
- [ ] Bisa pilih model yang tepat untuk problem yang diberikan:
  - Tabular data -> kenapa tree-based biasanya menang?
  - Image -> kenapa CNN?
  - Sequence -> kenapa RNN/Transformer?
- [ ] Bisa evaluasi model dengan benar (bukan cuma accuracy):
  - Kapan pakai F1 vs AUC-ROC?
  - Apa itu data leakage dan bagaimana menghindarinya?
- [ ] Pernah train model end-to-end pada dataset REAL (bukan toy/iris)
- [ ] Bisa debug model yang performanya jelek:
  - Overfitting? Underfitting? Data issue?

**Kurikulum yang harus selesai:** Fase 0-6 lengkap.

### Level 3: AI/Research Engineer (Long-term Goal)

Semua Level 1-2, PLUS:

- [ ] Bisa baca dan implement paper ML dari nol
- [ ] Paham backpropagation secara matematis (bukan cuma chain rule)
- [ ] Bisa design neural network architecture untuk problem baru
- [ ] Kontribusi ke open source ML project (llama.cpp, ggml, onnxruntime, dll)

**Kurikulum yang harus selesai:** Semua fase + Final Project.

---

## Assessment Praktis: 4 Ujian untuk Diri Sendiri

Kerjakan ini **tanpa lihat materi, tanpa googling** setelah menyelesaikan kurikulum.

### Test 1: Whiteboard Test (30 menit)

Jelaskan ke "interviewer" (bisa teman atau rekam kamera):

1. Bagaimana gradient descent bekerja? Gambarkan.
2. Apa bedanya L1 vs L2 regularization? Kapan pakai masing-masing?
3. Jelaskan bias-variance tradeoff dengan contoh konkret.

**Lulus kalau:** bisa jelaskan tanpa jeda panjang, dengan analogi yang masuk akal.

### Test 2: Live Coding Test (2 jam)

Tanpa library ML, hanya dengan C dan math.h:

1. Implement logistic regression + gradient descent
2. Train pada dataset yang diberikan (CSV)
3. Hitung accuracy, precision, recall

**Lulus kalau:** code compile clean, training converge, metrics masuk akal.

### Test 3: System Design (1 jam)

Soal: "Design sistem ML untuk memprediksi anomali pada sensor IoT."

- Bagaimana data pipeline-nya?
- Model apa yang kamu pilih? Mengapa?
- Bagaimana deploy di edge device?
- Bagaimana handle model update?
- Latency requirement 10ms, bagaimana achieve?

**Lulus kalau:** bisa gambar arsitektur lengkap dan justify setiap keputusan.

### Test 4: Debug Test (1 jam)

Diberikan neural network yang "tidak belajar" (loss tidak turun).
Diagnosa dan fix masalahnya.

Kemungkinan issues:

- Learning rate terlalu besar/kecil
- Weight initialization salah
- Data tidak normalized
- Bug di backprop

**Lulus kalau:** bisa identifikasi root cause secara sistematis, bukan trial-and-error.

---

## Portfolio yang Membedakan

Setelah selesai kurikulum, kamu punya amunisi yang kebanyakan kandidat ML tidak punya:

1. **GitHub repo ini** — bukti kamu paham ML dari level byte
2. **Final Project** (inference engine di C++) — bukti kamu bisa production
3. **Benchmark comparison** Python vs C++ — bukti kamu paham tradeoff

Tiga artefak itu lebih kuat dari 100 sertifikat Coursera.

---

## Scoring

Hitung skor kamu secara jujur:

```
Level 1 checklist: ___ / 6
Level 2 checklist: ___ / 6
Level 3 checklist: ___ / 4

Test 1 (Whiteboard):    LULUS / BELUM
Test 2 (Live Coding):   LULUS / BELUM
Test 3 (System Design): LULUS / BELUM
Test 4 (Debug):         LULUS / BELUM
```

**Mulai apply kalau:**

- Level 1 = 6/6 dan lulus minimal Test 1 + Test 3 -> apply ML Engineer / MLOps
- Level 2 = 6/6 dan lulus semua test -> apply ML/AI Developer
- Level 3 = 4/4 -> apply AI/Research Engineer
