# 🧠 Mental Health Hybrid AI System: Cost-Effective Clinical Triaging

Proyek ini adalah sistem triase klinis (skrinning awal) keluhan kesehatan mental menggunakan pendekatan **Hybrid AI Arsitektur**. Sistem ini dirancang untuk menyelesaikan tantangan nyata di industri kesehatan digital, yaitu mahalnya biaya operasional (*cost*) dan tingginya waktu tunggu (*latency*) jika mengandalkan LLM (seperti GPT atau Llama) untuk memproses setiap teks masukan dari pasien.

## 🚀 Solusi Arsitektur (Hybrid AI Pipeline)

Sistem ini membagi beban kerja menjadi dua tahapan cerdas:
1. **Skrinning Cepat (Model Lokal - Rp0):** Setiap keluhan pasien dianalisis terlebih dahulu menggunakan model Machine Learning Tradisional (**TF-IDF + Logistic Regression**) yang berjalan secara lokal di server. Model ini memprediksi tingkat urgensi (`Low`, `Medium`, `High`) dalam hitungan milidetik tanpa biaya API.
2. **Ekstraksi Mendalam (LLM Cloud API):** **HANYA** jika keluhan terdeteksi memiliki urgensi `Medium` atau `High`, sistem akan memicu **Groq API** untuk melakukan ekstraksi entitas klinis (gejala utama dan durasi) secara terstruktur (JSON). Default model saat ini adalah `openai/gpt-oss-20b`, pengganti resmi untuk `llama-3.1-8b-instant` yang sudah deprecated. Model bisa diganti lewat environment variable `GROQ_MODEL`. Kasus berkategori `Low` langsung diarahkan ke artikel mandiri, menghemat biaya API secara signifikan.

## 📁 Struktur Direktori Proyek

```text
mental-health-hybrid-ai/
│
├── data/
│   ├── Mental_Health_FAQ.csv                  # Dataset awal (Seed Data)
│   └── Mental_Health_Synthetic_Complaints.csv # Dataset hasil augmentasi LLM
│
├── models/
│   └── urgency_classifier_pipeline.pkl        # Artefak model ML Tradisional (.pkl)
│
├── app.py                                     # Aplikasi Utama Web Streamlit
├── requirements.txt                           # Daftar library dependency Python
└── README.md                                  # Dokumentasi proyek
