import streamlit as st
import joblib
import time
import json
import os
from groq import Groq

# Config halaman Streamlit
st.set_page_config(
    page_title="Hybrid AI: Clinical Triaging & Extraction",
    page_icon="🧠",
    layout="wide"
)

# Judul Aplikasi
st.title("🧠 Mental Health Hybrid AI System")
st.subheader("Advanced Data Science Portfolio Project: Cost-Effective Clinical Triaging")
st.markdown("---")

# Load Model Murid (ML Tradisional) secara Caching agar tidak reload setiap refresh
@st.cache_resource
def load_ml_model():
    return joblib.load('urgency_classifier_pipeline.pkl')

try:
    model_pipeline = load_ml_model()
except Exception as e:
    st.error(f"Gagal memuat model ML Tradisional (.pkl). Pastikan file berada di direktori yang sama. Error: {e}")
    st.stop()

# Inisialisasi Client Groq API secara aman
# Membaca dari Environment Variable local atau sistem rahasia hosting
api_key = os.environ.get("GROQ_API_KEY")
groq_client = Groq(api_key=api_key) if api_key else None

if not groq_client:
    st.sidebar.warning("⚠️ `GROQ_API_KEY` belum terpasang di Environment Variable komputer Anda. Fitur ekstraksi LLM akan dinonaktifkan.")

# Sidebar Informasi Teknis untuk Rekruter (Nilai Tambah Portofolio!)
with st.sidebar:
    st.header("🛠️ System Architecture")
    st.markdown("""
    Sistem ini menggunakan pendekatan **Hybrid AI** untuk optimasi biaya produksi:
    1. **Skrinning Awal (Triage):** Menggunakan model **TF-IDF + Logistic Regression** lokal yang ringan, cepat, dan gratis.
    2. **Analisis Mendalam:** Jika urgensi terdeteksi `Medium` atau `High`, sistem baru memanggil **Llama 3.1 8B via Groq API** untuk ekstraksi entitas klinis terstruktur.
    """)
    st.info("💡 Pro-Tip: Masukkan keluhan ringan (Low) untuk melihat penghematan biaya API, dan keluhan berat (High) untuk memicu ekstraksi cerdas LLM.")

# Layout Utama Web
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("📥 Input Keluhan Pasien")
    patient_input = st.text_area(
        "Ketik atau tempel teks keluhan/curhatan pasien di bawah ini:",
        placeholder="Contoh: Dok, saya sudah 3 hari ini cemas terus kalau mau tidur...",
        height=150
    )
    
    submit_button = st.button("Proses Keluhan", type="primary")

with col2:
    st.subheader("📊 Hasil Analisis Sistem")
    
    if submit_button and patient_input.strip():
        # Langkah 1: Prediksi Cepat ML Tradisional
        start_time = time.time()
        predicted_urgency = model_pipeline.predict([patient_input])[0]
        latency = time.time() - start_time
        
        # Tampilkan metrik kecepatan ML Lokal
        st.metric(label="Kecepatan Prediksi ML Lokal", value=f"{latency:.4f} detik")
        
        # Tampilkan badge Urgensi dengan warna representatif
        if predicted_urgency == 'Low':
            st.success(f"### Tingkat Urgensi: {predicted_urgency}")
            st.markdown("🎯 **Rekomendasi Tindakan:** Kasus bersifat umum/edukatif. Pasien dialihkan ke modul edukasi mandiri (Hemat biaya API 100%).")
        elif predicted_urgency == 'Medium':
            st.warning(f"### Tingkat Urgensi: {predicted_urgency}")
        else:
            st.error(f"### Tingkat Urgensi: {predicted_urgency}")
            
        # Langkah 2: Logika Pemicu LLM
        if predicted_urgency in ['Medium', 'High']:
            if groq_client:
                with st.spinner("🔄 Memicu LLM untuk ekstraksi gejala klinis terstruktur..."):
                    prompt = f"""
                    Bertindaklah sebagai Asisten Medis Psikiatri AI. Tugasmu adalah mengekstrak informasi klinis dari keluhan pasien berikut.
                    Teks Keluhan: "{patient_input}"
                    
                    Ekstrak informasi menjadi format JSON dengan key berikut:
                    1. "gejala_utama": (list gejala psikologis/fisik yang dirasakan)
                    2. "durasi": (jika disebutkan, jika tidak tulis "tidak disebutkan")
                    3. "rekomendasi_tindakan": (saran tindakan klinis awal singkat berdasarkan tingkat urgensi {predicted_urgency})
                    
                    Kembalikan output berupa RAW JSON saja, tanpa markdown, tanpa penjelasan tambahan.
                    """
                    
                    try:
                        response = groq_client.chat.completions.create(
                            model="llama-3.1-8b-instant",
                            messages=[{"role": "user", "content": prompt}],
                            response_format={"type": "json_object"},
                            temperature=0.2
                        )
                        
                        clinical_insights = json.loads(response.choices[0].message.content)
                        
                        st.markdown("---")
                        st.markdown("📋 **Hasil Ekstraksi Gejala Klinis (LLM Insight):**")
                        st.json(clinical_insights)
                        
                    except Exception as e:
                        st.error(f"Gagal memanggil Groq API: {e}")
            else:
                st.info("ℹ️ Ekstraksi LLM dilewati karena API Key tidak tersedia di environment variable.")
    elif submit_button:
        st.warning("Silakan masukkan teks keluhan terlebih dahulu.")