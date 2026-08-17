import streamlit as st
import joblib
import time
import json
import os
import pandas as pd
import numpy as np
from groq import Groq

# ==========================================
# 1. KONFIGURASI HALAMAN & STATE MANAGEMENT
# ==========================================
st.set_page_config(page_title="Pro Clinical AI Triaging", page_icon="🧠", layout="wide")

COST_PER_1M_PROMPT = 0.05
COST_PER_1M_COMPLETION = 0.08
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

if 'history' not in st.session_state:
    st.session_state.history = []
if 'stats' not in st.session_state:
    st.session_state.stats = {
        'total_requests': 0,
        'local_only': 0,
        'llm_called': 0,
        'actual_cost_usd': 0.0,
        'saved_cost_usd': 0.0,
        'total_prompt_tokens': 0,
        'total_comp_tokens': 0
    }

# ==========================================
# 2. LOAD MODEL & API
# ==========================================
@st.cache_resource
def load_ml_model():
    return joblib.load('models/urgency_classifier_pipeline.pkl')

try:
    model_pipeline = load_ml_model()
except Exception as e:
    st.error(f"Gagal memuat model. Error: {e}")
    st.stop()

api_key = os.environ.get("GROQ_API_KEY")
groq_client = Groq(api_key=api_key) if api_key else None

# ==========================================
# 3. FUNGSI EXPLAINABLE AI (XAI)
# ==========================================
def get_explainability(pipeline, text, predicted_class):
    tfidf_step = pipeline.named_steps['tfidf']
    clf_step = pipeline.named_steps['clf']
    vec = tfidf_step.transform([text])
    feature_names = tfidf_step.get_feature_names_out()
    class_idx = list(pipeline.classes_).index(predicted_class)
    coefs = clf_step.coef_[class_idx]
    non_zero_indices = vec.nonzero()[1]
    contributions = {feature_names[i]: (vec[0, i] * coefs[i]) for i in non_zero_indices}
    top_words = sorted(contributions.items(), key=lambda x: x[1], reverse=True)[:5]
    return top_words

# ==========================================
# 4. NAVIGASI SIDEBAR
# ==========================================
st.sidebar.title("🧠 Sistem Navigasi")
menu = st.sidebar.radio("Pilih Menu:", ["🩺 Clinical Triage", "📊 FinOps & Analytics", "⚙️ Model Evaluation"])

if not groq_client:
    st.sidebar.warning("⚠️ `GROQ_API_KEY` belum terpasang. Ekstraksi LLM nonaktif.")

st.sidebar.markdown("---")
st.sidebar.info("**Decision Engine Protocol:** \nRouting LLM akan aktif jika kriteria darurat terpenuhi, ATAU tingkat keyakinan (Confidence Score) ML lokal di bawah 75%.")

# ==========================================
# 5. HALAMAN UTAMA: CLINICAL TRIAGE
# ==========================================
if menu == "🩺 Clinical Triage":
    st.title("🩺 Clinical Triage & Hybrid AI")
    patient_input = st.text_area("Teks Keluhan/Anamnesis:", height=120)
    
    if st.button("Proses Analisis", type="primary"):
        if patient_input.strip():
            st.session_state.stats['total_requests'] += 1
            start_time = time.time()
            
            # 1. PREDIKSI ML LOKAL
            probabilities = model_pipeline.predict_proba([patient_input])[0]
            classes = model_pipeline.classes_
            raw_prediction = model_pipeline.predict([patient_input])[0]
            confidence_score = max(probabilities) * 100
            
            # 2. SAFETY LAYER (OVERRIDE)
            danger_keywords = ['bunuh diri', 'mati', 'akhiri hidup', 'menyakiti diri', 'lompat']
            is_emergency = any(word in patient_input.lower() for word in danger_keywords)
            
            predicted_urgency = 'High' if is_emergency else raw_prediction
            
            # 3. CONFIDENCE-BASED ROUTING ENGINE
            threshold_confidence = 75.0
            needs_llm = False
            routing_reason = ""
            
            if is_emergency:
                needs_llm, routing_reason = True, "Safety Override (Krisis Mutlak Terdeteksi)"
            elif predicted_urgency in ['Medium', 'High']:
                needs_llm, routing_reason = True, f"Kategori Urgensi {predicted_urgency}"
            elif confidence_score < threshold_confidence:
                needs_llm, routing_reason = True, f"Keyakinan Model Rendah ({confidence_score:.1f}% < {threshold_confidence}%)"
            else:
                needs_llm, routing_reason = False, f"Urgensi Low & Keyakinan Tinggi ({confidence_score:.1f}%)"
                
            latency = time.time() - start_time
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("🤖 Skrinning Model Lokal")
                st.metric("Kecepatan Inferensi", f"{latency:.4f} detik")
                
                st.markdown("**Distribusi Probabilitas Kelas:**")
                prob_df = pd.DataFrame({'Kelas': classes, 'Probabilitas': probabilities}).sort_values(by='Probabilitas', ascending=False)
                for _, row in prob_df.iterrows():
                    st.write(f"{row['Kelas']}: {row['Probabilitas']*100:.1f}%")
                    st.progress(float(row['Probabilitas']))
                
                st.markdown("---")
                st.markdown("**🔍 Explainable AI (Kontribusi Fitur):**")
                top_words = get_explainability(model_pipeline, patient_input, raw_prediction)
                if top_words:
                    tags = " ".join([f"`{w}` ({s:.2f})" for w, s in top_words])
                    st.markdown(tags)
                else:
                    st.write("Tidak ada fitur dominan.")

            with col2:
                st.subheader("⚡ Decision Engine & Analisis")
                
                with st.status(f"Routing Berdasarkan: {routing_reason}", expanded=True) as status:
                    if not needs_llm:
                        status.update(label="Proses Selesai: ML Lokal Saja", state="complete")
                        st.success("🎯 **Tingkat Urgensi: LOW**")
                        st.info("Kondisi ringan. Dialihkan ke modul self-care.")
                        
                        st.session_state.stats['local_only'] += 1
                        avg_p = (st.session_state.stats['total_prompt_tokens'] / max(1, st.session_state.stats['llm_called'])) if st.session_state.stats['llm_called'] > 0 else 250
                        avg_c = (st.session_state.stats['total_comp_tokens'] / max(1, st.session_state.stats['llm_called'])) if st.session_state.stats['llm_called'] > 0 else 150
                        saved = (avg_p / 1e6 * COST_PER_1M_PROMPT) + (avg_c / 1e6 * COST_PER_1M_COMPLETION)
                        st.session_state.stats['saved_cost_usd'] += saved
                        
                        report_data = None
                        
                    else:
                        st.write(f"Memicu Groq API ({GROQ_MODEL})...")
                        if is_emergency:
                            st.error("🚨 PROTOKOL KRISIS AKTIF!")
                            
                        prompt = f"""
                        Bertindaklah sebagai Psikiater Senior. Keluhan: "{patient_input}"
                        Urgensi Awal: {predicted_urgency}.
                        Kembalikan RAW JSON:
                        1. "ringkasan_kondisi"
                        2. "faktor_risiko" (list)
                        3. "tindak_lanjut" (list of dict: nama, deskripsi, prioritas)
                        """
                        try:
                            response = groq_client.chat.completions.create(
                                model=GROQ_MODEL,
                                messages=[{"role": "user", "content": prompt}],
                                response_format={"type": "json_object"},
                                temperature=0.1
                            )
                            usage = response.usage
                            st.session_state.stats['total_prompt_tokens'] += usage.prompt_tokens
                            st.session_state.stats['total_comp_tokens'] += usage.completion_tokens
                            actual_cost = (usage.prompt_tokens / 1e6 * COST_PER_1M_PROMPT) + (usage.completion_tokens / 1e6 * COST_PER_1M_COMPLETION)
                            st.session_state.stats['actual_cost_usd'] += actual_cost
                            st.session_state.stats['llm_called'] += 1
                            
                            report_data = json.loads(response.choices[0].message.content)
                            status.update(label="Proses Selesai: Hybrid AI Aktif", state="complete")
                            
                        except Exception as e:
                            status.update(label="Gagal Memanggil LLM", state="error")
                            st.error(f"API Error: {e}")
                            report_data = None

                if report_data:
                    st.markdown("### 📄 Laporan Klinis AI")
                    st.markdown(f"**Ringkasan:**\n{report_data.get('ringkasan_kondisi', '-')}")
                    
                    st.markdown("**Faktor Risiko:**")
                    for risiko in report_data.get('faktor_risiko', []):
                        st.markdown(f"- {risiko}")
                        
                    st.markdown("**Saran Tindak Lanjut:**")
                    tindak_lanjut = report_data.get('tindak_lanjut', [])
                    if isinstance(tindak_lanjut, list):
                        for item in tindak_lanjut:
                            if isinstance(item, dict):
                                nama = item.get('nama', 'Tindakan')
                                prioritas = item.get('prioritas', 'Normal')
                                prio_icon = "🔴" if str(prioritas).lower() == 'tinggi' else "🟡"
                                st.warning(f"{prio_icon} **{nama} ({prioritas})**\n\n{item.get('deskripsi', '')}")
                            else:
                                st.warning(f"• {item}")

            st.session_state.history.append({
                'waktu': pd.Timestamp.now().strftime("%H:%M:%S"),
                'keluhan': patient_input[:30] + "...",
                'prediksi': predicted_urgency,
                'confidence': f"{confidence_score:.1f}%",
                'routing': routing_reason
            })

# ==========================================
# 6. HALAMAN: FINOPS & ANALYTICS
# ==========================================
elif menu == "📊 FinOps & Analytics":
    st.title("📊 FinOps & Token Utilization Dashboard")
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trafik Analisis", st.session_state.stats['total_requests'])
    c2.metric("Diselesaikan ML Lokal", st.session_state.stats['local_only'])
    c3.metric("Diekskalasi ke LLM", st.session_state.stats['llm_called'])
    
    actual_cost = st.session_state.stats['actual_cost_usd']
    saved_cost = st.session_state.stats['saved_cost_usd']
    c4.metric("Biaya Dihemat (USD)", f"${saved_cost:.5f}", f"Biaya API Aktual: ${actual_cost:.5f}")
    
    st.markdown("---")
    st.subheader("📜 Log Keputusan Routing (Sesi Ini)")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)

# ==========================================
# 7. HALAMAN: MODEL EVALUATION (DYNAMIC LOAD)
# ==========================================
elif menu == "⚙️ Model Evaluation":
    st.title("⚙️ Comprehensive Model Evaluation")
    st.markdown("Metrik ditarik secara otomatis dari artefak hasil pelatihan `model_metadata.json`.")
    
    try:
        with open('models/model_metadata.json', 'r') as f:
            meta = json.load(f)
            
        metrics = meta['evaluation_metrics']
        dataset_info = meta['dataset_info']
        class_report = meta['classification_report']
        best_params = meta['best_parameters']
        
        # Tampilkan Metrik Utama
        c1, c2, c3 = st.columns(3)
        c1.metric("Akurasi (Accuracy)", f"{metrics['accuracy']*100:.2f}%")
        c2.metric("Macro F1-Score", f"{metrics['macro_f1_score']:.4f}")
        c3.metric("Cross-Val F1-Score", f"{metrics['cv_best_f1_score']:.4f}")
        
        st.markdown("---")
        
        col_rep, col_param = st.columns(2)
        with col_rep:
            st.subheader("Classification Report")
            # Konversi dictionary classification report ke DataFrame yang rapi
            report_df = pd.DataFrame(class_report).transpose()
            st.dataframe(report_df.style.format("{:.4f}").background_gradient(cmap='Blues'), use_container_width=True)
            
        with col_param:
            st.subheader("Informasi Pelatihan")
            st.write(f"**Waktu Pelatihan:** {meta['training_date']}")
            st.write(f"**Total Data:** {dataset_info['total_samples']} sampel")
            st.write("**Konfigurasi Parameter Terbaik (Grid Search):**")
            st.json(best_params)
            
        st.info(f"💡 **Catatan Data:** {dataset_info['data_source']}")
        
    except FileNotFoundError:
        st.error("⚠️ Berkas 'models/model_metadata.json' tidak ditemukan. Pastikan Anda telah menjalankan `train.py` versi MLOps yang baru.")
