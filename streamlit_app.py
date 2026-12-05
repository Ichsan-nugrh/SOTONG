import streamlit as st
import os
import uuid
import matplotlib.pyplot as plt
from openai import OpenAI

# Import semua fungsi dari file utils.py
import utils

# 1. KONFIGURASI HALAMAN & CSS
st.set_page_config(page_title="SOTONG AI", layout="centered")
st.markdown("""
    <style>
    .block-container { max-width: 800px; padding-top: 2rem; }
    #MainMenu {visibility: hidden;}
    .stDeployButton {display: none;}
    footer { visibility: hidden; }
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #888; border-radius: 4px; }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 SOTONG AI")
st.subheader("Sistem Observasi Tumor Otak dan Neural Geometri")
st.info("ℹ️ DISCLAIMER : SOTONG adalah proyek akademis, bukan alat diagnosis resmi")

# 2. INISIALISASI DATABASE & API
utils.init_db()

PRIMARY_MODEL = "openai/gpt-oss-120b" 
VISION_MODEL = "qwen/qwen3.8-27b" 

@st.cache_resource
def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY tidak ditemukan!")
        st.stop()
    return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)

client = get_groq_client()
cls_models, model_seg, class_names, device = utils.load_models()

# 3. SIDEBAR
with st.sidebar:
    st.header("⚙️ Menu SOTONG")
    uploaded_file = st.file_uploader("Unggah Citra MRI", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        analyze_btn = st.button("🔍 Analisis Gambar", use_container_width=True)
        
    st.divider()
    if st.button("🗑️ Mulai Obrolan Baru", use_container_width=True):
        if "session_id" in st.query_params:
            utils.clear_messages(st.query_params["session_id"])
        st.query_params.clear()
        st.session_state.clear()
        st.rerun()

# 4. MANAJEMEN SESI CHAT
if "session_id" not in st.query_params:
    st.query_params["session_id"] = str(uuid.uuid4())
current_session_id = st.query_params["session_id"]

if "messages" not in st.session_state:
    db_messages = utils.load_messages(current_session_id)
    if not db_messages:
        st.session_state.messages = [{"role": "assistant", "content": "Halo! Saya SOTONG. Silakan unggah gambar MRI melalui menu di kiri, lalu klik 'Analisis Gambar'."}]
    else:
        st.session_state.messages = db_messages

# 5. LOGIKA ANALISIS GAMBAR & AUTO-EXPLAIN
if uploaded_file is not None and 'analyze_btn' in locals() and analyze_btn:
    # Tampilkan pesan user (seolah-olah user mengirim gambar)
    with st.chat_message("user"):
        st.write("Tolong analisis gambar MRI ini.")
        st.image(uploaded_file, width=200)
    
    st.session_state.messages.append({"role": "user", "content": "Tolong analisis gambar MRI ini."})
    utils.save_message(current_session_id, "user", "Tolong analisis gambar MRI ini.")

    # Proses Prediksi
    with st.chat_message("assistant"):
        with st.spinner("Membaca gambar dan menganalisis jaringan otak..."):
            try:
                # PREDIKSI MENGGUNAKAN MODEL DEEP LEARNING
                label, conf, img_orig, img_overlay = utils.predict_image(uploaded_file, cls_models, model_seg, class_names, device)                
                # Hitung luas tumor
                tumor_area_mm2 = utils.calculate_tumor_area(img_overlay[:, :, 0], img_orig.shape) 

                # Cek Threshold Keyakinan
                if label == "Tidak Diketahui":
                    msg = f"❌ Sistem tidak yakin ini citra MRI (Keyakinan: {conf*100:.1f}%). Silakan unggah gambar MRI dengan kualitas lebih baik."
                    st.session_state.messages.append({"role": "assistant", "content": msg})
                    utils.save_message(current_session_id, "assistant", msg)
                    st.rerun() 
                    
                else:
                    # JIKA VALID, TAMPILKAN HASIL & MINTA PENJELASAN AI
                    st.session_state['ml_result'] = {"label": label, "confidence": conf}
                    
                    # Buat gambar Matplotlib
                    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
                    axes[0].imshow(img_orig, cmap='gray'); axes[0].set_title('MRI Original'); axes[0].axis('off')
                    axes[1].imshow(img_overlay); axes[1].set_title('Segmentasi Tumor'); axes[1].axis('off')
                    
                    # Tampilkan di UI
                    st.pyplot(fig)
                    
                    # TAMPILKAN HASIL KLASIFIKASI DAN LUAS TUMOR DI UI
                    st.markdown(f"**Hasil Klasifikasi:** {label} ({conf*100:.1f}%)")
                    st.markdown(f"**Estimasi Luas Area Tumor:** ± {tumor_area_mm2} mm²")
                                        
                    # Minta penjelasan ke LLM
                    hasil_analisis = f"Hasil klasifikasi: {label} ({conf*100:.1f}%) dengan estimasi luas area {tumor_area_mm2} mm²."
                    system_context = utils.load_prompt("chat_system.txt", hasil_analisis=hasil_analisis)
                    auto_prompt = "Tolong jelaskan secara detail hasil klasifikasi ini, kaitkan dengan area tumor yang terlihat pada segmentasi (warna merah), dan jelaskan arti dari estimasi luas area tersebut."

                    bot_reply = st.write_stream(utils.get_chat_response(
                        client, PRIMARY_MODEL, system_context, 
                        [{"role": "user", "content": auto_prompt}]
                    ))
                    
                    # Simpan gambar dan teks ke database
                    img_base64 = utils.fig_to_base64(fig)
                    final_msg = f"![segmentasi](data:image/png;base64,{img_base64})\n\n**Hasil Klasifikasi:** {label} ({conf*100:.1f}%)\n\n **Estimasi Luas Area Tumor:** ± {tumor_area_mm2} mm²\n\n{bot_reply}"
                    
                    st.session_state.messages.append({"role": "assistant", "content": final_msg})
                    utils.save_message(current_session_id, "assistant", final_msg)
                    st.rerun()

            except Exception as e:
                st.error(f"Gagal memproses gambar: {e}")

# 6. RENDER CHAT HISTORY
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 7. INPUT CHAT MANUAL
if prompt := st.chat_input("Tanya apa saja tentang hasil MRI..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    utils.save_message(current_session_id, "user", prompt)
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("SOTONG sedang berpikir..."):
            ml_result = st.session_state.get('ml_result', None)
            hasil_analisis = f"Hasil klasifikasi: {ml_result['label']} ({ml_result['confidence']*100:.1f}%)" if ml_result else "Pengguna belum melakukan analisis gambar."
            system_context = utils.load_prompt("chat_system.txt", hasil_analisis=hasil_analisis)

            try:
                bot_reply = st.write_stream(utils.get_chat_response(client, PRIMARY_MODEL, system_context, st.session_state.messages[-10:]))
                st.session_state.messages.append({"role": "assistant", "content": bot_reply})
                utils.save_message(current_session_id, "assistant", bot_reply)
            except Exception as e:
                st.error(f"Gagal menghubungi AI: {e}")