import os
import random
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Batu-Gunting-Kertas AI", page_icon="✊", layout="centered")
st.title("✊ ✋ ✌️ Permainan Batu-Gunting-Kertas")
st.caption("MLOps Kelompok 06 — Serving Model `@champion` via FastAPI")

try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    if health.get("model_loaded"):
        st.success(f"API Terhubung | Model aktif: `{health.get('model_uri')}`")
    else:
        st.warning("API aktif, tetapi model `@champion` belum dimuat di MLflow Registry.")
except Exception:
    st.error(f"Tidak dapat terhubung ke API di `{API_URL}`.")

input_mode = st.radio("Pilih metode input gambar tangan:", ["Upload Gambar", "Kamera (Snapshot)"], horizontal=True)

img_file = None
if input_mode == "Upload Gambar":
    img_file = st.file_uploader("Upload foto gestur tangan (rock / paper / scissors)", type=["jpg", "jpeg", "png"])
else:
    img_file = st.camera_input("Ambil foto gestur tanganmu")

BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
EMOJI = {"rock": "✊ Batu", "paper": "✋ Kertas", "scissors": "✌️ Gunting"}

if img_file is not None:
    st.image(img_file, caption="Gambar Input", width=250)

    if st.button("Mainkan & Prediksi!", type="primary"):
        with st.spinner("Mengirim gambar ke FastAPI..."):
            files = {"file": (img_file.name, img_file.getvalue(), img_file.type or "image/jpeg")}
            res = requests.post(f"{API_URL}/predict", files=files, timeout=10)

        if res.status_code == 200:
            data = res.json()
            user_move = data["predicted_class"]
            conf = data["confidence"]
            bot_move = random.choice(["rock", "paper", "scissors"])

            col1, col2 = st.columns(2)
            col1.metric("Prediksi Kamu", EMOJI[user_move], f"Confidence: {conf:.1%}")
            col2.metric("Pilihan Bot", EMOJI[bot_move])

            if user_move == bot_move:
                st.info("🤝 **Hasil: SERI!**")
            elif BEATS[user_move] == bot_move:
                st.balloons()
                st.success("🎉 **Hasil: KAMU MENANG!**")
            else:
                st.error("🤖 **Hasil: BOT MENANG!**")

            with st.expander("Detail Probabilitas"):
                st.json(data["probabilities"])
        else:
            st.error(f"Gagal memprediksi ({res.status_code}): {res.text}")
