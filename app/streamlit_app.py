import os
import random

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Rock-Paper-Scissors AI", page_icon="✊", layout="centered")
st.title("✊✋✌️ Rock-Paper-Scissors Classifier")

try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    if health.get("model_loaded"):
        st.success(f"Terhubung ke API (`{health['model_uri']}` aktif)")
    else:
        st.warning("API aktif, tetapi model `@champion` belum dimuat di MLflow Registry.")
except requests.RequestException:
    st.error(f"Tidak dapat terhubung ke API di `{API_URL}`.")

tab1, tab2 = st.tabs(["📁 Upload Gambar", "📷 Kamera Snapshot"])
img_bytes = None
filename = "upload.png"

with tab1:
    uploaded = st.file_uploader("Pilih gambar tangan (rock/paper/scissors)", type=["png", "jpg", "jpeg"])
    if uploaded:
        img_bytes = uploaded.getvalue()
        filename = uploaded.name
        st.image(img_bytes, caption="Gambar terunggah", width=250)

with tab2:
    cam_img = st.camera_input("Ambil foto pose tangan")
    if cam_img:
        img_bytes = cam_img.getvalue()
        filename = "camera.jpg"

if img_bytes and st.button("Prediksi & Main!", type="primary"):
    with st.spinner("Mengirim gambar ke FastAPI..."):
        res = requests.post(
            f"{API_URL}/predict",
            files={"file": (filename, img_bytes, "image/png")},
            timeout=10,
        )

    if res.status_code == 200:
        data = res.json()
        user_move = data["predicted_class"]
        bot_move = random.choice(["rock", "paper", "scissors"])

        st.subheader(f"Prediksi Kamu: **{user_move.upper()}** ({data['confidence'] * 100:.1f}%)")
        st.write(f"Pilihan Bot: **{bot_move.upper()}**")

        if user_move == bot_move:
            st.info("🤝 Hasil: **SERI!**")
        elif (
            (user_move == "rock" and bot_move == "scissors")
            or (user_move == "paper" and bot_move == "rock")
            or (user_move == "scissors" and bot_move == "paper")
        ):
            st.success("🎉 Hasil: **KAMU MENANG!**")
        else:
            st.error("🤖 Hasil: **BOT MENANG!**")

        st.bar_chart(data["probabilities"])
    else:
        st.error(f"Gagal memprediksi ({res.status_code}): {res.text}")
