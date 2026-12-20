"""Antarmuka Streamlit: ambil/unggah foto gestur, model menebak, komputer memilih, tampilkan pemenang.

Jalankan:  streamlit run ui/app.py        (variabel lingkungan API_URL, default http://localhost:8000)
"""
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from ui.client import ApiClient, ApiError
from ui.flow import process_photo
from ui.game import EMOJI, NAMES, RESULT_TEXT, new_score, update_score

st.set_page_config(page_title="Batu-Gunting-Kertas", page_icon="✌️", layout="centered")

API_URL = os.getenv("API_URL", "http://localhost:8000")
client = ApiClient(API_URL)

st.session_state.setdefault("score", new_score())
st.session_state.setdefault("history", [])
st.session_state.setdefault("last_digest", None)
st.session_state.setdefault("last", None)

# ---------------- sidebar: status model, skor, pengaturan ----------------
with st.sidebar:
    st.header("Model")
    try:
        info = client.health()
        st.success(f"{info['model_name']} v{info['model_version']} (@{info['model_alias']})")
    except ApiError as exc:
        info = None
        st.error(str(exc))
    if st.button("Muat ulang model", help="Ambil model yang ditunjuk alias champion"):
        try:
            client.reload()
            st.rerun()
        except ApiError as exc:
            st.error(str(exc))

    st.header("Skor")
    s = st.session_state["score"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Menang", s["win"])
    c2.metric("Kalah", s["lose"])
    c3.metric("Seri", s["draw"])
    if st.button("Reset skor"):
        st.session_state.update(score=new_score(), history=[], last_digest=None, last=None)
        st.rerun()

    min_conf = st.slider("Batas keyakinan model", 0.0, 1.0, 0.6, 0.05,
                         help="Di bawah batas ini ronde tidak dimainkan; ambil foto ulang.")

# ---------------- utama ----------------
st.title("✊ ✋ ✌️ Batu-Gunting-Kertas")
st.write("Tunjukkan gestur tanganmu. Model mengenali gesturnya, komputer memilih acak, lalu kita lihat siapa menang.")

if info is None:
    st.warning("Layanan model belum siap, jadi permainan belum bisa dimulai.")
    st.stop()

source = st.radio("Sumber foto", ["Kamera", "Unggah file"], horizontal=True)
photo = (st.camera_input("Ambil foto gestur (satu tangan, latar sederhana)")
         if source == "Kamera" else st.file_uploader("Pilih foto", type=["jpg", "jpeg", "png"]))

if photo is not None:
    image_bytes = photo.getvalue()
    digest = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state["last_digest"] != digest:  # tiap foto baru = satu ronde (rerun tidak mengocok ulang)
        try:
            outcome = process_photo(client, image_bytes, min_conf)
        except ApiError as exc:
            st.error(str(exc))
            st.stop()
        st.session_state["last_digest"], st.session_state["last"] = digest, outcome
        if outcome["status"] == "played":
            st.session_state["score"] = update_score(st.session_state["score"], outcome["result"])
            st.session_state["history"].append({
                "Kamu": NAMES[outcome["player"]], "Komputer": NAMES[outcome["computer"]],
                "Hasil": RESULT_TEXT[outcome["result"]],
                "Model": f"v{outcome['prediction']['model_version']}",
            })
            st.rerun()  # perbarui skor di sidebar

    outcome = st.session_state["last"]
    pred = outcome["prediction"]
    left, right = st.columns(2)
    with left:
        st.subheader("Kamu")
        st.image(image_bytes, use_container_width=True)
        st.write(f"Tebakan model: **{NAMES[pred['label']]}** {EMOJI[pred['label']]} "
                 f"({pred['confidence']:.0%})")
    if outcome["status"] == "low_confidence":
        right.warning(f"Model kurang yakin ({pred['confidence']:.0%} < {min_conf:.0%}). "
                      "Coba foto ulang: tangan lebih jelas, cahaya cukup, latar tidak ramai.")
    else:
        with right:
            st.subheader("Komputer")
            st.markdown(f"<div style='font-size:96px;text-align:center'>{EMOJI[outcome['computer']]}</div>",
                        unsafe_allow_html=True)
            st.write(f"Pilihan komputer: **{NAMES[outcome['computer']]}**")
        banner = {"win": st.success, "lose": st.error, "draw": st.info}[outcome["result"]]
        banner(RESULT_TEXT[outcome["result"]])
    with st.expander("Detail prediksi"):
        for label, p in sorted(pred["probabilities"].items(), key=lambda kv: -kv[1]):
            st.progress(float(p), text=f"{NAMES[label]}: {p:.1%}")
        st.caption(f"model v{pred['model_version']} · {pred['latency_ms']} ms · id {pred['request_id'][:8]}")

if st.session_state["history"]:
    st.subheader("Riwayat ronde")
    st.dataframe(list(reversed(st.session_state["history"])), use_container_width=True, hide_index=True)
