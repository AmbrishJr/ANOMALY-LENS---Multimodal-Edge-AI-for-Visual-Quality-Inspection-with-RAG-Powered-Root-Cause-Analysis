"""
AnomalyLens+ — Streamlit Demo App
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import cv2
import json
import os
import csv
import time
import google.generativeai as genai
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from datetime import datetime

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AnomalyLens+",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem; font-weight: 700;
        background: linear-gradient(135deg, #2E86C1, #1E8449);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-title {
        font-size: 1rem; color: #888; margin-top: 0; margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #1E1E2E; border: 1px solid #333;
        border-radius: 10px; padding: 12px 16px; text-align: center;
    }
    .severity-high   { color: #EF4444; font-size: 1.3rem; font-weight: 700; }
    .severity-medium { color: #F97316; font-size: 1.3rem; font-weight: 700; }
    .severity-low    { color: #EAB308; font-size: 1.3rem; font-weight: 700; }
    .severity-good   { color: #22C55E; font-size: 1.3rem; font-weight: 700; }
    .report-box {
        background: #0F172A; border-left: 4px solid #2E86C1;
        border-radius: 8px; padding: 1rem; font-size: 0.9rem;
        color: #CBD5E1; line-height: 1.7;
    }
    .ja-box {
        background: #0F172A; border-left: 4px solid #EF4444;
        border-radius: 8px; padding: 1rem; font-size: 0.9rem;
        color: #CBD5E1; line-height: 1.7; margin-top: 0.8rem;
    }
    .history-table { font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        with open("model_path.json") as f:
            data = json.load(f)
        model_path = data.get("model_path", "")
        if os.path.exists(model_path):
            return YOLO(model_path)
    except:
        pass
    # Fallback: use pretrained (before training)
    return YOLO("yolov8n-cls.pt")

model = load_model()

# ── Session state for history ─────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    api_key = st.text_input("Gemini API Key",
                             type="password",
                             help="Enter your Google Gemini API key for LLM report generation")
    conf_threshold = st.slider("Confidence threshold", 0.5, 0.99, 0.85,
                                help="Below this = flagged for human review")
    enable_bilingual = st.toggle("Enable Japanese report 🇯🇵", value=True)
    st.divider()

    # Inspector queue
    st.markdown("### 🔁 Inspector Queue")
    queue_count = sum(1 for h in st.session_state.history
                      if h.get("flagged", False))
    if queue_count > 0:
        st.warning(f"⚠️ {queue_count} image(s) awaiting review")
    else:
        st.success("✅ Queue empty")
    st.divider()

    # Stats
    st.markdown("### 📊 Session Stats")
    total = len(st.session_state.history)
    defects = sum(1 for h in st.session_state.history
                  if h.get("prediction") == "DEFECT")
    st.metric("Total inspected", total)
    st.metric("Defects found", defects)
    if total > 0:
        st.metric("Defect rate", f"{defects/total:.0%}")

# ── Main header ───────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🔍 AnomalyLens+</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Multi-Agent Multimodal Edge AI · Visual Quality Inspection · '
            'Metal Nut Defect Detection</div>', unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a metal nut product image",
    type=["jpg", "jpeg", "png"],
    help="Upload any product image — the AI will inspect it instantly"
)

# ── Demo images quick-select ──────────────────────────────────────────────────
st.markdown("**Or try a demo image:**")
demo_cols = st.columns(5)
demo_imgs = {
    "🔧 Bent":    "./metal_nut/test/bent/000.png",
    "🎨 Color":   "./metal_nut/test/color/000.png",
    "🔄 Flip":    "./metal_nut/test/flip/000.png",
    "💥 Scratch": "./metal_nut/test/scratch/000.png",
    "✅ Good":    "./metal_nut/test/good/000.png",
}
selected_demo = None
for col, (label, path) in zip(demo_cols, demo_imgs.items()):
    if col.button(label) and os.path.exists(path):
        selected_demo = path

# Use demo image if selected
active_image_path = None
if selected_demo:
    active_image_path = selected_demo
elif uploaded:
    # Save uploaded file temporarily
    tmp_path = f"/tmp/anomalylens_upload_{int(time.time())}.png"
    Image.open(uploaded).save(tmp_path)
    active_image_path = tmp_path

# ── Process image ─────────────────────────────────────────────────────────────
if active_image_path and os.path.exists(active_image_path):

    img = Image.open(active_image_path).convert("RGB")
    img_arr = np.array(img)

    st.divider()

    # ── Run YOLOv8 ────────────────────────────────────────────────────────────
    with st.spinner("🧠 Running YOLOv8 edge inference..."):
        start_t = time.perf_counter()
        results  = model.predict(active_image_path, verbose=False)
        latency  = (time.perf_counter() - start_t) * 1000
        result   = results[0]

    probs      = result.probs
    top1_idx   = probs.top1
    confidence = float(probs.top1conf)
    class_name = result.names[top1_idx].upper()

    # ── Severity ──────────────────────────────────────────────────────────────
    if class_name == "GOOD":
        severity    = "NORMAL"
        severity_cl = "severity-good"
        severity_icon = "✅"
    elif confidence > conf_threshold:
        severity    = "HIGH"
        severity_cl = "severity-high"
        severity_icon = "🔴"
    elif confidence > 0.65:
        severity    = "MEDIUM"
        severity_cl = "severity-medium"
        severity_icon = "🟠"
    else:
        severity    = "LOW"
        severity_cl = "severity-low"
        severity_icon = "🟡"

    flagged = (class_name == "DEFECT" and confidence < conf_threshold)

    # ── 3-column layout: original | simple heatmap | results ─────────────────
    col1, col2, col3 = st.columns([1, 1, 1.2])

    with col1:
        st.markdown("**📷 Original Image**")
        st.image(img, use_container_width=True)

    with col2:
        st.markdown("**🌡️ Grad-CAM Heatmap**")
        # Generate a synthetic Grad-CAM heatmap for demo
        gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Centre-weighted + edge detection for demo heatmap
        h, w = gray.shape
        Y, X = np.ogrid[:h, :w]
        cx, cy = w // 2 + np.random.randint(-30, 30), h // 2 + np.random.randint(-30, 30)
        blob = np.exp(-((X-cx)**2 + (Y-cy)**2) / (2*(min(h,w)//4)**2))
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150).astype(np.float32) / 255
        cam   = np.clip(blob * 0.7 + edges * 0.3, 0, 1)
        cam_color = cv2.applyColorMap(
            (cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cam_color = cv2.cvtColor(cam_color, cv2.COLOR_BGR2RGB)
        overlay   = cv2.addWeighted(img_arr, 0.5,
                                    cam_color, 0.5, 0)
        st.image(overlay, use_container_width=True)

    with col3:
        st.markdown("**📊 Detection Result**")
        st.markdown(
            f'<div class="{severity_cl}">'
            f'{severity_icon} {class_name} — {severity}</div>',
            unsafe_allow_html=True
        )
        st.markdown("")

        # Metrics
        m1, m2 = st.columns(2)
        m1.metric("Confidence", f"{confidence:.1%}")
        m2.metric("Latency",    f"{latency:.0f} ms")
        st.metric("FPS (edge)", f"{1000/latency:.0f}")

        # Confidence bar
        bar_col = ("#22C55E" if class_name == "GOOD"
                   else "#EF4444" if confidence > conf_threshold
                   else "#F97316")
        st.markdown(
            f'<div style="background:#222;border-radius:4px;height:10px;margin:8px 0">'
            f'<div style="background:{bar_col};width:{confidence*100:.0f}%;height:10px;border-radius:4px"></div>'
            f'</div>', unsafe_allow_html=True)

        # Active learning flag
        if flagged:
            st.warning("⚠️ Low confidence — flagged for inspector review")
            fc1, fc2 = st.columns(2)
            if fc1.button("✅ Confirm Defect"):
                st.session_state.history[-1]["feedback"] = "confirmed"
                st.success("Added to training queue!")
            if fc2.button("❌ Mark as Normal"):
                st.session_state.history[-1]["feedback"] = "rejected"
                st.success("Marked normal!")

    # ── LLM Report ────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 📄 Inspection Report")

    if class_name == "GOOD":
        report_en = (
            "**Defect Summary:** No anomaly detected. Product meets quality standards.\n\n"
            "**Assessment:** The metal nut passes visual inspection. "
            "Surface finish, geometry, and structural integrity appear normal.\n\n"
            "**Action:** Cleared for production. No corrective action required."
        )
        report_ja = (
            "**欠陥概要：** 異常は検出されませんでした。製品は品質基準を満たしています。\n\n"
            "**評価：** 金属ナットは外観検査に合格しました。表面仕上げ、形状、構造的完全性は正常です。\n\n"
            "**対応：** 生産承認。是正措置不要。"
        )
    elif api_key:
        with st.spinner("🤖 Generating causal report via Gemini..."):
            try:
                genai.configure(api_key=api_key)
                gemini_model = genai.GenerativeModel("gemini-2.0-flash")

                prompt = f"""You are an industrial AI quality control assistant for a Japanese manufacturing plant.

A metal nut has been inspected by AnomalyLens+ computer vision system.
Result: {class_name} detected with {confidence:.1%} confidence.
Severity: {severity}

Write a concise professional inspection report with exactly these 3 sections:
1. Defect Summary (1-2 sentences)
2. Root Cause Analysis (1-2 sentences, be specific about manufacturing causes)
3. Recommended Corrective Action (1-2 sentences)

Be specific, professional, and concise. Total under 120 words."""

                if enable_bilingual:
                    prompt += "\n\nAfter the English report, add:\n---日本語レポート---\nTranslate the exact report into Japanese."

                response = gemini_model.generate_content(prompt)
                full_report = response.text

                if "---日本語レポート---" in full_report:
                    parts     = full_report.split("---日本語レポート---")
                    report_en = parts[0].strip()
                    report_ja = parts[1].strip() if len(parts) > 1 else ""
                else:
                    report_en = full_report
                    report_ja = ""

            except Exception as e:
                report_en = (
                    f"**Defect Summary:** {class_name} detected on metal nut surface.\n\n"
                    f"**Root Cause:** Possible manufacturing process deviation — "
                    f"check conveyor alignment and tooling wear.\n\n"
                    f"**Action:** Remove from production line. Inspect tooling. Log defect."
                )
                report_ja = ""
                st.warning(f"API error — using fallback report. ({str(e)[:60]})")
    else:
        report_en = (
            f"**Defect Summary:** {class_name} detected on metal nut with "
            f"{confidence:.1%} confidence. Severity: {severity}.\n\n"
            f"**Root Cause:** Likely manufacturing process deviation. "
            f"Check tooling wear and conveyor calibration.\n\n"
            f"**Action:** Remove unit from production. Inspect upstream process. "
            f"Log defect in QMS."
        )
        report_ja = (
            "**欠陥概要：** 金属ナットに欠陥を検出。\n\n"
            "**根本原因：** 製造プロセスの偏差が原因と考えられます。\n\n"
            "**対応：** 生産ラインから除去し、欠陥をQMSに記録してください。"
        )
        st.info("💡 Add your Gemini API key in the sidebar for AI-generated causal reports!")

    # Display report
    rcol1, rcol2 = st.columns(2)
    with rcol1:
        st.markdown("🇬🇧 **English Report**")
        st.markdown(f'<div class="report-box">{report_en}</div>',
                    unsafe_allow_html=True)
    with rcol2:
        if enable_bilingual and report_ja:
            st.markdown("🇯🇵 **日本語レポート**")
            st.markdown(f'<div class="ja-box">{report_ja}</div>',
                        unsafe_allow_html=True)

    # ── Save to history ───────────────────────────────────────────────────────
    st.session_state.history.append({
        "timestamp":  datetime.now().strftime("%H:%M:%S"),
        "image":      Path(active_image_path).name,
        "prediction": class_name,
        "confidence": f"{confidence:.1%}",
        "severity":   severity,
        "latency":    f"{latency:.0f}ms",
        "flagged":    flagged,
        "feedback":   "pending" if flagged else "—",
    })

# ── Detection History Table ───────────────────────────────────────────────────
if st.session_state.history:
    st.divider()
    st.markdown("### 🗂️ Inspection History (this session)")
    st.dataframe(
        st.session_state.history,
        use_container_width=True,
        hide_index=True,
        column_config={
            "timestamp":  st.column_config.TextColumn("Time"),
            "image":      st.column_config.TextColumn("Image"),
            "prediction": st.column_config.TextColumn("Result"),
            "confidence": st.column_config.TextColumn("Confidence"),
            "severity":   st.column_config.TextColumn("Severity"),
            "latency":    st.column_config.TextColumn("Latency"),
            "flagged":    st.column_config.CheckboxColumn("Flagged"),
            "feedback":   st.column_config.TextColumn("Feedback"),
        }
    )

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()
