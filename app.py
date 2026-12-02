"""
AnomalyLens+ — Streamlit Demo App
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import cv2
import json
import os
import re
import time
from dotenv import load_dotenv
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from datetime import datetime

from gradcam_utils import GradCAM
from rag_utils import retrieve, build_report, kb_size, make_llm_client

# ── Environment / API key ─────────────────────────────────────────────────────
load_dotenv()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").strip()  # Ollama
LLM_MODEL    = os.getenv("LLM_MODEL", "llama3.1:8b").strip()
LLM_API_KEY  = os.getenv("LLM_API_KEY", "ollama").strip()


@st.cache_resource(ttl=60)
def get_llm_client():
    """Local OpenAI-compatible LLM (Ollama). None if unreachable; re-checked every 60 s."""
    return make_llm_client(LLM_BASE_URL, LLM_API_KEY)


API_KEY_READY = get_llm_client() is not None   # name kept: "is the LLM usable?"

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
    #MainMenu, footer { visibility: hidden; }
    .block-container { padding-top: 1.4rem; max-width: 1400px; }

    /* Hero header */
    .hero-badge {
        display: inline-flex; align-items: center; gap: .4rem;
        background: rgba(59,130,246,.12); border: 1px solid rgba(59,130,246,.35);
        color: #7EB8FF; font-size: .7rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase;
        padding: .28rem .85rem; border-radius: 999px;
    }
    .hero-title {
        font-size: 2.6rem; font-weight: 800; line-height: 1.1;
        margin: .45rem 0 0;
        background: linear-gradient(90deg, #60A5FA, #34D399);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-sub { color: #94A3B8; font-size: .95rem; margin-top: .35rem; }
    .hero-sub b { color: #CBD5E1; font-weight: 600; }

    /* Panels & cards */
    .cap {
        font-size: .72rem; font-weight: 700; letter-spacing: .12em;
        text-transform: uppercase; color: #93C5FD; margin-bottom: .45rem;
    }
    [data-testid="stImage"] img, [data-testid="stImage"] {
        border-radius: 14px; overflow: hidden;
        border: 1px solid rgba(148,163,184,.18);
        box-shadow: 0 10px 30px rgba(0,0,0,.35);
    }

    /* Verdict banners */
    .verdict {
        display: flex; align-items: center; gap: .9rem;
        border-radius: 14px; padding: .95rem 1.15rem;
        border: 1px solid; margin-bottom: .9rem;
    }
    .v-icon { font-size: 1.9rem; line-height: 1; }
    .v-main { font-size: 1.25rem; font-weight: 800; color: #F1F5F9; }
    .v-sub  { font-size: .7rem; letter-spacing: .16em; font-weight: 700; color: #94A3B8; margin-top: .1rem; }
    .verdict-pass { background: rgba(34,197,94,.10);  border-color: rgba(34,197,94,.45); }
    .verdict-pass .v-icon, .verdict-pass .v-sub { color: #86EFAC; }
    .verdict-high { background: rgba(239,68,68,.10);  border-color: rgba(239,68,68,.5); }
    .verdict-high .v-icon, .verdict-high .v-sub { color: #FCA5A5; }
    .verdict-med  { background: rgba(249,115,22,.10); border-color: rgba(249,115,22,.5); }
    .verdict-med .v-icon, .verdict-med .v-sub { color: #FDBA74; }
    .verdict-low  { background: rgba(234,179,8,.10);  border-color: rgba(234,179,8,.5); }
    .verdict-low .v-icon, .verdict-low .v-sub { color: #FDE68A; }

    /* Metrics */
    [data-testid="stMetric"] {
        background: linear-gradient(180deg, #111B2E, #0D1526);
        border: 1px solid rgba(148,163,184,.14);
        border-radius: 12px; padding: .7rem .9rem;
    }
    [data-testid="stMetricLabel"] p {
        color: #94A3B8 !important; font-size: .68rem;
        letter-spacing: .08em; text-transform: uppercase;
    }
    [data-testid="stMetricValue"] { color: #F1F5F9; font-weight: 700; }

    /* Confidence bar */
    .cbar-label {
        display: flex; justify-content: space-between;
        font-size: .72rem; color: #94A3B8; margin-bottom: .35rem;
        letter-spacing: .06em; text-transform: uppercase; font-weight: 600;
    }
    .cbar {
        background: #1B2740; border-radius: 999px; height: 10px;
        overflow: hidden; border: 1px solid rgba(148,163,184,.15);
    }
    .cbar > div { height: 100%; border-radius: 999px; transition: width .4s ease; }

    /* Buttons → pill style */
    div[data-testid="stButton"] > button {
        border-radius: 999px; border: 1px solid rgba(148,163,184,.22);
        background: linear-gradient(180deg, #141F36, #101828);
        color: #CBD5E1; font-weight: 600; font-size: .85rem;
        transition: all .15s ease;
    }
    div[data-testid="stButton"] > button:hover {
        border-color: #3B82F6; color: #fff; transform: translateY(-1px);
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(90deg, #2563EB, #059669);
        border: none; color: #fff;
    }

    /* Uploader dropzone */
    [data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(180deg, #111B2E, #0D1526);
        border: 1.6px dashed rgba(59,130,246,.4); border-radius: 16px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0A1120;
        border-right: 1px solid rgba(148,163,184,.12);
    }
    .side-card {
        background: linear-gradient(180deg, #111B2E, #0D1526);
        border: 1px solid rgba(148,163,184,.14);
        border-radius: 14px; padding: .85rem 1rem; margin-bottom: .4rem;
    }
    .side-card h4 {
        margin: 0 0 .55rem; font-size: .76rem; letter-spacing: .12em;
        text-transform: uppercase; color: #93C5FD;
    }
    .dot {
        display: inline-block; width: 8px; height: 8px;
        background: #22C55E; border-radius: 50%;
        box-shadow: 0 0 8px #22C55E; margin-right: .45rem;
    }
    .chip {
        display: inline-block; background: rgba(59,130,246,.12);
        border: 1px solid rgba(59,130,246,.3); color: #93C5FD;
        font-size: .71rem; font-weight: 600; border-radius: 999px;
        padding: .22rem .65rem; margin: 0 .25rem .35rem 0;
    }
    .chip-ok { background: rgba(34,197,94,.12); border-color: rgba(34,197,94,.35); color: #86EFAC; }
    .stats-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem; }
    .stat {
        background: linear-gradient(180deg, #111B2E, #0D1526);
        border: 1px solid rgba(148,163,184,.14); border-radius: 12px;
        text-align: center; padding: .6rem .2rem;
    }
    .stat-num { font-size: 1.25rem; font-weight: 800; color: #F1F5F9; }
    .stat-num.red { color: #F87171; }
    .stat-lbl {
        font-size: .6rem; letter-spacing: .08em;
        text-transform: uppercase; color: #8FA3BF; margin-top: .1rem;
    }

    /* Report card */
    .report-card {
        background: linear-gradient(180deg, #111B2E, #0D1526);
        border: 1px solid rgba(148,163,184,.14); border-radius: 16px;
        padding: 1rem 1.2rem;
    }
    .report-row {
        display: flex; gap: .85rem; padding: .6rem 0;
        border-bottom: 1px dashed rgba(148,163,184,.12);
    }
    .report-row:last-child { border-bottom: none; }
    .report-icon {
        flex-shrink: 0; width: 38px; height: 38px;
        display: flex; align-items: center; justify-content: center;
        background: rgba(59,130,246,.12);
        border: 1px solid rgba(59,130,246,.3);
        border-radius: 10px; font-size: 1.05rem;
    }
    .report-label {
        font-size: .66rem; font-weight: 700; letter-spacing: .14em;
        text-transform: uppercase; color: #93C5FD; margin-bottom: .15rem;
    }
    .report-text { color: #D7DEEA; font-size: .92rem; line-height: 1.65; }
    .src-chip {
        display: inline-block; font-size: .72rem; font-weight: 600;
        color: #94A3B8; background: rgba(148,163,184,.08);
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 999px; padding: .2rem .7rem; margin-left: .5rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Class metadata (5-class defect typing) ───────────────────────────────────
DEFECT_META = {
    "BENT":    {"icon": "🔧", "base": "HIGH",   "blurb": "structural deformation of the nut body"},
    "COLOR":   {"icon": "🎨", "base": "MEDIUM", "blurb": "surface discolouration / possible contamination"},
    "FLIP":    {"icon": "🔄", "base": "HIGH",   "blurb": "part presented in the wrong orientation"},
    "SCRATCH": {"icon": "💥", "base": "MEDIUM", "blurb": "surface scratch / tooling mark"},
}
SEV_ORDER = ["LOW", "MEDIUM", "HIGH"]
SEV_VCLS  = {"NORMAL": "pass", "HIGH": "high", "MEDIUM": "med", "LOW": "low"}
SEV_ICON  = {"NORMAL": "✅", "HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟡"}


# ── Load model + Grad-CAM ────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        with open("model_path.json") as f:
            model_path = json.load(f).get("model_path", "")
        if model_path and os.path.exists(model_path):
            return YOLO(model_path), Path(model_path).name, True
    except Exception:
        pass
    return YOLO("yolov8n-cls.pt"), "yolov8n-cls.pt", False


@st.cache_resource
def load_gradcam(_model_file):
    """Grad-CAM helper, keyed on the model filename so it rebuilds if the
    weights change. Returns None if the model has no usable conv layer."""
    try:
        imgsz = 256
        if os.path.exists("model_path.json"):
            imgsz = int(json.load(open("model_path.json")).get("imgsz", 256))
        return GradCAM(load_model()[0], imgsz=imgsz)
    except Exception:
        return None


model, model_file, trained_model = load_model()
gradcam = load_gradcam(model_file)


def compute_severity(class_name, confidence, conf_threshold):
    """Defect-type base severity, nudged by model confidence."""
    if class_name == "GOOD":
        return "NORMAL"
    base = DEFECT_META.get(class_name, {}).get("base", "MEDIUM")
    lvl = SEV_ORDER.index(base)
    if confidence >= conf_threshold and lvl < len(SEV_ORDER) - 1:
        lvl += 1                      # very confident -> escalate one level
    elif confidence < 0.65:
        lvl = 0                       # shaky call -> treat as low severity
    return SEV_ORDER[lvl]

# ── Helpers ───────────────────────────────────────────────────────────────────
def render_report_card(sections):
    rows = "".join(
        f'''
        <div class="report-row">
            <div class="report-icon">{icon}</div>
            <div><div class="report-label">{label}</div>
                 <div class="report-text">{body}</div></div>
        </div>'''
        for icon, label, body in sections
    )
    st.markdown(f'<div class="report-card">{rows}</div>',
                unsafe_allow_html=True)

def parse_llm_report(text):
    m = re.search(
        r"(?is)(?:\*\*)?\s*(?:\d[\.\)]\s*)?(?:\*\*)?summary(?:\*\*)?\s*[:\-]\s*(.+?)\s*"
        r"(?:\*\*)?\s*root\s*cause(?:\*\*)?\s*[:\-]\s*(.+?)\s*"
        r"(?:\*\*)?\s*(?:recommended\s+)?(?:corrective\s+)?action(?:\*\*)?\s*[:\-]\s*(.+)",
        text)
    if not m:
        return None
    clean = lambda s: s.strip().strip("*").strip()
    return {"summary": clean(m.group(1)),
            "cause":   clean(m.group(2)),
            "action":  clean(m.group(3))}

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "last_processed" not in st.session_state:
    st.session_state.last_processed = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    model_chip = (f"🧠 Trained · {model_file}" if trained_model
                  else "🧠 Pretrained fallback")
    _kb = kb_size()
    kb_chip = (f"📚 RAG · {_kb} cases" if _kb else "📚 RAG · not built")
    reasoning_chip = "🧠 LLM reasoning" if API_KEY_READY else "📄 Retrieval-only"
    st.markdown(f"""
    <div class='side-card'>
      <h4><span class='dot'></span>System Status</h4>
      <span class='chip {'chip-ok' if trained_model else ''}'>{model_chip}</span>
      <span class='chip'>⚡ Edge Ready · Grad-CAM</span>
      <span class='chip {'chip-ok' if _kb else ''}'>{kb_chip}</span>
      <span class='chip'>{reasoning_chip}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### ⚙️ Configuration")
    conf_threshold = st.slider("Confidence threshold", 0.5, 0.99, 0.85,
                               help="Defect predictions above this confidence are treated as HIGH severity")
    st.divider()

    st.markdown("#### 🔁 Inspector Queue")
    queue_count = sum(1 for h in st.session_state.history if h.get("flagged", False))
    if queue_count > 0:
        st.warning(f"⚠️ {queue_count} image(s) awaiting review")
    else:
        st.success("✅ Queue empty")
    st.divider()

    st.markdown("#### 📊 Session Stats")
    total = len(st.session_state.history)
    defects = sum(1 for h in st.session_state.history if h.get("prediction") == "DEFECT")
    rate = f"{defects/total:.0%}" if total else "—"
    st.markdown(f"""
    <div class='stats-grid'>
      <div class='stat'><div class='stat-num'>{total}</div><div class='stat-lbl'>Inspected</div></div>
      <div class='stat'><div class='stat-num red'>{defects}</div><div class='stat-lbl'>Defects</div></div>
      <div class='stat'><div class='stat-num'>{rate}</div><div class='stat-lbl'>Rate</div></div>
    </div>
    """, unsafe_allow_html=True)

# ── Main header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-badge'>⬡ Multimodal Edge AI · Visual Quality Inspection</div>
<div class='hero-title'>🔍 AnomalyLens+</div>
<div class='hero-sub'><b>YOLOv8</b> defect detection · <b>Local LLM</b> causal reports · Metal Nut Quality Control</div>
""", unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a metal nut product image",
    type=["jpg", "jpeg", "png"],
    help="Upload any product image — the AI will inspect it instantly"
)

# ── Demo images quick-select ──────────────────────────────────────────────────
st.markdown('<div class="cap">⚡ Or try a demo image</div>', unsafe_allow_html=True)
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
    if col.button(label, use_container_width=True) and os.path.exists(path):
        selected_demo = path

active_image_path = None
if selected_demo:
    active_image_path = selected_demo
elif uploaded:
    tmp_path = f"/tmp/anomalylens_upload_{int(time.time())}.png"
    Image.open(uploaded).save(tmp_path)
    active_image_path = tmp_path

# ── Process image ─────────────────────────────────────────────────────────────
if active_image_path and os.path.exists(active_image_path):

    img = Image.open(active_image_path).convert("RGB")
    img_arr = np.array(img)

    with st.spinner("🧠 Running YOLOv8 edge inference..."):
        start_t = time.perf_counter()
        results = model.predict(active_image_path, verbose=False)
        latency = (time.perf_counter() - start_t) * 1000
        result = results[0]

    probs      = result.probs
    top1_idx   = probs.top1
    confidence = float(probs.top1conf)
    class_name = result.names[top1_idx].upper()

    # full class ranking for the details panel
    prob_vec = probs.data.cpu().numpy()
    ranking  = sorted(
        ((result.names[i].upper(), float(prob_vec[i])) for i in range(len(prob_vec))),
        key=lambda kv: kv[1], reverse=True,
    )

    severity     = compute_severity(class_name, confidence, conf_threshold)
    verdict_cls  = SEV_VCLS[severity]
    severity_icon = SEV_ICON[severity]

    flagged = (class_name != "GOOD" and confidence < conf_threshold)

    new_image = active_image_path != st.session_state.last_processed
    if new_image:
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
        st.session_state.last_processed = active_image_path

    st.divider()

    col1, col2, col3 = st.columns([1, 1, 1.25])

    with col1:
        st.markdown('<div class="cap">📷 Original Image</div>', unsafe_allow_html=True)
        st.image(img, use_container_width=True)

    with col2:
        st.markdown('<div class="cap">🌡️ Grad-CAM Explainability</div>', unsafe_allow_html=True)
        cam_overlay = None
        if gradcam is not None:
            try:
                cam_overlay, _, _, _ = gradcam.run(img, class_idx=top1_idx)
            except Exception as e:
                st.caption(f"Grad-CAM unavailable: {str(e)[:60]}")
        if cam_overlay is not None:
            st.image(cam_overlay, use_container_width=True)
            st.caption(f"Model gradients for class “{class_name}” — warm regions "
                       f"are the pixels that drove the prediction.")
        else:
            st.image(img, use_container_width=True)
            st.caption("Grad-CAM unavailable for this model.")

    with col3:
        st.markdown('<div class="cap">📊 Detection Result</div>', unsafe_allow_html=True)
        st.markdown(
            f'''<div class="verdict verdict-{verdict_cls}">
                  <span class="v-icon">{severity_icon}</span>
                  <div><div class="v-main">{class_name}</div>
                       <div class="v-sub">{severity} SEVERITY</div></div>
                </div>''',
            unsafe_allow_html=True)

        if class_name != "GOOD":
            meta = DEFECT_META.get(class_name, {})
            st.caption(f"{meta.get('icon', '⚠️')} **{class_name.title()}** — "
                       f"{meta.get('blurb', 'surface anomaly')}")

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Confidence", f"{confidence:.1%}")
        mc2.metric("Latency", f"{latency:.0f} ms")
        mc3.metric("FPS (edge)", f"{1000/latency:.0f}")

        with st.expander("Per-class probabilities"):
            for cname, cval in ranking:
                st.markdown(
                    f'<div class="cbar-label"><span>{cname}</span>'
                    f'<span>{cval:.1%}</span></div>'
                    f'<div class="cbar"><div style="background:#3B82F6;'
                    f'width:{cval*100:.0f}%"></div></div>',
                    unsafe_allow_html=True)

        bar_col = {"pass": "#22C55E", "high": "#EF4444",
                   "med": "#F97316", "low": "#EAB308"}[verdict_cls]
        st.markdown("")
        st.markdown(
            f'<div class="cbar-label"><span>Model Confidence</span>'
            f'<span>{confidence:.1%}</span></div>'
            f'<div class="cbar"><div style="background:{bar_col};'
            f'width:{confidence*100:.0f}%"></div></div>',
            unsafe_allow_html=True)
        st.markdown("")

        if flagged:
            st.warning("⚠️ Low confidence — flagged for inspector review")
            fc1, fc2 = st.columns(2)
            if fc1.button("✅ Confirm Defect", use_container_width=True):
                st.session_state.history[-1]["feedback"] = "confirmed"
                st.success("Added to training queue!")
            if fc2.button("❌ Mark as Normal", use_container_width=True):
                st.session_state.history[-1]["feedback"] = "rejected"
                st.success("Marked normal!")

    # ── Retrieval + Causal-Reasoning Report (Phase 2 RAG) ────────────────────
    st.divider()

    if class_name == "GOOD":
        sections = [
            ("📋", "Summary",
             "No anomaly detected. Product meets quality standards."),
            ("🔍", "Assessment",
             "The metal nut passes visual inspection. Surface finish, "
             "geometry, and structural integrity appear normal."),
            ("✅", "Action",
             "Cleared for production. No corrective action required."),
        ]
        src = "📄 Template report"
    else:
        # 1) retrieve similar historical cases from the vector store
        observation = DEFECT_META.get(class_name, {}).get("blurb", "")
        with st.spinner("🔎 Retrieving similar cases from defect history..."):
            cases = retrieve(class_name.lower(), observation, k=3)

        if cases:
            st.markdown('<div class="cap">📚 Retrieved similar cases</div>',
                        unsafe_allow_html=True)
            for c in cases:
                st.markdown(
                    f"<div class='side-card' style='margin-bottom:.4rem'>"
                    f"<b>{c['defect_type'].title()}</b> · severity {c['severity']} · "
                    f"similarity {c['similarity']:.2f}<br>"
                    f"<span style='color:#94A3B8'>{c['description']}</span><br>"
                    f"<span style='color:#7EB8FF'>Cause:</span> {c['cause']}</div>",
                    unsafe_allow_html=True)

        # 2) causal reasoning grounded in those cases
        llm_client = get_llm_client()

        with st.spinner("🧠 Causal reasoning over retrieved evidence..."):
            sections, src = build_report(class_name.lower(), confidence, cases,
                                         llm_client=llm_client,
                                         llm_model=LLM_MODEL)

        if not API_KEY_READY:
            st.info(f"ℹ️ LLM server not reachable at {LLM_BASE_URL} — showing the retrieval-grounded report. "
                    "Start Ollama (`ollama serve`, `ollama pull " + LLM_MODEL + "`) for LLM reasoning.")

    st.markdown(f'### 📄 Inspection Report <span class="src-chip">{src}</span>',
                unsafe_allow_html=True)
    render_report_card(sections)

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
        st.session_state.last_processed = None
        st.rerun()
