import streamlit as st
import torch
import timm
import numpy as np
import cv2
import tempfile
import base64
import io
import os
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path
import mediapipe as mp
from google import genai
from google.genai import types as genai_types
from groq import Groq
import streamlit.components.v1 as components
from dotenv import load_dotenv
from streamlit_paste_button import paste_image_button
from feedback_system import setup_feedback_dirs, save_feedback, get_feedback_stats

load_dotenv(Path(__file__).resolve().parent / ".env")

st.set_page_config(page_title="Deepfake Detection System", page_icon="🧠", layout="centered")

BASE_DIR         = Path(__file__).resolve().parent
IMAGE_MODEL_PATH = BASE_DIR / "models" / "best_model_generalized.pth"
IMAGE_SIZE       = 224

# =========================
# STYLES
# =========================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ---- Header ---- */
.header-wrap { text-align: center; padding: 2rem 0 1.2rem 0; }
.title-text {
    font-size: 2.6rem; font-weight: 800; letter-spacing: -0.6px;
    margin-bottom: 0.4rem; color: var(--text-color, inherit);
}
.subtitle-text { font-size: 0.97rem; color: var(--text-color, #6b7280); opacity: 0.65; }

/* ---- Divider ---- */
.divider { border: none; border-top: 1px solid rgba(128,128,128,0.25); margin: 1.3rem 0; }

/* ---- Section label ---- */
.section-label {
    font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.1em; color: var(--text-color, #9ca3af); opacity: 0.55;
    margin-bottom: 0.5rem;
}

/* ---- Upload area ---- */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(128,128,128,0.35) !important;
    border-radius: 16px !important;
    padding: 1.8rem 1rem !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover { border-color: #6366f1 !important; }

/* ---- Preview ---- */
.preview-filename {
    font-size: 0.95rem; font-weight: 600; color: var(--text-color, inherit);
    margin-bottom: 0.2rem; word-break: break-all;
}
.preview-size { font-size: 0.78rem; color: var(--text-color, #9ca3af); opacity: 0.6; }

/* ---- Result banner (light mode) ---- */
.result-banner {
    border-radius: 14px; padding: 1.1rem 1.4rem;
    font-weight: 700; font-size: 1.15rem;
    margin-bottom: 1.2rem; letter-spacing: -0.2px;
}
.result-fake {
    background: linear-gradient(135deg, #fff1f2, #ffe4e6);
    border: 1.5px solid #fca5a5; color: #9f1239;
}
.result-real {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border: 1.5px solid #86efac; color: #14532d;
}
.result-uncertain {
    background: linear-gradient(135deg, #fefce8, #fef9c3);
    border: 1.5px solid #fde047; color: #713f12;
}

/* ---- Metric boxes ---- */
.metric-row { display: flex; gap: 0.75rem; margin: 0.5rem 0 0.2rem 0; }
.metric-box {
    flex: 1;
    background: var(--secondary-background-color, rgba(128,128,128,0.08));
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 12px; padding: 0.85rem 0.8rem; text-align: center;
}
.metric-label {
    font-size: 0.65rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--text-color, #9ca3af);
    opacity: 0.55; margin-bottom: 0.3rem;
}
.metric-value-red   { font-size: 1.6rem; font-weight: 800; color: #ef4444; line-height: 1.1; }
.metric-value-amber { font-size: 1.6rem; font-weight: 800; color: #f59e0b; line-height: 1.1; }
.metric-value-green { font-size: 1.6rem; font-weight: 800; color: #22c55e; line-height: 1.1; }

/* ---- Explanation box ---- */
.explanation-box {
    background: rgba(99,102,241,0.08); border-left: 4px solid #6366f1;
    border-radius: 0 12px 12px 0; padding: 1rem 1.2rem;
    font-size: 0.9rem; color: var(--text-color, inherit); line-height: 1.65;
    margin-top: 0.8rem;
}

/* ---- Primary button ---- */
div.stButton > button[kind="primary"] {
    background: #4f46e5; border: none; color: #fff;
    font-weight: 600; border-radius: 10px;
    padding: 0.55rem 1rem; transition: background 0.2s;
}
div.stButton > button[kind="primary"]:hover { background: #4338ca; color: #fff; }

/* ---- Feedback ---- */
.feedback-question {
    font-size: 0.9rem; font-weight: 600; color: var(--text-color, inherit); margin-bottom: 0.15rem;
}
.feedback-hint { font-size: 0.78rem; color: var(--text-color, #9ca3af); opacity: 0.6; margin-bottom: 0.6rem; }

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] > div { padding-top: 1.8rem; }
.sidebar-brand { font-size: 1.05rem; font-weight: 800; color: var(--text-color, inherit); margin-bottom: 0.15rem; }
.sidebar-tagline { font-size: 0.78rem; color: var(--text-color, #9ca3af); opacity: 0.6; margin-bottom: 1rem; }
.sidebar-section-title {
    font-size: 0.65rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.1em; color: var(--text-color, #9ca3af); opacity: 0.55;
    margin: 1rem 0 0.4rem 0;
}
.sidebar-pill-group { display: flex; flex-direction: column; gap: 0.3rem; margin-bottom: 0.4rem; }
.sidebar-pill {
    background: rgba(100,116,139,0.15); border-radius: 8px; padding: 0.35rem 0.65rem;
    font-size: 0.82rem; font-weight: 500; color: var(--text-color, inherit);
}
.sidebar-stat-row { display: flex; gap: 0.6rem; margin-bottom: 0.6rem; }
.sidebar-stat {
    flex: 1; background: rgba(100,116,139,0.15); border-radius: 10px;
    padding: 0.6rem 0.5rem; text-align: center;
}
.sidebar-stat-value { font-size: 1.1rem; font-weight: 800; color: #818cf8; }
.sidebar-stat-label {
    font-size: 0.65rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.07em; color: var(--text-color, #9ca3af); opacity: 0.55; margin-top: 0.15rem;
}
.sidebar-note { font-size: 0.75rem; color: var(--text-color, #9ca3af); opacity: 0.6; line-height: 1.5; margin-top: 0.6rem; }

/* ---- Dark mode result banner overrides (triggered by JS-set data-dark="1") ---- */
html[data-dark="1"] .result-fake {
    background: linear-gradient(135deg, #4c0519, #881337);
    border-color: #f43f5e; color: #fda4af;
}
html[data-dark="1"] .result-real {
    background: linear-gradient(135deg, #052e16, #14532d);
    border-color: #4ade80; color: #86efac;
}
html[data-dark="1"] .result-uncertain {
    background: linear-gradient(135deg, #422006, #713f12);
    border-color: #facc15; color: #fde68a;
}
</style>
""", unsafe_allow_html=True)

# =========================
# MODEL
# =========================
@st.cache_resource
def load_image_model():
    device = torch.device("cpu")
    model  = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(IMAGE_MODEL_PATH, map_location=device))
    model.eval()
    return model, device

model, device = load_image_model()
setup_feedback_dirs()

# =========================
# THEME DETECTOR
# Inject JS from an iframe (same origin) to detect Streamlit's dark mode
# and set data-dark="1" on <html> so our CSS banner overrides fire.
# =========================
components.html("""
<script>
(function() {
    function applyTheme() {
        try {
            var parentDoc = window.parent.document;
            var bg = window.parent.getComputedStyle(parentDoc.body).backgroundColor;
            var m = bg.match(/rgb\((\d+),\s*(\d+),\s*(\d+)\)/);
            if (m) {
                var lum = (parseInt(m[1])*299 + parseInt(m[2])*587 + parseInt(m[3])*114) / 1000;
                parentDoc.documentElement.setAttribute('data-dark', lum < 100 ? '1' : '0');
            }
            // Make all component iframes transparent so no black box appears
            parentDoc.querySelectorAll('iframe').forEach(function(f) {
                try {
                    if (f.contentDocument && f.contentDocument.body) {
                        f.contentDocument.body.style.background = 'transparent';
                        f.contentDocument.body.style.margin = '0';
                    }
                } catch(e) {}
            });
        } catch(e) {}
    }
    applyTheme();
    setInterval(applyTheme, 600);
})();
</script>
""", height=0)

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# =========================
# FACE DETECTION
# =========================
mp_face = mp.solutions.face_detection

def detect_and_crop_face(pil_image):
    image = np.array(pil_image.convert("RGB"))
    h, w, _ = image.shape

    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.4) as fd:
        results = fd.process(image)

    if not results.detections:
        return None

    best = max(results.detections, key=lambda d: d.score[0])
    bbox = best.location_data.relative_bounding_box
    x  = int(bbox.xmin  * w);  y  = int(bbox.ymin  * h)
    bw = int(bbox.width * w);  bh = int(bbox.height * h)

    x1 = max(0, x - int(0.20 * bw));  y1 = max(0, y - int(0.25 * bh))
    x2 = min(w, x + bw + int(0.20 * bw));  y2 = min(h, y + bh + int(0.15 * bh))

    crop = image[y1:y2, x1:x2]
    return None if crop.size == 0 else Image.fromarray(crop)

# =========================
# PREDICTION
# =========================
def predict_face_image(face_image):
    x = transform(face_image).unsqueeze(0).to(device)
    with torch.no_grad():
        real_prob = torch.sigmoid(model(x)).item()
    fake_prob = 1 - real_prob

    if 0.48 <= real_prob <= 0.52:
        label, confidence = "UNCERTAIN", max(real_prob, fake_prob)
    elif real_prob > 0.50:
        label, confidence = "REAL", real_prob
    else:
        label, confidence = "FAKE", fake_prob

    return {"label": label, "confidence": confidence,
            "real_probability": real_prob, "fake_probability": fake_prob}

def generate_gradcam(face_image):
    """Generate Grad-CAM heatmap overlay on the face crop."""
    try:
        x          = transform(face_image).unsqueeze(0).to(device)
        activation = {}
        gradient   = {}

        def fwd_hook(m, i, o):
            activation["feat"] = o

        def bwd_hook(m, i, o):
            gradient["feat"] = o[0]

        # Hook into the last conv block of EfficientNet-B0
        handle_fwd = model.blocks[-1].register_forward_hook(fwd_hook)
        handle_bwd = model.blocks[-1].register_full_backward_hook(bwd_hook)

        x.requires_grad_(True)
        output = model(x)
        model.zero_grad()
        output.backward()

        handle_fwd.remove()
        handle_bwd.remove()

        grads = gradient["feat"].squeeze(0)          # [C, H, W]
        acts  = activation["feat"].squeeze(0)        # [C, H, W]
        weights = grads.mean(dim=(1, 2))             # [C]
        cam = (weights[:, None, None] * acts).sum(0) # [H, W]
        cam = torch.relu(cam).cpu().detach().numpy()

        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to face image size and apply colour map
        h, w = face_image.size[1], face_image.size[0]
        cam_resized = cv2.resize(cam, (w, h))
        heatmap     = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap     = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Blend with original
        face_np  = np.array(face_image.resize((w, h)))
        overlay  = (0.55 * face_np + 0.45 * heatmap).astype(np.uint8)
        return Image.fromarray(overlay)

    except Exception:
        return None


def get_display_label(label, confidence):
    if label == "FAKE":
        return ("Likely a Deepfake" if confidence >= 0.75 else "Possibly a Deepfake"), "fake"
    if label == "REAL":
        return ("Likely Authentic"  if confidence >= 0.75 else "Possibly Authentic"),  "real"
    return "Inconclusive", "uncertain"

def _rule_based_explanation(result, media_type):
    label, conf = result["label"], result["confidence"] * 100
    frames_text = f" across {result['frames_analysed']} analysed frames" if result.get("frames_analysed") else ""
    if label == "REAL":
        return (f"No significant deepfake indicators were detected in the uploaded {media_type}"
                f"{frames_text} ({conf:.1f}% confidence). "
                "The facial region analyzed did not exhibit patterns typically associated with "
                "face manipulation or synthetic media. This assessment is probabilistic and does "
                "not constitute absolute verification of authenticity.")
    if label == "FAKE":
        return (f"Potential deepfake manipulation was detected in the uploaded {media_type}"
                f"{frames_text} ({conf:.1f}% confidence). "
                "The model identified visual patterns in the facial region commonly associated with "
                "face manipulation or synthetic media generation. This is an AI-based assessment — "
                "treat it as indicative rather than conclusive evidence.")
    return (f"The system could not make a confident determination for the uploaded {media_type}"
            f"{frames_text} ({conf:.1f}% confidence). "
            "The facial patterns fall within an ambiguous range. This may occur with unusual lighting, "
            "partial faces, heavy compression, or media outside the system's training distribution.")


def _build_prompt(result, media_type):
    label      = result["label"]
    conf       = result["confidence"] * 100
    fake_pct   = result["fake_probability"] * 100
    real_pct   = result["real_probability"] * 100
    frames_txt = f"The analysis covered {result['frames_analysed']} frames from the video." if result.get("frames_analysed") else ""
    return f"""You are an AI assistant explaining the output of a deepfake detection system to a general audience.

The system analysed the facial region and produced these results:
- Media type: {media_type}
- Detection result: {label}
- Confidence: {conf:.1f}%
- Deepfake likelihood: {fake_pct:.1f}%
- Authenticity likelihood: {real_pct:.1f}%
{frames_txt}

Write a clear, professional 3-4 sentence explanation for a non-technical user.
Mention visible visual cues in the face that support or question the result (e.g. unnatural skin texture, blurring around edges, lighting inconsistencies, asymmetry).
End with a brief note that this is probabilistic and not absolute proof.
Do not use bullet points. Write in plain paragraph form."""


def generate_explanation(result, face_crop_image, media_type="image"):
    """
    3-level cascade:
    1. Groq vision (Llama 4 Scout — sees the image)
    2. Groq text-only (if vision fails)
    3. Rule-based (if API unavailable)
    """
    groq_key = os.getenv("GROQ_API_KEY")
    prompt   = _build_prompt(result, media_type)

    # Level 1: Groq vision
    if groq_key:
        try:
            buf = io.BytesIO()
            face_crop_image.save(buf, format="JPEG", quality=90)
            img_b64 = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
            client   = Groq(api_key=groq_key)
            response = client.chat.completions.create(
                model="meta-llama/llama-4-scout-17b-16e-instruct",
                max_tokens=220,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": prompt}
                    ]
                }]
            )
            return response.choices[0].message.content.strip()
        except Exception:
            pass  # fall to level 2

    # Level 2: Groq text-only
    if groq_key:
        try:
            client   = Groq(api_key=groq_key)
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                max_tokens=220,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content.strip()
        except Exception:
            pass  # fall to level 3

    # Level 3: Rule-based
    return _rule_based_explanation(result, media_type)

# =========================
# VIDEO PREDICTION
# =========================
def predict_video(video_bytes, video_name, num_frames=12):
    """Extract frames, crop face, predict each, return aggregated result."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video_name).suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    cap   = cv2.VideoCapture(tmp_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        return None, "Could not read video frames."

    indices = np.linspace(0, total - 1, num=min(num_frames, total), dtype=int)

    real_probs      = []
    frames_analysed = 0
    sample_crop     = None

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        crop      = detect_and_crop_face(pil_frame)
        if crop is None:
            continue
        res = predict_face_image(crop)
        real_probs.append(res["real_probability"])
        frames_analysed += 1
        if sample_crop is None:
            sample_crop = crop

    cap.release()

    if frames_analysed == 0:
        return None, "No faces detected in video frames."

    avg_real = float(np.mean(real_probs))
    avg_fake = 1 - avg_real

    if 0.48 <= avg_real <= 0.52:
        label, confidence = "UNCERTAIN", max(avg_real, avg_fake)
    elif avg_real > 0.50:
        label, confidence = "REAL", avg_real
    else:
        label, confidence = "FAKE", avg_fake

    return {
        "label":            label,
        "confidence":       confidence,
        "real_probability": avg_real,
        "fake_probability": avg_fake,
        "frames_analysed":  frames_analysed,
        "frame_scores":     real_probs,
        "sample_crop":      sample_crop,
    }, None

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown("""
    <div class='sidebar-brand'>Deepfake Detector</div>
    <div class='sidebar-tagline'>EfficientNet-B0 · Fine-tuned</div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sidebar-section-title'>What it detects</div>", unsafe_allow_html=True)
    st.markdown("""<div class='sidebar-pill-group'>
        <div class='sidebar-pill'>Face-swap deepfakes</div>
        <div class='sidebar-pill'>Facial manipulation artifacts</div>
        <div class='sidebar-pill'>Synthetic facial patterns</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div class='sidebar-section-title'>Best results with</div>", unsafe_allow_html=True)
    st.markdown("""<div class='sidebar-pill-group'>
        <div class='sidebar-pill'>Clear front-facing media</div>
        <div class='sidebar-pill'>Single visible face</div>
        <div class='sidebar-pill'>Well-lit media</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div class='sidebar-section-title'>Model accuracy</div>", unsafe_allow_html=True)
    st.markdown("""<div class='sidebar-stat-row'>
        <div class='sidebar-stat'>
            <div class='sidebar-stat-value'>97.3%</div>
            <div class='sidebar-stat-label'>Media (Image)</div>
        </div>
        <div class='sidebar-stat'>
            <div class='sidebar-stat-value'>90.4%</div>
            <div class='sidebar-stat-label'>Media (Video)</div>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("""<div class='sidebar-note'>
        Optimised for face-swap deepfakes consistent with its training data.
        Results may vary for AI-generated media or content from newer generation tools.
    </div>""", unsafe_allow_html=True)

    stats = get_feedback_stats()
    if stats and stats["total"] > 0:
        st.markdown("<div class='sidebar-section-title'>Feedback collected</div>", unsafe_allow_html=True)
        st.markdown(f"""<div class='sidebar-stat-row'>
            <div class='sidebar-stat'>
                <div class='sidebar-stat-value'>{stats["total"]}</div>
                <div class='sidebar-stat-label'>Total</div>
            </div>
            <div class='sidebar-stat'>
                <div class='sidebar-stat-value'>{stats["accuracy"]}%</div>
                <div class='sidebar-stat-label'>Accuracy</div>
            </div>
        </div>""", unsafe_allow_html=True)
        if stats["corrections"] > 0:
            st.caption(f"{stats['corrections']} correction(s) saved for retraining.")

# =========================
# MAIN UI
# =========================
st.markdown("""
<div class='header-wrap'>
    <div class='title-text'>Deepfake Detection System</div>
    <div class='subtitle-text'>Upload or paste media to analyse it for signs of facial manipulation</div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

# Upload + paste
uploaded_file = st.file_uploader(
    "Upload media",
    type=["jpg", "jpeg", "png", "avif", "webp", "mp4", "mov", "avi"],
    label_visibility="collapsed"
)

paste_col, hint_col = st.columns([1, 3])
with paste_col:
    paste_result = paste_image_button(
        label="Paste from clipboard",
        key="paste_btn",
        background_color="#4f46e5",
        hover_background_color="#4338ca",
        text_color="#ffffff",
    )
with hint_col:
    st.caption("Drag & drop, browse, or paste   ·   JPG · PNG · AVIF · WEBP · MP4 · MOV")

# Resolve which media to use
VIDEO_EXTS = {".mp4", ".mov", ".avi"}
image       = None
video_bytes = None
image_name  = "pasted_image.png"
is_video    = False

if uploaded_file is not None and uploaded_file.name != st.session_state.get("dismissed_file"):
    st.session_state["dismissed"] = False

if not st.session_state.get("dismissed"):
    if uploaded_file is not None:
        image_name = uploaded_file.name
        if Path(image_name).suffix.lower() in VIDEO_EXTS:
            is_video    = True
            video_bytes = uploaded_file.read()
        else:
            image = Image.open(uploaded_file).convert("RGB")
    elif paste_result and paste_result.image_data is not None:
        image      = paste_result.image_data.convert("RGB")
        image_name = "pasted_image.png"

media_ready = image is not None or (is_video and video_bytes is not None)

# Reset session state on new file
if media_ready:
    if st.session_state.get("last_file") != image_name:
        st.session_state["last_file"]        = image_name
        st.session_state["feedback_given"]   = False
        st.session_state["show_correction"]  = False
        st.session_state["result"]           = None
        st.session_state["face_crop"]        = None
        st.session_state["dismissed"]        = False

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # Preview card
    p_col1, p_col2, p_col3 = st.columns([1, 4, 0.4])
    with p_col1:
        if is_video:
            st.markdown("<div style='font-size:2.5rem;text-align:center'>🎬</div>", unsafe_allow_html=True)
        else:
            img_thumb = image.copy()
            img_thumb.thumbnail((90, 90))
            st.image(img_thumb)
    with p_col2:
        media_type = "Video" if is_video else f"{image.size[0]} × {image.size[1]} px"
        st.markdown(f"""
        <div class='preview-filename'>{image_name}</div>
        <div class='preview-size'>{media_type}</div>
        """, unsafe_allow_html=True)
        st.markdown("")
        analyze = st.button("Analyse for Deepfake", type="primary", use_container_width=True)
    with p_col3:
        if st.button("✕", help="Remove", use_container_width=True):
            st.session_state["dismissed"]       = True
            st.session_state["dismissed_file"]  = image_name
            st.session_state["last_file"]       = None
            st.session_state["feedback_given"]  = False
            st.session_state["show_correction"] = False
            st.session_state["result"]          = None
            st.session_state["face_crop"]       = None
            st.rerun()

    if analyze:
        if is_video:
            with st.spinner("Extracting frames and analysing video..."):
                result, err = predict_video(video_bytes, image_name)
            if err:
                st.error(err)
            else:
                st.session_state["result"]          = result
                st.session_state["face_crop"]       = result["sample_crop"]
                st.session_state["feedback_given"]  = False
                st.session_state["show_correction"] = False
        else:
            with st.spinner("Detecting face and analysing..."):
                face_crop = detect_and_crop_face(image)
            if face_crop is None:
                st.error("No clear face detected. Please upload media with a visible front-facing portrait.")
            else:
                st.session_state["result"]          = predict_face_image(face_crop)
                st.session_state["face_crop"]       = face_crop
                st.session_state["feedback_given"]  = False
                st.session_state["show_correction"] = False

    # Show results if available
    if st.session_state.get("result") is not None:
        result      = st.session_state["result"]
        face_crop   = st.session_state["face_crop"]
        display_label, color = get_display_label(result["label"], result["confidence"])
        media_type  = "video" if result.get("frames_analysed") else "image"
        explanation = generate_explanation(result, face_crop, media_type)

        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

        # Results card
        st.markdown("<div class='section-label'>Detection Result</div>", unsafe_allow_html=True)

        # Result banner
        st.markdown(
            f"<div class='result-banner result-{color}'>{display_label}</div>",
            unsafe_allow_html=True
        )

        # Detected face + confidence side by side
        rc1, rc2 = st.columns([1, 3])
        with rc1:
            gradcam_img = generate_gradcam(face_crop)
            if gradcam_img is not None:
                tab1, tab2 = st.tabs(["Face", "Heatmap"])
                with tab1:
                    st.markdown("<div class='section-label'>Face Region</div>", unsafe_allow_html=True)
                    st.image(face_crop, use_container_width=True)
                with tab2:
                    st.markdown("<div class='section-label'>Attention Map</div>", unsafe_allow_html=True)
                    st.image(gradcam_img, use_container_width=True)
                    st.caption("Red/yellow = regions with strongest influence on the prediction.")
            else:
                st.markdown("<div class='section-label'>Face Region</div>", unsafe_allow_html=True)
                st.image(face_crop, use_container_width=True)
        with rc2:
            st.markdown(
                f"<div class='section-label'>Confidence &nbsp;·&nbsp; {result['confidence']*100:.1f}%</div>",
                unsafe_allow_html=True
            )
            st.progress(float(result["confidence"]))
            st.markdown("")

            fake_pct = result["fake_probability"] * 100
            real_pct = result["real_probability"] * 100
            fake_cls = "metric-value-red"   if fake_pct >= 60 else ("metric-value-amber" if fake_pct >= 40 else "metric-value-green")
            real_cls = "metric-value-green" if real_pct >= 60 else ("metric-value-amber" if real_pct >= 40 else "metric-value-red")

            st.markdown(f"""
            <div class='metric-row'>
                <div class='metric-box'>
                    <div class='metric-label'>Deepfake Likelihood</div>
                    <div class='{fake_cls}'>{fake_pct:.1f}%</div>
                </div>
                <div class='metric-box'>
                    <div class='metric-label'>Authenticity Likelihood</div>
                    <div class='{real_cls}'>{real_pct:.1f}%</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Video-specific: frames analysed + per-frame chart
        if result.get("frames_analysed"):
            st.markdown("")
            vc1, vc2 = st.columns(2)
            with vc1:
                st.markdown(f"""
                <div class='metric-box' style='text-align:center'>
                    <div class='metric-label'>Frames Analysed</div>
                    <div style='font-size:1.5rem;font-weight:800;color:#4f46e5'>{result["frames_analysed"]}</div>
                </div>""", unsafe_allow_html=True)
            with vc2:
                st.markdown(f"""
                <div class='metric-box' style='text-align:center'>
                    <div class='metric-label'>Analysis Method</div>
                    <div style='font-size:0.85rem;font-weight:600;color:#6b7280;padding-top:0.4rem'>Frame-by-frame face analysis</div>
                </div>""", unsafe_allow_html=True)
            st.markdown("")
            st.markdown("<div class='section-label'>Deepfake Likelihood per Frame</div>", unsafe_allow_html=True)
            frame_fake_pct = [round((1 - s) * 100, 1) for s in result["frame_scores"]]
            st.bar_chart(frame_fake_pct, height=160)
            st.caption("Each bar shows deepfake likelihood % for that frame. Higher = stronger manipulation signal.")

        # Explanation
        st.markdown("<div class='section-label' style='margin-top:1rem'>Analysis</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='explanation-box'>{explanation}</div>",
            unsafe_allow_html=True
        )

        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

        # Feedback
        is_borderline = 0.45 <= result["real_probability"] <= 0.65
        st.markdown("<div class='section-label'>Feedback</div>", unsafe_allow_html=True)

        if is_borderline:
            st.markdown("""
            <div class='feedback-question'>Was this prediction correct?</div>
            <div class='feedback-hint'>Confidence was low — select "Not sure" if you're uncertain.</div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("<div class='feedback-question'>Was this prediction correct?</div>", unsafe_allow_html=True)

        if "feedback_given" not in st.session_state:
            st.session_state["feedback_given"] = False
        if "show_correction" not in st.session_state:
            st.session_state["show_correction"] = False

        if not st.session_state["feedback_given"]:
            st.markdown("")
            if is_borderline:
                fb1, fb2, fb3 = st.columns(3)
                with fb1:
                    if st.button("Yes, correct", use_container_width=True):
                        save_feedback(face_crop, result["label"], "correct",
                                      confidence=result["confidence"], file_name=image_name)
                        st.session_state["feedback_given"] = True
                        st.success("Thanks — noted as a correct prediction.")
                with fb2:
                    if st.button("No, it was wrong", use_container_width=True):
                        st.session_state["show_correction"] = True
                with fb3:
                    if st.button("Not sure", use_container_width=True):
                        save_feedback(face_crop, result["label"], "unsure",
                                      confidence=result["confidence"], file_name=image_name)
                        st.session_state["feedback_given"] = True
                        st.info("Noted — borderline cases help improve the model.")
            else:
                fb1, fb2 = st.columns(2)
                with fb1:
                    if st.button("Yes, correct", use_container_width=True):
                        save_feedback(face_crop, result["label"], "correct",
                                      confidence=result["confidence"], file_name=image_name)
                        st.session_state["feedback_given"] = True
                        st.success("Thanks — noted as a correct prediction.")
                with fb2:
                    if st.button("No, it was wrong", use_container_width=True):
                        st.session_state["show_correction"] = True

            if st.session_state.get("show_correction"):
                correct_label = st.radio("What is the correct answer?",
                                         ["Authentic", "Deepfake"], horizontal=True)
                if st.button("Submit correction", use_container_width=True):
                    save_feedback(face_crop, result["label"], "correction",
                                  correct_label=correct_label,
                                  confidence=result["confidence"], file_name=image_name)
                    st.session_state["feedback_given"]  = True
                    st.session_state["show_correction"] = False
                    st.warning(f"Correction noted — marked as {correct_label}. "
                               "This will be used to improve the model.")
        else:
            st.caption("Feedback received. Thank you.")

        st.markdown("")
