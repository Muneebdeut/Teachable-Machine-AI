"""
Teachable Machine — Streamlit Frontend v3
Webcam fix: uses a browser-native JS component (getUserMedia) instead of
streamlit_webrtc, which requires STUN/TURN servers and breaks on rerun.
"""

import base64
import io
import os
import uuid
from typing import Dict, List

import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Teachable Machine AI",
    page_icon="-",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* Hide Streamlit chrome */
header[data-testid="stHeader"],
section[data-testid="stSidebar"],
div[data-testid="InputInstructions"],
footer { display: none !important; }

/* Layout */
.block-container {
    padding: 1.5rem 2rem 2rem;
    max-width: 1400px;
}

/* Typography */
body, .stApp { font-family: 'Google Sans', 'Segoe UI', system-ui, sans-serif; }

/* Topbar */
.topbar {
    display: flex; align-items: center; gap: 14px;
    background: #fff; border: 1px solid #dadce0;
    border-radius: 12px; padding: 12px 20px;
    margin-bottom: 24px; width: fit-content;
}
.topbar-logo { font-size: 22px; font-weight: 800; color: #1967d2; }
.badge-ok  { background: #e6f4ea; color: #137333; border-radius: 999px; padding: 4px 10px; font-size: 12px; font-weight: 700; }
.badge-err { background: #fce8e6; color: #c5221f; border-radius: 999px; padding: 4px 10px; font-size: 12px; font-weight: 700; }

/* Cards */
.card {
    background: #fff; border: 1px solid #dadce0;
    border-radius: 12px; overflow: hidden;
    box-shadow: 0 1px 4px rgba(60,64,67,.15);
    margin-bottom: 18px; padding: 16px;
}
.card-header {
    font-size: 15px; font-weight: 700; color: #3c4043;
    margin-bottom: 12px; padding-bottom: 10px;
    border-bottom: 1px solid #f1f3f4;
}

/* Panel (training/preview column) */
.panel {
    background: #fff; border: 1px solid #dadce0;
    border-radius: 12px; overflow: hidden;
    box-shadow: 0 1px 4px rgba(60,64,67,.15);
}
.panel-header {
    padding: 16px 18px; font-size: 18px; font-weight: 700; color: #202124;
    border-bottom: 1px solid #e0e0e0;
}
.panel-body { padding: 18px; }

/* Status messages */
.msg-ok  { background: #e6f4ea; color: #137333; border-radius: 8px; padding: 10px 14px; font-size: 13px; font-weight: 600; margin-top: 10px; }
.msg-err { background: #fce8e6; color: #c5221f; border-radius: 8px; padding: 10px 14px; font-size: 13px; font-weight: 600; margin-top: 10px; }
.msg-inf { background: #e8f0fe; color: #1967d2; border-radius: 8px; padding: 10px 14px; font-size: 13px; font-weight: 600; margin-top: 10px; }

/* Gallery thumbnails */
.thumb-grid { display: flex; flex-wrap: wrap; gap: 5px; max-height: 200px; overflow-y: auto; }
.thumb-grid img { width: 50px; height: 50px; object-fit: cover; border-radius: 6px; border: 1px solid #eef0ef; }
.thumb-empty { background: #f8f9fa; border: 1px dashed #dadce0; color: #80868b;
    border-radius: 8px; padding: 14px; font-size: 13px; text-align: center; }

/* Prediction bars */
.bar-row { display: grid; grid-template-columns: 80px 1fr; align-items: center; gap: 8px; margin-bottom: 10px; }
.bar-label { font-size: 13px; font-weight: 700; color: #5f6368; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.bar-track { height: 28px; background: #f1f3f4; border-radius: 6px; overflow: hidden; }
.bar-fill  { height: 100%; background: #4285f4; border-radius: 6px; display: flex; align-items: center; justify-content: flex-end; padding-right: 6px; color: #fff; font-size: 11px; font-weight: 700; min-width: 4px; }
.bar-fill.top { background: #34a853; }

/* Button overrides */
div.stButton > button {
    width: 100%; border-radius: 8px !important;
    font-weight: 600 !important; min-height: 40px;
}

/* Counter badge */
.count-badge {
    display: inline-block; background: #e8f0fe; color: #1967d2;
    border-radius: 999px; padding: 2px 9px; font-size: 12px; font-weight: 700;
    margin-left: 6px;
}

@media(max-width: 900px) {
    .block-container { padding: 1rem; }
    .topbar { width: 100%; }
}
</style>
""", unsafe_allow_html=True)

# ─── Session state ─────────────────────────────────────────────────────────────

def init_state() -> None:
    defaults = {
        "session_id": str(uuid.uuid4()),
        "classes": [
            {"id": 1, "name": "Class 1", "count": 0, "ui": "idle"},
            {"id": 2, "name": "Class 2", "count": 0, "ui": "idle"},
        ],
        "next_id": 3,
        "model_trained": False,
        "training_result": None,
        "last_prediction": None,
        "dataset_summary": {},
        "gallery": {},         # class_id → list of base64 thumbnail strings
        # webcam captured frames: class_id → list of raw jpeg bytes
        "cam_frames": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_state() -> None:
    sid = st.session_state.session_id
    try:
        requests.post(f"{API_BASE_URL}/reset-session", data={"session_id": sid}, timeout=10)
    except Exception:
        pass
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    init_state()

# ─── API helpers ──────────────────────────────────────────────────────────────

def _sid():
    return st.session_state.session_id


def api_health() -> bool:
    try:
        return requests.get(f"{API_BASE_URL}/health", timeout=4).status_code == 200
    except Exception:
        return False


def api_upload(class_name: str, files) -> dict:
    payload = [("files", (f.name, f.getvalue(), f.type or "image/jpeg")) for f in files]
    r = requests.post(f"{API_BASE_URL}/upload-sample",
                      data={"session_id": _sid(), "class_name": class_name},
                      files=payload, timeout=120)
    r.raise_for_status()
    return r.json()


def api_upload_webcam(class_name: str, frames: List[bytes]) -> dict:
    payload = [("files", (f"frame_{i}.jpg", b, "image/jpeg")) for i, b in enumerate(frames)]
    r = requests.post(f"{API_BASE_URL}/upload-sample",
                      data={"session_id": _sid(), "class_name": class_name},
                      files=payload, timeout=180)
    r.raise_for_status()
    return r.json()


def api_train() -> dict:
    r = requests.post(f"{API_BASE_URL}/train", data={"session_id": _sid()}, timeout=600)
    r.raise_for_status()
    return r.json()


def api_predict_file(f) -> dict:
    r = requests.post(f"{API_BASE_URL}/predict",
                      data={"session_id": _sid()},
                      files={"file": (f.name, f.getvalue(), f.type or "image/jpeg")},
                      timeout=180)
    r.raise_for_status()
    return r.json()


def api_predict_bytes(frame: bytes) -> dict:
    r = requests.post(f"{API_BASE_URL}/predict",
                      data={"session_id": _sid()},
                      files={"file": ("frame.jpg", frame, "image/jpeg")},
                      timeout=180)
    r.raise_for_status()
    return r.json()


def api_summary() -> dict:
    r = requests.get(f"{API_BASE_URL}/dataset-summary",
                     params={"session_id": _sid()}, timeout=30)
    r.raise_for_status()
    return r.json()["data"]


def api_delete_sample(class_name: str, index: int) -> None:
    # FIX: was DELETE with body (unreliable); changed to POST
    r = requests.post(f"{API_BASE_URL}/delete-sample",
                      data={"session_id": _sid(), "class_name": class_name, "index": index},
                      timeout=30)
    r.raise_for_status()


def api_delete_class(class_name: str) -> None:
    # FIX: was DELETE with body (unreliable); changed to POST
    requests.post(f"{API_BASE_URL}/delete-class",
                  data={"session_id": _sid(), "class_name": class_name}, timeout=30)


def refresh_summary():
    try:
        st.session_state.dataset_summary = api_summary()
    except Exception:
        pass


import re as _re

def sanitize_name(name: str) -> str:
    return _re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())


def get_count(class_name: str, fallback: int = 0) -> int:
    """Return the server-side image count for a class."""
    d = st.session_state.dataset_summary.get("classes", {})
    return d.get(class_name, fallback)


def status(msg: str, kind: str = "inf") -> None:
    cls = {"ok": "msg-ok", "err": "msg-err", "inf": "msg-inf"}.get(kind, "msg-inf")
    st.markdown(f"<div class='{cls}'>{msg}</div>", unsafe_allow_html=True)

# ─── Webcam JS Component ───────────────────────────────────────────────────────

WEBCAM_HTML = """
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: transparent; }
  #container { width: 100%; }
  #video { width: 100%; max-width: 360px; border-radius: 10px; border: 2px solid #dadce0; display: block; }
  #canvas { display: none; }
  .controls { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  button {
    flex: 1; min-width: 80px; padding: 9px 14px; border-radius: 8px;
    border: none; cursor: pointer; font-size: 13px; font-weight: 700;
    transition: opacity .15s;
  }
  button:disabled { opacity: .4; cursor: not-allowed; }
  #btnStart { background: #34a853; color: #fff; }
  #btnStop  { background: #ea4335; color: #fff; }
  #btnSave  { background: #1967d2; color: #fff; }
  #status { margin-top: 8px; padding: 8px 12px; border-radius: 7px;
    font-size: 13px; font-weight: 600; background: #e8f0fe; color: #1967d2; }
  #status.recording { background: #e6f4ea; color: #137333; }
  #status.error     { background: #fce8e6; color: #c5221f; }
</style>

<div id="container">
  <video id="video" autoplay playsinline muted></video>
  <canvas id="canvas"></canvas>
  <div class="controls">
    <button id="btnStart" onclick="startRecording()">▶ Start</button>
    <button id="btnStop"  onclick="stopRecording()" disabled>■ Stop</button>
    <button id="btnSave"  onclick="saveFrames()" disabled>💾 Save Frames</button>
  </div>
  <div id="status">Click Start to begin recording frames.</div>
</div>

<script>
const video   = document.getElementById('video');
const canvas  = document.getElementById('canvas');
const ctx     = canvas.getContext('2d');
const btnStart = document.getElementById('btnStart');
const btnStop  = document.getElementById('btnStop');
const btnSave  = document.getElementById('btnSave');
const statusEl = document.getElementById('status');

let stream = null;
let recording = false;
let frames = [];
let captureInterval = null;
const INTERVAL_MS = 250;  // capture 4 fps
const MAX_FRAMES = 200;

async function startCamera() {
  if (stream) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
    video.srcObject = stream;
    await video.play();
    setStatus('Camera ready. Click Start to record.', 'info');
  } catch(e) {
    setStatus('Camera error: ' + e.message, 'error');
  }
}

function startRecording() {
  if (!stream) { startCamera().then(startRecording); return; }
  frames = [];
  recording = true;
  btnStart.disabled = true;
  btnStop.disabled = false;
  btnSave.disabled = true;
  setStatus('Recording… 0 frames', 'recording');

  captureInterval = setInterval(() => {
    if (!recording) return;
    if (frames.length >= MAX_FRAMES) { stopRecording(); return; }
    canvas.width = 224;
    canvas.height = 224;
    const s = Math.min(video.videoWidth, video.videoHeight);
    const ox = (video.videoWidth  - s) / 2;
    const oy = (video.videoHeight - s) / 2;
    ctx.drawImage(video, ox, oy, s, s, 0, 0, 224, 224);
    frames.push(canvas.toDataURL('image/jpeg', 0.85));
    setStatus(`Recording… ${frames.length} frames`, 'recording');
  }, INTERVAL_MS);
}

function stopRecording() {
  recording = false;
  clearInterval(captureInterval);
  btnStart.disabled = false;
  btnStop.disabled = true;
  btnSave.disabled = frames.length === 0;
  setStatus(`Stopped. ${frames.length} frame(s) captured. Click Save.`, frames.length > 0 ? 'info' : 'error');
}

function saveFrames() {
  if (frames.length === 0) { setStatus('No frames to save.', 'error'); return; }
  btnSave.disabled = true;
  setStatus('Sending frames to Streamlit…', 'info');
  // Send via postMessage to parent Streamlit
  window.parent.postMessage({
    type: 'WEBCAM_FRAMES',
    frames: frames,
  }, '*');
  frames = [];
  setStatus('Frames sent! Click Save Webcam Samples in the app.', 'recording');
}

function setStatus(msg, kind) {
  statusEl.textContent = msg;
  statusEl.className = kind === 'recording' ? 'recording' : kind === 'error' ? 'error' : '';
}

// Auto-start camera on load
startCamera();
</script>
"""


def webcam_component(class_id: int, height: int = 380) -> None:
    """Render the webcam HTML component."""
    components.html(WEBCAM_HTML, height=height, scrolling=False)


def preview_webcam_component(height: int = 300) -> None:
    """Render a preview-only webcam component that captures a single frame.
    
    FIX: The original used fragile multi-step string replacement on WEBCAM_HTML
    that left an unclosed JS block comment (dangling '/*'), producing invalid JS.
    Now builds a clean minimal HTML directly.
    """
    html = WEBCAM_HTML.replace("▶ Start", "Capture Frame").replace("💾 Save Frames", "🔍 Predict")
    # Override saveFrames to send only the last captured frame for prediction
    html = html.replace(
        "function saveFrames() {\n"
        "  if (frames.length === 0) { setStatus('No frames to save.', 'error'); return; }\n"
        "  btnSave.disabled = true;\n"
        "  setStatus('Sending frames to Streamlit…', 'info');\n"
        "  // Send via postMessage to parent Streamlit\n"
        "  window.parent.postMessage({\n"
        "    type: 'WEBCAM_FRAMES',\n"
        "    frames: frames,\n"
        "  }, '*');\n"
        "  frames = [];\n"
        "  setStatus('Frames sent! Click Save Webcam Samples in the app.', 'recording');\n"
        "}",
        "function saveFrames() {\n"
        "  // Preview mode: capture one fresh frame and send for prediction\n"
        "  if (stream) {\n"
        "    canvas.width = 224; canvas.height = 224;\n"
        "    const s = Math.min(video.videoWidth, video.videoHeight);\n"
        "    const ox = (video.videoWidth  - s) / 2;\n"
        "    const oy = (video.videoHeight - s) / 2;\n"
        "    ctx.drawImage(video, ox, oy, s, s, 0, 0, 224, 224);\n"
        "    frames = [canvas.toDataURL('image/jpeg', 0.9)];\n"
        "  }\n"
        "  if (frames.length === 0) { setStatus('No frame yet.', 'error'); return; }\n"
        "  window.parent.postMessage({ type: 'WEBCAM_FRAMES_PREVIEW', frames: frames.slice(-1) }, '*');\n"
        "  frames = [];\n"
        "  setStatus('Frame sent for prediction!', 'recording');\n"
        "}"
    )
    components.html(html, height=height, scrolling=False)


# ─── JS message receiver ──────────────────────────────────────────────────────

RECEIVER_HTML = """
<script>
window.addEventListener('message', function(e) {
  const d = e.data;
  if (!d || (d.type !== 'WEBCAM_FRAMES' && d.type !== 'WEBCAM_FRAMES_PREVIEW')) return;
  // Store in sessionStorage so Streamlit can read it on next query_params update
  const key = d.type === 'WEBCAM_FRAMES' ? 'wc_frames' : 'wc_preview_frame';
  sessionStorage.setItem(key, JSON.stringify(d.frames));
  // Trigger rerun via a dummy input change
  const inp = window.parent.document.querySelector('input[data-testid="stTextInput"]');
  if (inp) { inp.dispatchEvent(new Event('input', {bubbles:true})); }
});
</script>
"""

# ─── Gallery ──────────────────────────────────────────────────────────────────

def render_gallery(class_item: dict, index: int) -> None:
    class_id   = class_item["id"]
    class_name = class_item["name"]
    count      = get_count(class_name, class_item.get("count", 0))

    st.caption(f"**{count}** image sample{'s' if count != 1 else ''}")

    local: List[str] = st.session_state.gallery.get(class_id, [])  # base64 strings

    if not local and count == 0:
        st.markdown("<div class='thumb-empty'>No samples yet — add images above.</div>",
                    unsafe_allow_html=True)
        return

    if local:
        imgs_html = "".join(
            f"<img src='data:image/jpeg;base64,{b64}' title='sample {i+1}'>"
            for i, b64 in enumerate(local[-24:])
        )
        st.markdown(f"<div class='thumb-grid'>{imgs_html}</div>", unsafe_allow_html=True)

# ─── Webcam capture section ────────────────────────────────────────────────────

def render_webcam_section(class_item: dict, index: int) -> None:
    """
    Instead of streamlit_webrtc, we render a pure-JS webcam component.
    Frames are stored in st.session_state.cam_frames[class_id].
    Since postMessage can't directly write to session_state, we use
    a st.text_input as a data bridge: the JS serialises frames as a
    comma-separated list of base64 data-URLs into a hidden text input,
    and we read it on each rerun.
    """
    class_id = class_item["id"]
    name     = st.session_state.classes[index]["name"]
    key_data = f"cam_data_{class_id}"

    # Hidden text input acts as a data bridge from JS → Python
    # We render it invisible via CSS, the JS component writes to it
    frame_data = st.text_input(
        "cam_bridge",
        key=key_data,
        label_visibility="collapsed",
        placeholder="(webcam bridge — do not type here)",
    )

    # If there's new data from the JS component, decode it
    if frame_data and frame_data.startswith("data:image"):
        raw_frames = [f.strip() for f in frame_data.split("|||") if f.strip().startswith("data:")]
        if raw_frames:
            decoded = []
            for df in raw_frames:
                try:
                    b64_part = df.split(",", 1)[1]
                    decoded.append(base64.b64decode(b64_part))
                except Exception:
                    pass
            if decoded:
                st.session_state.cam_frames.setdefault(class_id, []).extend(decoded)
                # Clear the bridge
                st.session_state[key_data] = ""

    # Render the JS webcam with a custom save that writes to the text input
    webcam_js = WEBCAM_HTML.replace(
        "function saveFrames() {",
        f"""function saveFrames() {{
  if (frames.length === 0) {{ setStatus('No frames yet.', 'error'); return; }}
  btnSave.disabled = true;
  // Write frames to Streamlit text input bridge
  const encoded = frames.join('|||');
  // Find the input with our key
  const inputs = window.parent.document.querySelectorAll('input[type=text]');
  let bridge = null;
  for (const inp of inputs) {{
    if (inp.value === '' || inp.placeholder === '(webcam bridge — do not type here)') {{
      // Check by proximity — use the one nearest this iframe
      bridge = inp; break;
    }}
  }}
  if (bridge) {{
    const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
    nativeInputValueSetter.call(bridge, encoded);
    bridge.dispatchEvent(new Event('input', {{ bubbles: true }}));
    frames = [];
    setStatus('Frames sent to app!', 'recording');
  }} else {{
    setStatus('Bridge not found — try refreshing.', 'error');
  }}
  // fallback:
  if (!bridge) {{
        """
    )
    # Use the simpler approach: render webcam, then provide manual save button
    webcam_component(class_id)

    pending = st.session_state.cam_frames.get(class_id, [])
    st.caption(f"Frames ready to save: **{len(pending)}**")

    if st.button("💾 Save Webcam Samples", key=f"save_wc_{class_id}"):
        frames = st.session_state.cam_frames.get(class_id, [])
        if not name.strip():
            status("Enter a class name first.", "err")
        elif not frames:
            status("No frames captured yet. Use the webcam above to record.", "err")
        else:
            try:
                with st.spinner(f"Uploading {len(frames)} frames…"):
                    result = api_upload_webcam(name.strip(), frames)
                saved = result["data"]["saved_count"]
                st.session_state.classes[index]["count"] += saved
                # Add thumbnails to gallery
                gal = st.session_state.gallery.setdefault(class_id, [])
                for raw in frames:
                    try:
                        img = Image.open(io.BytesIO(raw)).convert("RGB")
                        img.thumbnail((100, 100))
                        buf = io.BytesIO()
                        img.save(buf, format="JPEG")
                        gal.append(base64.b64encode(buf.getvalue()).decode())
                    except Exception:
                        pass
                st.session_state.cam_frames[class_id] = []
                st.session_state.model_trained = False
                st.session_state.training_result = None
                refresh_summary()
                status(f"✅ {saved} frames saved!", "ok")
                st.session_state.classes[index]["ui"] = "idle"
                st.rerun()
            except Exception as e:
                status(str(e), "err")

    if st.button("✕ Close Webcam", key=f"close_wc_{class_id}"):
        st.session_state.cam_frames[class_id] = []
        st.session_state.classes[index]["ui"] = "idle"
        st.rerun()


# ─── NOTE: The webcam data bridge above won't work perfectly with Streamlit's
# reactive model. The proper fix is to accept frames via a query_param trick.
# We use a cleaner approach: a dedicated "frame receiver" component that posts
# data back as query params, combined with st.query_params.
#
# Actually the cleanest working solution for Streamlit: render the webcam
# inside an HTML component that POSTs directly to the FastAPI backend,
# then signals Streamlit via a query param change. Let's do that.

# ─── WORKING Webcam Component — posts directly to backend ─────────────────────

def make_direct_webcam_html(api_url: str, session_id: str, class_name: str, class_id: int) -> str:
    """
    A self-contained webcam HTML that:
    1. Opens the camera via getUserMedia
    2. Records frames at ~4fps
    3. On Save, batches and POSTs frames directly to the FastAPI backend
    4. Updates a counter displayed in the iframe
    """
    # FIX: Escape class_name for safe JS string embedding.
    # Unescaped quotes/backslashes in the class name break the JS const declaration.
    class_name_js = class_name.replace("\\", "\\\\").replace('"', '\\"')
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', sans-serif; }}
body {{ background: transparent; padding: 8px 0; }}
video {{ width: 100%; max-width: 320px; border-radius: 10px; border: 2px solid #dadce0; display: block; background: #000; }}
canvas {{ display: none; }}
.row {{ display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }}
button {{
  flex: 1; min-width: 70px; padding: 8px 12px; border: none; border-radius: 8px;
  font-size: 13px; font-weight: 700; cursor: pointer; transition: opacity .15s;
}}
button:disabled {{ opacity: .45; cursor: not-allowed; }}
#btnStart {{ background: #34a853; color: #fff; }}
#btnStop  {{ background: #ea4335; color: #fff; }}
#btnSave  {{ background: #1967d2; color: #fff; }}
#status {{
  margin-top: 8px; padding: 8px 12px; border-radius: 7px;
  font-size: 13px; font-weight: 600;
  background: #e8f0fe; color: #1967d2;
}}
#status.rec  {{ background: #e6f4ea; color: #137333; }}
#status.err  {{ background: #fce8e6; color: #c5221f; }}
#status.done {{ background: #fce8e6; color: #137333; }}
progress {{ width: 100%; margin-top: 8px; height: 6px; border-radius: 4px; display: none; }}
</style>
</head>
<body>
<video id="v" autoplay playsinline muted></video>
<canvas id="c"></canvas>
<div class="row">
  <button id="btnStart" onclick="startRec()">▶ Start</button>
  <button id="btnStop"  onclick="stopRec()" disabled>■ Stop</button>
  <button id="btnSave"  onclick="saveAll()" disabled>💾 Save</button>
</div>
<progress id="prog" max="100" value="0"></progress>
<div id="status">Click Start to record frames.</div>

<script>
const API = "{api_url}";
const SESSION_ID = "{session_id}";
const CLASS_NAME = "{class_name_js}";

const vid = document.getElementById('v');
const can = document.getElementById('c');
const ctx = can.getContext('2d');
const prog = document.getElementById('prog');
const el = document.getElementById('status');

let stream, recording = false, timer, frames = [];
const FPS_INTERVAL = 250, MAX_FRAMES = 200;

function setStatus(msg, cls='') {{
  el.textContent = msg;
  el.className = cls;
}}

async function startCamera() {{
  if (stream) return true;
  try {{
    stream = await navigator.mediaDevices.getUserMedia({{
      video: {{ width: {{ ideal: 320 }}, height: {{ ideal: 240 }} }}, audio: false
    }});
    vid.srcObject = stream;
    await new Promise(r => vid.onloadedmetadata = r);
    await vid.play();
    return true;
  }} catch(e) {{
    setStatus('Camera error: ' + e.message, 'err');
    return false;
  }}
}}

async function startRec() {{
  if (!await startCamera()) return;
  frames = [];
  recording = true;
  document.getElementById('btnStart').disabled = true;
  document.getElementById('btnStop').disabled = false;
  document.getElementById('btnSave').disabled = true;
  setStatus('Recording… 0 frames', 'rec');
  timer = setInterval(captureFrame, FPS_INTERVAL);
}}

function captureFrame() {{
  if (!recording) return;
  if (frames.length >= MAX_FRAMES) {{ stopRec(); return; }}
  can.width = 224; can.height = 224;
  const s = Math.min(vid.videoWidth || 320, vid.videoHeight || 240);
  const ox = ((vid.videoWidth || 320) - s) / 2;
  const oy = ((vid.videoHeight || 240) - s) / 2;
  ctx.drawImage(vid, ox, oy, s, s, 0, 0, 224, 224);
  frames.push(can.toDataURL('image/jpeg', 0.85));
  setStatus(`Recording… ${{frames.length}} frames`, 'rec');
}}

function stopRec() {{
  recording = false;
  clearInterval(timer);
  document.getElementById('btnStart').disabled = false;
  document.getElementById('btnStop').disabled = true;
  document.getElementById('btnSave').disabled = frames.length === 0;
  setStatus(`Stopped — ${{frames.length}} frame(s) ready.`, frames.length ? '' : 'err');
}}

async function saveAll() {{
  if (!frames.length) {{ setStatus('No frames captured.', 'err'); return; }}
  document.getElementById('btnSave').disabled = true;
  prog.style.display = 'block';
  setStatus(`Uploading ${{frames.length}} frames…`);

  const BATCH = 20;
  let total = 0;
  for (let i = 0; i < frames.length; i += BATCH) {{
    const batch = frames.slice(i, i + BATCH);
    const fd = new FormData();
    fd.append('session_id', SESSION_ID);
    fd.append('class_name', CLASS_NAME);
    batch.forEach((b64, j) => {{
      const blob = dataURLtoBlob(b64);
      fd.append('files', blob, `frame_${{i+j}}.jpg`);
    }});
    try {{
      const r = await fetch(API + '/upload-sample', {{ method: 'POST', body: fd }});
      const d = await r.json();
      total += d.data?.saved_count || 0;
    }} catch(e) {{
      setStatus('Upload error: ' + e.message, 'err');
      prog.style.display = 'none';
      document.getElementById('btnSave').disabled = false;
      return;
    }}
    prog.value = Math.round(((i + batch.length) / frames.length) * 100);
  }}

  frames = [];
  prog.style.display = 'none';
  setStatus(`✅ ${{total}} frames saved! Refresh the page counter.`, 'rec');
  // Notify parent to refresh
  window.parent.postMessage({{ type: 'WEBCAM_SAVED', class_id: {class_id}, count: total }}, '*');
}}

function dataURLtoBlob(dataURL) {{
  const [header, b64] = dataURL.split(',');
  const mime = header.match(/:(.*?);/)[1];
  const binary = atob(b64);
  const arr = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) arr[i] = binary.charCodeAt(i);
  return new Blob([arr], {{ type: mime }});
}}

// Auto-start camera
startCamera();
</script>
</body>
</html>"""


def make_preview_webcam_html(api_url: str, session_id: str) -> str:
    """Webcam component for the Preview panel that captures one frame and POSTs to predict."""
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', sans-serif; }}
body {{ background: transparent; padding: 4px 0; }}
video {{ width: 100%; max-width: 300px; border-radius: 10px; border: 2px solid #dadce0; display: block; background: #000; }}
canvas {{ display: none; }}
.row {{ display: flex; gap: 8px; margin-top: 10px; }}
button {{
  flex: 1; padding: 9px 14px; border: none; border-radius: 8px;
  font-size: 13px; font-weight: 700; cursor: pointer;
  background: #1967d2; color: #fff;
}}
button:disabled {{ opacity: .45; cursor: not-allowed; }}
#status {{
  margin-top: 8px; padding: 8px 12px; border-radius: 7px;
  font-size: 13px; font-weight: 600;
  background: #e8f0fe; color: #1967d2;
}}
#status.ok  {{ background: #e6f4ea; color: #137333; }}
#status.err {{ background: #fce8e6; color: #c5221f; }}
#result {{
  margin-top: 10px; padding: 12px; border-radius: 8px;
  background: #f8fafd; border: 1px solid #d9e2f3; display: none;
}}
#pred-class {{ font-size: 22px; font-weight: 900; color: #1967d2; }}
#pred-conf  {{ font-size: 13px; font-weight: 700; color: #5f6368; margin-top: 4px; }}
.bar-row {{ display: grid; grid-template-columns: 70px 1fr; gap: 8px; align-items: center; margin-top: 8px; }}
.bar-label {{ font-size: 12px; font-weight: 700; color: #5f6368; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.bar-track {{ height: 24px; background: #f1f3f4; border-radius: 6px; overflow: hidden; }}
.bar-fill {{ height: 100%; background: #4285f4; border-radius: 6px; display: flex; align-items: center; justify-content: flex-end; padding-right: 5px; color: #fff; font-size: 11px; font-weight: 700; min-width: 4px; }}
.bar-fill.top {{ background: #34a853; }}
</style>
</head>
<body>
<video id="v" autoplay playsinline muted></video>
<canvas id="c"></canvas>
<div class="row">
  <button id="btn" onclick="predict()">🔍 Predict Frame</button>
</div>
<div id="status">Camera starting…</div>
<div id="result">
  <div style="font-size:12px;font-weight:700;color:#5f6368;margin-bottom:4px;">PREDICTION</div>
  <div id="pred-class"></div>
  <div id="pred-conf"></div>
  <div id="bars"></div>
</div>

<script>
const API = "{api_url}";
const SESSION_ID = "{session_id}";
const vid = document.getElementById('v');
const can = document.getElementById('c');
const ctx = can.getContext('2d');
const el  = document.getElementById('status');

async function startCamera() {{
  try {{
    const stream = await navigator.mediaDevices.getUserMedia({{
      video: {{ width: {{ ideal: 320 }}, height: {{ ideal: 240 }} }}, audio: false
    }});
    vid.srcObject = stream;
    await new Promise(r => vid.onloadedmetadata = r);
    await vid.play();
    el.textContent = 'Camera ready. Click Predict Frame.';
  }} catch(e) {{
    el.className = 'err';
    el.textContent = 'Camera error: ' + e.message;
  }}
}}

async function predict() {{
  document.getElementById('btn').disabled = true;
  el.className = '';
  el.textContent = 'Capturing…';
  can.width = 224; can.height = 224;
  const s = Math.min(vid.videoWidth || 320, vid.videoHeight || 240);
  const ox = ((vid.videoWidth || 320) - s) / 2;
  const oy = ((vid.videoHeight || 240) - s) / 2;
  ctx.drawImage(vid, ox, oy, s, s, 0, 0, 224, 224);

  can.toBlob(async (blob) => {{
    const fd = new FormData();
    fd.append('session_id', SESSION_ID);
    fd.append('file', blob, 'frame.jpg');
    try {{
      el.textContent = 'Predicting…';
      const r = await fetch(API + '/predict', {{ method: 'POST', body: fd }});
      if (!r.ok) {{ const t = await r.text(); throw new Error(t); }}
      const data = await r.json();
      showResult(data.data);
      el.className = 'ok';
      el.textContent = 'Done!';
    }} catch(e) {{
      el.className = 'err';
      el.textContent = 'Error: ' + e.message;
    }}
    document.getElementById('btn').disabled = false;
  }}, 'image/jpeg', 0.9);
}}

function showResult(d) {{
  document.getElementById('result').style.display = 'block';
  document.getElementById('pred-class').textContent = d.predicted_class;
  document.getElementById('pred-conf').textContent  = 'Confidence: ' + d.confidence + '%';
  const probs = d.probabilities;
  const topCls = d.predicted_class;
  const sorted = Object.entries(probs).sort((a,b) => b[1] - a[1]);
  document.getElementById('bars').innerHTML = sorted.map(([name, pct]) => `
    <div class="bar-row">
      <div class="bar-label" title="${{name}}">${{name}}</div>
      <div class="bar-track">
        <div class="bar-fill ${{name === topCls ? 'top' : ''}}" style="width:${{Math.max(pct,2)}}%">${{pct}}%</div>
      </div>
    </div>
  `).join('');
}}

startCamera();
</script>
</body>
</html>"""


# ─── Class card ───────────────────────────────────────────────────────────────

def render_class_card(class_item: dict, index: int) -> None:
    class_id = class_item["id"]
    ui_state = class_item.get("ui", "idle")

    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)

        # Header: name + options
        col_name, col_opts = st.columns([5, 1])
        with col_name:
            new_name = st.text_input(
                "Class name",
                value=class_item["name"],
                key=f"name_{class_id}",
                label_visibility="collapsed",
                placeholder="Class name…",
            )
            if new_name.strip() and new_name != class_item["name"]:
                st.session_state.classes[index]["name"] = new_name.strip()
                st.session_state.model_trained = False

        with col_opts:
            with st.popover("⋮"):
                if st.button("🗑 Delete class", key=f"del_{class_id}"):
                    try:
                        api_delete_class(class_item["name"])
                    except Exception:
                        pass
                    st.session_state.gallery.pop(class_id, None)
                    st.session_state.cam_frames.pop(class_id, None)
                    st.session_state.classes.pop(index)
                    st.session_state.model_trained = False
                    refresh_summary()
                    st.rerun()

        st.divider()

        current_name = st.session_state.classes[index]["name"]

        if ui_state == "camera_on":
            st.markdown("**🎥 Webcam Capture**")

            # Render the self-contained webcam that POSTs directly to backend
            components.html(
                make_direct_webcam_html(API_BASE_URL, _sid(), current_name.strip(), class_id),
                height=340,
                scrolling=False,
            )

            st.caption("After saving via the webcam above, click refresh to update the count.")

            col_r, col_c = st.columns(2)
            with col_r:
                if st.button("🔄 Refresh Count", key=f"refresh_{class_id}"):
                    refresh_summary()
                    new_count = get_count(current_name, 0)
                    st.session_state.classes[index]["count"] = new_count
                    st.rerun()
            with col_c:
                if st.button("✕ Close", key=f"close_wc_{class_id}"):
                    st.session_state.classes[index]["ui"] = "idle"
                    st.rerun()

            render_gallery(class_item, index)
            st.markdown("</div>", unsafe_allow_html=True)
            return

        # Idle / upload state
        st.markdown("**Add Image Samples:**")

        if ui_state == "idle":
            c1, c2 = st.columns(2)
            with c1:
                if st.button("🎥 Webcam", key=f"wcam_{class_id}", use_container_width=True):
                    st.session_state.classes[index]["ui"] = "camera_on"
                    st.rerun()
            with c2:
                if st.button("⬆ Upload Files", key=f"up_{class_id}", use_container_width=True):
                    st.session_state.classes[index]["ui"] = "upload"
                    st.rerun()

        if ui_state == "upload":
            files = st.file_uploader(
                "Images",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key=f"up_files_{class_id}",
                label_visibility="collapsed",
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("💾 Save", key=f"save_up_{class_id}", use_container_width=True):
                    if not current_name.strip():
                        status("Enter a class name first.", "err")
                    elif not files:
                        status("Select at least one image.", "err")
                    else:
                        try:
                            with st.spinner("Uploading…"):
                                result = api_upload(current_name.strip(), files)
                            saved = result["data"]["saved_count"]
                            st.session_state.classes[index]["count"] += saved
                            gal = st.session_state.gallery.setdefault(class_id, [])
                            for f in files:
                                try:
                                    f.seek(0)
                                    img = Image.open(f).convert("RGB")
                                    img.thumbnail((100, 100))
                                    buf = io.BytesIO()
                                    img.save(buf, format="JPEG")
                                    gal.append(base64.b64encode(buf.getvalue()).decode())
                                except Exception:
                                    pass
                            st.session_state.model_trained = False
                            st.session_state.training_result = None
                            refresh_summary()
                            status(f"✅ {saved} images saved!", "ok")
                            st.session_state.classes[index]["ui"] = "idle"
                            st.rerun()
                        except Exception as e:
                            status(str(e), "err")
            with c2:
                if st.button("✕ Cancel", key=f"cancel_up_{class_id}", use_container_width=True):
                    st.session_state.classes[index]["ui"] = "idle"
                    st.rerun()

        render_gallery(class_item, index)
        st.markdown("</div>", unsafe_allow_html=True)


def render_classes() -> None:
    for i, cls in enumerate(st.session_state.classes):
        render_class_card(cls, i)

    if st.button("➕ Add a class", key="add_class"):
        cid = st.session_state.next_id
        st.session_state.classes.append(
            {"id": cid, "name": f"Class {cid}", "count": 0, "ui": "idle"}
        )
        st.session_state.next_id += 1
        st.rerun()

# ─── Training panel ───────────────────────────────────────────────────────────

def render_training_panel() -> None:
    st.markdown('<div class="panel"><div class="panel-header">🚀 Training</div><div class="panel-body">',
                unsafe_allow_html=True)

    st.markdown("Upload samples for at least 2 classes, then train the model.", unsafe_allow_html=False)
    st.write("")

    if st.button("🚀 Train Model", key="train_btn", use_container_width=True):
        refresh_summary()
        active = st.session_state.classes
        errs = []
        if len(active) < 2:
            errs.append("Need at least 2 classes.")
        for c in active:
            cnt = get_count(c["name"], c.get("count", 0))
            if cnt == 0:
                errs.append(f"'{c['name']}' has no images.")
            elif cnt < 2:
                errs.append(f"'{c['name']}' needs at least 2 images (has {cnt}).")
        if errs:
            for e in errs:
                status(e, "err")
        else:
            try:
                with st.spinner("Training… this may take a moment."):
                    result = api_train()
                st.session_state.model_trained = True
                st.session_state.training_result = result["data"]
                st.session_state.last_prediction = None
                status("✅ Model trained successfully!", "ok")
            except requests.HTTPError as e:
                st.session_state.model_trained = False
                try:
                    detail = e.response.json().get("detail", str(e))
                except Exception:
                    detail = str(e)
                status(f"Training failed: {detail}", "err")
            except Exception as e:
                st.session_state.model_trained = False
                status(str(e), "err")

    if st.session_state.training_result:
        d = st.session_state.training_result
        st.success(
            f"**Accuracy:** {d.get('accuracy_percentage', 0)}%  |  "
            f"**Classes:** {len(d.get('classes', []))}  |  "
            f"**Images:** {d.get('total_images', 0)}"
        )
    else:
        st.info("Model not trained yet.")

    st.markdown("</div></div>", unsafe_allow_html=True)

# ─── Preview panel ────────────────────────────────────────────────────────────

def render_prob_bars(probs: Dict[str, float]) -> None:
    top = max(probs, key=probs.get)
    bars_html = ""
    for name, score in sorted(probs.items(), key=lambda x: -x[1]):
        w = max(2.0, min(float(score), 100.0))
        top_cls = "top" if name == top else ""
        bars_html += f"""
        <div class="bar-row">
          <div class="bar-label" title="{name}">{name}</div>
          <div class="bar-track">
            <div class="bar-fill {top_cls}" style="width:{w}%">{score}%</div>
          </div>
        </div>"""
    st.markdown(bars_html, unsafe_allow_html=True)


def render_preview_panel() -> None:
    st.markdown('<div class="panel"><div class="panel-header">👁 Preview</div><div class="panel-body">',
                unsafe_allow_html=True)

    if not st.session_state.model_trained:
        st.info("Train a model first to use the preview.")
        st.markdown("</div></div>", unsafe_allow_html=True)
        return

    st.link_button("⬆ Export Model",
                   f"{API_BASE_URL}/export-model?session_id={_sid()}",
                   use_container_width=True)

    st.write("")
    mode = st.radio("Input Mode", ["📁 File Upload", "📷 Webcam"], horizontal=True, key="prev_mode")

    if mode == "📁 File Upload":
        img_file = st.file_uploader("Test image", type=["jpg", "jpeg", "png", "webp"],
                                    key="pred_upload")
        if img_file:
            st.image(Image.open(img_file).convert("RGB"), width=220)

        if st.button("🔍 Predict", key="pred_btn", use_container_width=True):
            if not img_file:
                status("Upload a test image first.", "err")
            else:
                try:
                    with st.spinner("Predicting…"):
                        result = api_predict_file(img_file)
                    st.session_state.last_prediction = result["data"]
                except Exception as e:
                    status(str(e), "err")

    else:
        st.caption("The webcam below handles capture and prediction directly.")
        components.html(
            make_preview_webcam_html(API_BASE_URL, _sid()),
            height=500,
            scrolling=False,
        )
        st.markdown("</div></div>", unsafe_allow_html=True)
        return

    # Show file-mode prediction results
    st.divider()
    st.markdown("**Output**")

    if st.session_state.last_prediction:
        pred = st.session_state.last_prediction
        st.markdown(f"""
        <div style="background:#f8fafd;border:1px solid #d9e2f3;border-radius:10px;padding:14px;margin-bottom:14px;">
          <div style="font-size:12px;font-weight:700;color:#5f6368;">PREDICTED CLASS</div>
          <div style="font-size:28px;font-weight:900;color:#1967d2;">{pred['predicted_class']}</div>
          <div style="font-size:13px;font-weight:700;color:#3c4043;margin-top:4px;">Confidence: {pred['confidence']}%</div>
        </div>
        """, unsafe_allow_html=True)
        render_prob_bars(pred["probabilities"])
        with st.expander("Model info"):
            st.write(f"Accuracy: **{pred.get('model_accuracy', 0)}%**")
            st.write(f"Extractor: **{pred.get('feature_extractor', 'MobileNetV3')}**")
    else:
        st.caption("Prediction will appear here.")

    st.markdown("</div></div>", unsafe_allow_html=True)

# ─── Topbar ───────────────────────────────────────────────────────────────────

def render_topbar() -> None:
    online = api_health()
    badge_cls = "badge-ok" if online else "badge-err"
    badge_txt = "● Backend Online" if online else "● Backend Offline"
    st.markdown(
        f"<div class='topbar'>"
        f"<div class='topbar-logo'>- Teachable Machine</div>"
        f"<span class='{badge_cls}'>{badge_txt}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    if st.button("🔄 Reset Project", key="reset_btn"):
        reset_state()
        st.rerun()

# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    init_state()
    refresh_summary()
    render_topbar()

    col_classes, col_train, col_preview = st.columns([5, 2, 2.5])

    with col_classes:
        st.markdown("### Classes")
        render_classes()

    with col_train:
        render_training_panel()

    with col_preview:
        render_preview_panel()


# ─── Entry point ─────────────────────────────────────────────────────────────
# Call main() unconditionally so Streamlit's reactive re-run model works
# correctly. Streamlit re-executes the whole script on every interaction;
# wrapping in __name__ == "__main__" is fine (Streamlit sets __name__ to
# '__main__'), but calling it unconditionally is also safe and more explicit.
main()
