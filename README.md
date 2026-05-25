# 🧠 Teachable Machine AI

Train an image classifier in your browser — no coding required.

## What's new in v3

- **Webcam fixed**: replaced `streamlit_webrtc` (which needed STUN/TURN servers and broke on Streamlit reruns) with a self-contained JavaScript component that uses the browser's native `getUserMedia` API. Frames are POSTed **directly from the browser to the FastAPI backend** — no relay, no WebRTC, no STUN servers needed.
- **Smaller project**: removed the `.venv` folder from version control. Install dependencies with `pip install -r requirements.txt` or use Docker.
- **Cleaner frontend**: ~40% fewer lines, no nested raw HTML strings for layout.
- **Preview webcam**: also uses the same direct-JS approach — click "Predict Frame" and it captures + sends to the backend in one step, no page rerun needed.

## Quick start (Docker)

```bash
docker compose up --build
```

- Frontend: http://localhost:8501
- Backend API: http://localhost:8000
- API docs: http://localhost:8000/docs

## Quick start (local)

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Frontend (new terminal)
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

## How to use

1. **Add classes** — rename "Class 1", "Class 2", add more if needed.
2. **Add samples** — click "Webcam" to record frames live, or "Upload Files" to use existing images. Aim for 20+ samples per class.
3. **Train** — click "Train Model". Training uses MobileNetV3 feature extraction + logistic regression (fast, ~5–30 seconds).
4. **Preview** — upload a test image or use the webcam to get live predictions.
5. **Export** — download the trained `.pkl` model file.

## Project structure

```
teachable-machine/
├── backend/
│   ├── app/
│   │   ├── api/routes.py       # FastAPI endpoints
│   │   ├── core/config.py      # Settings
│   │   ├── utils/              # File & session helpers
│   │   ├── ml_engine.py        # MobileNetV3 + LogisticRegression
│   │   ├── store.py            # In-memory session store
│   │   └── main.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py                  # Streamlit UI
│   ├── requirements.txt        # streamlit + requests + pillow only
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

## Webcam — why it works now

The original code used `streamlit_webrtc`, which:
- Requires STUN/TURN servers (not included → WebRTC handshake fails on most networks)
- Runs the video callback in a background thread; calling `st.rerun()` (from Start/Stop buttons) kills and restarts the component, resetting the stream and losing all captured frames

The new approach:
- Uses `components.html()` to embed a pure-JS snippet
- Calls `navigator.mediaDevices.getUserMedia()` directly in the browser (no relay needed)
- Batches captured frames and POSTs them via `fetch()` directly to the FastAPI `/upload-sample` endpoint
- Streamlit is not in the frame-capture loop at all — no reruns, no lost frames
