"""
Enhanced Sign Language Detector — Web App
Streamlit + streamlit-webrtc with premium dashboard UI,
live confidence graph, prediction history, and model metrics.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import time
import threading

import av
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

import app as core

# ── Paths ────────────────────────────────────────────────────────────────────
METRICS_PATH = Path(__file__).parent / "models" / "sequence_metrics.txt"
LABELS_PATH  = Path(__file__).parent / "models" / "sequence_labels.npy"

# ── Shared state (thread-safe via lock) ──────────────────────────────────────
_lock = threading.Lock()


@dataclass
class SharedState:
    label: str = "--"
    confidence: float = 0.0
    mode: str = "none"
    status: str = "Waiting for hand"
    fps: float = 0.0
    history: list = field(default_factory=list)          # last N (label, conf, ts)
    conf_series: list = field(default_factory=list)      # last 60 confidence floats
    hand_detected: bool = False
    total_predictions: int = 0
    session_signs: dict = field(default_factory=dict)    # label → count


_shared = SharedState()

# ── Video Processor ──────────────────────────────────────────────────────────

class SignVideoProcessor:
    def __init__(self):
        self.hand_tracker    = core.create_hand_tracker()
        self.classifier      = core.load_classifier()
        self.sequence_model, self.sequence_labels = core.load_sequence_model()
        self.sequence_frames : deque = deque(maxlen=90)
        self.pred_history    : deque = deque(maxlen=core.SMOOTHING_WINDOW)
        self.frame_index     = 0
        self.previous_time   = time.time()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        global _shared
        image  = frame.to_ndarray(format="bgr24")
        result = core.process_frame(image, self.hand_tracker, self.frame_index)
        self.frame_index += 1

        landmark_array = core.extract_landmark_array(result)
        core.draw_hand_landmarks(image, result)

        if landmark_array is not None:
            self.sequence_frames.append(landmark_array)
        else:
            self.sequence_frames.clear()
            self.pred_history.clear()

        mode       = "none"
        status     = "No hand detected" if landmark_array is None else "Analyzing…"
        label      = "--"
        confidence = 0.0
        hand_det   = landmark_array is not None

        seq_pred: Optional[tuple[str, float]] = None
        if self.sequence_model is not None and self.sequence_labels is not None:
            seq_pred = core.predict_sign_sequence(
                self.sequence_model, self.sequence_labels, self.sequence_frames
            )

        if seq_pred is not None:
            label, confidence = core.smooth_prediction(self.pred_history, *seq_pred)
            label, confidence = core.apply_confidence_threshold(label, confidence)
            mode   = "sequence"
            status = "Sequence model active"
        elif self.classifier is None:
            mode   = "none"
            status = "No trained model found"
        elif landmark_array is not None:
            fp = core.predict_sign(self.classifier, landmark_array)
            label, confidence = core.smooth_prediction(self.pred_history, *fp)
            label, confidence = core.apply_confidence_threshold(label, confidence)
            mode   = "single-frame"
            status = "Fallback model active"

        fps, self.previous_time = core.calculate_fps(self.previous_time)
        core.draw_ui_panel(
            image,
            sign_label=label,
            confidence=confidence,
            mode_text=mode,
            status_text=status,
            fps=fps,
        )

        # ── Update shared state ──────────────────────────────────────────────
        with _lock:
            _shared.label        = label
            _shared.confidence   = confidence
            _shared.mode         = mode
            _shared.status       = status
            _shared.fps          = fps
            _shared.hand_detected = hand_det

            _shared.conf_series.append(round(confidence, 3))
            if len(_shared.conf_series) > 60:
                _shared.conf_series.pop(0)

            if label not in ("--", "Unknown") and confidence >= core.PREDICTION_CONFIDENCE_THRESHOLD:
                _shared.total_predictions += 1
                _shared.session_signs[label] = _shared.session_signs.get(label, 0) + 1
                # add to history if different from last
                if not _shared.history or _shared.history[-1]["label"] != label:
                    _shared.history.append({
                        "label": label,
                        "confidence": round(confidence, 3),
                        "time": time.strftime("%H:%M:%S"),
                    })
                    if len(_shared.history) > 50:
                        _shared.history.pop(0)

        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def __del__(self):
        if hasattr(self, "hand_tracker"):
            self.hand_tracker.close()


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_metrics_text() -> str:
    if METRICS_PATH.exists():
        return METRICS_PATH.read_text(encoding="utf-8")
    return "No metrics file found. Train a model first."


def load_label_names() -> list[str]:
    if LABELS_PATH.exists():
        return list(np.load(LABELS_PATH, allow_pickle=False))
    return []


def conf_bar_html(value: float, label: str = "") -> str:
    pct   = int(value * 100)
    color = "#22c55e" if pct >= 70 else "#f59e0b" if pct >= 40 else "#ef4444"
    return f"""
    <div style="margin:4px 0">
      <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#9ca3af;margin-bottom:2px">
        <span>{label}</span><span>{pct}%</span>
      </div>
      <div style="background:#1e2330;border-radius:6px;height:10px;overflow:hidden">
        <div style="width:{pct}%;height:100%;background:{color};border-radius:6px;
                    transition:width 0.3s ease"></div>
      </div>
    </div>"""


def sparkline_svg(values: list[float], w: int = 320, h: int = 60) -> str:
    if len(values) < 2:
        return ""
    n   = len(values)
    xs  = [i / (n - 1) * w for i in range(n)]
    ys  = [h - v * h for v in values]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    fill_pts = f"0,{h} " + pts + f" {w},{h}"
    return f"""
    <svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:60px">
      <defs>
        <linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#6366f1" stop-opacity="0.4"/>
          <stop offset="100%" stop-color="#6366f1" stop-opacity="0"/>
        </linearGradient>
      </defs>
      <polygon points="{fill_pts}" fill="url(#sg)"/>
      <polyline points="{pts}" fill="none" stroke="#818cf8" stroke-width="2"
                stroke-linejoin="round" stroke-linecap="round"/>
    </svg>"""


# ── Page config & CSS ─────────────────────────────────────────────────────────

def setup_page() -> None:
    st.set_page_config(
        page_title="SignSense · Detector",
        page_icon="🤟",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&display=swap');

      html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
      code, .stCode              { font-family: 'DM Mono', monospace; }

      /* ── Base ── */
      .stApp                     { background: #080b12; color: #e2e8f0; }
      section[data-testid="stSidebar"] { background: #0d1117 !important; border-right: 1px solid #1e2330; }
      .block-container           { padding: 1.4rem 2rem 2rem; max-width: 1300px; }
      #MainMenu, footer, header  { visibility: hidden; }

      /* ── Cards ── */
      .card {
        background: #0d1117;
        border: 1px solid #1e2330;
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 14px;
      }
      .card-title {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #6366f1;
        margin-bottom: 6px;
      }
      .big-label {
        font-size: 2.8rem;
        font-weight: 800;
        line-height: 1;
        color: #f1f5f9;
        letter-spacing: -0.02em;
      }
      .sub-text {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 4px;
      }

      /* ── Status badge ── */
      .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
      }
      .badge-green  { background: #052e16; color: #4ade80; border: 1px solid #166534; }
      .badge-yellow { background: #1c1407; color: #fbbf24; border: 1px solid #78350f; }
      .badge-red    { background: #1c0707; color: #f87171; border: 1px solid #7f1d1d; }
      .badge-gray   { background: #111827; color: #6b7280; border: 1px solid #374151; }

      /* ── History pill ── */
      .hist-row {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 7px 10px;
        border-radius: 10px;
        margin-bottom: 5px;
        background: #111827;
        border: 1px solid #1e2330;
        animation: fadeIn .25s ease;
      }
      .hist-sign  { font-weight: 700; font-size: 1rem; color: #818cf8; flex:1 }
      .hist-conf  { font-size: 0.72rem; color: #6b7280; }
      .hist-time  { font-size: 0.68rem; color: #374151; font-family:'DM Mono',monospace }

      @keyframes fadeIn { from{opacity:0;transform:translateY(-4px)} to{opacity:1;transform:translateY(0)} }

      /* ── Metrics ── */
      [data-testid="stMetric"]      { background:#0d1117; border:1px solid #1e2330; border-radius:14px; padding:12px 16px; }
      [data-testid="stMetricLabel"] { color:#6b7280 !important; font-size:0.72rem !important; text-transform:uppercase; letter-spacing:.08em; }
      [data-testid="stMetricValue"] { color:#f1f5f9 !important; font-weight:800; }
      [data-testid="stMetricDelta"] { font-size:0.72rem; }

      /* ── Video wrapper ── */
      div[data-testid="stVideo"] video,
      .stWebRtcVideo video {
        border-radius: 18px;
        border: 1px solid #1e2330;
        box-shadow: 0 12px 40px rgba(0,0,0,.5);
      }

      /* ── Expander ── */
      details summary { color: #6366f1 !important; font-weight: 600; }

      /* ── Scrollable log ── */
      .hist-scroll { max-height: 260px; overflow-y: auto; padding-right: 4px; }
      .hist-scroll::-webkit-scrollbar { width: 4px; }
      .hist-scroll::-webkit-scrollbar-thumb { background: #1e2330; border-radius: 4px; }
    </style>
    """, unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🤟 SignSense")
        st.markdown("<div style='height:1px;background:#1e2330;margin:8px 0 16px'></div>", unsafe_allow_html=True)

        labels = load_label_names()
        if labels:
            st.markdown("**Loaded Signs**")
            cols = st.columns(2)
            for i, lbl in enumerate(labels):
                cols[i % 2].markdown(
                    f"<div style='background:#111827;border:1px solid #1e2330;border-radius:8px;"
                    f"padding:5px 10px;margin:3px 0;font-size:0.8rem;color:#a5b4fc'>{lbl}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No labels found. Train a model first.")

        st.markdown("<div style='height:1px;background:#1e2330;margin:16px 0'></div>", unsafe_allow_html=True)
        st.markdown("**Thresholds**")
        st.markdown(
            f"<div class='sub-text'>Confidence threshold: "
            f"<code style='color:#818cf8'>{core.PREDICTION_CONFIDENCE_THRESHOLD:.0%}</code></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='sub-text'>Smoothing window: "
            f"<code style='color:#818cf8'>{core.SMOOTHING_WINDOW} frames</code></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:1px;background:#1e2330;margin:16px 0'></div>", unsafe_allow_html=True)
        with st.expander("📄 Model Metrics"):
            st.code(load_metrics_text(), language="text")

        st.markdown("<div style='height:1px;background:#1e2330;margin:16px 0'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='sub-text' style='text-align:center'>Show hand · press Start<br>"
            "Signs: yes · no · hello · iloveyou · thanks</div>",
            unsafe_allow_html=True,
        )


# ── Main layout ───────────────────────────────────────────────────────────────

def main() -> None:
    setup_page()
    render_sidebar()

    # Header
    st.markdown(
        "<h1 style='font-size:2.1rem;font-weight:800;letter-spacing:-0.03em;margin-bottom:0'>"
        "Sign Language Detector</h1>"
        "<p style='color:#475569;margin-top:4px;font-size:0.9rem'>"
        "Real-time ASL recognition · MediaPipe + LSTM sequence model</p>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:1px;background:#1e2330;margin:12px 0 20px'></div>", unsafe_allow_html=True)

    # ── Row 1: video + live stats ──────────────────────────────────────────────
    vid_col, stats_col = st.columns([3, 2], gap="large")

    with vid_col:
        webrtc_ctx = webrtc_streamer(
            key="sign-detector",
            mode=WebRtcMode.SENDRECV,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=SignVideoProcessor,
            async_processing=True,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        )

    with stats_col:
        # Live prediction card
        with _lock:
            lbl   = _shared.label
            conf  = _shared.confidence
            mode  = _shared.mode
            stat  = _shared.status
            fps   = _shared.fps
            hdet  = _shared.hand_detected
            cseries = list(_shared.conf_series)
            hist    = list(reversed(_shared.history[-8:]))
            total   = _shared.total_predictions
            signs   = dict(_shared.session_signs)

        # Badge
        if hdet and lbl not in ("--", "Unknown"):
            badge_cls, badge_txt = "badge-green", "● DETECTING"
        elif hdet:
            badge_cls, badge_txt = "badge-yellow", "● HAND FOUND"
        else:
            badge_cls, badge_txt = "badge-gray", "● NO HAND"

        pct = int(conf * 100)
        bar_color = "#22c55e" if pct >= 70 else "#f59e0b" if pct >= 40 else "#ef4444"

        st.markdown(f"""
        <div class="card">
          <div class="card-title">Live Prediction</div>
          <div class="big-label">{lbl}</div>
          <div style="margin:10px 0 4px">
            <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#64748b;margin-bottom:4px">
              <span>Confidence</span><span style="color:{bar_color};font-weight:700">{pct}%</span>
            </div>
            <div style="background:#1e2330;border-radius:8px;height:12px;overflow:hidden">
              <div style="width:{pct}%;height:100%;background:{bar_color};border-radius:8px;
                          transition:width .4s ease"></div>
            </div>
          </div>
          <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap">
            <span class="badge {badge_cls}">{badge_txt}</span>
            <span class="badge badge-gray" style="color:#818cf8;border-color:#312e81;background:#1e1b4b">
              {mode.upper()}
            </span>
          </div>
          <div class="sub-text" style="margin-top:8px">{stat} &nbsp;·&nbsp; {fps:.1f} FPS</div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence graph
        st.markdown(f"""
        <div class="card">
          <div class="card-title">Confidence · Last 60 Frames</div>
          {sparkline_svg(cseries)}
          <div style="display:flex;justify-content:space-between;font-size:0.68rem;color:#374151;margin-top:2px">
            <span>older</span><span>now</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # History
        hist_html = "".join(
            f"<div class='hist-row'>"
            f"<span class='hist-sign'>{h['label']}</span>"
            f"<span class='hist-conf'>{int(h['confidence']*100)}%</span>"
            f"<span class='hist-time'>{h['time']}</span>"
            f"</div>"
            for h in hist
        ) or "<div class='sub-text' style='padding:8px'>No predictions yet.</div>"

        st.markdown(f"""
        <div class="card">
          <div class="card-title">Recent Signs</div>
          <div class="hist-scroll">{hist_html}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Row 2: session stats ───────────────────────────────────────────────────
    st.markdown("<div style='height:1px;background:#1e2330;margin:8px 0 18px'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.7rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:#6366f1;margin-bottom:10px'>Session Statistics</div>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Predictions", total)
    m2.metric("Unique Signs", len(signs))
    m3.metric("Active Mode", mode.title() if mode != "none" else "—")
    top_sign = max(signs, key=signs.get) if signs else "—"
    m4.metric("Top Sign", top_sign)

    # Per-sign breakdown
    if signs:
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        max_count = max(signs.values()) or 1
        bars_html = "".join(conf_bar_html(v / max_count, k) for k, v in sorted(signs.items(), key=lambda x: -x[1]))
        st.markdown(f"""
        <div class="card">
          <div class="card-title">Sign Frequency (this session)</div>
          {bars_html}
        </div>
        """, unsafe_allow_html=True)

    # ── Auto-refresh while streaming ──────────────────────────────────────────
    if webrtc_ctx and webrtc_ctx.state.playing:
        time.sleep(0.35)
        st.rerun()


if __name__ == "__main__":
    main()
