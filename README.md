# Traffic Flow Prediction System

Real-time traffic density prediction from video using CNN-BiLSTM, YOLO11, and GNN fusion.

## Architecture

```
Video → YOLO11 detection → CNN-BiLSTM prediction → Kalman smoothing → Display
           ↓                        ↑
      ByteTrack IDs          Context encoder
      (unique counts)        (weather + time)
```

### Models
- **CNN-BiLSTM with Temporal Attention** (`models/cnn_bilstm.py`) — shared-weight CNN encodes each frame spatially; BiLSTM models the temporal sequence; attention weights which frames matter most
- **Context Encoder** (`models/context_encoder.py`) — encodes time-of-day, day-of-week, weather, temperature and visibility into a 32-dim vector fused into predictions
- **Kalman Smoother** (`models/kalman.py`) — RTS smoother for noise-free density curves
- **Multi-camera GNN** (`models/graph_fusion.py`) — propagates traffic states across a road network graph built from GPS coordinates

### Pipeline
- **YOLO11 + ByteTrack** (`video_pipeline/vehicle_detector.py`) — detects and tracks vehicles; counts each unique vehicle exactly once
- **Online Learner** (`training/online_learner.py`) — replay-buffer based incremental fine-tuning during live streams
- **Grad-CAM** (`utils/gradcam.py`) — heatmaps showing which road regions drove each prediction

## Quick Start

### UI (recommended)
```bash
pip install -r requirements.txt
streamlit run frontend/app_video.py
```

## UI Tabs

| Tab | What it does |
|-----|-------------|
| Video Link | Paste any public video link, fetch it and run the full pipeline (also has a library of saved clips) |
| Upload | Upload a local video file and run the full pipeline |
| Live Monitor | Real-time feed from a video link, looped video file, RTSP/HTTP camera or webcam |
| Network Fusion | Simulate multi-camera road network density fusion |

No live CCTV? Paste a traffic video link in **Live Monitor** — it plays as a simulated live camera
(recordings loop, live streams run as-is). If the stream can't be opened directly, a local copy is
fetched and looped automatically.

The UI uses a dark theme defined in `.streamlit/config.toml`.

## Live Stream Features
- Per-frame vehicle type counts (cars, trucks, buses, motorcycles)
- Passed-by tracking — each vehicle counted once as it exits the scene
- **Online Learning** — model continuously fine-tunes on live detections
- **Incident Alerts** — fires on high density or rapid traffic spikes


## Requirements

```
numpy<2  torch  scikit-learn  pykalman  pandas
opencv-python  ultralytics  streamlit  plotly  yt-dlp  pyyaml
```
## Deployment URL

[https://traffic-flow-predictiongit-7jsokhdenoixm8quspv3mh.streamlit.app/](https://traffic-flow-predictiongit-7jsokhdenoixm8quspv3mh.streamlit.app/)
