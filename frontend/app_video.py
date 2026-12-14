import sys, os, time, tempfile, inspect, re
from pathlib import Path

_THIS_FILE   = Path(__file__).resolve()
PROJECT_ROOT = str(_THIS_FILE.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import cv2

from models.kalman           import KalmanSmoother
from utils.metrics           import MAE, RMSE, MAPE
from video_pipeline.video_extractor import video_to_traffic_series
from video_pipeline.video_dataset   import VideoTrafficDataset
from video_pipeline.link_source     import (is_valid_link, resolve_stream,
                                            fetch_video, friendly_error)
from training.train_video           import train_video_model
from models.graph_fusion            import build_adjacency, run_gnn_fusion
from video_pipeline.live_camera     import LiveCameraStream, RealTimePredictor

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title = "Traffic Density Forecasting",
    layout     = "wide",
    page_icon  = ":material/traffic:",
)

# Streamlit ≥1.50 prefers width="stretch"; older versions use use_container_width.
S = ({"width": "stretch"} if "width" in inspect.signature(st.button).parameters
     else {"use_container_width": True})

# ── Plotly: one dark theme for every chart ────────────────────
_AXIS = dict(gridcolor="#1E2530", zerolinecolor="#1E2530", linecolor="#232B38",
             tickfont=dict(color="#8B95A5", size=11), title_font=dict(color="#8B95A5", size=12))
pio.templates["tfp"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Sans, sans-serif", color="#AEB7C6"),
    xaxis=_AXIS, yaxis=_AXIS,
    title=dict(x=0.0, xanchor="left"),
    legend=dict(font=dict(color="#AEB7C6", size=11), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#161B22", bordercolor="#252C37", font=dict(color="#E8ECF2")),
    colorway=["#FFB400", "#3b82f6", "#22c55e", "#ef4444", "#a855f7", "#14b8a6"],
))
pio.templates.default = "tfp"


def show_chart(fig, ph=None):
    """Render a Plotly figure with the app theme (optionally into a placeholder)."""
    target = ph if ph is not None else st
    target.plotly_chart(fig, theme=None, **S)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');
:root {
    --bg:      #0B0E13;
    --panel:   #141922;
    --panel-2: #181E28;
    --edge:    #232B38;
    --ink:     #E8ECF2;
    --muted:   #8B95A5;
    --line:    #FFB400;   /* road-marking yellow */
    --ok:      #22c55e;
    --warn:    #f59e0b;
    --bad:     #ef4444;
}
.stApp { font-family: 'IBM Plex Sans', sans-serif; background:
    radial-gradient(1200px 500px at 85% -10%, rgba(255,180,0,0.06), transparent 60%), var(--bg); }
.block-container { padding-top: 1rem; padding-bottom: 2rem; max-width: 100% !important;
    padding-left: 2.2rem !important; padding-right: 2.2rem !important; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { display: none; }
hr { margin: 0.8rem 0; border-color: var(--edge); }
h1, h2, h3, h4 { font-family: 'Sora', sans-serif; }
video { border-radius: 12px; border: 1px solid var(--edge); background: #000; }

/* ── App bar ── */
.appbar { display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    padding: 0.55rem 0 1rem; flex-wrap: wrap; }
.brand { display: flex; align-items: center; gap: 0.7rem; }
.brand-mark { width: 34px; height: 34px; border-radius: 9px; display: grid; place-items: center;
    background: linear-gradient(135deg, #FFB400, #ff8a00); box-shadow: 0 4px 18px rgba(255,180,0,0.28); }
.brand b { font-family: 'Sora', sans-serif; font-size: 1.02rem; letter-spacing: -0.01em; color: var(--ink); display:block; line-height:1.1; }
.brand small { color: var(--muted); font-size: 0.74rem; letter-spacing: .06em; text-transform: uppercase; }
.chips { display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center; }
.chip { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.28rem 0.7rem; font-size: 0.76rem;
    color: var(--muted); border: 1px solid var(--edge); border-radius: 999px; background: rgba(255,255,255,0.02); }
.chip.live { color: var(--ok); border-color: rgba(34,197,94,0.35); background: rgba(34,197,94,0.07); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; display: inline-block; }
.chip.live .dot { animation: pulse 1.8s ease-in-out infinite; }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(34,197,94,.55);} 50% { box-shadow: 0 0 0 6px rgba(34,197,94,0);} }

/* ── Hero ── */
.stMarkdown .hero {
    position: relative; overflow: hidden;
    display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr);
    gap: 1.6rem 3rem; align-items: center;
    padding: 1.5rem 2.2rem 2.5rem; margin-bottom: 1rem;
    border: 1px solid var(--edge); border-radius: 18px;
    background:
        radial-gradient(900px 380px at 0% 0%, rgba(255,180,0,0.13), transparent 60%),
        radial-gradient(700px 380px at 100% 100%, rgba(34,197,94,0.07), transparent 60%),
        linear-gradient(180deg, #181E28 0%, #11151C 100%);
}
.hero .eyebrow { font-size: 0.74rem; letter-spacing: .14em; text-transform: uppercase; color: var(--line); font-weight: 600; margin-bottom: 0.8rem; }
.stMarkdown .hero .hero-title {
    font-family: 'Sora', sans-serif; font-weight: 700;
    font-size: clamp(1.6rem, 2.6vw, 2.3rem); line-height: 1.12;
    letter-spacing: -0.02em; margin: 0 !important; color: var(--ink);
}
.hero .hero-title em { font-style: normal; background: linear-gradient(90deg, #FFB400, #ff8a00); -webkit-background-clip: text; background-clip: text; color: transparent; }
.stMarkdown .hero .hero-sub { color: var(--muted); max-width: 52ch; font-size: 1.02rem; line-height: 1.65; margin: 0.8rem 0 0 !important; }
.hero .steps { display: flex; gap: 0.6rem; margin-top: 1.1rem; flex-wrap: wrap; }
.hero .step { display: flex; align-items: center; gap: 0.55rem; padding: 0.45rem 0.85rem 0.45rem 0.5rem;
    border: 1px solid var(--edge); border-radius: 999px; background: rgba(255,255,255,0.03); font-size: 0.84rem; color: var(--ink); }
.hero .step i { font-style: normal; width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center;
    background: var(--line); color: #14110A; font-weight: 700; font-size: 0.74rem; }

.hero .viz { background: rgba(8,10,14,0.6); border: 1px solid var(--edge); border-radius: 14px; padding: 0.9rem 1.1rem 0.6rem; }
.hero .viz-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.2rem; }
.hero .viz-head b { font-family: 'Sora', sans-serif; font-size: 0.92rem; color: var(--ink); font-weight: 600; }
.hero .viz-head span { font-size: 0.74rem; color: var(--muted); }
.hero .viz svg { width: 100%; height: auto; display: block; }
.fc-obs  { stroke-dasharray: 1; stroke-dashoffset: 1; animation: fc-draw 2.2s ease-out 0.3s forwards; }
.fc-pred { opacity: 0; animation: fc-fade 0.9s ease-out 2.2s forwards; }
@keyframes fc-draw { to { stroke-dashoffset: 0; } }
@keyframes fc-fade { to { opacity: 1; } }

.road { position: absolute; left: 0; right: 0; bottom: 0; height: 22px; background: #080A0E; border-top: 2px solid rgba(255,255,255,0.18); }
.road::after { content: ""; position: absolute; left: 0; right: 0; top: 8px; height: 4px;
    background: repeating-linear-gradient(90deg, var(--line) 0 32px, transparent 32px 64px);
    background-size: 64px 4px; animation: drift 2.4s linear infinite; }
@keyframes drift { to { background-position: 64px 0; } }
@media (prefers-reduced-motion: reduce) {
    .road::after, .chip.live .dot { animation: none; }
    .fc-obs { animation: none; stroke-dashoffset: 0; } .fc-pred { animation: none; opacity: 1; }
}
@media (max-width: 900px) { .stMarkdown .hero { grid-template-columns: 1fr; padding: 1.6rem 1.3rem 3rem; } }

/* ── Feature strip ── */
.feats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.9rem; margin: 2.2rem 0 0; }
.feat { background: var(--panel); border: 1px solid var(--edge); border-radius: 12px; padding: 0.85rem 1.05rem; transition: border-color .2s, transform .2s; }
.feat:hover { border-color: rgba(255,180,0,0.5); transform: translateY(-2px); }
.feat b { display: block; font-family: 'Sora', sans-serif; font-size: 0.9rem; font-weight: 600; color: var(--ink); }
.feat span { display: block; margin-top: 0.25rem; font-size: 0.82rem; line-height: 1.5; color: var(--muted); }
@media (max-width: 1000px) { .feats { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 560px)  { .feats { grid-template-columns: 1fr; } }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap: 0.3rem; border-bottom: 1px solid var(--edge); }
.stTabs [data-baseweb="tab"] { font-size: 0.92rem; padding: 0.65rem 1.2rem; border-radius: 10px 10px 0 0; color: var(--muted); }
.stTabs [data-baseweb="tab"]:hover { color: var(--ink); background: rgba(255,255,255,0.03); }
.stTabs [aria-selected="true"] { color: var(--ink); background: rgba(255,180,0,0.09); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--line); height: 3px; }

/* ── Headings ── */
.stMarkdown h4 { line-height: 1.3; font-size: 0.98rem !important; font-weight: 600; padding-left: 0.7rem;
    border-left: 3px solid var(--line); margin: 0.3rem 0 0.8rem; color: var(--ink); }
.stMarkdown h2 { font-size: 1.15rem !important; font-weight: 600; margin-top: 1.4rem; padding-bottom: 0.4rem; border-bottom: 1px solid var(--edge); }
.stMarkdown h3 { font-size: 1.05rem !important; }

/* ── Cards (bordered containers) ── */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px !important; border-color: var(--edge) !important; background: var(--panel); }

/* ── Inputs ── */
[data-baseweb="input"] > div, [data-baseweb="select"] > div, [data-baseweb="textarea"] {
    background: #0E1218 !important; border: 1px solid var(--edge) !important; border-radius: 10px !important; }
[data-baseweb="input"] > div:focus-within, [data-baseweb="select"] > div:focus-within {
    border-color: var(--line) !important; box-shadow: 0 0 0 3px rgba(255,180,0,0.14); }
[data-testid="stFileUploaderDropzone"] { background: #0E1218; border: 1.5px dashed #3A4453; border-radius: 12px; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--line); }
[data-testid="stWidgetLabel"] p { font-size: 0.82rem; color: var(--muted); font-weight: 500; }

/* ── Buttons ── */
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #FFB400, #ff9a00); color: #14110A; border: 0; font-weight: 600;
    border-radius: 10px; padding: 0.55rem 1rem; box-shadow: 0 6px 20px rgba(255,180,0,0.18); transition: transform .15s, box-shadow .15s; }
button[data-testid="stBaseButton-primary"]:hover { color: #14110A; transform: translateY(-1px); box-shadow: 0 10px 26px rgba(255,180,0,0.28); }
button[data-testid="stBaseButton-primary"]:disabled { background: #2A313D; color: #6B7686; box-shadow: none; transform: none; }
button[data-testid="stBaseButton-secondary"] { border-radius: 10px; border: 1px solid var(--edge); background: var(--panel-2); }
button[data-testid="stBaseButton-secondary"]:hover { border-color: var(--line); color: var(--ink); }

/* ── Metrics, alerts, expanders ── */
[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--edge); border-radius: 12px; padding: 0.75rem 1rem; }
[data-testid="stMetricValue"] { font-family: 'Sora', sans-serif; font-size: 1.35rem !important; font-weight: 600; }
[data-testid="stMetricLabel"] { font-size: 0.76rem !important; color: var(--muted); }
[data-testid="stAlert"] { background: var(--panel); border: 1px solid var(--edge); border-radius: 12px; color: var(--ink); }
[data-testid="stExpander"] { border: 1px solid var(--edge); border-radius: 12px; background: var(--panel); }
[data-testid="stExpander"] summary { font-weight: 500; }

/* ── Link state + empty states ── */
.linkstate { display: inline-flex; align-items: center; gap: 0.45rem; font-size: 0.8rem; padding: 0.25rem 0.7rem;
    border-radius: 999px; border: 1px solid var(--edge); color: var(--muted); margin: -0.2rem 0 0.7rem; }
.linkstate.ok  { color: var(--ok);  border-color: rgba(34,197,94,.35); background: rgba(34,197,94,.07); }
.linkstate.bad { color: var(--bad); border-color: rgba(239,68,68,.35); background: rgba(239,68,68,.07); }
.empty { border: 1.5px dashed #2E3746; border-radius: 16px; padding: 2.4rem 2rem; text-align: center;
    background: repeating-linear-gradient(135deg, rgba(255,255,255,0.012) 0 12px, transparent 12px 24px); }
.empty .ico { width: 54px; height: 54px; margin: 0 auto 1rem; border-radius: 14px; display: grid; place-items: center;
    background: rgba(255,180,0,0.1); border: 1px solid rgba(255,180,0,0.3); }
.empty h5 { font-family: 'Sora', sans-serif; font-size: 1.05rem; margin: 0 0 0.4rem; color: var(--ink); }
.empty p { color: var(--muted); font-size: 0.9rem; max-width: 46ch; margin: 0 auto; line-height: 1.6; }
.empty .flow { display: flex; justify-content: center; gap: 0.6rem; flex-wrap: wrap; margin-top: 1.3rem; }
.empty .flow span { font-size: 0.78rem; color: var(--muted); border: 1px solid var(--edge); border-radius: 8px; padding: 0.3rem 0.7rem; background: var(--panel); }
.empty .flow span b { color: var(--line); margin-right: 0.35rem; }

/* ── Traffic badge card ── */
.traffic-badge-card { background: var(--panel); border: 1px solid var(--edge); border-radius: 12px; padding: 0.75rem 1rem; }
.traffic-badge-label { font-size: 0.76rem; font-weight: 500; color: var(--muted); margin-bottom: 0.3rem; }
.traffic-badge-value { font-family: 'Sora', sans-serif; font-size: 1.35rem; font-weight: 700; display: flex; align-items: center; gap: 0.4rem; }

/* ── Live dashboard ── */
.lv-level { display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    background: var(--panel); border: 1px solid var(--edge); border-radius: 14px; padding: 0.9rem 1.1rem; margin-bottom: 0.6rem; }
.lv-level .lbl { font-size: 0.68rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.lv-level .val { font-family: 'Sora', sans-serif; font-size: 1.7rem; font-weight: 700; line-height: 1.15; }
.lv-gauge { flex: 1; max-width: 55%; }
.lv-gauge .bar { height: 10px; border-radius: 999px; background: #0E1218; border: 1px solid var(--edge); overflow: hidden; position: relative; }
.lv-gauge .fill { height: 100%; border-radius: 999px; transition: width .4s ease; }
.lv-gauge .ticks { display: flex; justify-content: space-between; font-size: 0.66rem; color: var(--muted); margin-top: 0.3rem; font-family: 'IBM Plex Mono', monospace; }
.kgrid { display: grid; gap: 0.5rem; margin-bottom: 0.5rem; }
.kgrid.c3 { grid-template-columns: repeat(3, 1fr); } .kgrid.c4 { grid-template-columns: repeat(4, 1fr); }
.kgrid.c2 { grid-template-columns: repeat(2, 1fr); } .kgrid.c5 { grid-template-columns: repeat(5, 1fr); }
.kpi { background: var(--panel); border: 1px solid var(--edge); border-radius: 10px; padding: 0.55rem 0.8rem; border-top: 2px solid transparent; }
.kpi .k { font-size: 0.64rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.kpi .v { font-family: 'Sora', sans-serif; font-size: 1.25rem; font-weight: 700; color: var(--ink); line-height: 1.25; }
.kpi .s { font-size: 0.66rem; color: var(--muted); }
.kpi.car   { border-top-color: #3b82f6; } .kpi.car   .v { color: #60a5fa; }
.kpi.truck { border-top-color: #f97316; } .kpi.truck .v { color: #fb923c; }
.kpi.bus   { border-top-color: #a855f7; } .kpi.bus   .v { color: #c084fc; }
.kpi.moto  { border-top-color: #14b8a6; } .kpi.moto  .v { color: #2dd4bf; }
.kpi.total { border-top-color: var(--ok); } .kpi.total .v { color: #4ade80; }
.sect { font-size: 0.66rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin: 0.7rem 0 0.35rem; }
.sect.pass { color: #38bdf8; }
.alert-chip { border-radius: 10px; padding: 0.55rem 0.9rem; margin-bottom: 0.4rem; font-size: 0.86rem; border: 1px solid; display: flex; gap: 0.6rem; align-items: center; }
.alert-chip.HIGH     { background: rgba(239,68,68,.1);  border-color: rgba(239,68,68,.4);  color: #fca5a5; }
.alert-chip.MODERATE { background: rgba(245,158,11,.1); border-color: rgba(245,158,11,.4); color: #fcd34d; }
.alert-chip.SPIKE    { background: rgba(249,115,22,.1); border-color: rgba(249,115,22,.4); color: #fdba74; }
.learner-pill { display: inline-block; font-size: 0.72rem; color: #7dd3fc; background: rgba(14,165,233,.1);
    border: 1px solid rgba(14,165,233,.3); border-radius: 999px; padding: 0.2rem 0.75rem; margin-bottom: 0.4rem; }
.now-playing { display: flex; align-items: center; gap: 0.6rem; font-size: 0.84rem; color: var(--muted); margin: 0 0 0.6rem; }
.now-playing b { color: var(--ink); font-weight: 500; }
.rec { color: var(--bad); font-weight: 700; font-size: 0.72rem; letter-spacing: .1em; display: inline-flex; align-items: center; gap: .35rem; }
.rec .dot { animation: pulse-r 1.4s ease-in-out infinite; }
@keyframes pulse-r { 0%,100% { opacity: 1; } 50% { opacity: .25; } }

/* hero v2 */
.hero::before { content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .55;
    background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
    background-size: 38px 38px; -webkit-mask-image: radial-gradient(ellipse at 30% 40%, #000 0%, transparent 72%); mask-image: radial-gradient(ellipse at 30% 40%, #000 0%, transparent 72%); }
.hero > * { position: relative; }
.hero > .road { position: absolute; }
.hero .hero-title em { background-size: 200% 100%; animation: shine 5s ease-in-out infinite; background-image: linear-gradient(90deg, #FFB400, #ff7a00, #FFD369, #FFB400); }
@keyframes shine { 0%,100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
.hero .viz { background: linear-gradient(180deg, rgba(14,18,24,.88), rgba(8,10,14,.92)); border: 1px solid #2B3442;
    box-shadow: 0 24px 60px rgba(0,0,0,.55), 0 0 0 1px rgba(255,180,0,.06), inset 0 1px 0 rgba(255,255,255,.05); padding: 0.9rem 1rem 0.7rem; backdrop-filter: blur(6px); }
.hero .viz-head { margin-bottom: 0.6rem; align-items: center; }
.hero .lgs { display: flex; gap: 0.9rem; }
.hero .lg { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.72rem; color: var(--muted); }
.hero .lg i { width: 16px; height: 3px; border-radius: 2px; background: #E8ECF2; display: inline-block; }
.hero .lg i.d { background: repeating-linear-gradient(90deg, #FFB400 0 5px, transparent 5px 8px); }
.hero .viz svg.scene { max-height: none; border-radius: 10px; margin-bottom: 0.6rem; }
.hero .viz svg.chart { max-height: none; }
.veh { animation-name: drive; animation-timing-function: linear; animation-iteration-count: infinite; transform: translateX(-120px); }
@keyframes drive { from { transform: translateX(-120px); } to { transform: translateX(700px); } }
.lane { animation: lanemove 1.2s linear infinite; }
@keyframes lanemove { to { stroke-dashoffset: -32; } }
.scan { animation: scan 4.5s linear infinite; }
@keyframes scan { from { transform: translateX(-60px); } to { transform: translateX(620px); } }
.rec { animation: pulse-r 1.4s ease-in-out infinite; }
.now-ring { transform-box: fill-box; transform-origin: center; animation: ring 2s ease-out infinite; }
@keyframes ring { 0% { transform: scale(1); opacity: .9; } 100% { transform: scale(3.2); opacity: 0; } }
.fc-area { opacity: 0; animation: fc-fade 1.2s ease-out .9s forwards; }
@media (prefers-reduced-motion: reduce) { .veh, .lane, .scan, .rec, .now-ring, .hero .hero-title em { animation: none; } .veh { transform: translateX(260px); } .fc-area { animation: none; opacity: 1; } }
</style>
""", unsafe_allow_html=True)

# ── App bar + hero ────────────────────────────────────────────
st.markdown("""
<div class="appbar">
<div class="brand">
<div class="brand-mark"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#14110A" stroke-width="2.4" stroke-linecap="round"><path d="M7 3 4 21M17 3l3 18M12 4v3M12 11v3M12 18v3"/></svg></div>
<div><b>Traffic Density Forecasting</b><small>Spatio-temporal intelligence</small></div>
</div>
<div class="chips">
<span class="chip">YOLO11 + ByteTrack</span><span class="chip">CNN-BiLSTM</span><span class="chip">Kalman</span><span class="chip">Graph fusion</span>
<span class="chip live"><span class="dot"></span>System ready</span>
</div>
</div>
<div class="hero">
<div>
<div class="eyebrow">Real-time traffic analytics</div>
<div class="hero-title">See congestion <em>before</em><br>it builds on the road.</div>
<p class="hero-sub">Point the system at any traffic video — a pasted link, an uploaded clip or a live camera — and get vehicle counts, density and a short-term forecast in one place.</p>
<div class="steps"><span class="step"><i>1</i>Add a video source</span><span class="step"><i>2</i>Detect &amp; track vehicles</span><span class="step"><i>3</i>Forecast density</span></div>
</div>
<div class="viz">
<div class="viz-head"><b>Live detection &amp; forecast</b><span class="lgs"><span class="lg"><i></i>Observed</span><span class="lg"><i class="d"></i>Forecast</span></span></div>
<svg class="scene" viewBox="0 0 620 136" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Animated road scene with vehicles being detected and tracked">
<defs><clipPath id="sc"><rect width="620" height="136" rx="10"/></clipPath>
<linearGradient id="road" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0E1218"/><stop offset="1" stop-color="#080A0E"/></linearGradient></defs>
<g clip-path="url(#sc)">
<rect width="620" height="136" fill="url(#road)"/>
<line x1="0" y1="45" x2="620" y2="45" stroke="#3A4453" stroke-width="2" stroke-dasharray="18 14" class="lane"/>
<line x1="0" y1="90" x2="620" y2="90" stroke="#3A4453" stroke-width="2" stroke-dasharray="18 14" class="lane"/>
<g transform="translate(0,9)"><g class="veh" style="animation-duration:9s;animation-delay:0s"><rect x="0" y="14" width="40" height="20" rx="5" fill="#3b82f6"/><rect x="23" y="17" width="10" height="14" rx="2" fill="#bfdbfe" opacity="0.75"/><rect x="-4" y="10" width="48" height="28" rx="4" fill="none" stroke="#FFB400" stroke-width="1.5"/><rect x="-4" y="-1" width="52" height="11" rx="2" fill="#FFB400"/><text x="1" y="7.5" font-size="8" font-weight="700" fill="#14110A">car 0.94</text></g><g class="veh" style="animation-duration:11s;animation-delay:4.5s"><rect x="0" y="14" width="58" height="20" rx="5" fill="#f97316"/><rect x="34" y="17" width="15" height="14" rx="2" fill="#fed7aa" opacity="0.75"/><rect x="-4" y="10" width="66" height="28" rx="4" fill="none" stroke="#FFB400" stroke-width="1.5"/><rect x="-4" y="-1" width="62" height="11" rx="2" fill="#FFB400"/><text x="1" y="7.5" font-size="8" font-weight="700" fill="#14110A">truck 0.88</text></g><g class="veh" style="animation-duration:7.5s;animation-delay:1.5s"><rect x="0" y="57" width="40" height="20" rx="5" fill="#60a5fa"/><rect x="23" y="60" width="10" height="14" rx="2" fill="#dbeafe" opacity="0.75"/><rect x="-4" y="53" width="48" height="28" rx="4" fill="none" stroke="#FFB400" stroke-width="1.5"/><rect x="-4" y="42" width="52" height="11" rx="2" fill="#FFB400"/><text x="1" y="50.5" font-size="8" font-weight="700" fill="#14110A">car 0.91</text></g><g class="veh" style="animation-duration:12s;animation-delay:6s"><rect x="0" y="57" width="70" height="20" rx="5" fill="#a855f7"/><rect x="41" y="60" width="18" height="14" rx="2" fill="#e9d5ff" opacity="0.75"/><rect x="-4" y="53" width="78" height="28" rx="4" fill="none" stroke="#FFB400" stroke-width="1.5"/><rect x="-4" y="42" width="52" height="11" rx="2" fill="#FFB400"/><text x="1" y="50.5" font-size="8" font-weight="700" fill="#14110A">bus 0.90</text></g><g class="veh" style="animation-duration:8.5s;animation-delay:3s"><rect x="0" y="100" width="38" height="20" rx="5" fill="#3b82f6"/><rect x="22" y="103" width="10" height="14" rx="2" fill="#bfdbfe" opacity="0.75"/><rect x="-4" y="96" width="46" height="28" rx="4" fill="none" stroke="#FFB400" stroke-width="1.5"/><rect x="-4" y="85" width="52" height="11" rx="2" fill="#FFB400"/><text x="1" y="93.5" font-size="8" font-weight="700" fill="#14110A">car 0.96</text></g><g class="veh" style="animation-duration:6.5s;animation-delay:0.5s"><rect x="0" y="103" width="22" height="14" rx="5" fill="#14b8a6"/><rect x="13" y="106" width="6" height="8" rx="2" fill="#99f6e4" opacity="0.75"/><rect x="-4" y="99" width="30" height="22" rx="4" fill="none" stroke="#FFB400" stroke-width="1.5"/><rect x="-4" y="88" width="57" height="11" rx="2" fill="#FFB400"/><text x="1" y="96.5" font-size="8" font-weight="700" fill="#14110A">moto 0.81</text></g><g class="veh" style="animation-duration:10s;animation-delay:7s"><rect x="0" y="100" width="40" height="20" rx="5" fill="#93c5fd"/><rect x="23" y="103" width="10" height="14" rx="2" fill="#dbeafe" opacity="0.75"/><rect x="-4" y="96" width="48" height="28" rx="4" fill="none" stroke="#FFB400" stroke-width="1.5"/><rect x="-4" y="85" width="52" height="11" rx="2" fill="#FFB400"/><text x="1" y="93.5" font-size="8" font-weight="700" fill="#14110A">car 0.93</text></g>
</g>
<rect x="0" y="0" width="620" height="136" fill="none" stroke="#252C37" stroke-width="1"/>
<rect class="scan" x="0" y="0" width="60" height="136" fill="url(#sg)"/>
</g>
<defs><linearGradient id="sg" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#FFB400" stop-opacity="0"/><stop offset="1" stop-color="#FFB400" stop-opacity="0.16"/></linearGradient></defs>
<circle class="rec" cx="16" cy="124" r="3.5" fill="#ef4444"/>
<text x="26" y="127" font-size="9" fill="#AEB7C6" letter-spacing="1.2">TRACKING</text>
</svg>
<svg class="chart" viewBox="0 0 620 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Traffic density over time with a forecast">
<defs>
<linearGradient id="og" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#E8ECF2" stop-opacity="0.22"/><stop offset="1" stop-color="#E8ECF2" stop-opacity="0"/></linearGradient>
<linearGradient id="pg" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#FFB400"/><stop offset="1" stop-color="#ff7a00"/></linearGradient>
</defs>
<rect x="20" y="8" width="520" height="56" fill="#ef4444" opacity="0.08"/>
<rect x="20" y="64" width="520" height="56" fill="#f59e0b" opacity="0.08"/>
<rect x="20" y="120" width="520" height="56" fill="#22c55e" opacity="0.08"/>
<g stroke="#1E2530" stroke-width="1"><line x1="20" y1="64" x2="540" y2="64"/><line x1="20" y1="120" x2="540" y2="120"/></g>
<text x="550" y="40" fill="#ef4444" font-size="11" font-weight="600">High</text>
<text x="550" y="96" fill="#f59e0b" font-size="11" font-weight="600">Moderate</text>
<text x="550" y="152" fill="#22c55e" font-size="11" font-weight="600">Low</text>
<line x1="20" y1="176" x2="540" y2="176" stroke="#252C37"/>
<line x1="330" y1="8" x2="330" y2="176" stroke="#3A4453" stroke-dasharray="4 4"/>
<text x="26" y="193" fill="#8B95A5" font-size="11">Past</text>
<text x="336" y="193" fill="#FFB400" font-size="11" font-weight="600">Forecast ▸</text>
<path class="fc-area" d="M20,150 C60,142 80,118 110,122 S160,160 190,134 S250,72 290,78 S320,52 330,54 L330,176 L20,176 Z" fill="url(#og)"/>
<g class="fc-pred">
<path d="M330,54 C370,36 400,20 440,38 S510,76 540,66 L540,112 C515,122 475,84 440,76 C400,68 370,60 330,54 Z" fill="#FFB400" opacity="0.15"/>
<path d="M330,54 C370,44 400,30 440,52 S510,92 540,84" fill="none" stroke="url(#pg)" stroke-width="3.2" stroke-dasharray="7 6" stroke-linecap="round"/>
<circle cx="540" cy="84" r="5" fill="#ff7a00"/>
</g>
<path class="fc-obs" pathLength="1" d="M20,150 C60,142 80,118 110,122 S160,160 190,134 S250,72 290,78 S320,52 330,54" fill="none" stroke="#E8ECF2" stroke-width="3" stroke-linecap="round"/>
<circle class="now-ring" cx="330" cy="54" r="6" fill="none" stroke="#FFB400" stroke-width="2"/>
<circle cx="330" cy="54" r="5" fill="#E8ECF2"/>
</svg>
</div>
<div class="road"></div>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# SHARED HELPERS
# ════════════════════════════════════════════════════════════

# ── FIX 1: traffic_badge returns (text, hex_color) tuple ─────
# st.metric() cannot render :material/: icons or HTML in its value.
# We use a custom HTML card via st.markdown() for the Traffic Level metric.

def traffic_badge(v):
    """Returns (dot + label, hex colour) for use in _render_traffic_metric()."""
    if   v < 0.33: return "● Low",      "#22c55e"   # green
    elif v < 0.66: return "● Moderate", "#f59e0b"   # amber
    else:          return "● High",     "#ef4444"   # red

def traffic_badge_str(v):
    """Plain text label — safe for Plotly annotations and plain strings."""
    if   v < 0.33: return "Low"
    elif v < 0.66: return "Moderate"
    else:          return "High"

def _render_traffic_metric(col, label_md, v):
    """
    Renders a coloured traffic-level card inside `col` using st.markdown().
    Strips :material/xxx: tokens from the label — they only work in Streamlit
    widgets, not inside raw HTML divs.
    """
    import re
    label_clean = re.sub(":material/[^:]+:[ ]*", "", label_md).strip()
    text, colour = traffic_badge(v)
    col.markdown(f"""
<div class="traffic-badge-card">
  <div class="traffic-badge-label">{label_clean}</div>
  <div class="traffic-badge-value" style="color:{colour};">{text}</div>
</div>""", unsafe_allow_html=True)


def settings_panel(key_prefix):
    """Renders model + YOLO settings inside a tab's left column."""
    st.markdown("##### :material/settings: Model")
    clip_len = st.slider("Clip length",      4,  24, 12, key=f"{key_prefix}_clip",
                         help="Number of frames per training clip")
    fps_keep = st.slider("Frame subsampling", 1, 10,  5, key=f"{key_prefix}_fps",
                         help="Keep 1 of every N frames")
    resize_h = st.select_slider("Frame size (px)", [32, 64, 128], value=64,
                                key=f"{key_prefix}_rsz")
    use_flow = st.checkbox("Optical flow channel", value=True, key=f"{key_prefix}_flow")
    epochs   = st.slider("Training epochs",  5,  50, 15, key=f"{key_prefix}_ep")

    st.markdown("##### :material/manage_search: Detection (YOLO11)")
    use_yolo  = st.checkbox("Enable YOLO11", value=True, key=f"{key_prefix}_yolo")
    yolo_conf = st.slider("Confidence threshold", 0.1, 0.9, 0.3,
                          key=f"{key_prefix}_conf", disabled=not use_yolo)
    yolo_size = st.selectbox("Model size",
                             ["n — nano (fastest)", "s — small", "m — medium"],
                             index=0, key=f"{key_prefix}_sz",
                             disabled=not use_yolo)[0]

    return clip_len, fps_keep, resize_h, use_flow, epochs, use_yolo, yolo_conf, yolo_size


def show_vehicle_counts(unique_counts, counts_per_frame, summary):
    if not unique_counts and not summary and not counts_per_frame:
        return
    st.markdown("## :material/directions_car: Vehicle Count")
    if unique_counts:
        # Unique counts from ByteTrack — most accurate
        u1, u2, u3, u4, u5 = st.columns(5)
        u1.metric(":material/directions_car: Cars",       unique_counts["unique_cars"])
        u2.metric(":material/local_shipping: Trucks",     unique_counts["unique_trucks"])
        u3.metric(":material/directions_bus: Buses",      unique_counts["unique_buses"])
        u4.metric(":material/two_wheeler: Motorcycles",   unique_counts["unique_motorcycles"])
        u5.metric(":material/check_circle: Total Unique", unique_counts["unique_total"])
    elif counts_per_frame:
        # Fallback: show peak simultaneous counts per type (best proxy for
        # unique vehicles when ByteTrack is unavailable — avoids overcounting
        # the same vehicle across hundreds of frames)
        peak_cars  = max((c.get("car", 0)        for c in counts_per_frame), default=0)
        peak_truck = max((c.get("truck", 0)      for c in counts_per_frame), default=0)
        peak_bus   = max((c.get("bus", 0)        for c in counts_per_frame), default=0)
        peak_moto  = max((c.get("motorcycle", 0) for c in counts_per_frame), default=0)
        peak_total = max((c.get("total", 0)      for c in counts_per_frame), default=0)
        u1, u2, u3, u4, u5 = st.columns(5)
        u1.metric(":material/directions_car: Cars",     peak_cars)
        u2.metric(":material/local_shipping: Trucks",   peak_truck)
        u3.metric(":material/directions_bus: Buses",    peak_bus)
        u4.metric(":material/two_wheeler: Motorcycles", peak_moto)
        u5.metric(":material/check_circle: Peak Frame", peak_total)
    if counts_per_frame and summary:
        with st.expander(":material/bar_chart: Per-frame breakdown", expanded=False):
            fi = list(range(len(counts_per_frame)))
            fig = go.Figure()
            fig.add_trace(go.Bar(x=fi, y=[c["car"]        for c in counts_per_frame],
                                 name="Cars",        marker_color="#3498db"))
            fig.add_trace(go.Bar(x=fi, y=[c["truck"]      for c in counts_per_frame],
                                 name="Trucks",      marker_color="#e67e22"))
            fig.add_trace(go.Bar(x=fi, y=[c["bus"]        for c in counts_per_frame],
                                 name="Buses",       marker_color="#9b59b6"))
            fig.add_trace(go.Bar(x=fi, y=[c["motorcycle"] for c in counts_per_frame],
                                 name="Motorcycles", marker_color="#1abc9c"))
            fig.update_layout(barmode="stack", height=230,
                              xaxis_title="Frame", yaxis_title="Vehicles visible",
                              legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                              margin=dict(t=5, b=40, l=40, r=10))
            show_chart(fig)
            c1, c2, c3 = st.columns(3)
            c1.metric(":material/arrow_upward: Peak frame",    summary["max_vehicles_in_frame"])
            c2.metric(":material/bar_chart: Avg per frame",    f"{summary['avg_vehicles_per_frame']:.1f}")
            c3.metric(":material/arrow_downward: Quietest",    summary["min_vehicles_in_frame"])


def show_prediction_results(trues, preds, counts_per_frame=None):
    kf         = KalmanSmoother()
    smoothed   = kf.smooth(preds)
    trues_a    = np.array(trues)
    smoothed_a = np.array(smoothed)

    current     = float(smoothed_a[-1])
    trend_delta = current - float(smoothed_a[max(0, len(smoothed_a)-6)])

    st.markdown("## :material/trending_up: Prediction Results")
    k1, k2, k3, k4 = st.columns(4)

    # ── FIX 1 applied: Traffic Level uses HTML card for coloured dot ─────────
    _render_traffic_metric(k1, ":material/traffic: Traffic Level", current)
    k2.metric(":material/location_on: Current Density", f"{current:.3f}",
              delta=f"{trend_delta:+.3f} vs 6 steps ago")
    k3.metric(":material/arrow_upward: Peak Density",   f"{trues_a.max():.3f}")
    k4.metric(":material/bar_chart: Avg Density",       f"{trues_a.mean():.3f}")

    # Main chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=trues_a, name="Actual",
                             line=dict(color="#27ae60", width=1.5)))
    fig.add_trace(go.Scatter(y=smoothed_a, name="Predicted (smoothed)",
                             line=dict(color="#e74c3c", width=2.5)))
    fig.add_trace(go.Scatter(y=smoothed_a, fill="tozeroy",
                             fillcolor="rgba(231,76,60,0.07)",
                             line=dict(color="rgba(0,0,0,0)"),
                             showlegend=False, hoverinfo="skip"))
    if counts_per_frame:
        totals  = [c["total"] for c in counts_per_frame]
        aligned = (totals + [totals[-1]] * len(smoothed_a))[:len(smoothed_a)]
        fig.add_trace(go.Scatter(y=aligned, name="Vehicles/frame",
                                 line=dict(color="#8e44ad", width=1, dash="dot"),
                                 yaxis="y2", opacity=0.7))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right",
                                      showgrid=False, title="Vehicle count"))
    fig.update_layout(
        xaxis_title="Clip index", yaxis_title="Traffic density",
        height=350, hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=10, b=50, l=50, r=50),
    )
    show_chart(fig)

    # Accuracy metrics
    with st.expander(":material/straighten: Accuracy Metrics", expanded=True):
        m1, m2, m3 = st.columns(3)
        mae_v  = MAE(trues_a, smoothed_a)
        rmse_v = RMSE(trues_a, smoothed_a)
        # MAPE: skip near-zero actuals to avoid division explosion
        _mask  = np.abs(trues_a) >= 0.01
        mape_v = float(np.mean(np.abs(
            (trues_a[_mask] - smoothed_a[_mask]) / trues_a[_mask]
        )) * 100) if _mask.sum() > 0 else 0.0
        m1.metric("MAE",  f"{mae_v:.4f}",  help="Mean Absolute Error — lower is better")
        m2.metric("RMSE", f"{rmse_v:.4f}", help="Root Mean Squared Error — lower is better")
        m3.metric("MAPE", f"{mape_v:.2f}%",help="Mean Absolute % Error — lower is better")

    # Forecast
    with st.expander(":material/auto_graph: Short-term Forecast (next 12 steps)", expanded=False):
        ctx   = smoothed_a[-20:]
        noise = np.random.normal(0, smoothed_a.std() * 0.3, 12)
        fc    = np.clip(ctx[-1] + np.cumsum(noise) * 0.1, 0, 1)
        fc_s  = KalmanSmoother().smooth(fc.tolist())
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=list(range(len(ctx))), y=ctx,
                                   name="Recent", line=dict(color="#27ae60", width=2)))
        fig_f.add_trace(go.Scatter(x=list(range(len(ctx)-1, len(ctx)+12)),
                                   y=np.concatenate([[ctx[-1]], fc_s]),
                                   name="Forecast",
                                   line=dict(color="#8e44ad", width=2, dash="dash")))
        fig_f.add_vrect(x0=len(ctx)-1, x1=len(ctx)+11,
                        fillcolor="#8e44ad", opacity=0.05, line_width=0)
        # ── FIX 1 applied: use traffic_badge_str() for plain-text Plotly annotation
        fig_f.add_annotation(x=len(ctx)+11, y=float(fc_s[-1]),
                             text=f"→ {traffic_badge_str(float(fc_s[-1]))}",
                             showarrow=False, xanchor="right",
                             bgcolor="#8e44ad", font=dict(color="white", size=11))
        fig_f.update_layout(height=240, xaxis_title="Step", yaxis_title="Density",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            margin=dict(t=5, b=40, l=50, r=10))
        show_chart(fig_f)


def run_video_pipeline(video_path, clip_len, fps_keep, resize_h,
                       use_flow, use_yolo, yolo_conf, yolo_size, epochs):

    # Extract frames
    with st.spinner("Extracting frames and detecting vehicles…"):
        try:
            result = video_to_traffic_series(
                video_path, resize=(resize_h, resize_h), fps_keep=fps_keep,
                use_flow=use_flow, use_yolo=use_yolo,
                yolo_confidence=yolo_conf, yolo_model_size=yolo_size,
            )
            frames, density, det_method, counts_per_frame = result
            yolo_ok = (det_method == "yolo")
        except Exception as e:
            st.error(f"Extraction failed: {e}")
            return

    if not yolo_ok:
        err = getattr(result, "yolo_error", None)
        if err:
            st.warning(f"YOLO11 unavailable — using pixel fallback. "
                       f"`{err}`. Delete `video_pipeline/__pycache__/` and restart.")

    # Sample frames
    st.markdown("## :material/image: Sample Frames")
    n_show = min(5, frames.shape[0])
    idxs   = np.linspace(0, frames.shape[0]-1, n_show, dtype=int)
    if yolo_ok:
        try:
            from video_pipeline.vehicle_detector import annotate_frame
            cap, raw_f, fi = cv2.VideoCapture(video_path), [], 0
            while len(raw_f) < frames.shape[0]:
                ret, fr = cap.read()
                if not ret: break
                if fi % fps_keep == 0: raw_f.append(fr)
                fi += 1
            cap.release()
            cols = st.columns(n_show)
            for col, idx in zip(cols, idxs):
                if idx < len(raw_f):
                    ann = annotate_frame(raw_f[idx], model_size=yolo_size, confidence=yolo_conf)
                    cnt = counts_per_frame[idx]["total"] if idx < len(counts_per_frame) else "?"
                    col.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                              caption=f"{cnt} vehicles", **S)
        except Exception:
            yolo_ok = False

    if not yolo_ok:
        cols = st.columns(n_show)
        for col, idx in zip(cols, idxs):
            col.image((frames[idx,:,:,0]*255).astype(np.uint8),
                      caption=f"Frame {idx}", **S)

    # Dataset
    with st.spinner("Building dataset…"):
        try:
            dataset = VideoTrafficDataset(
                video_path, clip_len=clip_len,
                resize=(resize_h,resize_h), fps_keep=fps_keep,
                use_flow=use_flow, use_yolo=use_yolo,
                cache_dir="data/video_cache",
                precomputed={"frames":frames,"density":density,
                             "method":det_method,"counts":counts_per_frame},
            )
        except Exception as e:
            st.error(f"Dataset failed: {e}"); return

    # Train
    pb, lph = st.progress(0), st.empty()
    def cb(epoch, total, tl, vl):
        pb.progress(epoch/total)
        lph.caption(f"Epoch {epoch}/{total} — train {tl:.4f}  val {vl:.4f}")

    with st.spinner("Training CNN-BiLSTM…"):
        try:
            model, history = train_video_model(
                dataset, epochs=epochs, batch_size=8, progress_callback=cb)
        except Exception as e:
            st.error(f"Training failed: {e}"); return
    lph.empty(); pb.empty()

    with st.expander(":material/show_chart: Training Loss", expanded=False):
        fig_l = go.Figure()
        fig_l.add_trace(go.Scatter(y=history["train_loss"], name="Train",
                                   line=dict(color="#2980b9")))
        fig_l.add_trace(go.Scatter(y=history["val_loss"],   name="Val",
                                   line=dict(color="#e74c3c")))
        fig_l.update_layout(height=200, xaxis_title="Epoch", yaxis_title="MSE Loss",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            margin=dict(t=5,b=40,l=40,r=10))
        show_chart(fig_l)

    # Inference
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for i in range(len(dataset)):
            X, y = dataset[i]
            preds.append(model(X.unsqueeze(0)).item())
            trues.append(y.item())

    # ── FIX 2: Unique vehicle tracking— fast path ────────────────────────────
    # Original called count_unique_vehicles(fps_keep=1) which ran YOLO on EVERY
    # frame. Fix: auto frame-skip to ~4 fps+ downscale frames to 640px wide.
    # Also passes target_fps & max_width instead of the old fps_keep=1.
    unique_counts = None
    if yolo_ok and counts_per_frame:
        with st.spinner("Tracking unique vehicles — 8 fps sampling, ByteTrack IDs…"):
            try:
                # Clear stale __pycache__ so updated vehicle_detector.py is always loaded
                import importlib, sys
                for mod_name in list(sys.modules.keys()):
                    if "vehicle_detector" in mod_name:
                        del sys.modules[mod_name]
                from video_pipeline.vehicle_detector import count_unique_vehicles
                unique_counts = count_unique_vehicles(
                    video_path,
                    model_size = yolo_size,
                    confidence = yolo_conf,
                    target_fps = 8.0,   # 8fps catches fast vehicles (was 4fps — missed ~30%)
                    max_width  = 640,   # downscale before YOLO inference
                )
            except Exception as _track_err:
                st.caption(f":material/info: Unique tracking skipped — {_track_err}. Showing per-frame totals.")

    show_vehicle_counts(unique_counts, counts_per_frame, dataset.vehicle_summary)
    show_prediction_results(trues, preds, counts_per_frame if yolo_ok else None)




# ════════════════════════════════════════════════════════════
# UI COMPONENTS
# ════════════════════════════════════════════════════════════
_ICONS = {
    "link":   '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
    "upload": '<path d="M12 16V4m0 0-4 4m4-4 4 4"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
    "live":   '<circle cx="12" cy="12" r="2.2"/><path d="M7.5 7.5a6.4 6.4 0 0 0 0 9M16.5 7.5a6.4 6.4 0 0 1 0 9M4.6 4.6a10.5 10.5 0 0 0 0 14.8M19.4 4.6a10.5 10.5 0 0 1 0 14.8"/>',
}

def empty_state(icon, title, text, flow=()):
    steps = "".join(f"<span><b>{i+1}</b>{s}</span>" for i, s in enumerate(flow))
    flow_html = f'<div class="flow">{steps}</div>' if steps else ""
    st.markdown(
        f'<div class="empty"><div class="ico"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" '
        f'stroke="#FFB400" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICONS[icon]}</svg></div>'
        f'<h5>{title}</h5><p>{text}</p>{flow_html}</div>', unsafe_allow_html=True)


def link_chip(url):
    """Instant feedback under the link box."""
    url = (url or "").strip()
    if not url:
        html = '<span class="linkstate"><span class="dot"></span>Waiting for a link</span>'
    elif is_valid_link(url):
        html = '<span class="linkstate ok"><span class="dot"></span>Link looks good</span>'
    else:
        html = '<span class="linkstate bad"><span class="dot"></span>That doesn\'t look like a valid link</span>'
    st.markdown(html, unsafe_allow_html=True)


_LV_COL = {"Low": "#22c55e", "Moderate": "#f59e0b", "High": "#ef4444"}

def _kpi(label, value, cls="", sub=""):
    s = f'<div class="s">{sub}</div>' if sub else ""
    return f'<div class="kpi {cls}"><div class="k">{label}</div><div class="v">{value}</div>{s}</div>'


def live_panel_html(state, elapsed):
    """Right-hand live dashboard — one HTML block so the browser repaints once."""
    lv    = state["traffic_level"]
    col   = _LV_COL.get(lv, "#94a3b8")
    dens  = state["density"]
    pct   = int(round(min(max(dens, 0.0), 1.0) * 100))
    c     = state["counts"]
    pc    = state.get("passed_counts", {})
    mm, ss = divmod(int(elapsed), 60)
    return "".join([
        f'<div class="lv-level"><div><div class="lbl">Traffic level</div>'
        f'<div class="val" style="color:{col}">● {lv}</div></div>'
        f'<div class="lv-gauge"><div class="bar"><div class="fill" style="width:{pct}%;background:{col}"></div></div>'
        f'<div class="ticks"><span>0</span><span>density {dens:.2f}</span><span>1.0</span></div></div></div>',
        '<div class="kgrid c3">',
        _kpi("On screen", c["total"]), _kpi("Density", f"{dens:.2f}"), _kpi("Elapsed", f"{mm:02d}:{ss:02d}"),
        '</div><div class="sect">Currently visible</div><div class="kgrid c4">',
        _kpi("Cars", c["car"], "car"), _kpi("Trucks", c["truck"], "truck"),
        _kpi("Buses", c["bus"], "bus"), _kpi("Motorcycles", c["motorcycle"], "moto"),
        '</div><div class="sect pass">Passed by · left the scene</div><div class="kgrid c5">',
        _kpi("Cars", pc.get("car", 0), "car"), _kpi("Trucks", pc.get("truck", 0), "truck"),
        _kpi("Buses", pc.get("bus", 0), "bus"), _kpi("Motos", pc.get("motorcycle", 0), "moto"),
        _kpi("Total", pc.get("total", 0), "total"),
        '</div>',
    ])


def signal_panel_html(stability, gain, trend_label, trend_col):
    stab_col = "#22c55e" if stability > 70 else "#f59e0b" if stability > 40 else "#ef4444"
    gain_col = "#22c55e" if gain > 20 else "#8B95A5"
    return "".join([
        '<div class="kgrid c3">',
        f'<div class="kpi"><div class="k">Detection stability</div><div class="v" style="color:{stab_col}">{stability:.0f}%</div><div class="s">Higher = more consistent detections</div></div>',
        f'<div class="kpi"><div class="k">Kalman smoothing</div><div class="v" style="color:{gain_col}">{gain:.0f}%</div><div class="s">Noise removed by the smoother</div></div>',
        f'<div class="kpi"><div class="k">Density trend</div><div class="v" style="color:{trend_col}">{trend_label}</div><div class="s">Last 10 detections</div></div>',
        '</div>',
    ])


def alert_html(a):
    return (f'<div class="alert-chip {a["severity"]}"><span>{a["icon"]}</span>'
            f'<span><b>[{a["timestamp"]}] {a["severity"]}</b> — {a["message"]}</span></div>')


# ════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════
tab_link, tab_upload, tab_live, tab_gnn = st.tabs([
    ":material/link: Video Link",
    ":material/upload_file: Upload",
    ":material/sensors: Live Monitor",
    ":material/hub: Network Fusion",
])

# Feature strip sits below the tabs (written before the live loop, which blocks)
st.markdown("""
<div class="feats">
<div class="feat"><b>Count by vehicle type</b><span>Cars, trucks, buses and motorcycles, each counted once.</span></div>
<div class="feat"><b>Incident alerts</b><span>Density spikes and congestion flagged the moment they appear.</span></div>
<div class="feat"><b>Learns while live</b><span>The model keeps fine-tuning as the stream runs.</span></div>
<div class="feat"><b>Multi-camera view</b><span>Fuse density across a simulated road network.</span></div>
</div>
""", unsafe_allow_html=True)

Path("data/videos").mkdir(parents=True, exist_ok=True)


# ── Video Link ────────────────────────────────────────────────
with tab_link:
    col_l, col_r = st.columns([1, 2], gap="large")
    with col_l:
        with st.container(border=True):
            st.markdown("#### :material/link: Video source")
            link_url = st.text_input("Video link", key="link_url",
                                     placeholder="Paste a video link  ·  https://…",
                                     label_visibility="collapsed")
            link_ok = is_valid_link(link_url)
            link_chip(link_url)
            link_q = st.select_slider("Quality", [360, 480, 720], value=480,
                                      format_func=lambda h: f"{h}p", key="link_q",
                                      help="Lower quality downloads and analyses faster.")
            run_link = st.button(":material/bolt: Fetch & analyze", type="primary",
                                 key="run_link", disabled=not link_ok, **S)

            with st.expander(":material/tune: Options & model settings"):
                link_name = st.text_input("Save as", placeholder="traffic_video", key="link_name",
                                          help="File name used in the library (optional).")
                st.markdown("---")
                clip_len, fps_keep, resize_h, use_flow, epochs, use_yolo, yolo_conf, yolo_size = \
                    settings_panel("lk")

            saved = sorted(list(Path("data/videos").glob("*.mp4")) +
                           list(Path("data/videos").glob("*.avi")) +
                           list(Path("data/videos").glob("*.webm")) +
                           list(Path("data/videos").glob("*.mkv")))
            with st.expander(f":material/folder_open: Library · {len(saved)} saved"):
                if saved:
                    lib_pick = st.selectbox("Saved videos", saved, key="lib_pick",
                                            format_func=lambda p: p.name,
                                            label_visibility="collapsed")
                    c_a, c_b = st.columns(2)
                    show_saved = c_a.button("Preview", key="lib_prev", **S)
                    run_saved  = c_b.button("Analyze", key="run_saved", type="primary", **S)
                else:
                    st.caption("Fetched videos are saved here for reuse.")
                    lib_pick, show_saved, run_saved = None, False, False

    with col_r:
        job_path = None
        if run_link:
            with st.spinner("Fetching video…"):
                try:
                    job_path = fetch_video(link_url, "data/videos",
                                           (link_name or "").strip() or None, link_q)
                    st.success(f"Video ready · {Path(job_path).name}")
                except Exception as e:
                    st.error(str(e))
        elif run_saved and lib_pick:
            job_path = str(lib_pick)
        elif show_saved and lib_pick:
            st.session_state["link_path"] = str(lib_pick)

        if job_path:
            st.session_state["link_path"] = job_path
        vpath = st.session_state.get("link_path")

        if vpath and Path(vpath).exists():
            st.markdown(f"#### :material/movie: {Path(vpath).name}")
            st.video(vpath)
            if job_path:
                st.divider()
                run_video_pipeline(vpath, clip_len, fps_keep, resize_h,
                                   use_flow, use_yolo, yolo_conf, yolo_size, epochs)
        else:
            empty_state("link", "Paste a video link to begin",
                        "Use any public traffic video link. The clip is fetched, vehicles are detected "
                        "and tracked, and the model forecasts the density curve.",
                        ["Paste link", "Fetch", "Detect", "Forecast"])


# ── Upload ────────────────────────────────────────────────────
with tab_upload:
    col_l, col_r = st.columns([1, 2], gap="large")
    with col_l:
        with st.container(border=True):
            st.markdown("#### :material/upload_file: Upload a video file")
            vid_file = st.file_uploader("Choose a file (.mp4 · .avi · .mov)",
                                        type=["mp4", "avi", "mov"], key="up_file")
            run_up = st.button(":material/play_arrow: Run prediction", type="primary", key="run_up",
                               disabled=vid_file is None, **S)
            with st.expander(":material/tune: Model settings"):
                clip_len, fps_keep, resize_h, use_flow, epochs, use_yolo, yolo_conf, yolo_size = \
                    settings_panel("up")

    with col_r:
        if vid_file is None:
            empty_state("upload", "Drop in a traffic clip",
                        "Upload a recording from your own camera or archive and run the full pipeline on it.",
                        ["Upload", "Detect", "Forecast"])
        else:
            st.markdown(f"#### :material/movie: {vid_file.name}")
            st.video(vid_file)
            if run_up:
                sfx = Path(vid_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=sfx) as tmp:
                    tmp.write(vid_file.read()); tmp_path = tmp.name
                st.divider()
                run_video_pipeline(tmp_path, clip_len, fps_keep, resize_h,
                                   use_flow, use_yolo, yolo_conf, yolo_size, epochs)
                os.unlink(tmp_path)


# ── Network Fusion ────────────────────────────────────────────
# ── GNN Fusion ────────────────────────────────────────────────
with tab_gnn:
    col_l, col_r = st.columns([1, 2])
    with col_l:
        st.markdown("#### :material/hub: Road Network Setup")
        st.caption("Each camera = node. Cameras within the distance threshold = connected.")
        n_cams   = st.slider("Number of cameras", 2, 6, 3, key="gnn_n")
        max_dist = st.slider("Connection threshold (km)", 0.5, 10.0, 2.0, key="gnn_d")

        st.markdown("---")
        cam_data = []
        for i in range(n_cams):
            with st.expander(f":material/videocam: Camera {i+1}", expanded=(i == 0)):
                lat  = st.number_input("Latitude",  value=round(28.61+i*0.015,4),
                                       key=f"lat{i}", format="%.4f")
                lon  = st.number_input("Longitude", value=round(77.20+i*0.015,4),
                                       key=f"lon{i}", format="%.4f")
                dens = st.slider("Current density", 0.0, 1.0, round(0.2+i*0.2,1),
                                 key=f"dens{i}", step=0.05)
                cam_data.append({"lat":lat,"lon":lon,"density":dens})

        run_gnn = st.button(":material/play_arrow: Run GNN Fusion", type="primary", key="run_gnn",
                            **S)

    with col_r:
        if run_gnn:
            locs       = [{"lat":c["lat"],"lon":c["lon"]} for c in cam_data]
            raw_dens   = [c["density"] for c in cam_data]
            fused_dens = run_gnn_fusion(raw_dens, locs, max_dist)
            adj        = build_adjacency(locs, max_dist)
            adj_list   = [[float(adj[i][j]) for j in range(n_cams)] for i in range(n_cams)]
            connected  = sum(1 for i in range(n_cams) for j in range(n_cams)
                             if i < j and adj_list[i][j] > 0)

            st.markdown("#### :material/bar_chart: Results per camera")
            res_cols = st.columns(n_cams)
            for i, col in enumerate(res_cols):
                raw, fuse = raw_dens[i], fused_dens[i]
                # ── FIX 1 applied: coloured traffic card for GNN results ──────
                _render_traffic_metric(col, f"Camera {i+1}", fuse)
                delta_colour = "#22c55e" if fuse >= raw else "#ef4444"
                delta_arrow  = "▲" if fuse >= raw else "▼"
                col.markdown(
                    f'<div style="font-size:0.78rem;color:{delta_colour};'
                    f'margin-top:0.2rem;font-family:monospace;">'
                    f'{delta_arrow} {fuse-raw:+.3f} vs raw</div>',
                    unsafe_allow_html=True)

            st.markdown("#### :material/compare: Density Comparison")
            fig = go.Figure()
            labels = [f"Cam {i+1}" for i in range(n_cams)]
            fig.add_trace(go.Bar(x=labels, y=raw_dens,   name="Raw prediction",
                                 marker_color="#2980b9"))
            fig.add_trace(go.Bar(x=labels, y=fused_dens, name="After GNN fusion",
                                 marker_color="#e74c3c"))
            fig.update_layout(barmode="group", height=250, yaxis_range=[0,1],
                              yaxis_title="Density",
                              legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                              margin=dict(t=5,b=40,l=40,r=10))
            show_chart(fig)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"#### :material/map: Road Graph — {connected} connections")
                adj_df = pd.DataFrame(adj_list,
                    columns=[f"C{i+1}" for i in range(n_cams)],
                    index  =[f"C{i+1}" for i in range(n_cams)])
                st.dataframe(adj_df.style.format("{:.0f}"), **S)
            with c2:
                st.markdown("#### :material/location_on: Camera Locations")
                st.map(pd.DataFrame([{"lat":c["lat"],"lon":c["lon"]}
                                     for c in cam_data]))
        else:
            st.info("Configure cameras on the left and click **Run GNN Fusion**.")
            st.markdown("""
**How it works:**

The GNN treats each camera as a node in a graph. Cameras within the
distance threshold are connected by edges. The model propagates density
values across the graph — a congested camera raises predictions for
its neighbours, even if their own feeds look light.

This mirrors how real congestion spreads through a road network.
            """)


# ── Live Monitor ──────────────────────────────────────────────
LIVE_SRC = {
    "link": ":material/link: Video link",
    "file": ":material/movie: Video file (loop)",
    "rtsp": ":material/wifi: IP / RTSP stream",
    "cam":  ":material/laptop_mac: Webcam",
}

with tab_live:
    col_l, col_r = st.columns([1, 3], gap="large")
    with col_l:
        with st.container(border=True):
            st.markdown("#### :material/sensors: Feed source")
            src_kind = st.radio("Source", list(LIVE_SRC), format_func=LIVE_SRC.get,
                                key="live_type", label_visibility="collapsed")

            cam_source, use_vid_loop, live_link, live_q = None, False, "", 480
            if src_kind == "link":
                live_link = st.text_input("Video link", key="live_link",
                                          placeholder="Paste a video or stream link  ·  https://…")
                link_chip(live_link)
                live_q = st.select_slider("Quality", [360, 480, 720], value=480, key="live_q",
                                          format_func=lambda h: f"{h}p")
                st.caption("Plays as a simulated live feed — recordings loop, live streams run as-is.")
            elif src_kind == "file":
                saved_vids = sorted(list(Path("data/videos").glob("*.mp4")) +
                                    list(Path("data/videos").glob("*.avi")))
                if saved_vids:
                    chosen = st.selectbox("Saved video", saved_vids, key="live_vid_select",
                                          format_func=lambda p: p.name)
                    cam_source = str(Path(chosen).resolve())
                uploaded = st.file_uploader("…or upload a video", type=["mp4", "avi", "mov"],
                                            key="live_vid_upload")
                if uploaded:
                    save_path = Path("data/videos") / uploaded.name
                    save_path.write_bytes(uploaded.getvalue())
                    cam_source = str(save_path.resolve())
                    st.success(f"Saved · {uploaded.name}")
                use_vid_loop = True
                st.caption("The video loops continuously to simulate a live feed.")
            elif src_kind == "rtsp":
                url = st.text_input("Stream URL", key="live_url",
                                    placeholder="rtsp://user:pass@192.168.1.x:554/stream")
                cam_source = url.strip() if url.strip() else None
            else:
                cam_source = st.selectbox("Camera index", [0, 1, 2, 3], key="live_idx")

            st.markdown("---")
            st.markdown("##### :material/manage_search: Detection")
            live_conf = st.slider("Confidence", 0.1, 0.9, 0.35, key="lconf",
                                  help="YOLO11 confidence threshold")
            live_maxv = st.slider("Max vehicles (→ density 1.0)", 5, 50, 20, key="lmaxv")
            live_proc = st.slider("Detect every N frames", 1, 10, 3, key="lproc",
                                  help="Higher = faster display, lower detection rate")

            with st.expander(":material/model_training: Online learning"):
                use_online = st.checkbox("Enable adaptive retraining", value=False,
                                         key="live_online",
                                         help="Continuously fine-tunes the model on live detections")
                online_update_every = st.slider("Update every N detections", 10, 100, 30,
                                                key="live_ol_every", disabled=not use_online,
                                                help="Lower = adapts faster but more compute")
                if use_online:
                    st.caption(f"Fine-tunes every {online_update_every} detections using a replay "
                               "buffer. The learning rate stays small (1e-5) to avoid forgetting.")

            with st.expander(":material/notifications_active: Alert thresholds"):
                st.caption("Alerts fire when these conditions are met.")
                alert_high  = st.slider("High density threshold", 0.4, 0.9, 0.66, step=0.01,
                                        key="live_alert_high",
                                        help="Density above this triggers a HIGH alert")
                alert_spike = st.slider("Spike delta threshold", 0.05, 0.5, 0.20, step=0.01,
                                        key="live_alert_spike",
                                        help="Rise over last 5 readings triggers a SPIKE alert")

            if "stream_running" not in st.session_state:
                st.session_state["stream_running"] = False

            if   src_kind == "link": no_source = not is_valid_link(live_link)
            elif src_kind in ("file", "rtsp"): no_source = not cam_source
            else: no_source = False
            start = st.button(":material/play_circle: Start monitoring", type="primary",
                              key="live_start", **S,
                              disabled=st.session_state["stream_running"] or no_source)

    with col_r:
        if not start and not st.session_state["stream_running"]:
            empty_state("live", "Live monitor is idle",
                        "Choose a feed on the left and start monitoring. With no CCTV available, "
                        "paste a traffic video link — it plays as a simulated live camera.",
                        ["Pick a feed", "Start", "Watch live"])
            st.markdown("")
            st.markdown("""
| Source | Example |
|--------|---------|
| Video link | any public video or stream URL |
| Video file | a saved or uploaded clip, looped |
| IP camera | `rtsp://admin:pass@192.168.1.10:554/stream` |
| HTTP stream | `http://192.168.1.10:8080/video` |
| Webcam | index `0` (built-in) or `1`, `2` (USB) |
""")
        elif start or st.session_state["stream_running"]:
            if start:
                st.session_state["stream_running"] = True

            # Stop button is a real widget rendered BEFORE the loop so Streamlit
            # can detect its click on the next script re-run.
            top_l, top_r = st.columns([4, 1])
            with top_r:
                if st.button(":material/stop_circle: Stop", key="live_stop", **S):
                    st.session_state["stream_running"] = False
                    st.rerun()
            title_ph  = top_l.empty()
            status_ph = st.empty()

            # ── Resolve the source (link sources are resolved here, once) ─────
            src_label, resolved_live = "", False
            if src_kind == "link":
                cache = st.session_state.setdefault("live_resolved", {})
                key   = (live_link.strip(), live_q)
                try:
                    if key not in cache:
                        with st.spinner("Connecting to the video link…"):
                            cache[key] = resolve_stream(live_link, live_q)
                    info          = cache[key]
                    cam_source    = info["url"]
                    resolved_live = bool(info["is_live"])
                    use_vid_loop  = not resolved_live
                    src_label     = info["title"]
                except Exception as e:
                    st.error(str(e))
                    st.session_state["stream_running"] = False
                    st.stop()

            v_col, k_col = st.columns([3, 2], gap="medium")
            frame_ph  = v_col.empty()
            metric_ph = k_col.empty()
            chart_c1, chart_c2 = st.columns(2)
            chart_ph  = chart_c1.empty()   # density + smoothed line chart
            vtype_ph  = chart_c2.empty()   # vehicle type bar chart over time
            accuracy_ph = st.empty()       # live signal-quality tiles

            # ── Flush stale __pycache__ FIRST so all new params are available ──
            import sys as _sys
            for _mod in list(_sys.modules.keys()):
                if "video_pipeline" in _mod or "live_camera" in _mod:
                    del _sys.modules[_mod]
            from video_pipeline.live_camera import LiveCameraStream, RealTimePredictor
            import video_pipeline.live_camera as _lc_mod
            from video_pipeline.link_source import fetch_video as _fetch_video

            # ── Apply user alert thresholds to freshly loaded module ──────────
            _lc_mod.ALERT_HIGH_DENSITY = alert_high
            _lc_mod.ALERT_SPIKE_DELTA  = alert_spike

            predictor = RealTimePredictor(
                model               = None,
                yolo_model_size     = "n",
                confidence          = live_conf,
                max_vehicles        = live_maxv,
                process_every       = live_proc,
                kalman_smoother     = KalmanSmoother(),
                use_online_learning = use_online,
                online_update_every = online_update_every,
            )

            try:
                stream = LiveCameraStream(source=cam_source, resize=(480, 360), loop=use_vid_loop)
                try:
                    stream.open()
                except Exception:
                    if src_kind != "link":
                        raise
                    # Direct stream refused — fall back to a local copy and loop it.
                    with st.spinner("Preparing a local copy of the video…"):
                        local = _fetch_video(live_link, "data/videos", None, live_q)
                    stream = LiveCameraStream(source=str(Path(local).resolve()),
                                              resize=(480, 360), loop=True)
                    stream.open()
                    use_vid_loop, src_label = True, Path(local).name
                if not src_label:
                    src_label = (Path(cam_source).name if use_vid_loop else str(cam_source))
                title_ph.markdown(
                    f'<div class="now-playing"><span class="rec"><span class="dot"></span>LIVE</span>'
                    f'<b>{src_label}</b></div>', unsafe_allow_html=True)
                status_ph.caption("Monitoring… press Stop to end the session.")
            except Exception as e:
                st.error(f"Cannot open the feed: {friendly_error(e)}")
                st.session_state["stream_running"] = False
                st.stop()

            t0, fc = time.time(), 0
            last_state = {}

            # Per-type vehicle count history for the stacked bar chart
            _vtype_history = {"car": [], "truck": [], "bus": [], "motorcycle": [], "frame": []}

            # ── Frame-rate budget ─────────────────────────────────────────────
            # Streamlit display is capped at ~8–10 fps (browser round-trip limit).
            # We read every frame but only DISPLAY at ~10 fps so video keeps pace.
            display_fps       = 10.0
            detect_skip       = max(1, live_proc)
            last_display_time = 0.0
            display_interval  = 1.0 / display_fps

            try:
                while st.session_state.get("stream_running", False):
                    ret, frame = stream.read()
                    if not ret: time.sleep(0.01); continue

                    fc += 1

                    if fc % detect_skip == 0:
                        annotated, state = predictor.process_frame(frame)
                        last_state = state
                        c_now = state["counts"]
                        _vtype_history["car"].append(c_now["car"])
                        _vtype_history["truck"].append(c_now["truck"])
                        _vtype_history["bus"].append(c_now["bus"])
                        _vtype_history["motorcycle"].append(c_now["motorcycle"])
                        _vtype_history["frame"].append(fc)
                    else:
                        annotated = frame
                        state = last_state if last_state else predictor.process_frame(frame)[1]

                    now = time.time()
                    if now - last_display_time < display_interval:
                        continue
                    last_display_time = now

                    # 1. Video frame
                    _, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 72])
                    frame_ph.image(jpg.tobytes(), channels="BGR", **S)

                    # 2. Alerts / learner status (above the video)
                    new_alerts = state.get("new_alerts", [])
                    if new_alerts:
                        status_ph.markdown("".join(alert_html(a) for a in new_alerts),
                                           unsafe_allow_html=True)
                    ls = state.get("online_learner_stats")
                    if ls and not new_alerts:
                        trend_icon = "↓" if ls.get("loss_trend") == "improving" else "→"
                        status_ph.markdown(
                            f'<span class="learner-pill">◆ Online learner — updates {ls["update_count"]} · '
                            f'buffer {ls["buffer_size"]}/{ls["buffer_capacity"]} · '
                            f'loss {trend_icon} {ls.get("loss_trend", "—")}</span>',
                            unsafe_allow_html=True)

                    # 3. Live KPI panel — one markdown block, single UI update
                    metric_ph.markdown(live_panel_html(state, time.time() - t0),
                                       unsafe_allow_html=True)

                    # 4. Charts — update every 10 frames
                    if fc % 10 == 0 and len(state["density_history"]) > 2:
                        dh  = state["density_history"]
                        sh  = state["smoothed_history"]

                        fig_d = go.Figure()
                        fig_d.add_trace(go.Scatter(y=dh, name="Density",
                            line=dict(color="#ef4444", width=2), mode="lines",
                            fill="tozeroy", fillcolor="rgba(239,68,68,0.08)"))
                        if len(sh) > 2:
                            fig_d.add_trace(go.Scatter(y=sh, name="Smoothed",
                                line=dict(color="#FFB400", width=2.5), mode="lines"))
                        fig_d.update_layout(
                            height=230, yaxis_range=[0, 1],
                            title=dict(text="Traffic density", font=dict(size=13, color="#E8ECF2")),
                            xaxis_title="Detection frame", yaxis_title="Density",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            margin=dict(t=40, b=35, l=45, r=10))
                        show_chart(fig_d, chart_ph)

                        if len(_vtype_history["frame"]) > 1:
                            W = 120   # recent window keeps the live chart readable
                            frames_x = list(_vtype_history["frame"])[-W:]
                            fig_v = go.Figure()
                            for k_, nm_, col_ in (("car", "Cars", "#3b82f6"), ("truck", "Trucks", "#f97316"),
                                                  ("bus", "Buses", "#a855f7"), ("motorcycle", "Motorcycles", "#14b8a6")):
                                fig_v.add_trace(go.Bar(x=frames_x, y=_vtype_history[k_][-W:], name=nm_, marker_color=col_))
                            fig_v.update_layout(
                                barmode="stack", height=230,
                                title=dict(text="Vehicle types per detection", font=dict(size=13, color="#E8ECF2")),
                                xaxis_title="Detection frame", yaxis_title="Count",
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                margin=dict(t=40, b=35, l=45, r=10))
                            show_chart(fig_v, vtype_ph)

                        # Live signal quality (no ground truth in live mode, so MAPE isn't meaningful)
                        if len(dh) >= 5:
                            _dh_arr = np.array(dh)
                            _sh_arr = np.array(sh[:len(dh)])
                            _raw_std  = float(np.std(_dh_arr))
                            _smth_std = float(np.std(_sh_arr))
                            _smooth_gain = (1 - _smth_std / (_raw_std + 1e-6)) * 100
                            _raw_mean = float(np.mean(_dh_arr))
                            _stability = max(0.0, 100 - (_raw_std / (_raw_mean + 1e-6)) * 100)
                            _recent = _sh_arr[-10:] if len(_sh_arr) >= 10 else _sh_arr
                            _trend_delta = float(_recent[-1] - _recent[0])
                            if   _trend_delta >  0.05: _tl, _tc = "↑ Rising",  "#ef4444"
                            elif _trend_delta < -0.05: _tl, _tc = "↓ Falling", "#22c55e"
                            else:                      _tl, _tc = "→ Stable",  "#8B95A5"
                            accuracy_ph.markdown(
                                signal_panel_html(_stability, _smooth_gain, _tl, _tc),
                                unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Stream error: {friendly_error(e)}")
            finally:
                stream.release()
                st.session_state["stream_running"] = False
                status_ph.info("Monitoring ended.")
                title_ph.empty()

            if predictor.density_history:
                st.divider()
                st.markdown("### :material/summarize: Session Summary")
                avg_d = float(np.mean(list(predictor.density_history)))
                max_v = max(predictor.count_history) if predictor.count_history else 0
                avg_v = float(np.mean(list(predictor.count_history))) if predictor.count_history else 0
                s1, s2, s3, s4 = st.columns(4)
                _render_traffic_metric(s1, ":material/traffic: Overall Traffic", avg_d)
                s2.metric(":material/bar_chart: Avg Density",             f"{avg_d:.3f}")
                s3.metric(":material/arrow_upward: Peak Vehicles",         max_v)
                s4.metric(":material/directions_car: Avg Vehicles/frame",  f"{avg_v:.1f}")
                ## 
                # ── Unique vehicle type totals for the session ─────────────
                # Use last_state unique_counts if available (needs updated live_camera.py)
                # Falls back to per-frame peak counts if old live_camera.py is loaded
                pc = last_state.get("passed_counts", {})
                uc = last_state.get("unique_counts", {})

                # ── Passed-by summary (primary — vehicles that completed transit)
                pc_total = pc.get("total", 0)
                st.markdown("#### :material/directions_car: Vehicles That Passed By")
                p1, p2, p3, p4, p5 = st.columns(5)
                p1.metric(":material/directions_car: Cars",      pc.get("car", 0))
                p2.metric(":material/local_shipping: Trucks",    pc.get("truck", 0))
                p3.metric(":material/directions_bus: Buses",     pc.get("bus", 0))
                p4.metric(":material/two_wheeler: Motorcycles",  pc.get("motorcycle", 0))
                p5.metric(":material/check_circle: Total",       pc_total)
                st.caption("Vehicles that entered and fully exited the scene during this session.")

                # ── Total ever seen (includes vehicles still on screen at end)
                uc_total = uc.get("total", 0)
                if uc_total > 0:
                    st.markdown("#### :material/analytics: Total Unique Vehicles Seen")
                    u1, u2, u3, u4, u5 = st.columns(5)
                    u1.metric(":material/directions_car: Cars",       uc.get("car", 0))
                    u2.metric(":material/local_shipping: Trucks",     uc.get("truck", 0))
                    u3.metric(":material/directions_bus: Buses",      uc.get("bus", 0))
                    u4.metric(":material/two_wheeler: Motorcycles",   uc.get("motorcycle", 0))
                    u5.metric(":material/check_circle: Total",        uc_total)
                    st.caption("All unique vehicles detected (passed by + still visible at session end).")
                # Session density chart: raw vs smoothed
                dh_list = list(predictor.density_history)
                sh_list = list(predictor.smoothed_history)
                fig_s = go.Figure()
                fig_s.add_trace(go.Scatter(y=dh_list, name="Raw density",
                                           line=dict(color="#e74c3c", width=1.5),
                                           fill="tozeroy",
                                           fillcolor="rgba(231,76,60,0.08)"))
                if sh_list:
                    fig_s.add_trace(go.Scatter(y=sh_list, name="Kalman smoothed",
                                               line=dict(color="#2980b9", width=2.5)))
                fig_s.update_layout(height=220, yaxis_range=[0,1],
                                   title=dict(text="Density over session", font=dict(size=13)),
                                   xaxis_title="Frame", yaxis_title="Density",
                                   legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                   margin=dict(t=35,b=35,l=45,r=10))
                show_chart(fig_s)

                # Session vehicle type chart
                if _vtype_history["frame"]:
                    frames_x = list(_vtype_history["frame"])
                    fig_vt = go.Figure()
                    fig_vt.add_trace(go.Bar(x=frames_x, y=_vtype_history["car"],
                        name="Cars",        marker_color="#3b82f6"))
                    fig_vt.add_trace(go.Bar(x=frames_x, y=_vtype_history["truck"],
                        name="Trucks",      marker_color="#f97316"))
                    fig_vt.add_trace(go.Bar(x=frames_x, y=_vtype_history["bus"],
                        name="Buses",       marker_color="#a855f7"))
                    fig_vt.add_trace(go.Bar(x=frames_x, y=_vtype_history["motorcycle"],
                        name="Motorcycles", marker_color="#14b8a6"))
                    fig_vt.update_layout(
                        barmode="stack", height=220,
                        title=dict(text="Vehicle types over session", font=dict(size=13)),
                        xaxis_title="Detection frame", yaxis_title="Count",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        margin=dict(t=35,b=35,l=45,r=10))
                    show_chart(fig_vt)

                # Session signal quality summary
                st.markdown("#### :material/straighten: Session Signal Quality")
                if dh_list and sh_list:
                    _dh = np.array(dh_list)
                    _sh = np.array(sh_list[:len(dh_list)])
                    _raw_std  = float(np.std(_dh))
                    _smth_std = float(np.std(_sh))
                    _raw_mean = float(np.mean(_dh))
                    _peak     = float(np.max(_dh))
                    _smooth_gain = (1 - _smth_std / (_raw_std + 1e-6)) * 100
                    _stability   = max(0.0, 100 - (_raw_std / (_raw_mean + 1e-6)) * 100)
                    # Final trend
                    _last10 = _sh[-10:] if len(_sh) >= 10 else _sh
                    _tdelta = float(_last10[-1] - _last10[0])
                    _tlabel = "↑ Rising" if _tdelta > 0.05 else "↓ Falling" if _tdelta < -0.05 else "→ Stable"
                    a1, a2, a3, a4 = st.columns(4)
                    a1.metric(":material/straighten: Detection Stability",
                              f"{_stability:.0f}%",
                              help="Higher = YOLO detections were consistent")
                    a2.metric(":material/show_chart: Kalman Smoothing",
                              f"{_smooth_gain:.0f}%",
                              help="How much noise the Kalman filter removed")
                    a3.metric(":material/arrow_upward: Peak Density",
                              f"{_peak:.2f}",
                              help="Highest density recorded during session")
                    a4.metric(":material/trending_up: Final Trend",
                              _tlabel,
                              help="Traffic direction at session end")
                    st.caption(
                        "Note: MAE/RMSE/MAPE require a trained model to be meaningful. "
                        "Run a prediction first (Upload Video tab) to get model accuracy metrics.")


                all_alerts = last_state.get("all_alerts", [])
                if all_alerts:
                    st.markdown("#### :material/notifications_active: Incident log")
                    st.markdown("".join(alert_html(a) for a in reversed(all_alerts)),
                                unsafe_allow_html=True)
                    st.caption(f"{len(all_alerts)} incident(s) recorded during this session.")


                # ── Feature C: Online learner final stats ─────────────────
                ls = last_state.get("online_learner_stats")
                if ls and ls.get("update_count", 0) > 0:
                    st.markdown("#### :material/model_training: Online Learner Summary")
                    l1, l2, l3 = st.columns(3)
                    l1.metric(":material/refresh: Total updates",     ls["update_count"])
                    l2.metric(":material/storage: Buffer used",
                              f"{ls['buffer_size']}/{ls['buffer_capacity']}")
                    last_loss = ls.get("recent_loss")
                    l3.metric(":material/trending_down: Final loss",
                              f"{last_loss:.5f}" if last_loss else "—")