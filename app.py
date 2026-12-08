import base64
import io
import json
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

from benchmarks import BENCHMARKS
from algorithms import run_cso, run_wca


st.set_page_config(page_title="CSO & WCA — Pixel Simulator 60FPS", layout="wide")


SIDEBAR_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=VT323&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Mono', monospace !important;
    color: #111111;
}
.stApp {
    background-color: #D8DFE8;
    background-image: radial-gradient(#A8B5C7 1px, transparent 1px);
    background-size: 14px 14px;
}
.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 1rem !important;
}
section[data-testid="stSidebar"] {
    background-color: #C0C0C0 !important;
    border-right: 3px solid #000000 !important;
}
.win95-subbar {
    background-color: #000080;
    color: #FFFFFF;
    padding: 4px 10px;
    font-family: 'VT323', monospace;
    font-size: 22px;
    letter-spacing: 0.5px;
    border: 2px solid #000000;
    margin-bottom: 8px;
}
div.stButton > button {
    border-radius: 0px !important;
    background-color: #E84A43 !important;
    color: #FFFFFF !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    border-top: 2px solid #FF9A95 !important;
    border-left: 2px solid #FF9A95 !important;
    border-right: 2px solid #6B110D !important;
    border-bottom: 2px solid #6B110D !important;
}
div.stButton > button:hover {
    background-color: #D63932 !important;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 0px !important;
    border: 2px solid #000000 !important;
    background-color: #FFFFFF !important;
}
</style>
"""
st.markdown(SIDEBAR_CSS, unsafe_allow_html=True)


@st.cache_data
def build_terrain_base64(bench_name, algo_key, resolution=64):
    cfg = BENCHMARKS[bench_name]
    lb, ub = cfg["lb"], cfg["ub"]
    xs = np.linspace(lb[0], ub[0], resolution)
    ys = np.linspace(lb[1], ub[1], resolution)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    V = np.zeros_like(X)

    for i in range(resolution):
        for j in range(resolution):
            pt = np.array([X[i, j], Y[i, j]])
            Z[i, j] = cfg["func"](pt)
            V[i, j] = cfg["constraint"](pt)

    z_log = np.log1p(np.maximum(Z, 0.0))
    z_norm = (z_log - np.min(z_log)) / (np.max(z_log) - np.min(z_log) + 1e-12)

    cmap_name = "YlGnBu_r" if algo_key == "CSO" else "Blues_r"
    rgba = plt.get_cmap(cmap_name)(z_norm)
    alpha = 0.65
    rgb = rgba[..., :3] * alpha + (1.0 - alpha)

    if cfg["constrained"]:
        infeasible = V > 1e-6
        red = np.array([0.98, 0.56, 0.56])
        rgb[infeasible] = rgb[infeasible] * 0.45 + red * 0.55

        boundary = np.zeros_like(infeasible)
        boundary[1:, :] |= infeasible[1:, :] != infeasible[:-1, :]
        boundary[:, 1:] |= infeasible[:, 1:] != infeasible[:, :-1]
        rgb[boundary] = np.array([0.05, 0.12, 0.25])

    rgb = np.clip(rgb, 0.0, 1.0)
    buf = io.BytesIO()
    plt.imsave(buf, np.flipud(rgb), format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def serialize_snapshots(algo_key, res):
    out = []
    for s in res["snapshots"]:
        if algo_key == "CSO":
            out.append({
                "iter": int(s["iter"]),
                "positions": np.asarray(s["positions"], dtype=float).tolist(),
                "flags": np.asarray(s["flags"], dtype=int).tolist(),
                "best_pos": np.asarray(s["best_pos"], dtype=float).tolist(),
                "best_cost": float(s["best_cost"]),
                "best_viol": float(s["best_viol"]),
                "nfes": int(s["nfes"]),
                "n_seeking": int(s["n_seeking"]),
                "n_tracing": int(s["n_tracing"]),
                "trace_arrows": [
                    [np.asarray(a, dtype=float).tolist(), np.asarray(b, dtype=float).tolist()]
                    for a, b in s["trace_arrows"]
                ],
                "sample_seek_origin": (
                    np.asarray(s["sample_seek_origin"], dtype=float).tolist()
                    if s["sample_seek_origin"] is not None else None
                ),
                "sample_seek_clones": np.asarray(s["sample_seek_clones"], dtype=float).tolist(),
                "note": s["note"],
            })
        else:
            out.append({
                "iter": int(s["iter"]),
                "sea": np.asarray(s["sea"], dtype=float).tolist(),
                "rivers": np.asarray(s["rivers"], dtype=float).tolist(),
                "streams": np.asarray(s["streams"], dtype=float).tolist(),
                "stream_parent": np.asarray(s["stream_parent"], dtype=int).tolist(),
                "best_cost": float(s["best_cost"]),
                "best_viol": float(s["best_viol"]),
                "d_max": float(s["d_max"]),
                "eps": float(s["eps"]),
                "nfes": int(s["nfes"]),
                "swaps": int(s["swaps"]),
                "evap_events": int(s["evap_events"]),
                "rain_points": np.asarray(s["rain_points"], dtype=float).tolist(),
                "note": s["note"],
            })
    return out


with st.sidebar:
    st.markdown('<div class="win95-subbar">MENU DIEU KHIEN</div>', unsafe_allow_html=True)
    algo_label = st.radio(
        "Chọn thuật toán trình diễn:",
        ["CSO — Tối ưu hóa Bầy mèo", "WCA — Chu trình Nước"],
    )
    algo_key = "CSO" if algo_label.startswith("CSO") else "WCA"


    st.markdown('<div class="win95-subbar">BAI TOAN & QUAN THE</div>', unsafe_allow_html=True)
    bench_name = st.selectbox("Hàm kiểm thử 2D", list(BENCHMARKS.keys()))
    st.caption(BENCHMARKS[bench_name]["desc"])

    n_pop = st.slider("Kích thước quần thể (N)", 10, 45, 20, step=5)
    max_iter = st.slider("Số vòng lặp tối đa", 15, 100, 45, step=5)
    seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42)

    with st.expander("Tham số thuật toán (Mở rộng)", expanded=False):
        if algo_key == "CSO":
            mr = st.slider("Mixture Ratio (MR)", 0.10, 0.50, 0.20, step=0.05)
            smp = st.slider("Seeking Memory Pool (SMP)", 2, 10, 5)
            srd = st.slider("SRD", 0.05, 0.50, 0.20, step=0.05)
            cdc = st.slider("CDC (Tỷ lệ chiều)", 0.5, 1.0, 0.8, step=0.1)
            spc = st.checkbox("SPC = True", value=True)
            c1 = st.slider("Hằng số c1", 0.5, 3.0, 2.0, step=0.25)
        else:
            n_sr = st.slider("Số Sông + 1 Biển (N_sr)", 2, 8, 4)
            d_max = st.slider("Ngưỡng bay hơi (d_max)", 0.05, 1.00, 0.30, step=0.05)
            c_wca = st.slider("Hệ số dòng chảy (C)", 1.1, 2.0, 2.0, step=0.1)
            mu = st.slider("Hệ số mưa quanh Biển (μ)", 0.02, 0.30, 0.10, step=0.02)

    st.markdown('<div class="win95-subbar">HIEN THI TRUC QUAN</div>', unsafe_allow_html=True)
    if algo_key == "CSO":
        show_opt_1 = st.checkbox("Mũi tên vận tốc (Tracing)", value=True)
        show_opt_2 = st.checkbox("Bản sao SMP (1 mèo mẫu)", value=True)
    else:
        show_opt_1 = st.checkbox("Mạng lưới dòng chảy", value=True)
        show_opt_2 = st.checkbox("Vòng tròn bay hơi (d_max)", value=True)

    run_btn = st.button("KHỞI TẠO LẠI MÔ PHỎNG", use_container_width=True)


config_sig = (
    algo_key, bench_name, n_pop, max_iter, int(seed),
    (mr, smp, srd, cdc, spc, c1) if algo_key == "CSO" else (n_sr, d_max, c_wca, mu),
)

if run_btn or "sim_cache" not in st.session_state or st.session_state["sim_cache"]["sig"] != config_sig:
    cfg = BENCHMARKS[bench_name]
    if algo_key == "CSO":
        res = run_cso(
            func=cfg["func"], constraint=cfg["constraint"],
            lb=cfg["lb"], ub=cfg["ub"],
            n_cats=n_pop, max_iter=max_iter,
            mr=mr, smp=smp, srd=srd, cdc=cdc, spc=spc, c1=c1,
            seed=int(seed),
        )
    else:
        res = run_wca(
            func=cfg["func"], constraint=cfg["constraint"],
            lb=cfg["lb"], ub=cfg["ub"],
            n_pop=n_pop, n_sr=n_sr, d_max=d_max, c_val=c_wca, mu=mu,
            max_iter=max_iter, seed=int(seed),
        )
    st.session_state["sim_cache"] = {
        "sig": config_sig,
        "res": res,
        "snapshots_json": serialize_snapshots(algo_key, res),
        "history_cost": [float(v) for v in res["history_cost"]],
    }

sim = st.session_state["sim_cache"]
cfg = BENCHMARKS[bench_name]
terrain_b64 = build_terrain_base64(bench_name, algo_key)

payload = {
    "algo": algo_key,
    "benchName": bench_name,
    "constrained": bool(cfg["constrained"]),
    "lb": cfg["lb"].tolist(),
    "ub": cfg["ub"].tolist(),
    "optimum": cfg["optimum"].tolist(),
    "maxIter": int(max_iter),
    "showOpt1": bool(show_opt_1),
    "showOpt2": bool(show_opt_2),
    "terrainImg": terrain_b64,
    "historyCost": sim["history_cost"],
    "snapshots": sim["snapshots_json"],
}
payload_str = json.dumps(payload, ensure_ascii=False)

exe_title = (
    "CSO_SIMULATOR.EXE — THUẬT TOÁN TỐI ƯU HÓA BẦY MÈO (CSO)"
    if algo_key == "CSO"
    else "WCA_SIMULATOR.EXE — THUẬT TOÁN CHU TRÌNH NƯỚC (WCA)"
)

HTML_SIMULATOR = f"""
<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=VT323&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Space Mono', monospace;
    background: transparent;
    color: #111111;
    user-select: none;
  }}

  .win95-window {{
    background: #C0C0C0;
    border-top: 2px solid #FFFFFF;
    border-left: 2px solid #FFFFFF;
    border-right: 3px solid #000000;
    border-bottom: 3px solid #000000;
    padding: 8px;
  }}
  .win95-bar {{
    background: linear-gradient(90deg, #000080 0%, #104E8B 100%);
    color: #FFFFFF;
    padding: 5px 10px;
    border: 2px solid #000000;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }}
  .win95-title {{
    font-family: 'VT323', monospace;
    font-size: 27px;
    letter-spacing: 1px;
    line-height: 1;
  }}
  .win95-btns {{ display: flex; gap: 4px; }}
  .win95-btn {{
    background: #C0C0C0;
    color: #000;
    width: 22px; height: 22px;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 13px;
    border-top: 2px solid #FFF; border-left: 2px solid #FFF;
    border-right: 2px solid #000; border-bottom: 2px solid #000;
  }}

  .controls-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    background: #D4D4D4;
    border-top: 2px solid #808080;
    border-left: 2px solid #808080;
    border-right: 2px solid #FFFFFF;
    border-bottom: 2px solid #FFFFFF;
    padding: 8px 10px;
    margin-bottom: 10px;
  }}
  .px-btn {{
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 12.5px;
    padding: 6px 12px;
    background: #C0C0C0;
    color: #000000;
    cursor: pointer;
    border-top: 2px solid #FFFFFF;
    border-left: 2px solid #FFFFFF;
    border-right: 2px solid #000000;
    border-bottom: 2px solid #000000;
    box-shadow: inset -1px -1px 0 #808080;
  }}
  .px-btn:hover {{ background: #DCDCDC; color: #000080; }}
  .px-btn:active {{
    border-top: 2px solid #000; border-left: 2px solid #000;
    border-right: 2px solid #FFF; border-bottom: 2px solid #FFF;
  }}
  .px-btn-primary {{
    background: #E84A43;
    color: #FFFFFF;
    border-top: 2px solid #FF9A95;
    border-left: 2px solid #FF9A95;
    border-right: 2px solid #6B110D;
    border-bottom: 2px solid #6B110D;
    min-width: 155px;
  }}
  .px-btn-primary:hover {{ background: #D63932; color: #FFFFFF; }}

  .px-select {{
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    font-weight: 700;
    padding: 5px 8px;
    border: 2px solid #000000;
    background: #FFFFFF;
  }}
  .px-check {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    margin-left: 4px;
  }}
  .slider-wrap {{
    flex: 1;
    min-width: 180px;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-left: 6px;
  }}
  .slider-wrap input[type="range"] {{
    flex: 1;
    accent-color: #000080;
    cursor: pointer;
  }}
  .iter-badge {{
    font-family: 'VT323', monospace;
    font-size: 23px;
    background: #000000;
    color: #38BDF8;
    padding: 2px 8px;
    border: 2px solid #808080;
    min-width: 92px;
    text-align: center;
  }}

  .main-grid {{
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 12px;
    align-items: start;
  }}
  .panel {{
    background: #FFFFFF;
    border: 2px solid #000000;
    box-shadow: 3px 3px 0 #808080;
    padding: 8px;
  }}
  .subbar {{
    background: #000080;
    color: #FFFFFF;
    padding: 4px 10px;
    font-family: 'VT323', monospace;
    font-size: 22px;
    border: 2px solid #000000;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
  }}
  canvas {{
    display: block;
    width: 100%;
    height: auto;
    image-rendering: pixelated;
    border: 2px solid #000000;
    background: #FFFFFF;
  }}

  .legend-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    padding: 7px 6px 2px 6px;
    font-size: 11.5px;
    font-weight: 700;
    align-items: center;
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .leg-box {{
    width: 13px; height: 13px; display: inline-block;
    border: 2px solid #000000;
  }}

  .metrics-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .metric-card {{
    background: #F8FAFC;
    border: 2px solid #000000;
    box-shadow: 2px 2px 0 #808080;
    padding: 6px 9px;
  }}
  .metric-label {{
    font-size: 10.5px;
    font-weight: 700;
    color: #475569;
    text-transform: uppercase;
  }}
  .metric-val {{
    font-family: 'VT323', monospace;
    font-size: 27px;
    color: #000080;
    line-height: 1.05;
  }}
  .log-box {{
    background: #FFFBEB;
    border: 2px solid #000000;
    box-shadow: 2px 2px 0 #000000;
    padding: 8px 10px;
    font-size: 11.5px;
    line-height: 1.45;
    margin-bottom: 10px;
    min-height: 62px;
  }}
</style>
</head>
<body>
<div class="win95-window">
  <div class="win95-bar">
    <div class="win95-title">{exe_title}</div>
    <div class="win95-btns">
      <span class="win95-btn">_</span>
      <span class="win95-btn">□</span>
      <span class="win95-btn">×</span>
    </div>
  </div>

  <div class="controls-row">
    <button class="px-btn" id="btnFirst">⏮ VÒNG 0</button>
    <button class="px-btn" id="btnPrev">◀ LÙI</button>
    <button class="px-btn px-btn-primary" id="btnPlay">▶ PHÁT HOẠT ẢNH</button>
    <button class="px-btn" id="btnNext">TIẾN ▶</button>
    <button class="px-btn" id="btnLast">CUỐI ⏭</button>
<div style="display: none;">
    <select class="px-select" id="speedSel" title="Tốc độ mô phỏng">
      <option value="1.5">Tốc độ: Chậm (1.5 vòng/s)</option>
      <option value="3.5" selected>Tốc độ: Vừa (3.5 vòng/s)</option>
      <option value="7.0">Tốc độ: Nhanh (7 vòng/s)</option>
      <option value="14.0">Tốc độ: Rất nhanh (14 vòng/s)</option>
    </select>
    </div>

    <div style="display: none;">
    <label class="px-check">
      <input type="checkbox" id="chkSmooth" checked />
      Trượt mượt 60FPS
    </label>
      </div>

    <div class="slider-wrap">
      <input type="range" id="iterSlider" min="0" max="10" step="0.02" value="0" />
      <div class="iter-badge" id="iterBadge">00 / 00</div>
    </div>
  </div>


  <div class="main-grid">
    <div class="panel">
      <div class="subbar">
        <span id="mapHeader">KHONG GIAN TIM KIEM 2D</span>
        <span id="mapCostTag">BEST: 0.00000</span>
      </div>
      <canvas id="mapCanvas" width="660" height="500"></canvas>
      <div class="legend-bar" id="legendBar"></div>
    </div>

    <div class="panel">
      <div class="subbar">
        <span id="statusHeader">TRANG THAI VONG 00</span>
        <span>60 FPS</span>
      </div>

      <div class="metrics-grid">
        <div class="metric-card">
          <div class="metric-label">Best Cost</div>
          <div class="metric-val" id="mCost">-</div>
        </div>
        <div class="metric-card">
          <div class="metric-label">Tổng NFEs</div>
          <div class="metric-val" id="mNfes">-</div>
        </div>
        <div class="metric-card">
          <div class="metric-label" id="m3Label">-</div>
          <div class="metric-val" id="m3Val">-</div>
        </div>
        <div class="metric-card">
          <div class="metric-label" id="m4Label">-</div>
          <div class="metric-val" id="m4Val">-</div>
        </div>
      </div>

      <div class="log-box" id="logBox"></div>
      <canvas id="convCanvas" width="440" height="275"></canvas>
    </div>
  </div>
</div>

<script>
const DATA = {payload_str};

function createSpriteCanvas(grid, palette, scale) {{
  const h = grid.length, w = grid[0].length;
  const c = document.createElement("canvas");
  c.width = w * scale;
  c.height = h * scale;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  for (let r = 0; r < h; r++) {{
    for (let col = 0; col < w; col++) {{
      const ch = grid[r][col];
      if (palette[ch]) {{
        ctx.fillStyle = palette[ch];
        ctx.fillRect(col * scale, r * scale, scale, scale);
      }}
    }}
  }}
  return c;
}}

const CAT_GRID = [
  "..KK.....KK..",
  ".KPKK...KKPK.",
  ".KPPKKKKKPPK.",
  ".KBBBBBBBBBK.",
  ".KBKWBBBKWBK.",
  "KKBKKBKBKKBKK",
  ".KCCBKBKBCCK.",
  "KKBBBBBBBBBKK",
  "..KBBBBBBBK..",
  "...KKKKKKK..."
];
const DROP_GRID = [
  "....K....",
  "...KBK...",
  "..KBBBK..",
  ".KBBWBBK.",
  ".KBBBBBK.",
  "KBBBBBBBK",
  "KBBBBBBBK",
  ".KBBBBBK.",
  "..KKKKK.."
];
const STAR_GRID = [
  ".....K.....",
  "....KBK....",
  "...KBBBK...",
  "KKKBBWBBKKK",
  ".KBBBBBBBK.",
  "..KBBBBBK..",
  ".KBBBBBBBK.",
  ".KBBBKBBBK.",
  "KBBK...KBBK",
  "KKK.....KKK"
];
const DIAMOND_GRID = [
  ".....K.....",
  "....KBK....",
  "...KBBBK...",
  "..KBBWBBK..",
  ".KBBWBBBBK.",
  "KBBBBBBBBBK",
  ".KBBBBBBBK.",
  "..KBBBBBK..",
  "...KBBBK...",
  "....KBK....",
  ".....K....."
];

const SPRITES = {{
  cat_seek: createSpriteCanvas(CAT_GRID, {{ K:"#101018", B:"#5C669E", P:"#E64D5C", C:"#F299AD", W:"#FFFFFF" }}, 2),
  cat_trace: createSpriteCanvas(CAT_GRID, {{ K:"#101018", B:"#ED5924", P:"#FACC15", C:"#FDB88C", W:"#FFFFFF" }}, 2),
  cat_best: createSpriteCanvas(CAT_GRID, {{ K:"#0A0A10", B:"#FACC15", P:"#22C55E", C:"#F57A80", W:"#FFFFFF" }}, 3),
  stream: createSpriteCanvas(DROP_GRID, {{ K:"#0A2947", B:"#38B6FF", W:"#FFFFFF" }}, 2),
  river: createSpriteCanvas(STAR_GRID, {{ K:"#0A142E", B:"#1D6FA5", W:"#D9F5FF" }}, 3),
  sea: createSpriteCanvas(DIAMOND_GRID, {{ K:"#FFFFFF", B:"#0F2942", W:"#38BFFF" }}, 3)
}};

const mapCanvas = document.getElementById("mapCanvas");
const mapCtx = mapCanvas.getContext("2d");
const convCanvas = document.getElementById("convCanvas");
const convCtx = convCanvas.getContext("2d");

const btnFirst = document.getElementById("btnFirst");
const btnPrev  = document.getElementById("btnPrev");
const btnPlay  = document.getElementById("btnPlay");
const btnNext  = document.getElementById("btnNext");
const btnLast  = document.getElementById("btnLast");
const speedSel = document.getElementById("speedSel");
const chkSmooth = document.getElementById("chkSmooth");
const slider   = document.getElementById("iterSlider");
const iterBadge = document.getElementById("iterBadge");

slider.max = DATA.maxIter;

let currentPos = 0.0;
let isPlaying = false;
let lastTime = null;
let lastUIIdx = -1;

const terrainImg = new Image();
let terrainReady = false;
terrainImg.onload = () => {{ terrainReady = true; renderAll(currentPos); }};
terrainImg.src = DATA.terrainImg;

const legendBar = document.getElementById("legendBar");
if (DATA.algo === "CSO") {{
  legendBar.innerHTML = `
    <span class="leg-item"><span class="leg-box" style="background:#5C669E"></span>Seeking (Quan sát)</span>
    <span class="leg-item"><span class="leg-box" style="background:#ED5924"></span>Tracing (Săn đuổi)</span>
    <span class="leg-item"><span class="leg-box" style="background:#FACC15"></span>Mèo tốt nhất (x_best)</span>
    <span class="leg-item"><span class="leg-box" style="background:#FFFFFF;border-color:#1E40AF"></span>Bản sao SMP</span>
    <span class="leg-item"><span class="leg-box" style="background:#DC2626"></span>Đích tối ưu</span>
  `;
  document.getElementById("m3Label").textContent = "Seeking / Tracing";
  document.getElementById("m4Label").textContent = "Tọa độ x_best";
}} else {{
  legendBar.innerHTML = `
    <span class="leg-item"><span class="leg-box" style="background:#0F2942"></span>Biển (Sea)</span>
    <span class="leg-item"><span class="leg-box" style="background:#1D6FA5"></span>Sông (River)</span>
    <span class="leg-item"><span class="leg-box" style="background:#38B6FF"></span>Suối (Stream)</span>
    <span class="leg-item"><span class="leg-box" style="background:transparent;border-color:#F59E0B"></span>Mưa mới (Bay hơi → Mưa)</span>
    <span class="leg-item"><span class="leg-box" style="background:#DC2626"></span>Đích tối ưu</span>
  `;
  document.getElementById("m3Label").textContent = "Ngưỡng d_max";
  document.getElementById("m4Label").textContent = "Hoán đổi / Bay hơi";
}}
document.getElementById("mapHeader").textContent = DATA.benchName.toUpperCase();

function lerp(a, b, t) {{ return a + (b - a) * t; }}
function smoothstep(t) {{ return t * t * (3 - 2 * t); }}

const PAD = {{ l: 50, r: 18, t: 18, b: 36 }};
const PW = mapCanvas.width - PAD.l - PAD.r;
const PH = mapCanvas.height - PAD.t - PAD.b;

function toX(x) {{
  return PAD.l + ((x - DATA.lb[0]) / (DATA.ub[0] - DATA.lb[0])) * PW;
}}
function toY(y) {{
  return PAD.t + PH - ((y - DATA.lb[1]) / (DATA.ub[1] - DATA.lb[1])) * PH;
}}
function drawSprite(ctx, sprite, cx, cy) {{
  ctx.drawImage(sprite, Math.round(cx - sprite.width / 2), Math.round(cy - sprite.height / 2));
}}
function drawArrow(ctx, x1, y1, x2, y2, color) {{
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 3) return;
  const ang = Math.atan2(dy, dx);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  const head = 8;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(ang - 0.45), y2 - head * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - head * Math.cos(ang + 0.45), y2 - head * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
}}

function drawMap(posFloat) {{
  const i0 = Math.min(DATA.maxIter, Math.floor(posFloat));
  const i1 = Math.min(DATA.maxIter, i0 + 1);
  const rawT = chkSmooth.checked ? (posFloat - i0) : 0.0;
  const t = smoothstep(rawT);

  const s0 = DATA.snapshots[i0];
  const s1 = DATA.snapshots[i1];

  mapCtx.clearRect(0, 0, mapCanvas.width, mapCanvas.height);
  mapCtx.fillStyle = "#FFFFFF";
  mapCtx.fillRect(0, 0, mapCanvas.width, mapCanvas.height);

  mapCtx.imageSmoothingEnabled = false;
  if (terrainReady) {{
    mapCtx.drawImage(terrainImg, PAD.l, PAD.t, PW, PH);
  }}

  mapCtx.strokeStyle = "rgba(0,0,0,0.14)";
  mapCtx.lineWidth = 1;
  mapCtx.setLineDash([2, 4]);
  const ticks = 5;
  mapCtx.fillStyle = "#111111";
  mapCtx.font = "bold 11px 'Space Mono', monospace";
  for (let k = 0; k <= ticks; k++) {{
    const frac = k / ticks;
    const gx = PAD.l + frac * PW;
    const gy = PAD.t + frac * PH;

    mapCtx.beginPath(); mapCtx.moveTo(gx, PAD.t); mapCtx.lineTo(gx, PAD.t + PH); mapCtx.stroke();
    mapCtx.beginPath(); mapCtx.moveTo(PAD.l, gy); mapCtx.lineTo(PAD.l + PW, gy); mapCtx.stroke();

    const xv = DATA.lb[0] + frac * (DATA.ub[0] - DATA.lb[0]);
    const yv = DATA.ub[1] - frac * (DATA.ub[1] - DATA.lb[1]);
    mapCtx.textAlign = "center";
    mapCtx.fillText(xv.toFixed(1), gx, PAD.t + PH + 16);
    mapCtx.textAlign = "right";
    mapCtx.fillText(yv.toFixed(1), PAD.l - 7, gy + 4);
  }}
  mapCtx.setLineDash([]);

  mapCtx.strokeStyle = "#000000";
  mapCtx.lineWidth = 2;
  mapCtx.strokeRect(PAD.l, PAD.t, PW, PH);

  mapCtx.save();
  mapCtx.beginPath();
  mapCtx.rect(PAD.l, PAD.t, PW, PH);
  mapCtx.clip();

  const ox = toX(DATA.optimum[0]), oy = toY(DATA.optimum[1]);
  mapCtx.lineWidth = 5;
  mapCtx.strokeStyle = "#FFFFFF";
  mapCtx.beginPath();
  mapCtx.moveTo(ox - 8, oy - 8); mapCtx.lineTo(ox + 8, oy + 8);
  mapCtx.moveTo(ox + 8, oy - 8); mapCtx.lineTo(ox - 8, oy + 8);
  mapCtx.stroke();
  mapCtx.lineWidth = 3;
  mapCtx.strokeStyle = "#DC2626";
  mapCtx.beginPath();
  mapCtx.moveTo(ox - 7, oy - 7); mapCtx.lineTo(ox + 7, oy + 7);
  mapCtx.moveTo(ox + 7, oy - 7); mapCtx.lineTo(ox - 7, oy + 7);
  mapCtx.stroke();

  if (DATA.algo === "CSO") {{
    const cloneSnap = rawT > 0.5 ? s1 : s0;
    if (DATA.showOpt2 && cloneSnap.sample_seek_origin && cloneSnap.sample_seek_clones.length > 0) {{
      const sx = toX(cloneSnap.sample_seek_origin[0]);
      const sy = toY(cloneSnap.sample_seek_origin[1]);
      mapCtx.setLineDash([3, 3]);
      mapCtx.strokeStyle = "#1E40AF";
      mapCtx.lineWidth = 1.5;
      for (const cl of cloneSnap.sample_seek_clones) {{
        const cx = toX(cl[0]), cy = toY(cl[1]);
        mapCtx.beginPath(); mapCtx.moveTo(sx, sy); mapCtx.lineTo(cx, cy); mapCtx.stroke();
      }}
      mapCtx.setLineDash([]);
      for (const cl of cloneSnap.sample_seek_clones) {{
        const cx = toX(cl[0]), cy = toY(cl[1]);
        mapCtx.fillStyle = "#FFFFFF";
        mapCtx.strokeStyle = "#1E40AF";
        mapCtx.lineWidth = 2;
        mapCtx.fillRect(cx - 4, cy - 4, 8, 8);
        mapCtx.strokeRect(cx - 4, cy - 4, 8, 8);
      }}
    }}

    const arrowSnap = rawT > 0.25 ? s1 : s0;
    if (DATA.showOpt1 && arrowSnap.trace_arrows.length > 0) {{
      for (const pair of arrowSnap.trace_arrows) {{
        drawArrow(mapCtx, toX(pair[0][0]), toY(pair[0][1]), toX(pair[1][0]), toY(pair[1][1]), "#EA580C");
      }}
    }}


    const n = s0.positions.length;
    for (let k = 0; k < n; k++) {{
      const px = toX(lerp(s0.positions[k][0], s1.positions[k][0], t));
      const py = toY(lerp(s0.positions[k][1], s1.positions[k][1], t));
      const flag = rawT > 0.5 ? s1.flags[k] : s0.flags[k];
      drawSprite(mapCtx, flag === 0 ? SPRITES.cat_seek : SPRITES.cat_trace, px, py);
    }}


    const bx = toX(lerp(s0.best_pos[0], s1.best_pos[0], t));
    const by = toY(lerp(s0.best_pos[1], s1.best_pos[1], t));
    drawSprite(mapCtx, SPRITES.cat_best, bx, by);

  }} else {{

    const seaX = lerp(s0.sea[0], s1.sea[0], t);
    const seaY = lerp(s0.sea[1], s1.sea[1], t);
    const seaPx = toX(seaX), seaPy = toY(seaY);

    const riversPos = s0.rivers.map((r, idx) => [
      lerp(r[0], s1.rivers[idx][0], t),
      lerp(r[1], s1.rivers[idx][1], t)
    ]);
    const streamsPos = s0.streams.map((stPt, idx) => [
      lerp(stPt[0], s1.streams[idx][0], t),
      lerp(stPt[1], s1.streams[idx][1], t)
    ]);


    if (DATA.showOpt1) {{
      mapCtx.setLineDash([4, 4]);
      mapCtx.strokeStyle = "rgba(2, 132, 199, 0.72)";
      mapCtx.lineWidth = 1.3;
      for (let idx = 0; idx < streamsPos.length; idx++) {{
        const pid = s0.stream_parent[idx];
        const tx = pid === 0 ? seaPx : toX(riversPos[pid - 1][0]);
        const ty = pid === 0 ? seaPy : toY(riversPos[pid - 1][1]);
        mapCtx.beginPath();
        mapCtx.moveTo(toX(streamsPos[idx][0]), toY(streamsPos[idx][1]));
        mapCtx.lineTo(tx, ty);
        mapCtx.stroke();
      }}
      mapCtx.setLineDash([]);
      mapCtx.strokeStyle = "rgba(15, 41, 66, 0.85)";
      mapCtx.lineWidth = 2.0;
      for (const r of riversPos) {{
        mapCtx.beginPath();
        mapCtx.moveTo(toX(r[0]), toY(r[1]));
        mapCtx.lineTo(seaPx, seaPy);
        mapCtx.stroke();
      }}
    }}


    const dmaxCur = lerp(s0.d_max, s1.d_max, t);
    if (DATA.showOpt2 && dmaxCur > 0) {{
      const rx = (dmaxCur / (DATA.ub[0] - DATA.lb[0])) * PW;
      const ry = (dmaxCur / (DATA.ub[1] - DATA.lb[1])) * PH;
      mapCtx.setLineDash([4, 4]);
      mapCtx.strokeStyle = "#000080";
      mapCtx.lineWidth = 2.0;
      mapCtx.beginPath();
      mapCtx.ellipse(seaPx, seaPy, rx, ry, 0, 0, Math.PI * 2);
      mapCtx.stroke();
      mapCtx.setLineDash([]);
    }}


    const rainSnap = rawT > 0.3 ? s1 : s0;
    if (rainSnap.rain_points && rainSnap.rain_points.length > 0) {{
      mapCtx.strokeStyle = "#F59E0B";
      mapCtx.lineWidth = 2.5;
      for (const rp of rainSnap.rain_points) {{
        const rpx = toX(rp[0]), rpy = toY(rp[1]);
        mapCtx.strokeRect(rpx - 11, rpy - 11, 22, 22);
      }}
    }}


    for (const sp of streamsPos) drawSprite(mapCtx, SPRITES.stream, toX(sp[0]), toY(sp[1]));
    for (const rp of riversPos)  drawSprite(mapCtx, SPRITES.river,  toX(rp[0]), toY(rp[1]));
    drawSprite(mapCtx, SPRITES.sea, seaPx, seaPy);
  }}

  mapCtx.restore();
}}


function drawConvergence(stepIdx) {{
  const W = convCanvas.width, H = convCanvas.height;
  const p = {{ l: 56, r: 16, t: 28, b: 30 }};
  const cw = W - p.l - p.r;
  const ch = H - p.t - p.b;

  convCtx.clearRect(0, 0, W, H);
  convCtx.fillStyle = "#FFFFFF";
  convCtx.fillRect(0, 0, W, H);

 
  convCtx.fillStyle = "#000080";
  convCtx.font = "bold 11.5px 'Space Mono', monospace";
  convCtx.textAlign = "left";
  convCtx.fillText("BIEU DO HOI TU (BEST COST)", p.l, 18);

  const vals = DATA.historyCost;
  const useLog = !DATA.constrained && vals.every(v => v > 0);
  const mapped = vals.map(v => useLog ? Math.log10(Math.max(v, 1e-12)) : v);
  let yMin = Math.min(...mapped);
  let yMax = Math.max(...mapped);
  if (Math.abs(yMax - yMin) < 1e-9) {{ yMax += 1; yMin -= 1; }}
  const padY = (yMax - yMin) * 0.08;
  yMin -= padY; yMax += padY;

  const gx = (i) => p.l + (i / Math.max(1, DATA.maxIter)) * cw;
  const gy = (m) => p.t + ch - ((m - yMin) / (yMax - yMin)) * ch;


  convCtx.strokeStyle = "rgba(100,116,139,0.28)";
  convCtx.setLineDash([2, 3]);
  convCtx.lineWidth = 1;
  convCtx.fillStyle = "#334155";
  convCtx.font = "10px 'Space Mono', monospace";
  for (let k = 0; k <= 4; k++) {{
    const frac = k / 4;
    const mv = yMax - frac * (yMax - yMin);
    const y = p.t + frac * ch;
    convCtx.beginPath(); convCtx.moveTo(p.l, y); convCtx.lineTo(p.l + cw, y); convCtx.stroke();
    const realV = useLog ? Math.pow(10, mv) : mv;
    const lbl = realV >= 100 ? realV.toFixed(0) : (realV >= 0.01 ? realV.toFixed(2) : realV.toExponential(0));
    convCtx.textAlign = "right";
    convCtx.fillText(lbl, p.l - 6, y + 3);
  }}
  convCtx.setLineDash([]);

  
  convCtx.strokeStyle = "#000000";
  convCtx.lineWidth = 2;
  convCtx.strokeRect(p.l, p.t, cw, ch);

  
  convCtx.strokeStyle = "#CBD5E1";
  convCtx.lineWidth = 1.6;
  convCtx.setLineDash([4, 3]);
  convCtx.beginPath();
  for (let i = 0; i < mapped.length; i++) {{
    const x = gx(i), y = gy(mapped[i]);
    if (i === 0) convCtx.moveTo(x, y);
    else {{ convCtx.lineTo(x, gy(mapped[i - 1])); convCtx.lineTo(x, y); }}
  }}
  convCtx.stroke();
  convCtx.setLineDash([]);


  convCtx.strokeStyle = DATA.algo === "CSO" ? "#EA580C" : "#000080";
  convCtx.lineWidth = 2.6;
  convCtx.beginPath();
  for (let i = 0; i <= stepIdx; i++) {{
    const x = gx(i), y = gy(mapped[i]);
    if (i === 0) convCtx.moveTo(x, y);
    else {{ convCtx.lineTo(x, gy(mapped[i - 1])); convCtx.lineTo(x, y); }}
  }}
  convCtx.stroke();


  const cx = gx(stepIdx), cy = gy(mapped[stepIdx]);
  convCtx.fillStyle = "#E84A43";
  convCtx.strokeStyle = "#000000";
  convCtx.lineWidth = 1.8;
  convCtx.fillRect(cx - 4.5, cy - 4.5, 9, 9);
  convCtx.strokeRect(cx - 4.5, cy - 4.5, 9, 9);

  convCtx.fillStyle = "#111111";
  convCtx.font = "bold 10.5px 'Space Mono', monospace";
  convCtx.textAlign = "center";
  convCtx.fillText("Vong lap (0 -> " + DATA.maxIter + ")", p.l + cw / 2, H - 8);
}}


function updateMetrics(stepIdx) {{
  if (stepIdx === lastUIIdx) return;
  lastUIIdx = stepIdx;
  const s = DATA.snapshots[stepIdx];
  const pad2 = (n) => String(n).padStart(2, "0");

  iterBadge.textContent = `${{pad2(stepIdx)}} / ${{pad2(DATA.maxIter)}}`;
  document.getElementById("statusHeader").textContent = `TRANG THAI — VONG ${{pad2(stepIdx)}}`;
  document.getElementById("mapCostTag").textContent = `BEST: ${{s.best_cost.toFixed(5)}}`;
  document.getElementById("mCost").textContent = s.best_cost.toFixed(5);
  document.getElementById("mNfes").textContent = s.nfes;
  if (DATA.algo === "CSO") {{
    document.getElementById("m3Val").textContent = `${{s.n_seeking}} / ${{s.n_tracing}}`;
    document.getElementById("m4Val").textContent = `(${{s.best_pos[0].toFixed(2)}}, ${{s.best_pos[1].toFixed(2)}})`;
    document.getElementById("logBox").innerHTML = `<b>[LOG VÒNG ${{pad2(stepIdx)}}]</b> ${{s.note}}`;
  }} else {{
    document.getElementById("m3Val").textContent = s.d_max.toFixed(4);
    document.getElementById("m4Val").textContent = `${{s.swaps}} / ${{s.evap_events}}`;
    let extra = "";
    if (DATA.constrained) {{
      extra = `<br><b>Dung sai Quy tắc 2:</b> ε = ${{s.eps.toFixed(4)}} | <b>Vi phạm Biển:</b> ${{s.best_viol.toFixed(5)}}`;
    }}
    document.getElementById("logBox").innerHTML = `<b>[LOG VÒNG ${{pad2(stepIdx)}}]</b> ${{s.note}}${{extra}}`;
  }}
  drawConvergence(stepIdx);
}}

function renderAll(posFloat) {{
  const clamped = Math.max(0, Math.min(DATA.maxIter, posFloat));
  slider.value = clamped;
  drawMap(clamped);
  updateMetrics(Math.round(clamped));
}}


function setPlaying(state) {{
  isPlaying = state;
  btnPlay.textContent = isPlaying ? "⏸ TẠM DỪNG" : "▶ PHÁT HOẠT ẢNH";
  if (isPlaying) {{
    if (currentPos >= DATA.maxIter - 0.01) currentPos = 0;
    lastTime = performance.now();
    requestAnimationFrame(tick);
  }}
}}

function tick(now) {{
  if (!isPlaying) return;
  const dt = Math.min(0.1, (now - lastTime) / 1000.0);
  lastTime = now;
  const itersPerSec = parseFloat(speedSel.value);
  currentPos += dt * itersPerSec;

  if (currentPos >= DATA.maxIter) {{
    currentPos = DATA.maxIter;
    renderAll(currentPos);
    setPlaying(false);
    return;
  }}
  renderAll(currentPos);
  requestAnimationFrame(tick);
}}


btnPlay.addEventListener("click", () => setPlaying(!isPlaying));
btnFirst.addEventListener("click", () => {{ setPlaying(false); currentPos = 0; renderAll(currentPos); }});
btnLast.addEventListener("click", () => {{ setPlaying(false); currentPos = DATA.maxIter; renderAll(currentPos); }});
btnPrev.addEventListener("click", () => {{
  setPlaying(false);
  currentPos = Math.max(0, Math.round(currentPos) - 1);
  renderAll(currentPos);
}});
btnNext.addEventListener("click", () => {{
  setPlaying(false);
  currentPos = Math.min(DATA.maxIter, Math.round(currentPos) + 1);
  renderAll(currentPos);
}});
slider.addEventListener("input", (e) => {{
  setPlaying(false);
  currentPos = parseFloat(e.target.value);
  renderAll(currentPos);
}});
chkSmooth.addEventListener("change", () => renderAll(currentPos));


renderAll(0);
</script>
</body>
</html>
"""

components.html(HTML_SIMULATOR, height=740, scrolling=False)