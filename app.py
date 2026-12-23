import base64
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from algorithms import run_cso, run_wca
from benchmarks import BENCHMARKS


st.set_page_config(
    page_title="CSO & WCA - Mô phỏng tối ưu hóa",
    layout="wide",
    initial_sidebar_state="expanded",
)


BENCHMARK_UI = {
    "Sphere (Đơn cực trị)": {
        "title": "Hàm cầu",
        "tag": "Đơn cực trị",
        "header": "Hàm cầu (Đơn cực trị)",
    },
    "Rosenbrock (Thung lũng hẹp)": {
        "title": "Hàm Rosenbrock",
        "tag": "Thung lũng hẹp",
        "header": "Hàm Rosenbrock (Thung lũng hẹp)",
    },
    "Rastrigin (Đa cực trị)": {
        "title": "Hàm Rastrigin",
        "tag": "Đa cực trị",
        "header": "Hàm Rastrigin (Đa cực trị)",
    },
    "Constrained 2D (Có ràng buộc)": {
        "title": "Miền ràng buộc",
        "tag": "Hai chiều",
        "header": "Miền ràng buộc (Hai chiều)",
    },
}

ALGO_UI = {
    "CSO": {
        "card_label": "CSO — Tối ưu hóa bầy mèo",
        "card_help": "Thuật toán tối ưu hóa bầy mèo (CSO)",
        "title": "CAT SWARM",
        "subtitle": "Tối ưu hóa bầy mèo (CSO)",
    },
    "WCA": {
        "card_label": "WCA — Chu trình nước",
        "card_help": "Thuật toán chu trình nước (WCA)",
        "title": "WATER CYCLE",
        "subtitle": "Thuật toán chu trình nước (WCA)",
    },
}


@st.cache_data
def load_embedded_font_css() -> str:
    fonts_dir = Path(__file__).resolve().parent / "static" / "fonts"
    font_specs = [
        ("SVN-Retron 2000", "SVN-Retron2000.otf", "font/otf", "opentype"),
        ("SVN-Determination Sans", "SVN-DeterminationSans.otf", "font/otf", "opentype"),
    ]
    rules = []
    for family, filename, mime, fmt in font_specs:
        fpath = fonts_dir / filename
        if fpath.exists():
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            rules.append(
                f"@font-face {{"
                f" font-family: '{family}';"
                f" src: url('data:{mime};base64,{b64}') format('{fmt}');"
                f" font-weight: 400; font-style: normal; font-display: swap; }}"
            )
    return "\n".join(rules)


def _localize_note(algo_key: str, snap: dict, params: dict) -> str:
    it = int(snap["iter"])
    if algo_key == "CSO":
        if it == 0:
            return (
                "Khởi tạo ngẫu nhiên đàn mèo và phân bổ trạng thái quan sát / săn đuổi "
                "theo tỷ lệ phân chia."
            )
        n_seek = int(snap["n_seeking"])
        n_trace = int(snap["n_tracing"])
        smp = int(params["smp"])
        note = (
            f"{n_seek} mèo quan sát rà soát vùng lân cận ({smp} bản sao ghi nhớ mỗi mèo); "
            f"{n_trace} mèo săn đuổi tiến về tọa độ tốt nhất."
        )
        if snap.get("improved"):
            note += " Đã tìm thấy tọa độ tốt nhất mới!"
        return note

    if it == 0:
        n_pop = int(params["n_pop"])
        n_rivers = len(snap["rivers"])
        n_streams = len(snap["streams"])
        return (
            f"Khởi tạo {n_pop} giọt mưa, phân cấp thành 1 biển, "
            f"{n_rivers} sông và {n_streams} suối."
        )

    raw_note = str(snap.get("note", ""))
    cleaned = (
        raw_note.replace("Cập nhật dòng chảy (Suối → Sông → Biển).", "Cập nhật dòng chảy từ suối qua sông ra biển.")
        .replace("→", " sang ")
        .replace("μ=", "hệ số mưa = ")
        .replace("Bay hơi & Mưa toàn cục", "bay hơi và mưa toàn cục")
        .replace("Mưa quanh Biển", "Mưa quanh biển")
        .replace("nhánh Sông", "nhánh sông")
        .replace("Suối trực tiếp", "suối trực tiếp")
    )
    return cleaned


@st.cache_data
def build_terrain_base64(bench_name: str, resolution: int = 360) -> str:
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

    # Monochrome light-blue scale: darker blue corresponds to lower cost
    cmap = LinearSegmentedColormap.from_list(
        "clean_mono_blue",
        ["#78AEE2", "#97C1EA", "#B8D6F3", "#D9E9F9", "#F3F8FD"],
    )

    rgba = cmap(z_norm)
    rgb = rgba[..., :3].copy()

    levels = np.floor(z_norm * 10.0)
    contour = np.zeros_like(levels, dtype=bool)
    contour[1:, :] |= levels[1:, :] != levels[:-1, :]
    contour[:, 1:] |= levels[:, 1:] != levels[:, :-1]
    rgb[contour] = rgb[contour] * 0.90 + np.array([0.36, 0.52, 0.70]) * 0.10

    if cfg["constrained"]:
        infeasible = V > 1e-6
        # Soft light-gray infeasible overlay with a crisp thin red boundary
        rgb[infeasible] = rgb[infeasible] * 0.12 + np.array([0.875, 0.892, 0.914]) * 0.88

        boundary = np.zeros_like(infeasible)
        boundary[1:, :] |= infeasible[1:, :] != infeasible[:-1, :]
        boundary[:, 1:] |= infeasible[:, 1:] != infeasible[:, :-1]
        rgb[boundary] = np.array([0.84, 0.21, 0.22])

    rgb = np.clip(rgb, 0.0, 1.0)
    buf = io.BytesIO()
    plt.imsave(buf, np.flipud(rgb), format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def serialize_snapshots(algo_key: str, res: dict, params: dict) -> list[dict]:
    out = []
    for s in res["snapshots"]:
        localized_note = _localize_note(algo_key, s, params)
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
                    if s["sample_seek_origin"] is not None
                    else None
                ),
                "sample_seek_clones": np.asarray(s["sample_seek_clones"], dtype=float).tolist(),
                "note": localized_note,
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
                "note": localized_note,
            })
    return out


# Initialize persistent UI selection state
if "selected_algo" not in st.session_state:
    st.session_state["selected_algo"] = "CSO"
if "selected_bench" not in st.session_state:
    st.session_state["selected_bench"] = list(BENCHMARKS.keys())[0]


FONT_FACES_CSS = load_embedded_font_css()

HOST_HANDHELD_CSS = f"""
<style>
{FONT_FACES_CSS}

:root {{
    --page-bg: #D9DDE3;
    --shell-bg: #F5F6F8;
    --screen-bg: #FFFFFF;
    --ink: #1F2430;
    --ink-muted: #525B6C;
    --border: #B8BFCA;
    --accent: #1769C2;
}}

/* Hide default Streamlit toolbar chrome */
[data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
#MainMenu,
[data-testid="stDecoration"],
[data-testid="InputInstructions"],
footer {{
    display: none !important;
    visibility: hidden !important;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: visible !important;
    pointer-events: none !important;
}}

header[data-testid="stHeader"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {{
    pointer-events: auto !important;
    background: #FFFFFF !important;
    color: var(--ink) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    box-shadow: 0 2px 4px rgba(31, 36, 48, 0.08) !important;
    top: 8px !important;
    left: 8px !important;
}}

html, body, .stApp {{
    background: var(--page-bg) !important;
    color: var(--ink) !important;
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 15px !important;
    line-height: 1.4 !important;
}}

[data-testid="stMainBlockContainer"] {{
    padding-top: 0.5rem !important;
    padding-bottom: 0.4rem !important;
    padding-left: 0.9rem !important;
    padding-right: 0.9rem !important;
    max-width: 100% !important;
}}

/* Light, clean handheld sidebar */
section[data-testid="stSidebar"] {{
    background: var(--shell-bg) !important;
    border-right: 1px solid var(--border) !important;
    box-shadow: none !important;
    min-width: 292px !important;
    max-width: 308px !important;
}}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
    padding-top: 0.65rem !important;
    padding-bottom: 0.75rem !important;
}}

section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    gap: 0.48rem !important;
}}

.hh-sb-header {{
    padding: 4px 2px 8px 2px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2px;
}}
.hh-sb-title {{
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    line-height: 1.35 !important;
    color: var(--ink) !important;
}}
.hh-sb-sub {{
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.35 !important;
    color: var(--ink-muted) !important;
}}

.hh-sb-group-label {{
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    line-height: 1.35 !important;
    color: var(--ink) !important;
    margin-top: 2px;
    margin-bottom: -2px;
}}

.hh-sb-caption {{
    background: var(--screen-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.42 !important;
    color: var(--ink-muted) !important;
}}

/* Algorithm toggle buttons: sole #1769C2 accent only on selected button */
section[data-testid="stSidebar"] [class*="st-key-algo_card_"] button,
section[data-testid="stSidebar"] .st-key-btn_reset_sim button {{
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.38 !important;
    min-height: 40px !important;
    padding: 6px 12px !important;
    border-radius: 10px !important;
    transition: background-color 0.12s ease, border-color 0.12s ease, transform 0.06s ease !important;
}}

section[data-testid="stSidebar"] [class*="st-key-algo_card_"] button {{
    text-align: left !important;
    justify-content: flex-start !important;
}}

section[data-testid="stSidebar"] [class*="st-key-algo_card_"] button[kind="secondary"],
section[data-testid="stSidebar"] .st-key-btn_reset_sim button {{
    background: #FFFFFF !important;
    color: var(--ink) !important;
    border: 1px solid var(--border) !important;
    box-shadow: 0 2px 0 #CFD5DF, 0 2px 4px rgba(31, 36, 48, 0.05) !important;
}}

section[data-testid="stSidebar"] [class*="st-key-algo_card_"] button[kind="secondary"]:hover,
section[data-testid="stSidebar"] .st-key-btn_reset_sim button:hover {{
    background: #EDF0F5 !important;
    border-color: #9FA8B6 !important;
    color: var(--ink) !important;
}}

section[data-testid="stSidebar"] [class*="st-key-algo_card_"] button[kind="primary"] {{
    background: var(--accent) !important;
    color: #FFFFFF !important;
    border: 1px solid #1256A1 !important;
    box-shadow: 0 2px 0 #0F4B8C, 0 2px 5px rgba(23, 105, 194, 0.18) !important;
}}

section[data-testid="stSidebar"] [class*="st-key-algo_card_"] button[kind="primary"]:hover {{
    background: #145DAB !important;
}}

section[data-testid="stSidebar"] [class*="st-key-algo_card_"] button p,
section[data-testid="stSidebar"] .st-key-btn_reset_sim button p {{
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.38 !important;
}}

section[data-testid="stSidebar"] [class*="st-key-algo_card_"] button[kind="primary"] p {{
    color: #FFFFFF !important;
}}

/* Sidebar widgets typography >= 14px SVN-Determination Sans */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] label p,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] p,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] div,
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTickBar"],
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTickBar"] *,
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMax"],
section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"],
section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] *,
section[data-testid="stSidebar"] input[type="number"] {{
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.4 !important;
    color: var(--ink) !important;
}}

section[data-testid="stSidebar"] [data-testid="stExpander"] {{
    background: var(--screen-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}}

[data-baseweb="popover"] ul li {{
    font-family: 'SVN-Determination Sans', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.4 !important;
    color: var(--ink) !important;
}}

@media (max-width: 960px) {{
    section[data-testid="stSidebar"] {{
        min-width: 256px !important;
        max-width: 288px !important;
    }}
}}

@media (prefers-reduced-motion: reduce) {{
    section[data-testid="stSidebar"] button {{
        transition: none !important;
    }}
}}
</style>
"""
st.html(HOST_HANDHELD_CSS)


with st.sidebar:
    st.html(
        """
        <div class="hh-sb-header">
            <div class="hh-sb-title">Bảng điều khiển</div>
            <div class="hh-sb-sub">Cấu hình bài toán và thuật toán</div>
        </div>
        """
    )

    st.html('<div class="hh-sb-group-label">Thuật toán</div>')
    for key in ["CSO", "WCA"]:
        info = ALGO_UI[key]
        is_active = st.session_state["selected_algo"] == key
        if st.button(
            info["card_label"],
            key=f"algo_card_{key.lower()}",
            type="primary" if is_active else "secondary",
            width="stretch",
            help=info["card_help"],
        ):
            st.session_state["selected_algo"] = key
            st.rerun()

    algo_key = st.session_state["selected_algo"]

    bench_keys = list(BENCHMARKS.keys())
    bench_name = st.selectbox(
        "Hàm kiểm thử",
        options=bench_keys,
        index=bench_keys.index(st.session_state["selected_bench"]),
        format_func=lambda k: BENCHMARK_UI[k]["header"],
        key="select_bench",
        help="Chọn hàm mục tiêu hai chiều để chạy mô phỏng.",
    )
    st.session_state["selected_bench"] = bench_name
    st.html(f'<div class="hh-sb-caption">{BENCHMARKS[bench_name]["desc"]}</div>')

    n_pop = st.slider(
        "Kích thước quần thể",
        10,
        45,
        20,
        step=5,
        key="slider_npop",
        help="Số lượng cá thể tham gia tìm kiếm tối ưu trong mỗi vòng lặp.",
    )
    max_iter = st.slider(
        "Số vòng lặp tối đa",
        15,
        100,
        45,
        step=5,
        key="slider_max_iter",
        help="Tổng số vòng lặp thực hiện mô phỏng thuật toán.",
    )
    seed = st.number_input(
        "Hạt giống ngẫu nhiên",
        min_value=0,
        max_value=9999,
        value=42,
        key="input_seed",
        help="Giá trị khởi tạo bộ sinh số ngẫu nhiên để tái lập cùng một kết quả.",
    )

    with st.expander("Tham số thuật toán", expanded=False):
        if algo_key == "CSO":
            mr = st.slider(
                "Tỷ lệ phân chia",
                0.10,
                0.50,
                0.20,
                step=0.05,
                key="cso_mr",
                help="Tỷ lệ mèo chuyển sang trạng thái săn đuổi trong mỗi vòng lặp.",
            )
            smp = st.slider(
                "Số bản sao ghi nhớ",
                2,
                10,
                5,
                key="cso_smp",
                help="Số lượng bản sao ứng viên mỗi mèo quan sát tạo ra xung quanh mình.",
            )
            srd = st.slider(
                "Biên độ biến đổi vị trí",
                0.05,
                0.50,
                0.20,
                step=0.05,
                key="cso_srd",
                help="Độ lớn bước thay đổi tọa độ khi tạo các bản sao ghi nhớ.",
            )
            cdc = st.slider(
                "Tỷ lệ chiều biến đổi",
                0.5,
                1.0,
                0.8,
                step=0.1,
                key="cso_cdc",
                help="Tỷ lệ số chiều tọa độ được biến đổi trên mỗi bản sao ghi nhớ.",
            )
            spc = st.checkbox(
                "Giữ lại vị trí hiện tại",
                value=True,
                key="cso_spc",
                help="Khi bật, vị trí hiện tại của mèo cũng là một ứng viên lựa chọn.",
            )
            c1 = st.slider(
                "Hệ số gia tốc",
                0.5,
                3.0,
                2.0,
                step=0.25,
                key="cso_c1",
                help="Hệ số kéo vận tốc của mèo săn đuổi hướng về tọa độ tốt nhất.",
            )
        else:
            n_sr = st.slider(
                "Số sông và một biển",
                2,
                8,
                4,
                key="wca_nsr",
                help="Tổng số nghiệm dẫn đầu gồm một biển và các dòng sông.",
            )
            d_max = st.slider(
                "Ngưỡng bay hơi",
                0.05,
                1.00,
                0.30,
                step=0.05,
                key="wca_dmax",
                help="Khoảng cách tối thiểu để kích hoạt quá trình bay hơi và tạo mưa mới.",
            )
            c_wca = st.slider(
                "Hệ số dòng chảy",
                1.1,
                2.0,
                2.0,
                step=0.1,
                key="wca_c",
                help="Hệ số bước tiến khi suối chảy về sông và sông chảy về biển.",
            )
            mu = st.slider(
                "Hệ số mưa quanh biển",
                0.02,
                0.30,
                0.10,
                step=0.02,
                key="wca_mu",
                help="Độ phân tán khi sinh các giọt mưa mới xung quanh vùng biển.",
            )

    with st.expander("Tùy chọn hiển thị", expanded=False):
        if algo_key == "CSO":
            show_opt_1 = st.checkbox(
                "Mũi tên vận tốc (săn đuổi)",
                value=True,
                key="cso_opt_1",
                help="Hiển thị hướng di chuyển của các mèo đang săn đuổi.",
            )
            show_opt_2 = st.checkbox(
                "Bản sao ghi nhớ (1 mèo mẫu)",
                value=True,
                key="cso_opt_2",
                help="Hiển thị các bản sao ghi nhớ xung quanh một mèo quan sát tiêu biểu.",
            )
        else:
            show_opt_1 = st.checkbox(
                "Đường dòng chảy",
                value=True,
                key="wca_opt_1",
                help="Hiển thị các nhánh dòng chảy mảnh từ suối về sông và ra biển.",
            )
            show_opt_2 = st.checkbox(
                "Vòng tròn bay hơi",
                value=True,
                key="wca_opt_2",
                help="Hiển thị vùng bán kính ngưỡng bay hơi xung quanh biển.",
            )

    run_btn = st.button(
        "Khởi tạo lại mô phỏng",
        key="btn_reset_sim",
        type="secondary",
        width="stretch",
        help="Chạy lại toàn bộ mô phỏng từ vòng 0 với cấu hình hiện tại.",
    )


config_sig = (
    algo_key,
    bench_name,
    n_pop,
    max_iter,
    int(seed),
    (mr, smp, srd, cdc, spc, c1) if algo_key == "CSO" else (n_sr, d_max, c_wca, mu),
)

if run_btn or "sim_cache" not in st.session_state or st.session_state["sim_cache"]["sig"] != config_sig:
    cfg = BENCHMARKS[bench_name]
    with st.spinner("Đang tính toán mô phỏng..."):
        if algo_key == "CSO":
            res = run_cso(
                func=cfg["func"],
                constraint=cfg["constraint"],
                lb=cfg["lb"],
                ub=cfg["ub"],
                n_cats=n_pop,
                max_iter=max_iter,
                mr=mr,
                smp=smp,
                srd=srd,
                cdc=cdc,
                spc=spc,
                c1=c1,
                seed=int(seed),
            )
            params_info = {"smp": smp}
        else:
            res = run_wca(
                func=cfg["func"],
                constraint=cfg["constraint"],
                lb=cfg["lb"],
                ub=cfg["ub"],
                n_pop=n_pop,
                n_sr=n_sr,
                d_max=d_max,
                c_val=c_wca,
                mu=mu,
                max_iter=max_iter,
                seed=int(seed),
            )
            params_info = {"n_pop": n_pop}

    st.session_state["sim_cache"] = {
        "sig": config_sig,
        "res": res,
        "snapshots_json": serialize_snapshots(algo_key, res, params_info),
        "history_cost": [float(v) for v in res["history_cost"]],
    }

sim = st.session_state["sim_cache"]
cfg = BENCHMARKS[bench_name]
terrain_b64 = build_terrain_base64(bench_name)
bench_display = BENCHMARK_UI[bench_name]["header"]
algo_display = ALGO_UI[algo_key]

payload = {
    "algo": algo_key,
    "benchDisplay": bench_display,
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

console_title = algo_display["title"]
console_subtitle = algo_display["subtitle"]

HTML_SIMULATOR = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  {FONT_FACES_CSS}

  :root {{
    --page-bg: #D9DDE3;
    --shell-bg: #F5F6F8;
    --screen-bg: #FFFFFF;
    --ink: #1F2430;
    --ink-muted: #525B6C;
    --border: #B8BFCA;
    --border-soft: #DCE0E7;
    --accent: #1769C2;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  button, input, select {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    color: var(--ink);
  }}
  html, body {{
    width: 100%;
    background: transparent;
    color: var(--ink);
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    line-height: 1.4;
    user-select: none;
    overflow-x: hidden;
  }}

  /* ===== WHITE DUAL-SCREEN HANDHELD SHELL ===== */
  .handheld-shell {{
    width: 100%;
    max-width: 1500px;
    margin: 14px auto 6px auto;
    background: var(--shell-bg);
    border: 1.5px solid var(--border);
    border-radius: 28px;
    box-shadow:
      0 10px 26px rgba(31, 36, 48, 0.09),
      0 2px 6px rgba(31, 36, 48, 0.05),
      inset 0 2px 0 #FFFFFF;
    padding: 12px 18px 14px 18px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}

  /* ===== TOP CONSOLE BAR ===== */
  .shell-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 0 6px;
  }}

  .speaker-dots {{
    display: grid;
    grid-template-columns: repeat(3, 5px);
    gap: 4px;
    padding: 4px 6px;
  }}
  .speaker-dots span {{
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: #C4CBD6;
    display: block;
    box-shadow: inset 0 1px 1px rgba(31, 36, 48, 0.18);
  }}

  .console-head-center {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .console-title {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 22px;
    font-weight: 700;
    line-height: 1.2;
    letter-spacing: 2px;
    color: var(--ink);
  }}
  .console-subtitle {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    line-height: 1.35;
    color: var(--ink-muted);
    background: var(--screen-bg);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 2px 12px;
    white-space: nowrap;
  }}

  /* ===== DUAL SCREEN BAY (65% LEFT | SLIM HINGE | 35% RIGHT) ===== */
  .dual-bay {{
    display: grid;
    grid-template-columns: minmax(0, 65fr) 14px minmax(0, 35fr);
    gap: 10px;
    align-items: stretch;
  }}

  .screen-panel {{
    background: var(--screen-bg);
    border: 1.5px solid var(--border);
    border-radius: 14px;
    padding: 10px 12px;
    box-shadow: inset 0 1px 3px rgba(31, 36, 48, 0.05);
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }}

  /* Slim molded vertical hinge between the two screens */
  .center-hinge {{
    position: relative;
    width: 14px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: linear-gradient(90deg, #E2E6ED 0%, #FFFFFF 36%, #E6EAF0 72%, #D0D6E0 100%);
    box-shadow: inset 0 1px 0 #FFFFFF, 0 1px 2px rgba(31, 36, 48, 0.05);
  }}
  .center-hinge::before,
  .center-hinge::after {{
    content: "";
    position: absolute;
    left: 1px;
    right: 1px;
    height: 1.5px;
    background: var(--border);
  }}
  .center-hinge::before {{ top: 34px; }}
  .center-hinge::after {{ bottom: 34px; }}

  .screen-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border-soft);
    flex-wrap: wrap;
  }}
  .screen-title {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 15px;
    font-weight: 700;
    line-height: 1.35;
    color: var(--ink);
  }}
  .screen-tag {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    line-height: 1.35;
    color: var(--ink-muted);
    background: var(--shell-bg);
    border: 1px solid var(--border-soft);
    border-radius: 999px;
    padding: 1px 10px;
  }}

  /* Canvas Stages */
  .canvas-stage {{
    position: relative;
    width: 100%;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--screen-bg);
    overflow: hidden;
  }}
  .conv-stage {{
    flex: 1;
    display: flex;
    align-items: center;
  }}
  canvas {{
    display: block;
    width: 100%;
    height: auto;
  }}
  #mapCanvas {{
    aspect-ratio: 860 / 492;
  }}
  #convCanvas {{
    aspect-ratio: 480 / 236;
  }}

  .canvas-status {{
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(255, 255, 255, 0.94);
    color: var(--ink);
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 15px;
    line-height: 1.4;
    padding: 16px;
    text-align: center;
    z-index: 4;
  }}
  .canvas-status.hidden {{ display: none; }}
  .canvas-status.error {{ color: #C22D30; }}

  .canvas-tooltip {{
    position: absolute;
    pointer-events: none;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 4px 9px;
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    line-height: 1.38;
    color: var(--ink);
    box-shadow: 0 4px 12px rgba(31, 36, 48, 0.12);
    white-space: nowrap;
    z-index: 5;
    display: none;
  }}

  /* Map Legend Bar */
  .legend-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 16px;
    padding: 6px 10px;
    background: var(--shell-bg);
    border: 1px solid var(--border-soft);
    border-radius: 8px;
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    line-height: 1.38;
    color: var(--ink);
    align-items: center;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .leg-svg {{
    width: 18px;
    height: 18px;
    flex-shrink: 0;
    display: block;
  }}

  /* ===== RIGHT SCREEN: HERO COST + SUB-METRICS + CONVERGENCE + LOG ===== */
  .hero-metric {{
    background: var(--shell-bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 12px 7px 12px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .hero-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .metric-label {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    line-height: 1.35;
    color: var(--ink-muted);
  }}
  .hero-val {{
    font-family: 'SVN-Retron 2000', sans-serif;
    font-size: 32px;
    line-height: 1.24;
    color: var(--ink);
    letter-spacing: 0.4px;
    word-break: break-word;
  }}

  .sub-metrics-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }}
  .sub-card {{
    background: var(--shell-bg);
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    padding: 6px 10px;
    display: flex;
    flex-direction: column;
    gap: 1px;
  }}
  .sub-val {{
    font-family: 'SVN-Retron 2000', sans-serif;
    font-size: 20px;
    line-height: 1.28;
    color: var(--ink);
    word-break: break-word;
  }}

  .inline-metric {{
    background: var(--shell-bg);
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    padding: 6px 11px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .inline-val {{
    font-family: 'SVN-Retron 2000', sans-serif;
    font-size: 18px;
    line-height: 1.28;
    color: var(--ink);
    white-space: nowrap;
  }}
  .inline-val.text-val {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 15px;
    font-weight: 600;
  }}

  /* Iteration Log Box */
  .log-box {{
    background: var(--shell-bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 11px;
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    line-height: 1.44;
    color: var(--ink);
    min-height: 82px;
    max-height: 114px;
    overflow-y: auto;
  }}
  .log-tag {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-weight: 700;
    color: var(--ink);
    margin-right: 4px;
  }}

  /* ===== BOTTOM TACTILE PLASTIC CONTROL STRIP ===== */
  .control-strip {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    padding: 10px 8px 2px 8px;
    border-top: 1px solid var(--border-soft);
    flex-wrap: wrap;
  }}

  .btn-bank {{
    display: flex;
    align-items: flex-end;
    gap: 14px;
    flex-wrap: wrap;
  }}
  .btn-slot {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 5px;
  }}
  .btn-caption {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    line-height: 1.3;
    color: var(--ink);
    white-space: nowrap;
  }}

  /* Round tactile white plastic handheld buttons */
  .hh-round-btn {{
    width: 42px;
    height: 42px;
    border-radius: 50%;
    border: 1.5px solid var(--border);
    background: linear-gradient(180deg, #FFFFFF 0%, #EBEEF3 100%);
    color: var(--ink);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow:
      0 3px 0 #C5CCD6,
      0 4px 8px rgba(31, 36, 48, 0.09),
      inset 0 1px 0 #FFFFFF;
    transition: transform 0.06s ease, box-shadow 0.06s ease, background 0.12s ease, border-color 0.12s ease;
    outline: none;
  }}
  .hh-round-btn:hover {{
    background: linear-gradient(180deg, #FFFFFF 0%, #E3E7EE 100%);
    border-color: #9DA6B4;
  }}
  .hh-round-btn:focus-visible {{
    box-shadow:
      0 3px 0 #C5CCD6,
      0 0 0 3px rgba(23, 105, 194, 0.30);
  }}
  .hh-round-btn:active {{
    transform: translateY(2px);
    box-shadow:
      0 1px 0 #C5CCD6,
      0 2px 3px rgba(31, 36, 48, 0.08),
      inset 0 1px 2px rgba(31, 36, 48, 0.08);
  }}

  .hh-round-btn.btn-play {{
    width: 50px;
    height: 50px;
  }}
  .hh-round-btn.btn-play.is-playing {{
    background: linear-gradient(180deg, #1E76D6 0%, #1769C2 100%);
    border-color: #1256A1;
    color: #FFFFFF;
    box-shadow:
      0 2px 0 #0F4B8C,
      0 3px 6px rgba(23, 105, 194, 0.22),
      inset 0 1px 0 rgba(255, 255, 255, 0.28);
    transform: translateY(1px);
  }}

  .hh-icon {{
    width: 19px;
    height: 19px;
    fill: currentColor;
    display: block;
  }}
  .btn-play .hh-icon {{
    width: 23px;
    height: 23px;
  }}

  /* Iteration progress bar & slider */
  .iter-control {{
    flex: 1;
    min-width: 280px;
    background: var(--screen-bg);
    border: 1.5px solid var(--border);
    border-radius: 12px;
    padding: 7px 14px 8px 14px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .iter-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .iter-label {{
    font-family: 'SVN-Determination Sans', sans-serif;
    font-size: 14px;
    font-weight: 600;
    line-height: 1.35;
    color: var(--ink);
  }}
  .iter-badge {{
    font-family: 'SVN-Retron 2000', sans-serif;
    font-size: 17px;
    line-height: 1.25;
    color: var(--ink);
    background: var(--shell-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1px 10px;
    min-width: 86px;
    text-align: center;
  }}

  .track-box {{
    position: relative;
    height: 22px;
    display: flex;
    align-items: center;
  }}
  .track-bg {{
    position: absolute;
    left: 0;
    right: 0;
    height: 10px;
    background: #E4E8EE;
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
    pointer-events: none;
  }}
  .track-fill {{
    height: 100%;
    width: 0%;
    background: var(--accent);
    border-radius: 999px;
  }}

  #iterSlider {{
    position: relative;
    z-index: 2;
    width: 100%;
    height: 22px;
    -webkit-appearance: none;
    appearance: none;
    background: transparent;
    cursor: pointer;
    margin: 0;
  }}
  #iterSlider::-webkit-slider-thumb {{
    -webkit-appearance: none;
    appearance: none;
    width: 20px;
    height: 20px;
    background: #FFFFFF;
    border: 2px solid var(--accent);
    border-radius: 50%;
    box-shadow: 0 2px 4px rgba(31, 36, 48, 0.18);
    cursor: grab;
  }}
  #iterSlider::-moz-range-thumb {{
    width: 20px;
    height: 20px;
    background: #FFFFFF;
    border: 2px solid var(--accent);
    border-radius: 50%;
    box-shadow: 0 2px 4px rgba(31, 36, 48, 0.18);
    cursor: grab;
  }}

  /* Responsive fallback for narrower screens */
  @media (max-width: 900px) {{
    .dual-bay {{
      grid-template-columns: minmax(0, 1fr);
    }}
    .center-hinge {{
      width: 100%;
      height: 12px;
      background: linear-gradient(180deg, #E2E6ED 0%, #FFFFFF 36%, #E6EAF0 72%, #D0D6E0 100%);
    }}
    .center-hinge::before,
    .center-hinge::after {{
      display: none;
    }}
    .control-strip {{
      justify-content: center;
    }}
    .iter-control {{
      width: 100%;
      min-width: 0;
    }}
  }}

  @media (prefers-reduced-motion: reduce) {{
    .hh-round-btn {{
      transition: none;
    }}
  }}
</style>
</head>
<body>
<div class="handheld-shell">
  <!-- TOP CONSOLE STRIP -->
  <header class="shell-top">
    <div class="speaker-dots" aria-hidden="true">
      <span></span><span></span><span></span>
      <span></span><span></span><span></span>
    </div>
    <div class="console-head-center">
      <div class="console-title">{console_title}</div>
      <div class="console-subtitle">{console_subtitle}</div>
    </div>
    <div class="speaker-dots" aria-hidden="true">
      <span></span><span></span><span></span>
      <span></span><span></span><span></span>
    </div>
  </header>

  <!-- DUAL-SCREEN BAY: 65% LEFT SCREEN | SLIM HINGE | 35% RIGHT SCREEN -->
  <div class="dual-bay">
    <!-- LEFT SCREEN: 2D MAP & LEGEND -->
    <section class="screen-panel screen-left" aria-label="Bản đồ tìm kiếm hai chiều">
      <div class="screen-head">
        <span class="screen-title" id="mapHeader">{bench_display}</span>
        <span class="screen-tag">Bản đồ hai chiều</span>
      </div>
      <div class="canvas-stage" id="mapStage">
        <canvas id="mapCanvas" width="860" height="492" title="Rê chuột lên bản đồ để xem tọa độ"></canvas>
        <div class="canvas-status" id="mapStatus">Đang tải bản đồ địa hình...</div>
        <div class="canvas-tooltip" id="mapTooltip"></div>
      </div>
      <div class="legend-bar" id="legendBar"></div>
    </section>

    <!-- SLIM VERTICAL HINGE -->
    <div class="center-hinge" aria-hidden="true"></div>

    <!-- RIGHT SCREEN: HERO COST, SUB-METRICS, CONVERGENCE, LOG -->
    <aside class="screen-panel screen-right" aria-label="Chỉ số tối ưu và biểu đồ hội tụ">
      <div class="hero-metric">
        <div class="hero-top">
          <span class="metric-label">Chi phí tốt nhất</span>
          <span class="screen-tag" id="statusHeader">Vòng 00</span>
        </div>
        <div class="hero-val" id="mCost">-</div>
      </div>

      <div class="sub-metrics-row">
        <div class="sub-card">
          <div class="metric-label">Số lần đánh giá hàm</div>
          <div class="sub-val" id="mNfes">-</div>
        </div>
        <div class="sub-card">
          <div class="metric-label" id="m3Label">-</div>
          <div class="sub-val" id="m3Val">-</div>
        </div>
      </div>

      <div class="inline-metric">
        <span class="metric-label" id="m4Label">-</span>
        <span class="inline-val" id="m4Val">-</span>
      </div>

      <div class="canvas-stage conv-stage" id="convStage">
        <canvas id="convCanvas" width="480" height="236" title="Rê chuột lên biểu đồ để xem chi phí từng vòng lặp"></canvas>
        <div class="canvas-tooltip" id="convTooltip"></div>
      </div>

      <div class="log-box" id="logBox" aria-live="polite">Đang chuẩn bị nhật ký mô phỏng...</div>
    </aside>
  </div>

  <!-- BOTTOM CONTROL STRIP -->
  <div class="control-strip">
    <div class="btn-bank">
      <div class="btn-slot">
        <button type="button" class="hh-round-btn" id="btnFirst" title="Về vòng lặp đầu tiên (vòng 0)" aria-label="Về đầu">
          <svg class="hh-icon" viewBox="0 0 24 24"><rect x="4" y="5" width="3" height="14" rx="1"/><polygon points="20,5 9,12 20,19"/></svg>
        </button>
        <span class="btn-caption">Về đầu</span>
      </div>

      <div class="btn-slot">
        <button type="button" class="hh-round-btn" id="btnPrev" title="Lùi lại 1 vòng lặp" aria-label="Lùi">
          <svg class="hh-icon" viewBox="0 0 24 24"><polygon points="18,5 6,12 18,19"/></svg>
        </button>
        <span class="btn-caption">Lùi</span>
      </div>

      <div class="btn-slot">
        <button type="button" class="hh-round-btn btn-play" id="btnPlay" title="Phát hoặc tạm dừng mô phỏng" aria-label="Phát mô phỏng">
          <svg class="hh-icon" id="playIcon" viewBox="0 0 24 24"><polygon points="7,4 20,12 7,20"/></svg>
        </button>
        <span class="btn-caption" id="playCaption">Phát</span>
      </div>

      <div class="btn-slot">
        <button type="button" class="hh-round-btn" id="btnNext" title="Tiến thêm 1 vòng lặp" aria-label="Tiến">
          <svg class="hh-icon" viewBox="0 0 24 24"><polygon points="6,5 18,12 6,19"/></svg>
        </button>
        <span class="btn-caption">Tiến</span>
      </div>

      <div class="btn-slot">
        <button type="button" class="hh-round-btn" id="btnLast" title="Nhảy đến vòng lặp cuối cùng" aria-label="Đến cuối">
          <svg class="hh-icon" viewBox="0 0 24 24"><polygon points="4,5 15,12 4,19"/><rect x="17" y="5" width="3" height="14" rx="1"/></svg>
        </button>
        <span class="btn-caption">Đến cuối</span>
      </div>
    </div>

    <div style="display:none;">
      <select id="speedSel" title="Tốc độ mô phỏng">
        <option value="1.5">Chậm</option>
        <option value="3.5" selected>Vừa</option>
        <option value="7.0">Nhanh</option>
      </select>
      <input type="checkbox" id="chkSmooth" checked />
    </div>

    <div class="iter-control">
      <div class="iter-top">
        <span class="iter-label">Vòng lặp</span>
        <div class="iter-badge" id="iterBadge">00 / 00</div>
      </div>
      <div class="track-box">
        <div class="track-bg">
          <div class="track-fill" id="stageFill"></div>
        </div>
        <input
          type="range"
          id="iterSlider"
          min="0"
          max="10"
          step="0.02"
          value="0"
          title="Kéo thanh tiến trình để chọn vòng lặp"
          aria-label="Thanh vòng lặp"
        />
      </div>
    </div>
  </div>
</div>

<script>
const DATA = {payload_str};

const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
let prefersReducedMotion = reducedMotionQuery.matches;
if (reducedMotionQuery.addEventListener) {{
  reducedMotionQuery.addEventListener("change", (e) => {{
    prefersReducedMotion = e.matches;
    renderAll(currentPos);
  }});
}}

const mapCanvas = document.getElementById("mapCanvas");
const mapCtx = mapCanvas.getContext("2d");
const convCanvas = document.getElementById("convCanvas");
const convCtx = convCanvas.getContext("2d");
const mapStatus = document.getElementById("mapStatus");
const mapTooltip = document.getElementById("mapTooltip");
const convTooltip = document.getElementById("convTooltip");

const btnFirst = document.getElementById("btnFirst");
const btnPrev = document.getElementById("btnPrev");
const btnPlay = document.getElementById("btnPlay");
const btnNext = document.getElementById("btnNext");
const btnLast = document.getElementById("btnLast");
const playIcon = document.getElementById("playIcon");
const playCaption = document.getElementById("playCaption");
const speedSel = document.getElementById("speedSel");
const chkSmooth = document.getElementById("chkSmooth");
const slider = document.getElementById("iterSlider");
const iterBadge = document.getElementById("iterBadge");
const stageFill = document.getElementById("stageFill");

slider.max = DATA.maxIter;

let currentPos = 0.0;
let isPlaying = false;
let lastTime = null;
let lastUIIdx = -1;
let animFrameId = null;

const terrainImg = new Image();
let terrainReady = false;
terrainImg.onload = () => {{
  terrainReady = true;
  mapStatus.classList.add("hidden");
  renderAll(currentPos);
}};
terrainImg.onerror = () => {{
  mapStatus.textContent = "Không thể tải bản đồ địa hình. Vui lòng khởi tạo lại mô phỏng.";
  mapStatus.classList.remove("hidden");
  mapStatus.classList.add("error");
}};
terrainImg.src = DATA.terrainImg;

const legendBar = document.getElementById("legendBar");
const m4ValEl = document.getElementById("m4Val");

function makeCatSvg(fill, strokeW, withCrown) {{
  const crown = withCrown
    ? `<path d="M5.5 6.8 L6.2 3.2 L9 5.3 L11.8 3.2 L12.5 6.8 Z" fill="#F4B819" stroke="#1F2430" stroke-width="1.3" stroke-linejoin="round"/>`
    : "";
  const yShift = withCrown ? 1.8 : 0;
  return `<svg class="leg-svg" viewBox="0 0 18 18" aria-hidden="true">
    ${{crown}}
    <g transform="translate(0,${{yShift}})">
      <path d="M4.2 8.2 L3.4 4.2 L6.8 6.0 A5.2 5.0 0 0 1 11.2 6.0 L14.6 4.2 L13.8 8.2 A5.2 5.0 0 1 1 4.2 8.2 Z"
            fill="${{fill}}" stroke="#1F2430" stroke-width="${{strokeW}}" stroke-linejoin="round"/>
      <circle cx="7.1" cy="10.2" r="0.9" fill="#1F2430"/>
      <circle cx="10.9" cy="10.2" r="0.9" fill="#1F2430"/>
    </g>
  </svg>`;
}}

function makeTargetSvg() {{
  return `<svg class="leg-svg" viewBox="0 0 18 18" aria-hidden="true">
    <circle cx="9" cy="9" r="5.5" fill="none" stroke="#D63638" stroke-width="1.8"/>
    <line x1="2" y1="9" x2="5.5" y2="9" stroke="#1F2430" stroke-width="1.4"/>
    <line x1="12.5" y1="9" x2="16" y2="9" stroke="#1F2430" stroke-width="1.4"/>
    <line x1="9" y1="2" x2="9" y2="5.5" stroke="#1F2430" stroke-width="1.4"/>
    <line x1="9" y1="12.5" x2="9" y2="16" stroke="#1F2430" stroke-width="1.4"/>
    <circle cx="9" cy="9" r="1.6" fill="#D63638"/>
  </svg>`;
}}

function makeWaveSvg() {{
  return `<svg class="leg-svg" viewBox="0 0 20 18" aria-hidden="true">
    <path d="M2 13.5 C3.5 7.5 8.5 3.5 14 4.2 C16.8 4.6 17.8 6.8 16.2 8.5 C14.8 9.8 12.6 8.8 12.8 7.4 C11 7.6 10.2 9.8 11.8 11.2 C13.5 12.5 16.2 12.2 18 11.4 L18 14.5 C14 15.6 6 15.6 2 13.5 Z"
          fill="#F4B819" stroke="#1F2430" stroke-width="1.7" stroke-linejoin="round"/>
  </svg>`;
}}

function makeDropSvg(fill, scale) {{
  return `<svg class="leg-svg" viewBox="0 0 18 18" aria-hidden="true">
    <g transform="translate(9,9) scale(${{scale}}) translate(-9,-9)">
      <path d="M9 2.5 C9 2.5 4 8.4 4 11.4 A5 5 0 0 0 14 11.4 C14 8.4 9 2.5 9 2.5 Z"
            fill="${{fill}}" stroke="#1F2430" stroke-width="1.6" stroke-linejoin="round"/>
      <circle cx="7.4" cy="10.8" r="1.0" fill="rgba(255,255,255,0.75)"/>
    </g>
  </svg>`;
}}

if (DATA.algo === "CSO") {{
  legendBar.innerHTML = `
    <span class="leg-item">${{makeCatSvg("#2B7DE9", 1.4, false)}}Mèo quan sát</span>
    <span class="leg-item">${{makeCatSvg("#E8711A", 1.4, false)}}Mèo săn đuổi</span>
    <span class="leg-item">${{makeCatSvg("#F4B819", 1.8, true)}}Mèo tốt nhất</span>
    <span class="leg-item">
      <svg class="leg-svg" viewBox="0 0 18 18" aria-hidden="true">
        <rect x="4.5" y="4.5" width="9" height="9" rx="1.5" fill="#FFFFFF" stroke="#1769C2" stroke-width="1.8"/>
      </svg>Bản sao ghi nhớ
    </span>
    <span class="leg-item">${{makeTargetSvg()}}Cực tiểu toàn cục</span>
  `;
  document.getElementById("m3Label").textContent = "Quan sát / Săn đuổi";
  document.getElementById("m4Label").textContent = "Tọa độ tốt nhất";
  m4ValEl.classList.add("text-val");
}} else {{
  legendBar.innerHTML = `
    <span class="leg-item">${{makeWaveSvg()}}Biển (tốt nhất)</span>
    <span class="leg-item">${{makeDropSvg("#144B8F", 1.0)}}Sông</span>
    <span class="leg-item">${{makeDropSvg("#16A394", 0.74)}}Suối</span>
    <span class="leg-item">
      <svg class="leg-svg" viewBox="0 0 18 18" aria-hidden="true">
        <circle cx="9" cy="9" r="5.2" fill="none" stroke="#C2840A" stroke-width="1.8" stroke-dasharray="2.5 2"/>
      </svg>Mưa mới (bay hơi)
    </span>
    <span class="leg-item">${{makeTargetSvg()}}Cực tiểu toàn cục</span>
  `;
  document.getElementById("m3Label").textContent = "Ngưỡng bay hơi";
  document.getElementById("m4Label").textContent = "Hoán đổi / Bay hơi";
  m4ValEl.classList.remove("text-val");
}}
document.getElementById("mapHeader").textContent = DATA.benchDisplay;

function lerp(a, b, t) {{ return a + (b - a) * t; }}
function smoothstep(t) {{ return t * t * (3 - 2 * t); }}

const PAD = {{ l: 54, r: 18, t: 16, b: 36 }};
const PW = mapCanvas.width - PAD.l - PAD.r;
const PH = mapCanvas.height - PAD.t - PAD.b;

function toX(x) {{
  return PAD.l + ((x - DATA.lb[0]) / (DATA.ub[0] - DATA.lb[0])) * PW;
}}
function toY(y) {{
  return PAD.t + PH - ((y - DATA.lb[1]) / (DATA.ub[1] - DATA.lb[1])) * PH;
}}

function drawArrow(ctx, x1, y1, x2, y2, color) {{
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 3) return;
  const ang = Math.atan2(dy, dx);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  const head = 7.5;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(ang - 0.45), y2 - head * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - head * Math.cos(ang + 0.45), y2 - head * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}}

function drawOptimumTarget(ctx, ox, oy) {{
  ctx.save();
  // Clean white halo so crosshair reads clearly over light or deeper blue terrain
  ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
  ctx.lineWidth = 4.2;
  ctx.beginPath();
  ctx.arc(ox, oy, 8, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = "#D63638";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.arc(ox, oy, 8, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = "#1F2430";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(ox - 13, oy); ctx.lineTo(ox - 5, oy);
  ctx.moveTo(ox + 5, oy);  ctx.lineTo(ox + 13, oy);
  ctx.moveTo(ox, oy - 13); ctx.lineTo(ox, oy - 5);
  ctx.moveTo(ox, oy + 5);  ctx.lineTo(ox, oy + 13);
  ctx.stroke();

  ctx.fillStyle = "#D63638";
  ctx.beginPath();
  ctx.arc(ox, oy, 2.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}}

function drawCatIcon(ctx, cx, cy, r, fillColor, earInner, strokeWidth, withCrown) {{
  ctx.save();
  ctx.translate(cx, cy);

  // Unified cat head + pointed ears path
  ctx.beginPath();
  ctx.moveTo(-r * 0.84, -r * 0.28);
  ctx.lineTo(-r * 0.98, -r * 1.18);
  ctx.lineTo(-r * 0.28, -r * 0.78);
  ctx.quadraticCurveTo(0, -r * 0.88, r * 0.28, -r * 0.78);
  ctx.lineTo(r * 0.98, -r * 1.18);
  ctx.lineTo(r * 0.84, -r * 0.28);
  ctx.bezierCurveTo(r * 1.05, r * 0.38, r * 0.65, r * 0.95, 0, r * 0.95);
  ctx.bezierCurveTo(-r * 0.65, r * 0.95, -r * 1.05, r * 0.38, -r * 0.84, -r * 0.28);
  ctx.closePath();

  ctx.fillStyle = fillColor;
  ctx.fill();
  ctx.lineWidth = strokeWidth;
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#1F2430";
  ctx.stroke();

  // Inner ear accents
  ctx.fillStyle = earInner;
  ctx.beginPath();
  ctx.moveTo(-r * 0.74, -r * 0.42);
  ctx.lineTo(-r * 0.80, -r * 0.92);
  ctx.lineTo(-r * 0.42, -r * 0.68);
  ctx.closePath();
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(r * 0.74, -r * 0.42);
  ctx.lineTo(r * 0.80, -r * 0.92);
  ctx.lineTo(r * 0.42, -r * 0.68);
  ctx.closePath();
  ctx.fill();

  // Eyes & tiny nose
  ctx.fillStyle = "#1F2430";
  const eyeR = Math.max(1.25, r * 0.14);
  ctx.beginPath();
  ctx.arc(-r * 0.34, r * 0.04, eyeR, 0, Math.PI * 2);
  ctx.arc(r * 0.34, r * 0.04, eyeR, 0, Math.PI * 2);
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(-r * 0.13, r * 0.28);
  ctx.lineTo(r * 0.13, r * 0.28);
  ctx.lineTo(0, r * 0.42);
  ctx.closePath();
  ctx.fill();

  // Golden crown above the best cat
  if (withCrown) {{
    const cw = r * 0.82;
    const baseY = -r * 0.95;
    ctx.beginPath();
    ctx.moveTo(-cw * 0.72, baseY);
    ctx.lineTo(-cw * 0.90, baseY - r * 0.72);
    ctx.lineTo(-cw * 0.32, baseY - r * 0.34);
    ctx.lineTo(0, baseY - r * 0.88);
    ctx.lineTo(cw * 0.32, baseY - r * 0.34);
    ctx.lineTo(cw * 0.90, baseY - r * 0.72);
    ctx.lineTo(cw * 0.72, baseY);
    ctx.closePath();
    ctx.fillStyle = "#F4B819";
    ctx.fill();
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = "#1F2430";
    ctx.lineJoin = "round";
    ctx.stroke();
  }}

  ctx.restore();
}}

function drawDropletIcon(ctx, cx, cy, r, fillColor, strokeWidth) {{
  ctx.save();
  ctx.translate(cx, cy);
  ctx.beginPath();
  ctx.moveTo(0, -r * 1.48);
  ctx.bezierCurveTo(r * 0.82, -r * 0.42, r * 1.02, r * 0.12, r * 0.96, r * 0.45);
  ctx.arc(0, r * 0.45, r * 0.96, 0, Math.PI, false);
  ctx.bezierCurveTo(-r * 1.02, r * 0.12, -r * 0.82, -r * 0.42, 0, -r * 1.48);
  ctx.closePath();

  ctx.fillStyle = fillColor;
  ctx.fill();
  ctx.lineWidth = strokeWidth;
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#1F2430";
  ctx.stroke();

  // Subtle light sheen inside water droplet
  ctx.fillStyle = "rgba(255, 255, 255, 0.72)";
  ctx.beginPath();
  ctx.ellipse(-r * 0.34, r * 0.34, r * 0.20, r * 0.34, -0.32, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}}

function drawWaveIcon(ctx, cx, cy) {{
  ctx.save();
  ctx.translate(cx, cy);

  // Golden curling sea wave with bold dark outline
  ctx.beginPath();
  ctx.moveTo(-15, 7);
  ctx.bezierCurveTo(-13, -4, -3, -12, 8, -10.5);
  ctx.bezierCurveTo(14.5, -9.6, 16.2, -4.2, 12.2, -1.2);
  ctx.bezierCurveTo(9.2, 1.0, 5.2, -0.6, 5.8, -3.5);
  ctx.bezierCurveTo(2.4, -3.2, 1.0, 1.2, 4.4, 3.6);
  ctx.bezierCurveTo(8.0, 6.0, 12.6, 5.2, 15.5, 3.8);
  ctx.lineTo(15.5, 9.2);
  ctx.bezierCurveTo(7.5, 11.8, -6.5, 11.8, -15, 7);
  ctx.closePath();

  ctx.fillStyle = "#F4B819";
  ctx.fill();
  ctx.lineWidth = 2.8;
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#1F2430";
  ctx.stroke();

  // Crisp inner foam highlight line
  ctx.beginPath();
  ctx.moveTo(-9.5, 5.6);
  ctx.bezierCurveTo(-6.5, -2.2, 1.2, -7.2, 8.2, -6.8);
  ctx.strokeStyle = "#FFF5D1";
  ctx.lineWidth = 1.8;
  ctx.lineCap = "round";
  ctx.stroke();

  ctx.restore();
}}

function drawMap(posFloat) {{
  const i0 = Math.min(DATA.maxIter, Math.floor(posFloat));
  const i1 = Math.min(DATA.maxIter, i0 + 1);
  const useSmooth = chkSmooth.checked && !prefersReducedMotion;
  const rawT = useSmooth ? (posFloat - i0) : 0.0;
  const t = smoothstep(rawT);

  const s0 = DATA.snapshots[i0];
  const s1 = DATA.snapshots[i1];

  mapCtx.clearRect(0, 0, mapCanvas.width, mapCanvas.height);
  mapCtx.fillStyle = "#FFFFFF";
  mapCtx.fillRect(0, 0, mapCanvas.width, mapCanvas.height);

  mapCtx.imageSmoothingEnabled = true;
  if (terrainReady) {{
    mapCtx.drawImage(terrainImg, PAD.l, PAD.t, PW, PH);
  }}

  // Clean subtle coordinate grid & axis labels (14px SVN-Determination Sans)
  mapCtx.strokeStyle = "rgba(31, 36, 48, 0.12)";
  mapCtx.lineWidth = 1;
  const ticks = 5;
  mapCtx.fillStyle = "#1F2430";
  mapCtx.font = "14px 'SVN-Determination Sans', sans-serif";
  for (let k = 0; k <= ticks; k++) {{
    const frac = k / ticks;
    const gx = PAD.l + frac * PW;
    const gy = PAD.t + frac * PH;

    mapCtx.beginPath(); mapCtx.moveTo(gx, PAD.t); mapCtx.lineTo(gx, PAD.t + PH); mapCtx.stroke();
    mapCtx.beginPath(); mapCtx.moveTo(PAD.l, gy); mapCtx.lineTo(PAD.l + PW, gy); mapCtx.stroke();

    const xv = DATA.lb[0] + frac * (DATA.ub[0] - DATA.lb[0]);
    const yv = DATA.ub[1] - frac * (DATA.ub[1] - DATA.lb[1]);
    mapCtx.textAlign = "center";
    mapCtx.textBaseline = "top";
    mapCtx.fillText(xv.toFixed(1), gx, PAD.t + PH + 8);
    mapCtx.textAlign = "right";
    mapCtx.textBaseline = "middle";
    mapCtx.fillText(yv.toFixed(1), PAD.l - 8, gy);
  }}

  mapCtx.strokeStyle = "#B8BFCA";
  mapCtx.lineWidth = 1.5;
  mapCtx.strokeRect(PAD.l, PAD.t, PW, PH);

  mapCtx.save();
  mapCtx.beginPath();
  mapCtx.rect(PAD.l, PAD.t, PW, PH);
  mapCtx.clip();

  const ox = toX(DATA.optimum[0]), oy = toY(DATA.optimum[1]);
  drawOptimumTarget(mapCtx, ox, oy);

  if (DATA.algo === "CSO") {{
    const cloneSnap = rawT > 0.5 ? s1 : s0;
    if (DATA.showOpt2 && cloneSnap.sample_seek_origin && cloneSnap.sample_seek_clones.length > 0) {{
      const sx = toX(cloneSnap.sample_seek_origin[0]);
      const sy = toY(cloneSnap.sample_seek_origin[1]);
      mapCtx.save();
      mapCtx.setLineDash([4, 3]);
      mapCtx.strokeStyle = "rgba(23, 105, 194, 0.55)";
      mapCtx.lineWidth = 1.4;
      for (const cl of cloneSnap.sample_seek_clones) {{
        const cx = toX(cl[0]), cy = toY(cl[1]);
        mapCtx.beginPath(); mapCtx.moveTo(sx, sy); mapCtx.lineTo(cx, cy); mapCtx.stroke();
      }}
      mapCtx.setLineDash([]);
      for (const cl of cloneSnap.sample_seek_clones) {{
        const cx = toX(cl[0]), cy = toY(cl[1]);
        mapCtx.fillStyle = "#FFFFFF";
        mapCtx.strokeStyle = "#1769C2";
        mapCtx.lineWidth = 1.8;
        mapCtx.fillRect(cx - 4, cy - 4, 8, 8);
        mapCtx.strokeRect(cx - 4, cy - 4, 8, 8);
      }}
      mapCtx.restore();
    }}

    const arrowSnap = rawT > 0.25 ? s1 : s0;
    if (DATA.showOpt1 && arrowSnap.trace_arrows.length > 0) {{
      for (const pair of arrowSnap.trace_arrows) {{
        drawArrow(mapCtx, toX(pair[0][0]), toY(pair[0][1]), toX(pair[1][0]), toY(pair[1][1]), "#D96312");
      }}
    }}

    const n = s0.positions.length;
    for (let k = 0; k < n; k++) {{
      const px = toX(lerp(s0.positions[k][0], s1.positions[k][0], t));
      const py = toY(lerp(s0.positions[k][1], s1.positions[k][1], t));
      const flag = rawT > 0.5 ? s1.flags[k] : s0.flags[k];
      if (flag === 0) {{
        drawCatIcon(mapCtx, px, py, 9.2, "#2B7DE9", "#BDD9FA", 1.8, false);
      }} else {{
        drawCatIcon(mapCtx, px, py, 9.2, "#E8711A", "#FFD6B0", 1.8, false);
      }}
    }}

    // Best cat: golden yellow with bold dark outline and crown
    const bx = toX(lerp(s0.best_pos[0], s1.best_pos[0], t));
    const by = toY(lerp(s0.best_pos[1], s1.best_pos[1], t));
    drawCatIcon(mapCtx, bx, by, 12.2, "#F4B819", "#FFF0B3", 2.9, true);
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

    // Thin, faint toggleable flow lines
    if (DATA.showOpt1) {{
      mapCtx.save();
      mapCtx.setLineDash([3, 3]);
      mapCtx.strokeStyle = "rgba(22, 163, 148, 0.34)";
      mapCtx.lineWidth = 1.1;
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
      mapCtx.strokeStyle = "rgba(20, 75, 143, 0.38)";
      mapCtx.lineWidth = 1.4;
      for (const r of riversPos) {{
        mapCtx.beginPath();
        mapCtx.moveTo(toX(r[0]), toY(r[1]));
        mapCtx.lineTo(seaPx, seaPy);
        mapCtx.stroke();
      }}
      mapCtx.restore();
    }}

    const dmaxCur = lerp(s0.d_max, s1.d_max, t);
    if (DATA.showOpt2 && dmaxCur > 0) {{
      const rx = (dmaxCur / (DATA.ub[0] - DATA.lb[0])) * PW;
      const ry = (dmaxCur / (DATA.ub[1] - DATA.lb[1])) * PH;
      mapCtx.save();
      mapCtx.setLineDash([5, 4]);
      mapCtx.strokeStyle = "rgba(186, 126, 10, 0.68)";
      mapCtx.lineWidth = 1.6;
      mapCtx.beginPath();
      mapCtx.ellipse(seaPx, seaPy, rx, ry, 0, 0, Math.PI * 2);
      mapCtx.stroke();
      mapCtx.restore();
    }}

    const rainSnap = rawT > 0.3 ? s1 : s0;
    if (rainSnap.rain_points && rainSnap.rain_points.length > 0) {{
      mapCtx.save();
      mapCtx.setLineDash([3, 2]);
      mapCtx.strokeStyle = "#C2840A";
      mapCtx.lineWidth = 1.8;
      for (const rp of rainSnap.rain_points) {{
        const rpx = toX(rp[0]), rpy = toY(rp[1]);
        mapCtx.beginPath();
        mapCtx.arc(rpx, rpy, 9.5, 0, Math.PI * 2);
        mapCtx.stroke();
      }}
      mapCtx.restore();
    }}

    // Streams: small teal water drops; Rivers: large dark-blue water drops; Sea: bold-outlined gold wave
    for (const sp of streamsPos) {{
      drawDropletIcon(mapCtx, toX(sp[0]), toY(sp[1]), 5.6, "#16A394", 1.5);
    }}
    for (const rp of riversPos) {{
      drawDropletIcon(mapCtx, toX(rp[0]), toY(rp[1]), 9.2, "#144B8F", 2.0);
    }}
    drawWaveIcon(mapCtx, seaPx, seaPy);
  }}

  mapCtx.restore();
}}

const CONV_PAD = {{ l: 66, r: 16, t: 40, b: 34 }};

function drawConvergence(stepIdx) {{
  const W = convCanvas.width, H = convCanvas.height;
  const p = CONV_PAD;
  const cw = W - p.l - p.r;
  const ch = H - p.t - p.b;

  convCtx.clearRect(0, 0, W, H);
  convCtx.fillStyle = "#FFFFFF";
  convCtx.fillRect(0, 0, W, H);

  convCtx.fillStyle = "#1F2430";
  convCtx.font = "14px 'SVN-Determination Sans', sans-serif";
  convCtx.textAlign = "left";
  convCtx.textBaseline = "middle";
  convCtx.fillText("Biểu đồ hội tụ (chi phí tốt nhất)", 12, 16);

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

  convCtx.strokeStyle = "#E4E8EE";
  convCtx.lineWidth = 1;
  convCtx.fillStyle = "#525B6C";
  convCtx.font = "14px 'SVN-Determination Sans', sans-serif";
  convCtx.textBaseline = "middle";
  for (let k = 0; k <= 4; k++) {{
    const frac = k / 4;
    const mv = yMax - frac * (yMax - yMin);
    const y = p.t + frac * ch;
    convCtx.beginPath(); convCtx.moveTo(p.l, y); convCtx.lineTo(p.l + cw, y); convCtx.stroke();
    const realV = useLog ? Math.pow(10, mv) : mv;
    const lbl = realV >= 100 ? realV.toFixed(0) : (realV >= 0.01 ? realV.toFixed(2) : realV.toExponential(0));
    convCtx.textAlign = "right";
    convCtx.fillText(lbl, p.l - 7, y);
  }}

  convCtx.strokeStyle = "#B8BFCA";
  convCtx.lineWidth = 1.5;
  convCtx.strokeRect(p.l, p.t, cw, ch);

  // Full trajectory preview (subtle gray dashed)
  convCtx.strokeStyle = "#B8BFCA";
  convCtx.lineWidth = 1.4;
  convCtx.setLineDash([4, 3]);
  convCtx.beginPath();
  for (let i = 0; i < mapped.length; i++) {{
    const x = gx(i), y = gy(mapped[i]);
    if (i === 0) convCtx.moveTo(x, y);
    else {{ convCtx.lineTo(x, gy(mapped[i - 1])); convCtx.lineTo(x, y); }}
  }}
  convCtx.stroke();
  convCtx.setLineDash([]);

  // Clean stepped convergence curve (no glow)
  convCtx.strokeStyle = "#1769C2";
  convCtx.lineWidth = 2.4;
  convCtx.beginPath();
  for (let i = 0; i <= stepIdx; i++) {{
    const x = gx(i), y = gy(mapped[i]);
    if (i === 0) convCtx.moveTo(x, y);
    else {{ convCtx.lineTo(x, gy(mapped[i - 1])); convCtx.lineTo(x, y); }}
  }}
  convCtx.stroke();

  // Current step point marker
  const cx = gx(stepIdx), cy = gy(mapped[stepIdx]);
  convCtx.fillStyle = "#1769C2";
  convCtx.strokeStyle = "#FFFFFF";
  convCtx.lineWidth = 2;
  convCtx.beginPath();
  convCtx.arc(cx, cy, 4.8, 0, Math.PI * 2);
  convCtx.fill();
  convCtx.stroke();

  convCtx.strokeStyle = "#1F2430";
  convCtx.lineWidth = 1.2;
  convCtx.beginPath();
  convCtx.arc(cx, cy, 5.4, 0, Math.PI * 2);
  convCtx.stroke();

  convCtx.fillStyle = "#525B6C";
  convCtx.font = "14px 'SVN-Determination Sans', sans-serif";
  convCtx.textAlign = "center";
  convCtx.textBaseline = "middle";
  convCtx.fillText(`Vòng lặp (0 đến ${{DATA.maxIter}})`, p.l + cw / 2, H - 14);
}}

function updateMetrics(stepIdx) {{
  if (stepIdx === lastUIIdx) return;
  lastUIIdx = stepIdx;
  const s = DATA.snapshots[stepIdx];
  const pad2 = (n) => String(n).padStart(2, "0");

  iterBadge.textContent = `${{pad2(stepIdx)}} / ${{pad2(DATA.maxIter)}}`;
  document.getElementById("statusHeader").textContent = `Vòng ${{pad2(stepIdx)}}`;
  document.getElementById("mCost").textContent = s.best_cost.toFixed(5);
  document.getElementById("mNfes").textContent = s.nfes;

  if (DATA.algo === "CSO") {{
    document.getElementById("m3Val").textContent = `${{s.n_seeking}} / ${{s.n_tracing}}`;
    document.getElementById("m4Val").textContent = `(${{s.best_pos[0].toFixed(2)}}, ${{s.best_pos[1].toFixed(2)}})`;
    document.getElementById("logBox").innerHTML =
      `<span class="log-tag">Nhật ký vòng ${{pad2(stepIdx)}}:</span> ${{s.note}}`;
  }} else {{
    document.getElementById("m3Val").textContent = s.d_max.toFixed(4);
    document.getElementById("m4Val").textContent = `${{s.swaps}} / ${{s.evap_events}}`;
    let extra = "";
    if (DATA.constrained) {{
      extra = `<br><span class="log-tag">Dung sai quy tắc 2:</span> ${{s.eps.toFixed(4)}} &nbsp;|&nbsp; <span class="log-tag">Vi phạm của biển:</span> ${{s.best_viol.toFixed(5)}}`;
    }}
    document.getElementById("logBox").innerHTML =
      `<span class="log-tag">Nhật ký vòng ${{pad2(stepIdx)}}:</span> ${{s.note}}${{extra}}`;
  }}
  drawConvergence(stepIdx);
}}

function renderAll(posFloat) {{
  const clamped = Math.max(0, Math.min(DATA.maxIter, posFloat));
  slider.value = clamped;
  const pct = (clamped / Math.max(1, DATA.maxIter)) * 100;
  stageFill.style.width = `${{pct.toFixed(2)}}%`;
  drawMap(clamped);
  updateMetrics(Math.round(clamped));
}}

function setPlaying(state) {{
  isPlaying = state;
  btnPlay.classList.toggle("is-playing", isPlaying);
  if (isPlaying) {{
    playIcon.innerHTML = '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>';
    playCaption.textContent = "Tạm dừng";
    btnPlay.setAttribute("aria-label", "Tạm dừng mô phỏng");
    if (currentPos >= DATA.maxIter - 0.01) currentPos = 0;
    lastTime = performance.now();
    if (animFrameId === null) {{
      animFrameId = requestAnimationFrame(loop);
    }}
  }} else {{
    playIcon.innerHTML = '<polygon points="7,4 20,12 7,20"/>';
    playCaption.textContent = "Phát";
    btnPlay.setAttribute("aria-label", "Phát mô phỏng");
    if (animFrameId !== null) {{
      cancelAnimationFrame(animFrameId);
      animFrameId = null;
    }}
  }}
}}

function loop(now) {{
  if (!isPlaying) {{
    animFrameId = null;
    return;
  }}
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
  animFrameId = requestAnimationFrame(loop);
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

// Vietnamese hover tooltip on 2D map
mapCanvas.addEventListener("mousemove", (e) => {{
  const rect = mapCanvas.getBoundingClientRect();
  const sx = ((e.clientX - rect.left) / rect.width) * mapCanvas.width;
  const sy = ((e.clientY - rect.top) / rect.height) * mapCanvas.height;
  if (sx < PAD.l || sx > PAD.l + PW || sy < PAD.t || sy > PAD.t + PH) {{
    mapTooltip.style.display = "none";
    return;
  }}
  const xVal = DATA.lb[0] + ((sx - PAD.l) / PW) * (DATA.ub[0] - DATA.lb[0]);
  const yVal = DATA.ub[1] - ((sy - PAD.t) / PH) * (DATA.ub[1] - DATA.lb[1]);
  mapTooltip.textContent = `Tọa độ: (${{xVal.toFixed(2)}}, ${{yVal.toFixed(2)}})`;
  mapTooltip.style.display = "block";
  const tx = Math.min(rect.width - 175, Math.max(8, e.clientX - rect.left + 12));
  const ty = Math.max(8, e.clientY - rect.top - 34);
  mapTooltip.style.left = `${{tx}}px`;
  mapTooltip.style.top = `${{ty}}px`;
}});
mapCanvas.addEventListener("mouseleave", () => {{ mapTooltip.style.display = "none"; }});

// Vietnamese hover tooltip on convergence chart
convCanvas.addEventListener("mousemove", (e) => {{
  const rect = convCanvas.getBoundingClientRect();
  const sx = ((e.clientX - rect.left) / rect.width) * convCanvas.width;
  const sy = ((e.clientY - rect.top) / rect.height) * convCanvas.height;
  const cw = convCanvas.width - CONV_PAD.l - CONV_PAD.r;
  const ch = convCanvas.height - CONV_PAD.t - CONV_PAD.b;
  if (sx < CONV_PAD.l || sx > CONV_PAD.l + cw || sy < CONV_PAD.t || sy > CONV_PAD.t + ch) {{
    convTooltip.style.display = "none";
    return;
  }}
  const frac = (sx - CONV_PAD.l) / cw;
  const idx = Math.max(0, Math.min(DATA.maxIter, Math.round(frac * DATA.maxIter)));
  const cost = DATA.historyCost[idx];
  convTooltip.textContent = `Vòng ${{String(idx).padStart(2, "0")}}: chi phí tốt nhất = ${{cost.toFixed(5)}}`;
  convTooltip.style.display = "block";
  const tx = Math.min(rect.width - 245, Math.max(8, e.clientX - rect.left + 10));
  const ty = Math.max(8, e.clientY - rect.top - 34);
  convTooltip.style.left = `${{tx}}px`;
  convTooltip.style.top = `${{ty}}px`;
}});
convCanvas.addEventListener("mouseleave", () => {{ convTooltip.style.display = "none"; }});

// Keep iframe height tightly synced to handheld shell height
function syncFrameHeight() {{
  try {{
    const shell = document.querySelector(".handheld-shell");
    if (shell && window.frameElement) {{
      const h = Math.ceil(shell.getBoundingClientRect().height + 28);
      window.frameElement.style.height = `${{h}}px`;
      window.frameElement.style.minHeight = `${{h}}px`;
    }}
  }} catch (_err) {{}}
}}
if (typeof ResizeObserver !== "undefined") {{
  const ro = new ResizeObserver(() => syncFrameHeight());
  ro.observe(document.querySelector(".handheld-shell"));
}}
window.addEventListener("resize", syncFrameHeight);

if (document.fonts && document.fonts.ready) {{
  document.fonts.ready.then(() => {{
    lastUIIdx = -1;
    renderAll(currentPos);
    syncFrameHeight();
  }});
}}
renderAll(0);
syncFrameHeight();
</script>
</body>
</html>
"""

st.iframe(
    HTML_SIMULATOR,
    width="stretch",
    height="content",
    alt="Máy mô phỏng hai màn hình cho thuật toán tối ưu CSO và WCA",
)
