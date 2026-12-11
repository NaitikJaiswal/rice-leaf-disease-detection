"""Interactive 3D visualizations and UI styling helpers for the Rice Leaf app."""

import json
import html
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components


APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --bg-deep: #060d0b;
    --bg-card: rgba(14, 28, 23, 0.78);
    --border-soft: rgba(74, 222, 128, 0.18);
    --border-glow: rgba(52, 211, 153, 0.42);
    --accent: #34d399;
    --accent-bright: #6ee7b7;
    --warn: #fbbf24;
    --danger: #f87171;
    --text-main: #ecfdf5;
    --text-muted: #94a3b8;
}

.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(16, 185, 129, 0.16), transparent 36%),
        radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.11), transparent 34%),
        radial-gradient(circle at 50% 90%, rgba(16, 185, 129, 0.10), transparent 45%),
        linear-gradient(160deg, #050b09 0%, #091512 55%, #060d0b 100%);
    color: var(--text-main);
    font-family: 'Inter', system-ui, sans-serif;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', system-ui, sans-serif !important;
    letter-spacing: -0.02em;
}

[data-testid="stSidebar"] {
    background: rgba(7, 15, 12, 0.92);
    border-right: 1px solid var(--border-soft);
}

.hero-shell {
    position: relative;
    padding: 1.65rem 1.9rem;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(16, 40, 31, 0.88), rgba(9, 22, 18, 0.92));
    border: 1px solid var(--border-glow);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    margin-bottom: 1.25rem;
    overflow: hidden;
}

.hero-shell::after {
    content: "";
    position: absolute;
    inset: -40% -10% auto auto;
    width: 320px;
    height: 320px;
    background: radial-gradient(circle, rgba(52, 211, 153, 0.20), transparent 65%);
    pointer-events: none;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.78rem;
    border-radius: 999px;
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: var(--accent-bright);
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-size: clamp(1.7rem, 3vw, 2.35rem);
    font-weight: 700;
    color: #f0fdf4;
    margin: 0 0 0.4rem 0;
    line-height: 1.15;
}

.hero-sub {
    color: #cbd5e1;
    font-size: 0.98rem;
    margin: 0 0 1.1rem 0;
    max-width: 720px;
}

.kpi-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
}

@media (max-width: 820px) {
    .kpi-row {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.kpi-card {
    background: rgba(11, 24, 19, 0.78);
    border: 1px solid var(--border-soft);
    border-radius: 14px;
    padding: 0.75rem 0.95rem;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    transform-style: preserve-3d;
}

.kpi-card:hover {
    transform: perspective(700px) rotateX(4deg) translateY(-3px);
    border-color: var(--border-glow);
    box-shadow: 0 12px 24px rgba(0, 0, 0, 0.35);
}

.kpi-label {
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    margin-bottom: 0.2rem;
}

.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--accent-bright);
}

.glass-card {
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.32);
    transition: transform 0.22s ease, border-color 0.22s ease;
}

.glass-card:hover {
    border-color: var(--border-glow);
}

.verdict-card {
    border-radius: 18px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
    border: 1px solid;
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.35);
}

.verdict-healthy {
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.55), rgba(10, 29, 22, 0.9));
    border-color: rgba(52, 211, 153, 0.55);
}

.verdict-diseased {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.50), rgba(28, 16, 18, 0.92));
    border-color: rgba(248, 113, 113, 0.55);
}

.verdict-tag {
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    opacity: 0.9;
}

.verdict-main {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    margin: 0.25rem 0 0.3rem 0;
}

.bar-track {
    width: 100%;
    height: 10px;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.35rem 0 0.65rem 0;
}

.bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(10, 22, 18, 0.75);
    padding: 0.4rem;
    border-radius: 14px;
    border: 1px solid var(--border-soft);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.5rem 1rem;
    color: #cbd5e1;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: rgba(52, 211, 153, 0.18) !important;
    color: #6ee7b7 !important;
}
</style>
"""


def inject_theme():
    """Inject the custom dark-botanical glassmorphism CSS theme."""
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_hero():
    """Render the interactive hero header and model KPI cards."""
    st.markdown(
        """
        <div class="hero-shell">
            <div class="hero-badge">Two-Stage RBF-SVM &bull; Interactive 3D Diagnostics</div>
            <div class="hero-title">Rice Leaf Disease Detection Studio</div>
            <p class="hero-sub">
                Inspect segmented leaf morphology in interactive 3D relief, explore where samples sit inside the
                26-feature PCA manifold, and analyze HSV/LAB color, GLCM texture, and LBP descriptors in real time.
            </p>
            <div class="kpi-row">
                <div class="kpi-card">
                    <div class="kpi-label">Training Corpus</div>
                    <div class="kpi-value">160 Leaves</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Feature Vector</div>
                    <div class="kpi-value">26 Descriptors</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Stage 1 Holdout</div>
                    <div class="kpi-value">96.88% Acc</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Stage 2 Holdout</div>
                    <div class="kpi-value">83.33% Acc</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compute_lesion_overlay(image_rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute a normalized disease-stress heatmap and a visual RGB overlay."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue = hsv[:, :, 0]  # 0..179 (green typically ~35..85)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0

    # Deviation from healthy green hue (~55) plus dark necrotic spots
    hue_dev = np.clip(np.abs(hue - 55.0) / 35.0, 0.0, 1.0)
    darkness = np.clip((0.55 - val) / 0.45, 0.0, 1.0)
    stress = np.where(mask, np.clip(0.65 * hue_dev + 0.35 * darkness * (0.4 + 0.6 * sat), 0.0, 1.0), 0.0)

    # Create masked overlay image
    overlay = image_rgb.copy()
    heat_u8 = (stress * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    stressed_pixels = mask & (stress > 0.32)
    overlay[stressed_pixels] = (
        0.45 * overlay[stressed_pixels] + 0.55 * heat_rgb[stressed_pixels]
    ).astype(np.uint8)

    # Dim background slightly to emphasize leaf boundary
    overlay[~mask] = (overlay[~mask].astype(np.float32) * 0.25).astype(np.uint8)

    leaf_pixels = int(np.count_nonzero(mask))
    stress_ratio = float(np.count_nonzero(stressed_pixels) / leaf_pixels) if leaf_pixels > 0 else 0.0
    return stress, overlay, stress_ratio


def render_3d_leaf_surface(image_rgb: np.ndarray, mask: np.ndarray, stress_map: np.ndarray, height: int = 470):
    """Render an interactive 3D rotatable terrain mesh of the segmented leaf."""
    grid_n = 52
    rgb_small = cv2.resize(image_rgb, (grid_n, grid_n), interpolation=cv2.INTER_AREA)
    mask_small = cv2.resize(mask.astype(np.uint8), (grid_n, grid_n), interpolation=cv2.INTER_NEAREST) > 0
    stress_small = cv2.resize(stress_map.astype(np.float32), (grid_n, grid_n), interpolation=cv2.INTER_AREA)
    gray_small = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Elevation combines leaf presence + surface texture/lesion relief
    elev = np.where(
        mask_small,
        0.18 + 0.52 * stress_small + 0.28 * (1.0 - np.abs(gray_small - 0.5)),
        0.0,
    )

    payload = {
        "n": grid_n,
        "rgb": rgb_small.reshape(-1, 3).tolist(),
        "mask": mask_small.astype(int).reshape(-1).tolist(),
        "stress": np.round(stress_small.reshape(-1), 3).tolist(),
        "z": np.round(elev.reshape(-1), 3).tolist(),
    }
    data_json = json.dumps(payload)

    widget_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; user-select: none; }}
      body {{
        margin: 0; padding: 0; overflow: hidden;
        background: radial-gradient(circle at 50% 35%, #0e221b 0%, #050c09 100%);
        font-family: 'Inter', system-ui, sans-serif; color: #e2e8f0;
      }}
      #wrap {{ position: relative; width: 100%; height: {height}px; }}
      canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
      canvas:active {{ cursor: grabbing; }}
      .hud-top {{
        position: absolute; top: 12px; left: 12px; right: 12px;
        display: flex; justify-content: space-between; align-items: center;
        gap: 8px; flex-wrap: wrap; pointer-events: none;
      }}
      .hud-group {{
        display: flex; gap: 6px; flex-wrap: wrap; pointer-events: auto;
        background: rgba(6, 15, 12, 0.78); backdrop-filter: blur(10px);
        border: 1px solid rgba(52, 211, 153, 0.25); border-radius: 12px; padding: 5px 8px;
      }}
      .btn {{
        background: transparent; color: #cbd5e1; border: 1px solid transparent;
        border-radius: 8px; padding: 5px 10px; font-size: 12px; font-weight: 600;
        cursor: pointer; transition: all 0.15s ease;
      }}
      .btn:hover {{ color: #fff; background: rgba(52, 211, 153, 0.14); }}
      .btn.active {{
        background: rgba(52, 211, 153, 0.24); color: #6ee7b7;
        border-color: rgba(52, 211, 153, 0.45);
      }}
      .hud-bottom {{
        position: absolute; bottom: 12px; left: 12px; right: 12px;
        display: flex; justify-content: space-between; align-items: center;
        pointer-events: none; font-size: 12px; color: #94a3b8;
      }}
      .slider-box {{
        display: flex; align-items: center; gap: 8px; pointer-events: auto;
        background: rgba(6, 15, 12, 0.78); backdrop-filter: blur(10px);
        border: 1px solid rgba(52, 211, 153, 0.22); border-radius: 10px; padding: 5px 10px;
      }}
      input[type=range] {{ accent-color: #34d399; width: 95px; }}
      .hint {{
        background: rgba(6, 15, 12, 0.72); border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px; padding: 5px 10px;
      }}
    </style>
    </head>
    <body>
    <div id="wrap">
      <canvas id="c"></canvas>
      <div class="hud-top">
        <div class="hud-group" id="modes">
          <button class="btn active" data-mode="rgb">True Leaf RGB</button>
          <button class="btn" data-mode="stress">Lesion Relief</button>
          <button class="btn" data-mode="mask">Leaf Mask</button>
          <button class="btn" data-mode="wire">Wireframe</button>
        </div>
        <div class="hud-group">
          <button class="btn active" id="spinBtn">Auto-Orbit</button>
          <button class="btn" id="resetBtn">Reset View</button>
        </div>
      </div>
      <div class="hud-bottom">
        <div class="slider-box">
          <span>Relief</span>
          <input type="range" id="relief" min="0.2" max="2.4" step="0.1" value="1.2" />
        </div>
        <div class="hint">Drag to orbit 3D &bull; Scroll to zoom &bull; Double-click to reset</div>
      </div>
    </div>
    <script>
    const D = {data_json};
    const canvas = document.getElementById('c');
    const ctx = canvas.getContext('2d');
    let mode = 'rgb', autoSpin = true, reliefScale = 1.2;
    let yaw = 0.65, pitch = 0.82, zoom = 1.05;
    let dragging = false, lx = 0, ly = 0;

    function resize() {{
      const dpr = window.devicePixelRatio || 1;
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }}
    window.addEventListener('resize', resize);
    resize();

    document.querySelectorAll('#modes .btn').forEach(b => {{
      b.addEventListener('click', () => {{
        document.querySelectorAll('#modes .btn').forEach(x => x.classList.remove('active'));
        b.classList.add('active');
        mode = b.dataset.mode;
      }});
    }});
    const spinBtn = document.getElementById('spinBtn');
    spinBtn.addEventListener('click', () => {{
      autoSpin = !autoSpin;
      spinBtn.classList.toggle('active', autoSpin);
    }});
    function resetCam() {{ yaw = 0.65; pitch = 0.82; zoom = 1.05; }}
    document.getElementById('resetBtn').addEventListener('click', resetCam);
    canvas.addEventListener('dblclick', resetCam);
    document.getElementById('relief').addEventListener('input', e => {{ reliefScale = parseFloat(e.target.value); }});

    canvas.addEventListener('pointerdown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); }});
    canvas.addEventListener('pointermove', e => {{
      if (!dragging) return;
      yaw += (e.clientX - lx) * 0.009;
      pitch = Math.max(0.18, Math.min(1.45, pitch + (e.clientY - ly) * 0.009));
      lx = e.clientX; ly = e.clientY;
    }});
    canvas.addEventListener('pointerup', () => {{ dragging = false; }});
    canvas.addEventListener('wheel', e => {{
      e.preventDefault();
      zoom = Math.max(0.55, Math.min(2.3, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    }}, {{ passive: false }});

    function heatColor(t) {{
      const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 * t - 0.15)));
      const g = Math.round(255 * Math.sin(Math.PI * Math.min(1, Math.max(0, t))));
      const b = Math.round(255 * Math.max(0, 1 - 1.6 * t));
      return [r, g, b];
    }}

    function project(x, y, z, w, h) {{
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const x1 = x * cy - y * sy;
      const y1 = x * sy + y * cy;
      const y2 = y1 * cp - z * sp;
      const z2 = y1 * sp + z * cp;
      const dist = 3.2;
      const fov = Math.min(w, h) * 0.72 * zoom;
      const scale = fov / (dist - y2);
      return {{ sx: w * 0.5 + x1 * scale, sy: h * 0.54 - z2 * scale, depth: y2 }};
    }}

    function draw() {{
      if (autoSpin && !dragging) yaw += 0.0045;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);

      // Subtle base grid ring
      const N = D.n;
      const pts = new Array(N * N);
      for (let r = 0; r < N; r++) {{
        for (let c = 0; c < N; c++) {{
          const idx = r * N + c;
          const nx = (c / (N - 1) - 0.5) * 1.9;
          const ny = (r / (N - 1) - 0.5) * 1.9;
          const nz = D.z[idx] * 0.48 * reliefScale - 0.15;
          pts[idx] = project(nx, ny, nz, w, h);
        }}
      }}

      const quads = [];
      for (let r = 0; r < N - 1; r++) {{
        for (let c = 0; c < N - 1; c++) {{
          const i0 = r * N + c, i1 = i0 + 1, i2 = i0 + N + 1, i3 = i0 + N;
          const m = D.mask[i0] || D.mask[i1] || D.mask[i2] || D.mask[i3];
          if (!m && mode !== 'wire') continue;
          const depth = (pts[i0].depth + pts[i1].depth + pts[i2].depth + pts[i3].depth) * 0.25;
          quads.push({{ i0, i1, i2, i3, depth, m }});
        }}
      }}
      quads.sort((a, b) => a.depth - b.depth);

      for (const q of quads) {{
        const p0 = pts[q.i0], p1 = pts[q.i1], p2 = pts[q.i2], p3 = pts[q.i3];
        ctx.beginPath();
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.lineTo(p3.sx, p3.sy);
        ctx.closePath();

        if (mode === 'wire') {{
          ctx.strokeStyle = q.m ? 'rgba(52, 211, 153, 0.72)' : 'rgba(148, 163, 184, 0.12)';
          ctx.lineWidth = q.m ? 1.0 : 0.5;
          ctx.stroke();
          continue;
        }}

        let rgb;
        if (mode === 'rgb') {{
          rgb = D.rgb[q.i0];
        }} else if (mode === 'stress') {{
          rgb = heatColor(D.stress[q.i0]);
        }} else {{
          rgb = q.m ? [52, 211, 153] : [30, 41, 59];
        }}
        const shade = Math.min(1.18, Math.max(0.55, 0.75 + D.z[q.i0] * 0.55));
        ctx.fillStyle = `rgb(${{Math.min(255, Math.round(rgb[0]*shade))}},${{Math.min(255, Math.round(rgb[1]*shade))}},${{Math.min(255, Math.round(rgb[2]*shade))}})`;
        ctx.fill();
        ctx.strokeStyle = 'rgba(0,0,0,0.08)';
        ctx.lineWidth = 0.4;
        ctx.stroke();
      }}
      requestAnimationFrame(draw);
    }}
    requestAnimationFrame(draw);
    </script>
    </body>
    </html>
    """
    components.html(widget_html, height=height + 6)


def render_3d_feature_space(
    points_df,
    sample_point: dict | None = None,
    height: int = 490,
):
    """Render an interactive 3D PCA manifold of the 160 leaves plus the active sample."""
    records = []
    for _, row in points_df.iterrows():
        records.append({
            "x": round(float(row["pc1"]), 4),
            "y": round(float(row["pc2"]), 4),
            "z": round(float(row["pc3"]), 4),
            "cls": str(row["class"]),
            "name": str(row["image_path"]).split("\\")[-1].split("/")[-1],
        })

    payload = {
        "points": records,
        "query": sample_point,
    }
    data_json = json.dumps(payload)

    widget_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; user-select: none; }}
      body {{
        margin: 0; padding: 0; overflow: hidden;
        background: radial-gradient(circle at 50% 45%, #0c1d18 0%, #050a08 100%);
        font-family: 'Inter', system-ui, sans-serif; color: #e2e8f0;
      }}
      #wrap {{ position: relative; width: 100%; height: {height}px; }}
      canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
      canvas:active {{ cursor: grabbing; }}
      .legend {{
        position: absolute; top: 12px; left: 12px; right: 12px;
        display: flex; justify-content: space-between; align-items: center;
        gap: 8px; flex-wrap: wrap; pointer-events: none;
      }}
      .pill-bar {{
        display: flex; gap: 6px; flex-wrap: wrap; pointer-events: auto;
        background: rgba(6, 15, 12, 0.80); backdrop-filter: blur(10px);
        border: 1px solid rgba(52, 211, 153, 0.24); border-radius: 12px; padding: 5px 8px;
      }}
      .pill {{
        display: inline-flex; align-items: center; gap: 6px;
        padding: 4px 10px; border-radius: 8px; font-size: 12px; font-weight: 600;
        cursor: pointer; border: 1px solid rgba(255,255,255,0.1); color: #e2e8f0;
        background: rgba(255,255,255,0.04); transition: opacity 0.15s ease;
      }}
      .pill.off {{ opacity: 0.35; }}
      .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
      .tip {{
        position: absolute; pointer-events: none; display: none;
        background: rgba(5, 13, 10, 0.94); border: 1px solid rgba(52, 211, 153, 0.5);
        border-radius: 10px; padding: 7px 10px; font-size: 12px;
        box-shadow: 0 10px 24px rgba(0,0,0,0.45);
      }}
      .footer {{
        position: absolute; bottom: 12px; left: 12px; right: 12px;
        display: flex; justify-content: space-between; pointer-events: none;
        font-size: 12px; color: #94a3b8;
      }}
      .tag {{
        background: rgba(6, 15, 12, 0.76); border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 9px; padding: 4px 10px;
      }}
    </style>
    </head>
    <body>
    <div id="wrap">
      <canvas id="c"></canvas>
      <div class="legend">
        <div class="pill-bar" id="filters"></div>
        <div class="pill-bar">
          <button class="pill" id="spinBtn">Auto-Spin: ON</button>
          <button class="pill" id="resetBtn">Reset</button>
        </div>
      </div>
      <div class="tip" id="tip"></div>
      <div class="footer">
        <div class="tag">PCA 3D Feature Manifold (26-D &rarr; 3-D)</div>
        <div class="tag">Drag to rotate &bull; Hover points &bull; Click legend to filter</div>
      </div>
    </div>
    <script>
    const D = {data_json};
    const COLORS = {{
      "Healthy": "#34d399",
      "Bacterial leaf blight": "#f59e0b",
      "Brown spot": "#fb7185",
      "Leaf smut": "#38bdf8"
    }};
    const visible = {{
      "Healthy": true,
      "Bacterial leaf blight": true,
      "Brown spot": true,
      "Leaf smut": true
    }};

    const filtersEl = document.getElementById('filters');
    Object.keys(COLORS).forEach(cls => {{
      const btn = document.createElement('button');
      btn.className = 'pill';
      btn.innerHTML = `<span class="dot" style="background:${{COLORS[cls]}}"></span>${{cls}}`;
      btn.addEventListener('click', () => {{
        visible[cls] = !visible[cls];
        btn.classList.toggle('off', !visible[cls]);
      }});
      filtersEl.appendChild(btn);
    }});

    const canvas = document.getElementById('c');
    const ctx = canvas.getContext('2d');
    const tip = document.getElementById('tip');
    let yaw = 0.7, pitch = 0.42, zoom = 1.0, autoSpin = true;
    let dragging = false, lx = 0, ly = 0, mx = -999, my = -999, tick = 0;

    function resize() {{
      const dpr = window.devicePixelRatio || 1;
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }}
    window.addEventListener('resize', resize);
    resize();

    const spinBtn = document.getElementById('spinBtn');
    spinBtn.addEventListener('click', () => {{
      autoSpin = !autoSpin;
      spinBtn.textContent = autoSpin ? 'Auto-Spin: ON' : 'Auto-Spin: OFF';
    }});
    document.getElementById('resetBtn').addEventListener('click', () => {{ yaw = 0.7; pitch = 0.42; zoom = 1.0; }});

    canvas.addEventListener('pointerdown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); }});
    canvas.addEventListener('pointermove', e => {{
      const rect = canvas.getBoundingClientRect();
      mx = e.clientX - rect.left; my = e.clientY - rect.top;
      if (!dragging) return;
      yaw += (e.clientX - lx) * 0.008;
      pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - ly) * 0.008));
      lx = e.clientX; ly = e.clientY;
    }});
    canvas.addEventListener('pointerup', () => {{ dragging = false; }});
    canvas.addEventListener('pointerleave', () => {{ mx = -999; my = -999; }});
    canvas.addEventListener('wheel', e => {{
      e.preventDefault();
      zoom = Math.max(0.55, Math.min(2.4, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    }}, {{ passive: false }});

    function proj(x, y, z, w, h) {{
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const x1 = x * cy - y * sy;
      const y1 = x * sy + y * cy;
      const y2 = y1 * cp - z * sp;
      const z2 = y1 * sp + z * cp;
      const fov = Math.min(w, h) * 0.56 * zoom;
      const s = fov / (3.4 - y2);
      return {{ sx: w * 0.5 + x1 * s, sy: h * 0.53 - z2 * s, depth: y2, scale: s / 160 }};
    }}

    function drawAxes(w, h) {{
      const axes = [
        [[-1.3, 0, 0], [1.3, 0, 0], 'PC1'],
        [[0, -1.3, 0], [0, 1.3, 0], 'PC2'],
        [[0, 0, -1.3], [0, 0, 1.3], 'PC3']
      ];
      ctx.lineWidth = 1;
      ctx.font = '11px Inter, sans-serif';
      for (const [a, b, label] of axes) {{
        const pa = proj(a[0], a[1], a[2], w, h);
        const pb = proj(b[0], b[1], b[2], w, h);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
        ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
        ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
        ctx.fillText(label, pb.sx + 4, pb.sy);
      }}
    }}

    function draw() {{
      tick += 0.06;
      if (autoSpin && !dragging) yaw += 0.004;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);
      drawAxes(w, h);

      const items = [];
      for (const p of D.points) {{
        if (!visible[p.cls]) continue;
        const pr = proj(p.x, p.y, p.z, w, h);
        items.push({{ ...p, ...pr, isQuery: false }});
      }}
      let qProj = null;
      if (D.query) {{
        qProj = proj(D.query.x, D.query.y, D.query.z, w, h);
        items.push({{ ...D.query, ...qProj, isQuery: true }});
      }}

      items.sort((a, b) => a.depth - b.depth);

      // Draw faint connectors from active sample to 3 nearest points
      if (qProj) {{
        const nearest = items
          .filter(it => !it.isQuery)
          .map(it => ({{ it, d: Math.hypot(it.x - D.query.x, it.y - D.query.y, it.z - D.query.z) }}))
          .sort((a, b) => a.d - b.d)
          .slice(0, 3);
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
        ctx.lineWidth = 1.2;
        for (const n of nearest) {{
          ctx.beginPath(); ctx.moveTo(qProj.sx, qProj.sy); ctx.lineTo(n.it.sx, n.it.sy); ctx.stroke();
        }}
        ctx.setLineDash([]);
      }}

      let hovered = null;
      for (const it of items) {{
        if (it.isQuery) {{
          const pulse = 11 + Math.sin(tick * 1.8) * 3.5;
          ctx.beginPath();
          ctx.arc(it.sx, it.sy, pulse, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(255, 255, 255, 0.16)';
          ctx.fill();
          ctx.beginPath();
          ctx.arc(it.sx, it.sy, 7.5, 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.fill();
          ctx.lineWidth = 2.5;
          ctx.strokeStyle = COLORS[it.cls] || '#34d399';
          ctx.stroke();
        }} else {{
          const rad = Math.max(3.4, Math.min(7.5, 4.8 * it.scale));
          ctx.beginPath();
          ctx.arc(it.sx, it.sy, rad, 0, Math.PI * 2);
          ctx.fillStyle = COLORS[it.cls] || '#94a3b8';
          ctx.globalAlpha = Math.max(0.42, Math.min(0.95, 0.65 + it.depth * 0.25));
          ctx.fill();
          ctx.globalAlpha = 1;
        }}
        if (Math.hypot(mx - it.sx, my - it.sy) < 11) hovered = it;
      }}

      if (hovered) {{
        tip.style.display = 'block';
        tip.style.left = Math.min(w - 190, Math.max(12, hovered.sx + 12)) + 'px';
        tip.style.top = Math.max(12, hovered.sy - 36) + 'px';
        const badge = hovered.isQuery ? 'ACTIVE SAMPLE &bull; ' : '';
        tip.innerHTML = `<strong style="color:${{COLORS[hovered.cls] || '#fff'}}">${{badge}}${{hovered.cls}}</strong><br/>${{hovered.name}}<br/><span style="color:#94a3b8">PC(${{hovered.x.toFixed(2)}}, ${{hovered.y.toFixed(2)}}, ${{hovered.z.toFixed(2)}})</span>`;
      }} else {{
        tip.style.display = 'none';
      }}

      requestAnimationFrame(draw);
    }}
    requestAnimationFrame(draw);
    </script>
    </body>
    </html>
    """
    components.html(widget_html, height=height + 6)


def render_score_bar(label: str, pct: float, color: str, subtitle: str = ""):
    """Render a sleek horizontal confidence/affinity progress bar."""
    safe_label = html.escape(label)
    safe_sub = html.escape(subtitle)
    clamped = max(0.0, min(100.0, pct))
    st.markdown(
        f"""
        <div style="margin-bottom:0.45rem;">
            <div style="display:flex; justify-content:space-between; font-size:0.88rem; font-weight:600;">
                <span>{safe_label}</span>
                <span style="color:{color};">{clamped:.1f}%</span>
            </div>
            <div class="bar-track">
                <div class="bar-fill" style="width:{clamped:.1f}%; background:{color};"></div>
            </div>
            {f'<div style="font-size:0.76rem; color:#94a3b8; margin-top:-0.35rem;">{safe_sub}</div>' if safe_sub else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )
