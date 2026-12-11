"""Interactive 3D Streamlit frontend for Two-Stage Rice Leaf Disease Detection."""

from pathlib import Path
import html
import json
import tempfile

import altair as alt
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from feature_extraction import create_leaf_mask, extract_all_features
from preprocessing import preprocess_image
from ui_3d import (
    compute_lesion_overlay,
    inject_theme,
    render_3d_feature_space,
    render_3d_leaf_surface,
    render_hero,
    render_score_bar,
)


# ==========================================
# 1. PROJECT PATHS & METADATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
DATASET_DIR = BASE_DIR / "Dataset"

BINARY_MODEL_PATH = MODEL_DIR / "binary_svm_model.pkl"
DISEASE_MODEL_PATH = MODEL_DIR / "disease_svm_model.pkl"
FEATURES_CSV_PATH = OUTPUT_DIR / "features.csv"

CLASSES = [
    "Healthy",
    "Bacterial leaf blight",
    "Brown spot",
    "Leaf smut",
]

CLASS_COLORS = {
    "Healthy": "#34d399",
    "Bacterial leaf blight": "#f59e0b",
    "Brown spot": "#fb7185",
    "Leaf smut": "#38bdf8",
}

DISEASE_GUIDE = {
    "Healthy": {
        "summary": "Uniform chlorophyll distribution with intact leaf blade and minimal non-green lesions.",
        "symptoms": "Vibrant green hue, low color variance, and smooth surface texture without necrotic patches.",
        "action": "Continue routine irrigation, balanced NPK fertilization, and periodic field scouting.",
    },
    "Bacterial leaf blight": {
        "summary": "Caused by Xanthomonas oryzae pv. oryzae; spreads rapidly in warm, humid conditions.",
        "symptoms": "Water-soaked yellow-to-straw stripes starting along leaf margins and drying from tips inward.",
        "action": "Avoid excess nitrogen, improve field drainage, remove infected stubble, and use resistant cultivars.",
    },
    "Brown spot": {
        "summary": "Fungal infection (Bipolaris oryzae) often linked to nutrient-deficient or stressed paddies.",
        "symptoms": "Circular to oval dark-brown lesions with yellow halos scattered across the leaf surface.",
        "action": "Correct potassium/silicon/nitrogen deficiencies, maintain steady water levels, and treat seeds.",
    },
    "Leaf smut": {
        "summary": "Fungal disease (Entyloma oryzae) producing small raised dark spots on rice foliage.",
        "symptoms": "Tiny linear or angular black sori (spots) distributed across the leaf, occasionally yellowing tips.",
        "action": "Practice clean cultivation, clear crop residue post-harvest, and avoid overcrowding.",
    },
}


# ==========================================
# 2. PAGE CONFIGURATION & THEME
# ==========================================

st.set_page_config(
    page_title="Rice Leaf Disease Studio 3D",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


# ==========================================
# 3. CACHED DATA & MODEL LOADERS
# ==========================================

@st.cache_resource
def load_models():
    """Load trained binary and multiclass SVM model bundles."""
    binary_bundle = joblib.load(BINARY_MODEL_PATH)
    disease_bundle = joblib.load(DISEASE_MODEL_PATH)
    return (
        binary_bundle["model"],
        disease_bundle["model"],
        binary_bundle["feature_columns"],
        disease_bundle["feature_columns"],
    )


@st.cache_data
def load_manifold_data(feature_columns: list[str]):
    """Load dataset features and fit a normalized 3D PCA manifold."""
    if not FEATURES_CSV_PATH.exists():
        return None
    df = pd.read_csv(FEATURES_CSV_PATH)
    X_raw = df[feature_columns].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    pca = PCA(n_components=3, random_state=42)
    coords = pca.fit_transform(X_scaled)

    # Normalize coordinates into [-1.15, 1.15] cube for clean 3D viewport framing
    max_abs = float(np.max(np.abs(coords))) or 1.0
    coords_norm = (coords / max_abs) * 1.12

    manifold_df = df[["class", "binary_label", "image_path"]].copy()
    manifold_df["pc1"] = coords_norm[:, 0]
    manifold_df["pc2"] = coords_norm[:, 1]
    manifold_df["pc3"] = coords_norm[:, 2]

    class_means = df.groupby("class")[feature_columns].mean()
    return {
        "df": df,
        "manifold_df": manifold_df,
        "scaler": scaler,
        "pca": pca,
        "max_abs": max_abs,
        "class_means": class_means,
        "explained": pca.explained_variance_ratio_,
    }


@st.cache_data
def discover_samples() -> dict[str, list[str]]:
    """List sample image paths per class from Dataset/ for instant exploration."""
    samples: dict[str, list[str]] = {}
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for cls in CLASSES:
        folder = DATASET_DIR / cls
        if not folder.exists():
            continue
        files = sorted(
            str(p) for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in exts
        )
        if files:
            samples[cls] = files[:12]
    return samples


# ==========================================
# 4. INFERENCE & ANALYSIS PIPELINE
# ==========================================

def softmax(values: np.ndarray) -> np.ndarray:
    """Convert raw decision scores into normalized affinity percentages."""
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def analyze_image_bytes(image_bytes: bytes, filename: str, manifold: dict | None) -> dict:
    """Run preprocessing, segmentation, feature extraction, and two-stage SVM inference."""
    binary_model, disease_model, binary_features, disease_features = load_models()
    if binary_features != disease_features:
        raise ValueError("Model feature columns do not match!")

    suffix = Path(filename).suffix.lower() or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        temp_file.write(image_bytes)
        temp_path = Path(temp_file.name)

    try:
        orig_bgr = cv2.imread(str(temp_path))
        if orig_bgr is None:
            raise ValueError("Could not decode the input image.")
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

        preprocessed = preprocess_image(temp_path)
        if preprocessed is None:
            raise ValueError("Image preprocessing failed.")

        mask = create_leaf_mask(preprocessed)
        stress_map, lesion_overlay, stress_ratio = compute_lesion_overlay(preprocessed, mask)
        features = extract_all_features(preprocessed)

        X = pd.DataFrame([features]).reindex(columns=binary_features)
        if X.isnull().any().any():
            raise ValueError("Missing image features detected.")

        binary_pred = int(binary_model.predict(X)[0])
        binary_margin = float(binary_model.decision_function(X)[0])
        diseased_score = float(1.0 / (1.0 + np.exp(-binary_margin))) * 100.0

        disease_scores = disease_model.decision_function(X[disease_features])[0]
        disease_classes = list(disease_model.classes_)
        disease_affinities = softmax(np.asarray(disease_scores, dtype=float)) * 100.0

        if binary_pred == 0:
            condition = "Healthy"
            predicted_disease = None
            final_label = "Healthy"
        else:
            condition = "Diseased"
            predicted_disease = str(disease_model.predict(X[disease_features])[0])
            final_label = predicted_disease

        pca_point = None
        nearest_df = None
        if manifold is not None:
            x_scaled = manifold["scaler"].transform(X.values)
            pc = manifold["pca"].transform(x_scaled)[0]
            pc_norm = (pc / manifold["max_abs"]) * 1.12
            pca_point = {
                "x": round(float(pc_norm[0]), 4),
                "y": round(float(pc_norm[1]), 4),
                "z": round(float(pc_norm[2]), 4),
                "cls": final_label,
                "name": filename,
            }

            mdf = manifold["manifold_df"].copy()
            mdf["distance"] = np.sqrt(
                (mdf["pc1"] - pc_norm[0]) ** 2
                + (mdf["pc2"] - pc_norm[1]) ** 2
                + (mdf["pc3"] - pc_norm[2]) ** 2
            )
            nearest_df = mdf.sort_values("distance").head(5)[["class", "image_path", "distance"]]

        mask_coverage = float(np.count_nonzero(mask) / mask.size) * 100.0

        return {
            "filename": filename,
            "orig_rgb": orig_rgb,
            "preprocessed": preprocessed,
            "mask": mask,
            "stress_map": stress_map,
            "lesion_overlay": lesion_overlay,
            "stress_ratio": stress_ratio * 100.0,
            "mask_coverage": mask_coverage,
            "features": features,
            "feature_columns": binary_features,
            "condition": condition,
            "disease": predicted_disease,
            "final_label": final_label,
            "binary_margin": binary_margin,
            "diseased_score": diseased_score,
            "healthy_score": 100.0 - diseased_score,
            "disease_affinities": dict(zip(disease_classes, disease_affinities.tolist())),
            "pca_point": pca_point,
            "nearest_df": nearest_df,
        }
    finally:
        temp_path.unlink(missing_ok=True)


# ==========================================
# 5. SIDEBAR & INPUT SELECTION
# ==========================================

render_hero()

_, _, binary_feature_cols, _ = load_models()
manifold_data = load_manifold_data(binary_feature_cols)
sample_catalog = discover_samples()

with st.sidebar:
    st.markdown("### Leaf Input")
    input_mode = st.radio(
        "Choose source",
        ["Upload Photo", "Explore Dataset Sample"],
        index=0,
    )

    active_bytes = None
    active_name = None

    if input_mode == "Upload Photo":
        uploaded = st.file_uploader(
            "Upload rice leaf image",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Supports JPG, JPEG, PNG, and BMP leaf photographs.",
        )
        if uploaded is not None:
            active_bytes = uploaded.getvalue()
            active_name = uploaded.name
    else:
        if sample_catalog:
            selected_class = st.selectbox("Sample Class", list(sample_catalog.keys()), index=1 if "Bacterial leaf blight" in sample_catalog else 0)
            class_files = sample_catalog[selected_class]
            selected_path = st.selectbox(
                "Sample Image",
                class_files,
                format_func=lambda p: Path(p).name,
            )
            active_bytes = Path(selected_path).read_bytes()
            active_name = Path(selected_path).name
        else:
            st.warning("No sample images found in Dataset/.")

    st.divider()
    st.markdown("### 3D Viewport Settings")
    relief_height = st.slider("3D Canvas Height (px)", 380, 620, 470, step=10)
    show_raw_table = st.checkbox("Show all 26 raw feature values", value=False)

    st.divider()
    st.caption("Pipeline: 256×256 Pad → Otsu HSV Mask → Color/GLCM/LBP → 2-Stage RBF-SVM")


# Quick sample pills right on main canvas when no upload is chosen yet
if active_bytes is None and sample_catalog:
    st.markdown("#### Quick Interactive Demo — Pick a Sample or Upload via Sidebar")
    demo_cols = st.columns(len(sample_catalog))
    if "demo_sample_path" not in st.session_state:
        first_cls = "Bacterial leaf blight" if "Bacterial leaf blight" in sample_catalog else next(iter(sample_catalog))
        st.session_state["demo_sample_path"] = sample_catalog[first_cls][0]

    for col, (cls_name, files) in zip(demo_cols, sample_catalog.items()):
        with col:
            if st.button(f"🌿 {cls_name}", key=f"demo_{cls_name}", width="stretch"):
                st.session_state["demo_sample_path"] = files[0]

    chosen_demo = Path(st.session_state["demo_sample_path"])
    if chosen_demo.exists():
        active_bytes = chosen_demo.read_bytes()
        active_name = chosen_demo.name


if active_bytes is None or active_name is None:
    st.info("Upload a rice leaf image from the sidebar to launch 3D inspection and SVM diagnosis.")
    st.stop()


# ==========================================
# 6. RUN ANALYSIS & TOP DIAGNOSTIC SUMMARY
# ==========================================

with st.spinner("Extracting 26 descriptors and building 3D geometry..."):
    res = analyze_image_bytes(active_bytes, active_name, manifold_data)

top_left, top_right = st.columns([1.15, 1.35], gap="large")

with top_left:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.image(
        res["orig_rgb"],
        caption=f"Active Specimen: {res['filename']} ({res['orig_rgb'].shape[1]}×{res['orig_rgb'].shape[0]} px)",
        width="stretch",
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Mask Coverage", f"{res['mask_coverage']:.1f}%")
    m2.metric("Lesion Stress", f"{res['stress_ratio']:.1f}%")
    m3.metric("File Size", f"{len(active_bytes) / 1024:.1f} KB")
    st.markdown("</div>", unsafe_allow_html=True)

with top_right:
    is_healthy = res["condition"] == "Healthy"
    verdict_cls = "verdict-healthy" if is_healthy else "verdict-diseased"
    accent_color = CLASS_COLORS[res["final_label"]]
    safe_label = html.escape(res["final_label"])
    guide_info = DISEASE_GUIDE[res["final_label"]]

    st.markdown(
        f"""
        <div class="verdict-card {verdict_cls}">
            <div class="verdict-tag" style="color:{accent_color};">
                Stage 1: {html.escape(res['condition'])} &bull; Two-Stage SVM Diagnosis
            </div>
            <div class="verdict-main" style="color:#ffffff;">{safe_label}</div>
            <div style="color:#d1fae5; font-size:0.93rem;">{html.escape(guide_info['summary'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("##### Decision Margin Scores")
    render_score_bar(
        "Stage 1 — Healthy vs Diseased (Healthy Score)",
        res["healthy_score"],
        "#34d399",
        f"Binary SVM raw margin: {res['binary_margin']:+.3f} (< 0 favors Healthy)",
    )
    if res["condition"] == "Diseased":
        st.markdown("##### Stage 2 — Disease Class Affinity (OvO Margin Softmax)")
        for cls_name, pct in sorted(res["disease_affinities"].items(), key=lambda kv: kv[1], reverse=True):
            render_score_bar(cls_name, pct, CLASS_COLORS[cls_name])
    else:
        st.caption("Stage 2 disease classifier is bypassed because Stage 1 classified this leaf as Healthy.")
    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# 7. INTERACTIVE 3D & ANALYTICS TABS
# ==========================================

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
tab_3d_leaf, tab_3d_space, tab_features, tab_guide = st.tabs([
    "🧊 3D Leaf & Lesion View",
    "🌌 3D Feature Space",
    "📊 Feature & SVM Breakdown",
    "🩺 Disease Guide & Model Metrics",
])

with tab_3d_leaf:
    st.markdown("#### Interactive 3D Leaf Morphology & Lesion Relief")
    st.caption(
        "Drag to rotate 360°, scroll to zoom, switch between True Leaf RGB / Lesion Relief / Mask / Wireframe, "
        "and adjust elevation height."
    )
    render_3d_leaf_surface(
        res["preprocessed"],
        res["mask"],
        res["stress_map"],
        height=relief_height,
    )

    st.markdown("##### Pipeline Visual Stages (256×256 Standardized)")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.image(res["orig_rgb"], caption="1. Original Input", width="stretch")
    with s2:
        st.image(res["preprocessed"], caption="2. Padded 256×256 RGB", width="stretch")
    with s3:
        mask_vis = np.where(res["mask"][:, :, None], res["preprocessed"], 18).astype(np.uint8)
        st.image(mask_vis, caption="3. Segmented Leaf Mask", width="stretch")
    with s4:
        st.image(res["lesion_overlay"], caption="4. Lesion Stress Overlay", width="stretch")


with tab_3d_space:
    if manifold_data is not None:
        exp = manifold_data["explained"] * 100.0
        st.markdown("#### Interactive 3D PCA Manifold (160 Dataset Leaves + Active Sample)")
        st.caption(
            f"26 extracted features projected onto 3 principal components "
            f"(PC1: {exp[0]:.1f}%, PC2: {exp[1]:.1f}%, PC3: {exp[2]:.1f}% — total {exp.sum():.1f}% variance). "
            "The glowing white marker is your active leaf."
        )
        render_3d_feature_space(
            manifold_data["manifold_df"],
            sample_point=res["pca_point"],
            height=relief_height,
        )

        if res["nearest_df"] is not None:
            st.markdown("##### Closest Dataset Neighbors in 3D PCA Space")
            st.dataframe(
                res["nearest_df"].rename(columns={
                    "class": "Class",
                    "image_path": "Dataset Image",
                    "distance": "3D Euclidean Distance",
                }),
                width="stretch",
                hide_index=True,
            )
    else:
        st.warning("Dataset feature cache (`outputs/features.csv`) not found.")


with tab_features:
    st.markdown("#### Extracted Descriptor Comparison vs Class Average")
    feat_dict = res["features"]

    group_choice = st.selectbox(
        "Select feature group to inspect",
        ["Color Descriptors (HSV & LAB)", "GLCM Texture", "LBP Uniform Histogram"],
    )

    if group_choice == "Color Descriptors (HSV & LAB)":
        cols = [c for c in res["feature_columns"] if c.startswith(("HSV_", "LAB_"))]
    elif group_choice == "GLCM Texture":
        cols = [c for c in res["feature_columns"] if c.startswith("GLCM_")]
    else:
        cols = [c for c in res["feature_columns"] if c.startswith("LBP_")]

    rows = []
    for col_name in cols:
        rows.append({
            "Feature": col_name,
            "Series": f"Active ({res['filename']})",
            "Value": float(feat_dict[col_name]),
        })
        if manifold_data is not None and res["final_label"] in manifold_data["class_means"].index:
            rows.append({
                "Feature": col_name,
                "Series": f"{res['final_label']} Mean",
                "Value": float(manifold_data["class_means"].loc[res["final_label"], col_name]),
            })

    chart_df = pd.DataFrame(rows)
    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Feature:N", sort=cols, axis=alt.Axis(labelAngle=-35, labelColor="#cbd5e1")),
            y=alt.Y("Value:Q", axis=alt.Axis(labelColor="#cbd5e1")),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(range=["#34d399", "#38bdf8"]),
                legend=alt.Legend(orient="top", labelColor="#e2e8f0", titleColor="#94a3b8"),
            ),
            xOffset="Series:N",
            tooltip=["Feature", "Series", alt.Tooltip("Value:Q", format=".4f")],
        )
        .properties(height=340)
        .configure_view(strokeWidth=0, fill="transparent")
        .configure(background="transparent")
    )
    st.altair_chart(chart, width="stretch")

    report_payload = {
        "filename": res["filename"],
        "condition": res["condition"],
        "predicted_disease": res["disease"],
        "binary_svm_margin": round(res["binary_margin"], 5),
        "disease_svm_affinities_pct": {k: round(v, 2) for k, v in res["disease_affinities"].items()},
        "mask_coverage_pct": round(res["mask_coverage"], 2),
        "lesion_stress_pct": round(res["stress_ratio"], 2),
        "features": {k: round(float(v), 6) for k, v in feat_dict.items()},
    }
    st.download_button(
        "Download JSON Diagnostic Report",
        data=json.dumps(report_payload, indent=2),
        file_name=f"{Path(res['filename']).stem}_diagnosis.json",
        mime="application/json",
    )

    if show_raw_table:
        raw_df = pd.DataFrame(
            [{"Feature": k, "Value": v} for k, v in feat_dict.items()]
        )
        st.dataframe(raw_df, width="stretch", hide_index=True)


with tab_guide:
    st.markdown("#### Rice Leaf Condition Reference")
    g_cols = st.columns(2)
    for idx, cls_name in enumerate(CLASSES):
        info = DISEASE_GUIDE[cls_name]
        color = CLASS_COLORS[cls_name]
        with g_cols[idx % 2]:
            st.markdown(
                f"""
                <div class="glass-card" style="margin-bottom:0.9rem; border-left:4px solid {color};">
                    <h4 style="margin:0 0 0.35rem 0; color:{color};">{html.escape(cls_name)}</h4>
                    <p style="margin:0 0 0.45rem 0; font-size:0.9rem;">{html.escape(info['summary'])}</p>
                    <p style="margin:0 0 0.35rem 0; font-size:0.84rem; color:#cbd5e1;">
                        <strong>Visual Signs:</strong> {html.escape(info['symptoms'])}
                    </p>
                    <p style="margin:0; font-size:0.84rem; color:#94a3b8;">
                        <strong>Management:</strong> {html.escape(info['action'])}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    bin_cm_path = OUTPUT_DIR / "binary_confusion_matrix.png"
    dis_cm_path = OUTPUT_DIR / "disease_confusion_matrix.png"
    if bin_cm_path.exists() or dis_cm_path.exists():
        st.markdown("#### Holdout Confusion Matrices")
        cm1, cm2 = st.columns(2)
        if bin_cm_path.exists():
            with cm1:
                st.image(str(bin_cm_path), caption="Stage 1: Binary SVM (96.88% Holdout Accuracy)", width="stretch")
        if dis_cm_path.exists():
            with cm2:
                st.image(str(dis_cm_path), caption="Stage 2: Multiclass SVM (83.33% Holdout Accuracy)", width="stretch")


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()
st.caption("Rice Leaf Disease Detection Studio | Two-Stage RBF-SVM + Interactive 3D Diagnostics")
