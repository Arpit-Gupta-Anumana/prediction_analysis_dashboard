"""
Prediction Analysis Dashboard
Browse results, run new predictions, analyze errors, compare datasets.

Usage:
    python -m streamlit run app.py
    python -m streamlit run app.py -- --config /path/to/config.yaml
"""

import os, sys, re, json, subprocess, argparse
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from pathlib import Path

from config_loader import load_config

CFG = load_config()
THRESHOLD = CFG["threshold"]

st.set_page_config(page_title="Prediction Analysis Dashboard", layout="wide", page_icon="📊")


# ------------------------------------------------------------------ helpers
@st.cache_data(ttl=60)
def discover_datasets():
    """Find all datasets that have test_metrics/metrics.json under results_dir."""
    datasets = {}
    root = CFG["results_dir"]
    if not os.path.isdir(root):
        return datasets
    for d in sorted(os.listdir(root)):
        mf = os.path.join(root, d, "test_metrics", "metrics.json")
        if os.path.isfile(mf):
            datasets[d] = {
                "metrics_json": mf,
                "predictions_csv": os.path.join(root, d, "test_metrics", "detailed_predictions.csv"),
                "input_csv": os.path.join(root, d, f"{d}.csv"),
                "crop_dir": os.path.join(root, d, "Cropped"),
            }
    return datasets


@st.cache_data(ttl=60)
def load_metrics(path):
    with open(path) as f:
        return json.load(f)


@st.cache_data(ttl=60)
def load_predictions(path):
    if path and os.path.isfile(path):
        return pd.read_csv(path)
    return None


def parse_metric_val(val):
    """Parse '0.95 +- 0.0' -> 0.95, or pass through floats."""
    if isinstance(val, str) and "+-" in val:
        return float(val.split("+-")[0].strip())
    return float(val)


def classify_predictions(preds_df, threshold):
    """Add Classification column (TP/TN/FP/FN) to predictions dataframe."""
    true_col = preds_df.columns[0]
    pred_col = preds_df.columns[1]
    y_true = preds_df[true_col].astype(int)
    y_pred = (preds_df[pred_col] >= threshold).astype(int)

    conditions = [
        (y_true == 1) & (y_pred == 1),
        (y_true == 0) & (y_pred == 0),
        (y_true == 0) & (y_pred == 1),
        (y_true == 1) & (y_pred == 0),
    ]
    labels = ["TP", "TN", "FP", "FN"]
    preds_df = preds_df.copy()
    preds_df["Classification"] = np.select(conditions, labels, default="?")
    preds_df["Predicted_Label"] = y_pred
    return preds_df


def compute_binary_metrics(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = len(y_true)
    sens = tp / (tp + fn) if (tp + fn) else 0
    spec = tn / (tn + fp) if (tn + fp) else 0
    ppv = tp / (tp + fp) if (tp + fp) else 0
    npv = tn / (tn + fn) if (tn + fn) else 0
    acc = (tp + tn) / n if n else 0
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) else 0
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, sens=sens, spec=spec,
                ppv=ppv, npv=npv, acc=acc, f1=f1)


# ------------------------------------------------------------------ styling
def inject_css():
    st.markdown("""<style>
    .block-container {padding-top: 1rem; max-width: 1400px;}
    div[data-testid="metric-container"] {
        background: #f8f9fa; border-radius: 8px;
        padding: 12px 16px; border-left: 4px solid #4361ee;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 20px; border-radius: 6px 6px 0 0; font-weight: 500;
    }
    </style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ pages
def page_overview():
    st.header("Dataset Overview")
    datasets = discover_datasets()
    if not datasets:
        st.warning("No datasets found. Check `results_dir` in config.yaml or run predictions first.")
        return

    rows = []
    for name, info in datasets.items():
        m = load_metrics(info["metrics_json"])
        preds = load_predictions(info["predictions_csv"])
        n_total = len(preds) if preds is not None else 0
        n_pos = int(preds.iloc[:, 0].sum()) if preds is not None else 0
        n_neg = n_total - n_pos
        prev = f"{n_pos / n_total * 100:.1f}%" if n_total else "?"
        rows.append({
            "Dataset": name, "N": n_total,
            "Positive (LEF)": n_pos, "Negative": n_neg, "Prevalence": prev,
            "AUC": parse_metric_val(m.get("PatientAuc", 0)),
            "Sensitivity (J)": parse_metric_val(m.get("PatientJSensitivity", 0)),
            "Specificity (J)": parse_metric_val(m.get("PatientJSpecificity", 0)),
            "PPV (J)": parse_metric_val(m.get("PatientJPPV", 0)),
            "NPV (J)": parse_metric_val(m.get("PatientJNPV", 0)),
            "F1 Threshold": m.get("PatientF1Threshold", "?"),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("AUC Comparison")
    fig = px.bar(df, x="Dataset", y="AUC", color="Dataset", text_auto=".4f")
    fig.update_layout(yaxis_range=[max(0.5, df["AUC"].min() - 0.05), 1.0],
                      height=400, showlegend=False)
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sensitivity vs Specificity")
    fig2 = go.Figure()
    for _, r in df.iterrows():
        fig2.add_trace(go.Scatter(
            x=[r["Specificity (J)"]], y=[r["Sensitivity (J)"]],
            mode="markers+text", text=[r["Dataset"]],
            textposition="top center", name=r["Dataset"],
            marker=dict(size=14),
        ))
    lo = min(df["Sensitivity (J)"].min(), df["Specificity (J)"].min()) - 0.05
    fig2.update_layout(xaxis_title="Specificity", yaxis_title="Sensitivity",
                       xaxis_range=[lo, 1.0], yaxis_range=[lo, 1.0], height=450)
    st.plotly_chart(fig2, use_container_width=True)


def page_dataset_detail():
    st.header("Dataset Detail")
    datasets = discover_datasets()
    if not datasets:
        st.warning("No datasets found.")
        return

    sel = st.selectbox("Select dataset", list(datasets.keys()))
    info = datasets[sel]
    metrics = load_metrics(info["metrics_json"])
    preds = load_predictions(info["predictions_csv"])
    if preds is None:
        st.error("No predictions file found.")
        return

    true_col, pred_col = preds.columns[0], preds.columns[1]
    preds = classify_predictions(preds, THRESHOLD)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("AUC", f"{parse_metric_val(metrics.get('PatientAuc', 0)):.4f}")
    c2.metric("Sensitivity", parse_metric_val(metrics.get("PatientJSensitivity", 0)))
    c3.metric("Specificity", parse_metric_val(metrics.get("PatientJSpecificity", 0)))
    c4.metric("PPV", parse_metric_val(metrics.get("PatientJPPV", 0)))
    c5.metric("NPV", parse_metric_val(metrics.get("PatientJNPV", 0)))

    # prevalence
    st.subheader("Prevalence")
    n_pos = int(preds[true_col].sum())
    n_neg = len(preds) - n_pos
    ca, cb = st.columns([1, 2])
    with ca:
        st.metric("Total Samples", len(preds))
        st.metric("LEF Positive", f"{n_pos} ({n_pos / len(preds) * 100:.1f}%)")
        st.metric("LEF Negative", f"{n_neg} ({n_neg / len(preds) * 100:.1f}%)")
    with cb:
        fig_p = px.pie(values=[n_pos, n_neg], names=["LEF Positive", "LEF Negative"],
                       color_discrete_sequence=["#f72585", "#4cc9f0"], hole=0.4)
        fig_p.update_layout(height=280, margin=dict(t=20, b=20))
        st.plotly_chart(fig_p, use_container_width=True)

    # score distribution
    st.subheader("Prediction Score Distribution")
    fig_d = go.Figure()
    for label, color, lname in [(0, "#4cc9f0", "Negative (GT=0)"), (1, "#f72585", "Positive (GT=1)")]:
        fig_d.add_trace(go.Histogram(x=preds[preds[true_col] == label][pred_col],
                                      nbinsx=50, name=lname, marker_color=color, opacity=0.7))
    fig_d.add_vline(x=THRESHOLD, line_dash="dash", line_color="red",
                    annotation_text=f"Threshold={THRESHOLD}")
    fig_d.update_layout(barmode="overlay", xaxis_title="Predicted Score",
                        yaxis_title="Count", height=350)
    st.plotly_chart(fig_d, use_container_width=True)

    # confusion matrix
    st.subheader("Confusion Matrix")
    counts = preds["Classification"].value_counts()
    tp, tn = counts.get("TP", 0), counts.get("TN", 0)
    fp, fn = counts.get("FP", 0), counts.get("FN", 0)
    cm1, cm2 = st.columns([1, 2])
    with cm1:
        fig_cm = px.imshow(np.array([[tn, fp], [fn, tp]]), text_auto=True,
                           x=["Pred Neg", "Pred Pos"], y=["Actual Neg", "Actual Pos"],
                           color_continuous_scale="Blues", labels=dict(color="Count"))
        fig_cm.update_layout(height=350, width=350)
        st.plotly_chart(fig_cm)
    with cm2:
        fpr_val = fp / (fp + tn) * 100 if (fp + tn) else 0
        fnr_val = fn / (fn + tp) * 100 if (fn + tp) else 0
        st.markdown(f"""
| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | TN = {tn} | FP = {fp} |
| **Actual Positive** | FN = {fn} | TP = {tp} |

- **False Positive Rate**: {fpr_val:.1f}% ({fp} cases)
- **False Negative Rate**: {fnr_val:.1f}% ({fn} cases)
- **Threshold**: {THRESHOLD}
        """)

    # ROC
    st.subheader("ROC Curve")
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, thresholds = roc_curve(preds[true_col], preds[pred_col])
    roc_auc = auc(fpr, tpr)
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                  name=f"ROC (AUC={roc_auc:.4f})",
                                  line=dict(color="#4361ee", width=2)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                  name="Random", line=dict(dash="dash", color="gray")))
    j_idx = np.argmax(tpr - fpr)
    fig_roc.add_trace(go.Scatter(x=[fpr[j_idx]], y=[tpr[j_idx]], mode="markers",
                                  name=f"Youden J (thresh={thresholds[j_idx]:.3f})",
                                  marker=dict(size=12, color="red")))
    fig_roc.update_layout(xaxis_title="FPR", yaxis_title="TPR", height=400)
    st.plotly_chart(fig_roc, use_container_width=True)

    with st.expander("Full Metrics JSON"):
        st.json(metrics)


def page_error_analysis():
    st.header("Error Analysis")
    datasets = discover_datasets()
    if not datasets:
        st.warning("No datasets found.")
        return

    sel = st.selectbox("Select dataset", list(datasets.keys()), key="err_ds")
    info = datasets[sel]
    preds = load_predictions(info["predictions_csv"])
    if preds is None:
        st.error("No predictions found.")
        return

    pred_col = preds.columns[1]
    preds = classify_predictions(preds, THRESHOLD)

    error_type = st.radio("Show", ["FP (False Positives)", "FN (False Negatives)",
                                    "TP (True Positives)", "All Errors (FP + FN)"],
                          horizontal=True)
    filter_map = {
        "FP (False Positives)": ["FP"],
        "FN (False Negatives)": ["FN"],
        "TP (True Positives)": ["TP"],
        "All Errors (FP + FN)": ["FP", "FN"],
    }
    subset = preds[preds["Classification"].isin(filter_map[error_type])]
    sort_col = st.selectbox("Sort by", [pred_col, preds.columns[0], "Classification"], key="err_sort")
    subset = subset.sort_values(sort_col, ascending=st.checkbox("Ascending", False, key="err_asc"))
    st.write(f"**{len(subset)}** cases")

    if len(subset) > 0:
        fig_err = px.histogram(subset, x=pred_col, color="Classification", nbins=30,
                                color_discrete_map={"FP": "#ff6b6b", "FN": "#ffd93d", "TP": "#51cf66"},
                                opacity=0.8)
        fig_err.add_vline(x=THRESHOLD, line_dash="dash", line_color="red")
        fig_err.update_layout(height=250, xaxis_title="Predicted Score", yaxis_title="Count")
        st.plotly_chart(fig_err, use_container_width=True)

    # paginated image browser
    page_size = 12
    n_pages = max(1, (len(subset) + page_size - 1) // page_size)
    page = st.number_input("Page", 1, n_pages, 1, key="err_page")
    page_data = subset.iloc[(page - 1) * page_size: page * page_size]

    true_col = preds.columns[0]
    cols_per_row = 4
    for row_start in range(0, len(page_data), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, (_, row) in enumerate(page_data.iloc[row_start:row_start + cols_per_row].iterrows()):
            with cols[j]:
                img_path = row.get("IMAGE_PATH", "")
                if img_path and os.path.isfile(str(img_path)):
                    try:
                        st.image(Image.open(img_path), use_container_width=True)
                    except Exception:
                        st.text("(image error)")
                else:
                    st.text("(no image)")
                cls = row["Classification"]
                color = {"FP": "red", "FN": "orange", "TP": "green", "TN": "blue"}.get(cls, "gray")
                pid = row.get("NFER_PID", row.get("MUSE_PATIENTID", "?"))
                st.markdown(f"**:{color}[{cls}]** | ID: `{pid}`<br>"
                            f"GT: `{int(row[true_col])}` | Pred: `{row[pred_col]:.4f}`",
                            unsafe_allow_html=True)

    with st.expander("Download Error Table"):
        st.dataframe(subset, use_container_width=True, hide_index=True)
        st.download_button("Download CSV", subset.to_csv(index=False),
                           f"{sel}_errors.csv", "text/csv")


def page_comparison():
    st.header("Side-by-Side Comparison")
    datasets = discover_datasets()
    if len(datasets) < 2:
        st.warning("Need at least 2 datasets to compare.")
        return

    selected = st.multiselect("Select datasets", list(datasets.keys()),
                               default=list(datasets.keys())[:4])
    if len(selected) < 2:
        st.info("Select at least 2 datasets.")
        return

    all_m = {n: load_metrics(datasets[n]["metrics_json"]) for n in selected}
    all_p = {n: load_predictions(datasets[n]["predictions_csv"]) for n in selected}

    metric_keys = ["PatientAuc", "PatientJSensitivity", "PatientJSpecificity",
                   "PatientJPPV", "PatientJNPV", "PatientF1Sensitivity",
                   "PatientF1Specificity", "PatientF1PPV", "PatientF1Threshold"]
    rows = []
    for mk in metric_keys:
        row = {"Metric": mk.replace("Patient", "").replace("J", "J-").replace("F1", "F1-")}
        for n in selected:
            v = all_m[n].get(mk, "N/A")
            row[n] = parse_metric_val(v) if isinstance(v, str) and "+-" in str(v) else v
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # grouped bar
    st.subheader("Key Metrics Comparison")
    bar_keys = ["PatientAuc", "PatientJSensitivity", "PatientJSpecificity", "PatientJPPV"]
    bar_data = []
    for n in selected:
        for mk in bar_keys:
            v = all_m[n].get(mk, 0)
            bar_data.append({"Dataset": n, "Metric": mk.replace("Patient", ""),
                             "Value": parse_metric_val(v) if isinstance(v, str) else v})
    fig_b = px.bar(pd.DataFrame(bar_data), x="Metric", y="Value", color="Dataset",
                   barmode="group", text_auto=".3f")
    fig_b.update_layout(yaxis_range=[0.3, 1.0], height=400)
    fig_b.update_traces(textposition="outside")
    st.plotly_chart(fig_b, use_container_width=True)

    # overlaid ROC
    st.subheader("ROC Curves")
    from sklearn.metrics import roc_curve, auc
    fig_roc = go.Figure()
    colors = px.colors.qualitative.Set2
    for i, n in enumerate(selected):
        p = all_p[n]
        if p is not None and len(p) > 0:
            fpr, tpr, _ = roc_curve(p.iloc[:, 0], p.iloc[:, 1])
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                          name=f"{n} (AUC={auc(fpr, tpr):.4f})",
                                          line=dict(color=colors[i % len(colors)], width=2)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                  name="Random", line=dict(dash="dash", color="gray")))
    fig_roc.update_layout(xaxis_title="FPR", yaxis_title="TPR", height=450)
    st.plotly_chart(fig_roc, use_container_width=True)

    # prevalence
    st.subheader("Prevalence Comparison")
    prev_data = []
    for n in selected:
        p = all_p[n]
        if p is not None:
            n_pos = int(p.iloc[:, 0].sum())
            prev_data.append({"Dataset": n, "Positive": n_pos, "Negative": len(p) - n_pos,
                              "Prevalence %": n_pos / len(p) * 100})
    if prev_data:
        fig_pv = px.bar(pd.DataFrame(prev_data), x="Dataset", y="Prevalence %",
                        text_auto=".1f", color="Dataset")
        fig_pv.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_pv, use_container_width=True)

    # score distributions
    st.subheader("Score Distributions (Positive class)")
    fig_s = go.Figure()
    for i, n in enumerate(selected):
        p = all_p[n]
        if p is not None:
            fig_s.add_trace(go.Histogram(x=p[p.iloc[:, 0] == 1].iloc[:, 1],
                                          nbinsx=40, name=n, opacity=0.5,
                                          marker_color=colors[i % len(colors)]))
    fig_s.update_layout(barmode="overlay", xaxis_title="Predicted Score",
                        yaxis_title="Count", height=300)
    st.plotly_chart(fig_s, use_container_width=True)


def page_threshold_explorer():
    st.header("Threshold Explorer")
    datasets = discover_datasets()
    if not datasets:
        st.warning("No datasets found.")
        return

    sel = st.selectbox("Select dataset", list(datasets.keys()), key="thresh_ds")
    preds = load_predictions(datasets[sel]["predictions_csv"])
    if preds is None:
        st.error("No predictions found.")
        return

    true_col, pred_col = preds.columns[0], preds.columns[1]
    threshold = st.slider("Classification Threshold", 0.0, 1.0, THRESHOLD, 0.01)

    y_true = preds[true_col].values
    y_scores = preds[pred_col].values
    bm = compute_binary_metrics(y_true, (y_scores >= threshold).astype(int))

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Sensitivity", f"{bm['sens']:.4f}")
    c2.metric("Specificity", f"{bm['spec']:.4f}")
    c3.metric("PPV", f"{bm['ppv']:.4f}")
    c4.metric("NPV", f"{bm['npv']:.4f}")
    c5.metric("Accuracy", f"{bm['acc']:.4f}")
    c6.metric("F1", f"{bm['f1']:.4f}")
    st.markdown(f"TP={bm['tp']} | TN={bm['tn']} | FP={bm['fp']} | FN={bm['fn']}")

    # sweep curve
    thresholds_sweep = np.arange(0.01, 1.0, 0.01)
    sweep = []
    for t in thresholds_sweep:
        m = compute_binary_metrics(y_true, (y_scores >= t).astype(int))
        sweep.append({"Threshold": t, "Sensitivity": m["sens"], "Specificity": m["spec"],
                      "PPV": m["ppv"], "F1": m["f1"]})
    sdf = pd.DataFrame(sweep)
    fig = go.Figure()
    for col, color in [("Sensitivity", "#f72585"), ("Specificity", "#4361ee"),
                        ("PPV", "#4cc9f0"), ("F1", "#7209b7")]:
        fig.add_trace(go.Scatter(x=sdf["Threshold"], y=sdf[col], mode="lines",
                                  name=col, line=dict(color=color, width=2)))
    fig.add_vline(x=threshold, line_dash="dash", line_color="red",
                  annotation_text=f"Current={threshold}")
    fig.update_layout(xaxis_title="Threshold", yaxis_title="Value",
                      height=400, yaxis_range=[0, 1.05])
    st.plotly_chart(fig, use_container_width=True)


def page_run_predictions():
    st.header("Run New Predictions")
    st.markdown("""
    Provide a folder of ECG images and a ground truth CSV/parquet.
    Pipeline: **YOLO crop** → **Build CSV** → **LVEF predict** → **Metrics**.
    """)

    with st.form("run_form"):
        col1, col2 = st.columns(2)
        with col1:
            image_dir = st.text_input("Image folder path",
                                       placeholder="/path/to/images/")
            dataset_name = st.text_input("Dataset name",
                                          placeholder="my_experiment")
        with col2:
            gt_file = st.text_input("Ground truth file (.pq or .csv)",
                                     placeholder="/path/to/labels.csv")
            sid_pattern = st.text_input("SID regex from filename", value=r"^(\d+)_")

        st.markdown("""
        **Ground truth file** must have columns: `sid` (int, matches filename prefix) and `y_true` (0 or 1).
        """)
        submitted = st.form_submit_button("Run Pipeline", type="primary")

    if submitted:
        errors = []
        if not image_dir or not os.path.isdir(image_dir):
            errors.append(f"Image folder not found: `{image_dir}`")
        if not gt_file or not os.path.isfile(gt_file):
            errors.append(f"GT file not found: `{gt_file}`")
        if not dataset_name:
            errors.append("Provide a dataset name.")
        if errors:
            for e in errors:
                st.error(e)
            return

        out_dir = os.path.join(CFG["results_dir"], dataset_name)
        crop_dir = os.path.join(out_dir, "Cropped")
        os.makedirs(crop_dir, exist_ok=True)

        progress = st.empty()

        # load GT
        progress.info("Loading ground truth...")
        if gt_file.endswith(".pq"):
            gt = pd.read_parquet(gt_file)
        else:
            gt = pd.read_csv(gt_file)
        if "sid" not in gt.columns or "y_true" not in gt.columns:
            st.error("GT file must have `sid` and `y_true` columns.")
            return
        gt_map = dict(zip(gt["sid"], gt["y_true"]))

        # YOLO crop
        progress.info("Loading YOLO model...")
        from pipeline import load_yolo, yolo_crop_single
        import cv2
        ym, ys, yi, yd = load_yolo(CFG)

        files = sorted(f for f in os.listdir(image_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png')))
        already = set(os.listdir(crop_dir))
        todo = [f for f in files if f not in already]

        pbar = st.progress(0, text=f"Cropping {len(todo)} images...")
        no_det = 0
        for i, fname in enumerate(todo):
            img = cv2.imread(os.path.join(image_dir, fname))
            if img is None:
                continue
            crop = yolo_crop_single(img, ym, ys, yi, yd, CFG)
            if crop is None:
                no_det += 1
                continue
            cv2.imwrite(os.path.join(crop_dir, fname), crop)
            if (i + 1) % 50 == 0 or i == len(todo) - 1:
                pbar.progress((i + 1) / len(todo),
                              text=f"Cropped {i + 1}/{len(todo)} ({no_det} failed)")
        pbar.progress(1.0, text=f"Done: {len(todo) - no_det} cropped, {no_det} failed.")

        # build CSV
        progress.info("Building prediction CSV...")
        crops = sorted(os.listdir(crop_dir))
        rows = []
        for fname in crops:
            m = re.match(sid_pattern, fname)
            if not m:
                continue
            sid = int(m.group(1))
            if sid not in gt_map:
                continue
            rows.append({"NFER_PID": sid, "NFER_DTM": sid,
                         "IMAGE_PATH": os.path.join(crop_dir, fname),
                         "LABEL.1": gt_map[sid], "NFER_AGE": 50, "GENDER": "M"})
        csv_path = os.path.join(out_dir, f"{dataset_name}.csv")
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        progress.info(f"CSV: {len(rows)} rows")

        # predict
        progress.info("Running LVEF prediction...")
        cmd = [CFG["python_bin"], "predict.py",
               "--model_name", CFG["model_name"],
               "--metrics_dir", out_dir,
               "--test_file_path", csv_path,
               "--disable_val_compute"]
        result = subprocess.run(cmd, cwd=CFG["ecg_repo"],
                                capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            progress.success("Predictions complete!")
            mf = os.path.join(out_dir, "test_metrics", "metrics.json")
            if os.path.isfile(mf):
                st.json(load_metrics.__wrapped__(mf))
            st.cache_data.clear()
            st.balloons()
        else:
            progress.error(f"predict.py failed (exit {result.returncode})")
            with st.expander("stderr"):
                st.code(result.stderr[-3000:] if result.stderr else "(empty)")

    st.divider()
    st.subheader("Existing Results")
    datasets = discover_datasets()
    for name, info in datasets.items():
        m = load_metrics(info["metrics_json"])
        st.write(f"**{name}** — AUC: {parse_metric_val(m.get('PatientAuc', 0)):.4f}")


# ------------------------------------------------------------------ main
def main():
    inject_css()
    st.sidebar.title("Prediction Dashboard")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Dataset Detail", "Error Analysis",
         "Comparison", "Threshold Explorer", "Run Predictions"],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Results: `{CFG['results_dir']}`")
    st.sidebar.caption(f"Threshold: {THRESHOLD}")
    if st.sidebar.button("Clear Cache"):
        st.cache_data.clear()
        st.rerun()

    {"Overview": page_overview, "Dataset Detail": page_dataset_detail,
     "Error Analysis": page_error_analysis, "Comparison": page_comparison,
     "Threshold Explorer": page_threshold_explorer,
     "Run Predictions": page_run_predictions}[page]()


if __name__ == "__main__":
    main()
