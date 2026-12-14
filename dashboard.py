"""AstroShield planetary-defence analytics dashboard (read-only artifacts)."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard_style import PALETTE, apply_theme, plotly_layout
from dashboard_support import (
    DISPLAY_FEATURES,
    FEATURES,
    MODEL_PATHS,
    ROOT,
    artifact_exists,
    create_dashboard_spark,
    feature_influence,
    load_saved_classifier,
    read_cluster_sample,
    read_json,
    score_saved_models,
)

st.set_page_config(page_title="AstroShield | Planetary Defense Intelligence", page_icon="A", layout="wide", initial_sidebar_state="expanded")
apply_theme(st)


@st.cache_data(ttl=300, show_spinner=False)
def cached_json(relative_path: str, signature: tuple[int, int] | None):
    del signature
    return read_json(relative_path)


@st.cache_data(ttl=900, show_spinner=False)
def cached_cluster_sample(signature: tuple[int, int], sample_rows: int = 9000):
    del signature
    return read_cluster_sample(sample_rows=sample_rows)


@st.cache_resource(show_spinner=False)
def spark_session_resource(hadoop_home: str):
    """One Spark session per Streamlit server process/cache key."""
    return create_dashboard_spark(hadoop_home)


@st.cache_resource(show_spinner=False)
def saved_classifier_resource(model_name: str, hadoop_home: str, _spark):
    """Load each fitted pipeline once; underscore excludes the Spark object from hashing."""
    return load_saved_classifier(_spark, model_name)


def initialize_saved_models(hadoop_home: str):
    """Warm the cached session and per-model resources, with visible progress."""
    models = {}
    with st.status("Initializing saved Spark classifiers…", expanded=True) as status:
        try:
            st.write("Starting or reusing the local SparkSession…")
            spark = spark_session_resource(hadoop_home)
            st.write(f"Spark {spark.version} session ready; loading fitted pipelines…")
            for model_name in MODEL_PATHS:
                st.write(f"Loading or reusing {model_name}…")
                models[model_name] = saved_classifier_resource(model_name, hadoop_home, spark)
            explanations = feature_influence(models)
            st.session_state["model_initialization"] = "ready"
            st.session_state["model_initialization_error"] = None
            st.session_state["model_explanations"] = explanations
            st.session_state["model_spark_version"] = spark.version
            status.update(label="Saved models ready", state="complete", expanded=False)
        except Exception:
            status.update(label="Model initialization failed", state="error", expanded=True)
            raise
    return spark, models


def _signature(relative_path: str):
    p = ROOT / relative_path
    try:
        s = p.stat()
        return (s.st_mtime_ns, s.st_size)
    except OSError:
        return None


def data(relative_path: str):
    return cached_json(relative_path, _signature(relative_path))


def panel_title(text: str):
    st.markdown(f'<div class="panel-title">{text}</div>', unsafe_allow_html=True)


def page_header(kicker: str, title: str, subtitle: str):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def state_well(title: str, message: str, kind: str = ""):
    st.markdown(f'<div class="state-well {kind}"><strong>{title}</strong><br>{message}</div>', unsafe_allow_html=True)


def footer():
    st.markdown('<div class="footer">ASTROSHIELD&nbsp;&nbsp;|&nbsp;&nbsp;PLANETARY DEFENSE INTELLIGENCE</div>', unsafe_allow_html=True)


def show_metric_row(items):
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        column.metric(label, value, help=help_text)


def plotly_chart(fig, key: str, height: int = 320):
    fig.update_layout(**plotly_layout())
    fig.update_layout(height=height)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "responsive": True}, key=key)


def confusion_matrix_panel(name: str, matrix):
    panel_title(name)
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    st.markdown(
        "<div class='cm-grid' role='table' aria-label='Confusion matrix. Rows are actual classes and columns are predicted classes.'>"
        "<div></div><div class='cm-head'>Predicted<br>non-hazardous</div><div class='cm-head'>Predicted<br>hazardous</div>"
        f"<div class='cm-rowhead'>Actual<br>non-hazardous</div><div class='cm-cell'>{tn:,}</div><div class='cm-cell'>{fp:,}</div>"
        f"<div class='cm-rowhead'>Actual<br>hazardous</div><div class='cm-cell fn'>{fn:,}</div><div class='cm-cell tp'>{tp:,}</div>"
        "</div>", unsafe_allow_html=True,
    )
    st.caption("Rows = actual · columns = predicted · hazardous is positive. Amber = false negative; violet = true positive.")


def explainability_figure(name: str, explanation: dict):
    """Build a ranked Plotly chart directly from extracted saved-model values."""
    items = explanation["items"]
    y = [DISPLAY_FEATURES.get(item["feature"], item["feature"]) for item in items]
    if explanation["kind"] == "signed_coefficient":
        x = [item["magnitude"] for item in items]
        direction_colors = {
            "toward hazardous": PALETTE["violet"],
            "away from hazardous": PALETTE["cyan"],
            "no linear direction": PALETTE["ink-3"],
        }
        marker_colors = [direction_colors.get(item["direction"], PALETTE["sapphire"]) for item in items]
        custom = [[item["value"], item["direction"]] for item in items]
        hover = "%{y}<br>|coefficient|=%{x:.5g}<br>coefficient=%{customdata[0]:.5g}<br>%{customdata[1]}<extra></extra>"
        x_title = "Absolute coefficient magnitude (per raw feature unit)"
    else:
        x = [item["magnitude"] for item in items]
        marker_colors = PALETTE["sapphire"] if name == "Decision Tree" else PALETTE["cyan"]
        custom = [[item["magnitude"]] for item in items]
        hover = "%{y}<br>global impurity importance=%{customdata[0]:.5f}<extra></extra>"
        x_title = "Global feature importance"
    fig = go.Figure(go.Bar(
        x=x, y=y, orientation="h", marker_color=marker_colors,
        customdata=custom, hovertemplate=hover,
    ))
    fig.update_layout(
        xaxis_title=x_title, yaxis={"autorange": "reversed"},
        showlegend=False, height=300,
        margin={"l": 10, "r": 14, "t": 8, "b": 62},
    )
    return fig


def explainability_panel(explanations: dict):
    st.markdown('<div class="eyebrow">ASTEROID INTELLIGENCE / MODEL EXPLAINABILITY</div>', unsafe_allow_html=True)
    st.subheader("Learned feature signal")
    st.markdown("Global fitted-model explanations for the five inputs. These describe model structure, not a causal reason for one asteroid’s prediction.")
    cols = st.columns(3)
    model_order = ["Logistic Regression", "Decision Tree", "Random Forest"]
    for col, name in zip(cols, model_order):
        explanation = explanations.get(name, {"available": False, "items": [], "description": "No saved explanation was returned for this model."})
        with col, st.container(border=True):
            panel_title(name)
            if not explanation.get("available") or not explanation.get("items"):
                state_well("Explanation unavailable", explanation.get("description", "Saved estimator exposes no supported feature explanation."))
                continue
            items = explanation["items"]
            fig = explainability_figure(name, explanation)
            plotly_chart(fig, f"explainability-{name}", 300)
            st.caption(explanation["description"])
            if explanation["kind"] == "signed_coefficient":
                direction_rows = [
                    f"**{DISPLAY_FEATURES.get(item['feature'], item['feature'])}:** {item['direction']} · coefficient `{item['value']:.5g}`"
                    for item in items
                ]
                st.markdown("\n\n".join(direction_rows))
            else:
                top = items[0]
                st.markdown(f"Highest global importance: **{DISPLAY_FEATURES.get(top['feature'], top['feature'])}** (`{top['magnitude']:.4f}`).")
    st.caption("Logistic coefficients are scale-sensitive because the saved classification pipeline assembles raw features without standardization. Tree importance has no positive/negative direction. Neither chart is a per-observation causal attribution.")


@st.cache_data(ttl=300, show_spinner=False)
def load_all_artifacts(signature: tuple):
    del signature
    paths = {
        "audit": "outputs/reports/data_audit.json",
        "report": "outputs/reports/astroshield_report.json",
        "classification": "outputs/metrics/classification_metrics.json",
        "clustering": "outputs/metrics/clustering_metrics.json",
        "benchmark": "outputs/benchmarks/storage_benchmark.json",
        "recall": "outputs/experiments/recall_diagnostic/recall_diagnostic.json",
    }
    return {key: read_json(path) for key, path in paths.items()}


def artifacts():
    paths = ["outputs/reports/data_audit.json", "outputs/reports/astroshield_report.json", "outputs/metrics/classification_metrics.json", "outputs/metrics/clustering_metrics.json", "outputs/benchmarks/storage_benchmark.json", "outputs/experiments/recall_diagnostic/recall_diagnostic.json"]
    signature = tuple((p, _signature(p)) for p in paths)
    return load_all_artifacts(signature)


def page_mission(a):
    page_header("Historical NEO survey · Spark local[*]", "Mission Control", "A measured view of the project’s completed near-Earth-object analytics run. Values below come from saved project artifacts; no live telemetry is used.")
    audit, cleaning = a["audit"], (a["report"] or {}).get("cleaning", {})
    if not audit:
        state_well("Dataset audit unavailable", "outputs/reports/data_audit.json is missing or unreadable.")
        footer(); return
    hazards = int(audit.get("hazard_distribution", {}).get("True", 0))
    safe = int(audit.get("hazard_distribution", {}).get("False", 0))
    total = int(audit.get("raw_record_count", hazards + safe))
    prevalence = hazards / total if total else 0
    show_metric_row([
        ("Survey records", f"{total:,}", "Raw rows in the audited historical dataset."),
        ("Hazardous labels", f"{hazards:,}", "Stored is_hazardous=true labels; positive class."),
        ("Hazard prevalence", f"{prevalence:.1%}", "Hazardous labels divided by audited rows."),
        ("Repeated NEO IDs", f"{int(audit.get('repeated_neo_id_count', 0)):,}", "Unique IDs appearing on multiple observation rows."),
    ])
    left, right = st.columns([1.25, 1])
    with left, st.container(border=True):
        panel_title("Label distribution")
        fig = go.Figure(go.Bar(x=[safe, hazards], y=["Non-hazardous", "Hazardous"], orientation="h", marker_color=[PALETTE["cyan"], PALETTE["violet"]], text=[f"{safe:,}", f"{hazards:,}"], textposition="outside", hovertemplate="%{y}: %{x:,}<extra></extra>"))
        fig.update_layout(showlegend=False, xaxis_title="Recorded observations", yaxis_title=None, height=235, margin={"l": 18, "r": 35, "t": 12, "b": 35})
        plotly_chart(fig, "mission-labels", 235)
        st.caption("Hazardous is the positive class. Label prevalence is approximately 12.8%, so accuracy alone can hide missed hazardous cases.")
    with right, st.container(border=True):
        panel_title("Classifier signal · PR-AUC")
        cls = (a["classification"] or {}).get("metrics", {})
        recall = (a["recall"] or {}).get("models", {})
        names = list(cls)
        vals = [recall.get(n, {}).get("pr_auc") for n in names]
        if names and all(v is not None for v in vals):
            colors = [PALETTE["sapphire"], PALETTE["cyan"], PALETTE["violet"]]
            fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colors[:len(names)], text=[f"{v:.3f}" for v in vals], textposition="outside", hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
            fig.update_layout(showlegend=False, xaxis={"range": [0, max(vals) * 1.25], "title": "PR-AUC · hazardous positive class"}, yaxis={"autorange": "reversed"}, height=235, margin={"l": 15, "r": 35, "t": 12, "b": 35})
            plotly_chart(fig, "mission-prauc", 235)
            st.caption("Random Forest has the strongest saved PR-AUC. These are the submitted random-split baseline metrics.")
        else:
            state_well("Model metrics unavailable", "The saved classification metrics or recall diagnostic is missing.")
    with st.container(border=True):
        panel_title("Survey record & run provenance")
        report = a["report"] or {}
        execution = report.get("execution", {})
        col1, col2, col3, col4 = st.columns(4)
        col1.markdown("**Dataset**\n\n`nearest-earth-objects(1910-2024).csv`")
        col2.markdown(f"**Spark**\n\n`{execution.get('spark_version', 'Not recorded')}` · `{execution.get('spark_mode', 'Not recorded')}`")
        col3.markdown(f"**Cleaned rows**\n\n`{int(cleaning.get('after_valid_numeric_filter', 0)):,}`")
        col4.markdown(f"**Run window**\n\n`{str(execution.get('started_utc', 'Not recorded'))[:10]}`")
        st.caption("Source attribution: NASA Near-Earth Object observations curated as the local 1910–2024 CSV. Historical records only; not a live hazard-monitoring service.")
    footer()


def page_analyzer():
    page_header("Scoring workspace · saved Spark pipelines", "Asteroid Analyzer", "Score one hypothetical or user-specified observation with the three existing fitted classifiers. Model scores are classifier outputs, not calibrated collision probabilities.")
    mode = st.radio(
        "Prediction mode",
        ["Without Optimization", "With Optimization"],
        horizontal=True,
        label_visibility="collapsed",
        key="analyzer-prediction-mode",
    )
    if mode == "With Optimization":
        st.markdown('<div class="eyebrow">EXPERIMENTAL RESULTS · NOT LIVE PREDICTIONS</div>', unsafe_allow_html=True)
        st.subheader("Optimization techniques")
        techniques = st.columns(4)
        technique_details = [
            ("Class weighting", "Weight classes inversely to their frequency."),
            ("Random oversampling", "Duplicate minority-class training samples."),
            ("Random undersampling", "Reduce majority-class training samples."),
            ("Validation-based threshold", "Choose the threshold using validation F1."),
        ]
        for column, (title, description) in zip(techniques, technique_details):
            with column, st.container(border=True):
                panel_title(title)
                st.markdown(description)

        st.markdown('<div class="eyebrow">BEST EXPERIMENTAL RESULTS</div>', unsafe_allow_html=True)
        highlights = st.columns(3)
        highlights[0].metric("Highest recall", "98.72%", help="Random Forest · random undersampling")
        highlights[1].metric("Highest PR-AUC", "0.5064", help="Random Forest · random oversampling")
        highlights[2].metric("Highest F1", "0.5077", help="Decision Tree · random oversampling")
        st.caption(
            "Higher recall catches more hazardous cases, but usually flags more non-hazardous cases and lowers precision; "
            "the highest-recall result had 33.66% precision."
        )
        st.caption("Precomputed evaluation results only. Optimized models are not connected, so this mode does not score observations.")
        footer()
        return

    ready = st.session_state.get("model_initialization") == "ready"
    init_error = st.session_state.get("model_initialization_error")
    if ready:
        st.success(f"MODEL STATUS: READY · Spark {st.session_state.get('model_spark_version', 'session reused')} · 3 fitted pipelines cached")
    elif init_error:
        state_well("Model initialization failed", init_error, "error")
        st.warning("Initialization can be retried. Successfully cached models and the SparkSession are reused; a model that failed to load is retried.")
    else:
        st.info("MODEL STATUS: NOT INITIALIZED · Initialize once before submitting predictions.")
    init_label = "RETRY MODEL INITIALIZATION" if init_error else ("MODELS READY · REUSE CACHED MODELS" if ready else "INITIALIZE MODELS")
    if st.button(init_label, type="primary", key="initialize-saved-models", help="Creates or reuses one SparkSession and loads the three saved pipelines into Streamlit's resource cache."):
        try:
            with st.spinner("Preparing cached Spark session and saved classifiers…"):
                initialize_saved_models(os.environ.get("HADOOP_HOME", ""))
            st.success("All three saved models are initialized and cached. Predictions will reuse these resources.")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            st.session_state["model_initialization"] = "error"
            st.session_state["model_initialization_error"] = message
            st.error("Model initialization failed. No model was retrained. Correct the runtime issue and retry.")
            state_well("Initialization details", message, "error")
    demo = st.toggle("Demo mode · illustrative example values", value=False, help="Applies a labelled example observation; it is not a live NASA object or an alert.")
    demo_values = {"absolute_magnitude": 22.0, "estimated_diameter_min": 0.12, "estimated_diameter_max": 0.27, "relative_velocity": 48_000.0, "miss_distance": 36_000_000.0}
    if demo and not st.session_state.get("_demo_applied", False):
        for key, value in demo_values.items(): st.session_state[f"input_{key}"] = value
        st.session_state["_demo_applied"] = True
    if not demo: st.session_state["_demo_applied"] = False
    if demo: st.info("DEMO MODE: values below are an illustrative input example, not a real-time object or collision alert.")
    with st.form("asteroid-analyzer-form"):
        c1, c2, c3 = st.columns(3)
        magnitude = c1.number_input("Absolute magnitude (H)", min_value=-10.0, max_value=50.0, value=20.0, step=0.1, key="input_absolute_magnitude", help="Lower absolute magnitude usually corresponds to a brighter/larger object; model association is not causal evidence.")
        dmin = c2.number_input("Minimum estimated diameter (km)", min_value=0.0, max_value=100.0, value=0.1, step=0.01, format="%.4f", key="input_estimated_diameter_min")
        dmax = c3.number_input("Maximum estimated diameter (km)", min_value=0.0, max_value=100.0, value=0.2, step=0.01, format="%.4f", key="input_estimated_diameter_max")
        c4, c5 = st.columns(2)
        velocity = c4.number_input("Relative velocity (km/h)", min_value=0.0, max_value=1_000_000.0, value=45_000.0, step=100.0, key="input_relative_velocity")
        distance = c5.number_input("Miss distance (km)", min_value=0.0, max_value=1_000_000_000.0, value=35_000_000.0, step=100_000.0, key="input_miss_distance")
        submitted = st.form_submit_button("ANALYZE OBSERVATION", type="primary", use_container_width=True)
    if submitted:
        if dmin > dmax:
            st.error("Minimum estimated diameter must not exceed maximum estimated diameter.")
        elif st.session_state.get("model_initialization") != "ready":
            st.error("Initialize the saved classifiers above before analyzing an observation.")
        else:
            hadoop_home = os.environ.get("HADOOP_HOME", "")
            try:
                with st.spinner("Scoring with the initialized classifiers…"):
                    spark = spark_session_resource(hadoop_home)
                    models = {name: saved_classifier_resource(name, hadoop_home, spark) for name in MODEL_PATHS}
                    row = dict(zip(FEATURES, [magnitude, dmin, dmax, velocity, distance]))
                    scored = score_saved_models(spark, models, row)
                st.session_state["analyzer_result"] = {"scores": scored, "input": row}
            except Exception as exc:
                st.session_state.pop("analyzer_result", None)
                msg = f"{type(exc).__name__}: {exc}"
                st.error("Saved-model scoring is unavailable in this session.")
                state_well("Model load or scoring failed", msg + " Check that the model artifacts are present and that this Spark/Windows session has the matching Hadoop 3.4.1 native support configured.", "error")
    result = st.session_state.get("analyzer_result")
    if result:
        st.divider()
        panel_title("Classifier comparison · hazardous is positive")
        cols = st.columns(3)
        ordered = [n for n in MODEL_PATHS if n in result["scores"]]
        for col, name in zip(cols, ordered):
            pred = result["scores"][name]
            hazardous = pred["prediction"] == 1
            with col, st.container(border=True):
                st.markdown(f"### {name}")
                st.markdown(f"**Prediction:** <span style='color:{PALETTE['violet'] if hazardous else PALETTE['cyan']}'>{'HAZARDOUS' if hazardous else 'NON-HAZARDOUS'}</span>", unsafe_allow_html=True)
                score = pred.get("hazardous_score")
                if score is not None:
                    st.metric("Hazardous-class model score", f"{score:.1%}", help="Probability-vector output from this fitted classifier. It is not scientifically calibrated collision risk.")
                else:
                    st.caption("This model did not expose a class score for the returned prediction.")
        st.caption("Scores describe model output for the provided features; they are not calibrated real-world impact probabilities.")
        explanations = st.session_state.get("model_explanations", {})
        if explanations:
            explainability_panel(explanations)
    else:
        state_well("Ready for a local model score", "The dashboard will load the saved pipelines only after ANALYZE is pressed. No model is retrained.")
    footer()


def page_analysis(a):
    page_header("Model evaluation · saved baseline", "Analysis Workspace", "Submitted random-split model metrics and confusion matrices, with PR-AUC from the separate recall diagnostic where available.")
    cls = a["classification"]
    if not cls:
        state_well("Classification results unavailable", "outputs/metrics/classification_metrics.json is missing or unreadable.")
        footer(); return
    metrics = cls.get("metrics", {})
    pr = (a["recall"] or {}).get("models", {})
    rows = []
    for name, item in metrics.items():
        rows.append({"Model": name, "Accuracy": item.get("accuracy"), "Precision": item.get("precision"), "Recall": item.get("recall"), "F1": item.get("f1"), "ROC-AUC": item.get("roc_auc"), "PR-AUC": pr.get(name, {}).get("pr_auc")})
    with st.container(border=True):
        panel_title("Model comparison · hazardous is positive")
        st.dataframe(pd.DataFrame(rows).style.format({k: "{:.4f}" for k in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]}), hide_index=True, use_container_width=True)
    cols = st.columns(3)
    for col, (name, matrix) in zip(cols, cls.get("confusion_matrices", {}).items()):
        with col, st.container(border=True):
            confusion_matrix_panel(name, matrix)
    with st.container(border=True):
        panel_title("Precision vs recall · submitted default thresholds")
        if rows and all(r["Precision"] is not None and r["Recall"] is not None for r in rows):
            fig = go.Figure()
            series_colors = [PALETTE["sapphire"], PALETTE["cyan"], PALETTE["violet"]]
            for color, row in zip(series_colors, rows):
                fig.add_trace(go.Scatter(x=[row["Recall"]], y=[row["Precision"]], mode="markers+text", name=row["Model"], text=[row["Model"]], textposition="top center", marker={"size": 13, "color": color}, hovertemplate="%{text}<br>Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>"))
            fig.update_layout(xaxis={"title": "Recall"}, yaxis={"title": "Precision", "range": [0, 1]}, height=330)
            plotly_chart(fig, "precision-recall-baseline", 330)
        st.caption("The positive class is hazardous. Class imbalance is substantial; high accuracy does not imply strong hazardous-case recall. Random Forest leads the saved models in PR-AUC.")
    footer()


def page_threshold(a):
    page_header("Exploratory diagnostic · saved score aggregates", "Threshold Calibration Lab", "Explore previously calculated test-split threshold aggregates. Row-level scores are not persisted, so only the thresholds actually evaluated in the diagnostic are available.")
    diag = a["recall"]
    if not diag or not diag.get("models"):
        state_well("Threshold calibration unavailable", "No saved diagnostic score aggregates were found. The project did not persist row-level prediction scores; this view will not fabricate them.")
        footer(); return
    st.warning("Exploratory results only: these aggregates were calculated on the reconstructed original test split. Do not choose a final threshold from this test-set view; validate any candidate on separate validation data.")
    names = list(diag["models"])
    model_name = st.selectbox("Classifier", names, key="threshold-model")
    rows = diag["models"][model_name].get("thresholds", [])
    available = sorted({float(r["threshold"]) for r in rows})
    if not available:
        state_well("Threshold aggregates unavailable", f"No threshold rows are saved for {model_name}.")
        footer(); return
    threshold = st.select_slider("Exploratory threshold", options=available, value=min(available, key=lambda x: abs(x - 0.2)), format_func=lambda x: f"{x:.2f}", help="Only thresholds present in the saved diagnostic can be selected.")
    current = next(r for r in rows if float(r["threshold"]) == float(threshold))
    with st.container(border=True):
        panel_title(f"{model_name} · threshold {threshold:.2f} · hazardous is positive")
        show_metric_row([( "Precision", f"{current['precision']:.3f}", "Share of predicted hazardous rows that are labeled hazardous."), ("Recall", f"{current['recall']:.3f}", "Share of labeled hazardous rows found by the model."), ("F1", f"{current['f1']:.3f}", "Harmonic mean of precision and recall."), ("Predicted hazardous", f"{int(current['predicted_hazardous']):,}", "Rows classified hazardous at this exploratory threshold.")])
        st.caption(f"Confusion matrix [[TN, FP], [FN, TP]]: {current['confusion_matrix']}")
    with st.container(border=True):
        panel_title("Saved threshold trade-off")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[r["threshold"] for r in rows], y=[r["precision"] for r in rows], mode="lines+markers", name="Precision", line={"color": PALETTE["sapphire"]}))
        fig.add_trace(go.Scatter(x=[r["threshold"] for r in rows], y=[r["recall"] for r in rows], mode="lines+markers", name="Recall", line={"color": PALETTE["violet"]}))
        fig.add_trace(go.Scatter(x=[r["threshold"] for r in rows], y=[r["f1"] for r in rows], mode="lines+markers", name="F1", line={"color": PALETTE["cyan"]}))
        fig.update_layout(xaxis={"title": "Threshold", "autorange": "reversed"}, yaxis={"title": "Score", "range": [0, 1]}, height=350)
        plotly_chart(fig, "threshold-tradeoff", 350)
        st.caption("Lowering the threshold generally increases recall and the number of hazardous predictions while reducing precision. No continuous interpolation is shown because per-row scores are not saved.")
    footer()


def page_clusters(a):
    page_header("Unsupervised analysis · K-Means k=3", "Cluster Explorer", "Inspect existing K-Means outputs. Cluster IDs are data-driven groupings, not official astronomical or physical asteroid classes.")
    clusters = a["clustering"]
    profiles = (clusters or {}).get("profiles", [])
    if not profiles:
        state_well("Cluster profiles unavailable", "outputs/metrics/clustering_metrics.json contains no saved profiles.")
        footer(); return
    show_metric_row([("Clusters", str(clusters.get("k", 3)), "Existing fitted K-Means result."), ("Silhouette", f"{clusters.get('silhouette', float('nan')):.3f}", "Saved cluster-separation metric."), ("Assigned observations", f"{sum(int(p['population']) for p in profiles):,}", "Population summed from saved cluster profiles."), ("Random seed", str(clusters.get("seed", "—")), "Seed recorded with the original K-Means run.")])
    prof = pd.DataFrame(profiles).sort_values("prediction")
    features = [("average_absolute_magnitude", "Absolute magnitude", "mag"), ("average_relative_velocity", "Relative velocity", "km/h"), ("average_miss_distance", "Miss distance", "km")]
    zrows = []
    for key, label, _unit in features:
        vals = [float(x) for x in prof[key]]
        mean = sum(vals) / len(vals)
        variance = sum((x - mean) ** 2 for x in vals) / len(vals)
        sd = variance ** 0.5
        zrows.append([((x - mean) / sd if sd else 0.0) for x in vals])
    with st.container(border=True):
        panel_title("Cluster profiles · normalized means for visual comparison")
        fig = go.Figure(go.Heatmap(z=zrows, x=[f"Cluster {int(x)}" for x in prof["prediction"]], y=[f[1] for f in features], colorscale=[[0, PALETTE["sapphire"]], [0.5, "#01082B"], [1, PALETTE["violet"]]], zmid=0, text=[[f"{z:.2f}" for z in row] for row in zrows], texttemplate="%{text}", colorbar={"title": "z-score"}, hovertemplate="%{y}<br>%{x}<br>z=%{z:.2f}<extra></extra>"))
        fig.update_layout(height=265, margin={"l": 10, "r": 20, "t": 10, "b": 30})
        plotly_chart(fig, "cluster-zscores", 265)
        st.caption("Z-scores are calculated across the three saved cluster means for each feature, so incompatible physical units can be compared. They are a visualization aid, not model input values.")
    left, right = st.columns([1.15, 1])
    with left, st.container(border=True):
        panel_title("Raw cluster means")
        raw = pd.DataFrame([{"Cluster": f"Cluster {int(r['prediction'])}", "Population": int(r["population"]), "Absolute magnitude (mag)": r["average_absolute_magnitude"], "Relative velocity (km/h)": r["average_relative_velocity"], "Miss distance (km)": r["average_miss_distance"]} for r in profiles])
        st.dataframe(raw.style.format({"Absolute magnitude (mag)": "{:.3f}", "Relative velocity (km/h)": "{:,.1f}", "Miss distance (km)": "{:,.0f}"}), hide_index=True, use_container_width=True)
    with right, st.container(border=True):
        panel_title("Population by cluster")
        fig = go.Figure(go.Bar(x=[f"Cluster {int(x)}" for x in prof["prediction"]], y=prof["population"], marker_color=[PALETTE["sapphire"], PALETTE["cyan"], PALETTE["violet"]], text=[f"{int(x):,}" for x in prof["population"]], textposition="outside"))
        fig.update_layout(showlegend=False, yaxis_title="Observations", height=290, margin={"l": 20, "r": 20, "t": 16, "b": 30})
        plotly_chart(fig, "cluster-populations", 290)
    with st.container(border=True):
        panel_title("Existing assignment sample · interactive feature view")
        folder = ROOT / "outputs" / "models" / "cluster_assignments_csv"
        signature = (folder.stat().st_mtime_ns, sum(p.stat().st_size for p in folder.glob("part-*.csv"))) if folder.exists() else (0, 0)
        sample = cached_cluster_sample(signature)
        if sample.empty:
            state_well("Assignment visualization unavailable", "The saved cluster assignment CSV parts are missing or lack the required feature columns.")
        else:
            option_map = {DISPLAY_FEATURES["absolute_magnitude"]: "absolute_magnitude", DISPLAY_FEATURES["relative_velocity"]: "relative_velocity", DISPLAY_FEATURES["miss_distance"]: "miss_distance"}
            xcol, ycol = st.columns(2)
            x_label = xcol.selectbox("X feature", list(option_map), index=0, key="cluster-x")
            y_label = ycol.selectbox("Y feature", list(option_map), index=1, key="cluster-y")
            xfield, yfield = option_map[x_label], option_map[y_label]
            if xfield == yfield:
                st.info("Choose two different features to view their relationship.")
            else:
                fig = go.Figure()
                palette = [PALETTE["sapphire"], PALETTE["cyan"], PALETTE["violet"]]
                for i, cluster_id in enumerate(sorted(sample["prediction"].unique())):
                    chunk = sample[sample["prediction"] == cluster_id]
                    fig.add_trace(go.Scattergl(x=chunk[xfield], y=chunk[yfield], mode="markers", name=f"Cluster {cluster_id}", marker={"size": 4, "opacity": .52, "color": palette[i % len(palette)]}, hovertemplate=f"{x_label}: %{{x:,.3g}}<br>{y_label}: %{{y:,.3g}}<extra>Cluster {cluster_id}</extra>"))
                fig.update_layout(xaxis_title=x_label, yaxis_title=y_label, height=390)
                plotly_chart(fig, "cluster-feature-scatter", 390)
                st.caption(f"Deterministic visual sample of {len(sample):,} rows from saved assignments; cluster labels are statistical groupings only.")
    footer()


def page_quality(a):
    page_header("Data quality · saved run ledger", "Data Quality", "Audit the historical dataset, cleaning results, storage benchmark, and recorded pipeline stage outcomes.")
    audit, report, bench = a["audit"], a["report"] or {}, a["benchmark"]
    cleaning = report.get("cleaning", {})
    if audit:
        show_metric_row([("Raw records", f"{audit.get('raw_record_count', 0):,}", "Rows in the input CSV."), ("Exact duplicates", f"{audit.get('exact_duplicate_rows', 0):,}", "Rows removed by exact full-row deduplication."), ("Invalid numeric rows", f"{cleaning.get('invalid_numeric_rows_removed', 0):,}", "Rows removed by required numeric validation."), ("Unique NEO IDs", f"{audit.get('distinct_neo_id_count', 0):,}", "Distinct asteroid identifiers in audit.")])
        with st.container(border=True):
            panel_title("Missing and invalid values")
            missing, invalid = audit.get("missing_values", {}), audit.get("invalid_numeric_values", {})
            table = pd.DataFrame([{"Column": col, "Missing values": missing.get(col, 0), "Invalid numeric values": invalid.get(col, 0)} for col in missing])
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.caption("Missing and invalid numeric counts can refer to the same rows; they are not added together as unique records.")
    else:
        state_well("Audit unavailable", "outputs/reports/data_audit.json is missing or unreadable.")
    left, right = st.columns(2)
    with left, st.container(border=True):
        panel_title("CSV vs Parquet benchmark · saved run")
        if bench:
            size_mb = [bench.get("csv_bytes", 0) / 1e6, bench.get("parquet_bytes", 0) / 1e6]
            fig = go.Figure(go.Bar(x=["CSV", "Parquet"], y=size_mb, marker_color=[PALETTE["sapphire"], PALETTE["cyan"]], text=[f"{x:.2f} MB" for x in size_mb], textposition="outside"))
            fig.update_layout(showlegend=False, yaxis_title="Stored size (MB)", height=255, margin={"l": 20, "r": 20, "t": 12, "b": 25})
            plotly_chart(fig, "storage-size", 255)
            st.markdown(f"- Compression ratio (CSV ÷ Parquet): **{bench.get('compression_ratio_csv_to_parquet', 0):.2f}×**\n- Write time: CSV **{bench.get('csv_write_seconds', 0):.3f}s**, Parquet **{bench.get('parquet_write_seconds', 0):.3f}s**\n- Read time: CSV **{bench.get('csv_read_seconds', 0):.3f}s**, Parquet **{bench.get('parquet_read_seconds', 0):.3f}s**\n- Codec: `{bench.get('parquet_codec', 'not recorded')}`")
            st.caption("These are the saved benchmark measurements, not a benchmark rerun by this dashboard.")
        else:
            state_well("Benchmark unavailable", "outputs/benchmarks/storage_benchmark.json is missing or unreadable.")
    with right, st.container(border=True):
        panel_title("Pipeline stage ledger")
        failures, warnings = report.get("stage_failures", {}), report.get("stage_warnings", {})
        artifacts = [
            ("Dataset audit", "outputs/reports/data_audit.json"),
            ("Classification metrics", "outputs/metrics/classification_metrics.json"),
            ("Regression metrics", "outputs/metrics/regression_metrics.json"),
            ("Clustering profiles", "outputs/metrics/clustering_metrics.json"),
            ("Storage benchmark", "outputs/benchmarks/storage_benchmark.json"),
            ("Submitted report", "outputs/reports/astroshield_report.json"),
        ]
        for label, path in artifacts:
            exists = artifact_exists(path)
            st.markdown(f"<span class='{'status-ok' if exists else 'status-partial'}'>{'●' if exists else '○'}</span> **{label}** · <span class='mono'>{'available' if exists else 'missing'} · {path}</span>", unsafe_allow_html=True)
        if failures:
            with st.expander("Recorded stage failures", expanded=True):
                for stage, message in failures.items(): st.error(f"{stage}: {message}")
        if warnings:
            with st.expander("Recorded stage warnings"):
                st.json(warnings)
        if not failures and not warnings:
            st.caption("The submitted report records no stage failures or warnings for this run.")
    with st.container(border=True):
        panel_title("Processing provenance")
        execution = report.get("execution", {})
        st.markdown(f"- Spark version: `{execution.get('spark_version', 'Not recorded')}`\n- Execution mode: `{execution.get('spark_mode', 'Not recorded')}`\n- Local parallelism: `{execution.get('parallelism', 'Not recorded')}`\n- Dataset: `{report.get('dataset', {}).get('path', 'Not recorded')}`\n- Source: [NASA NEO dataset, Hugging Face curated copy](https://huggingface.co/datasets/IvanSher/NASA_Nearest_Earth_Objects_1910-2024)")
        st.caption("The dashboard reads saved artifacts only. It does not fetch remote data, rerun Spark stages, or emit live collision alerts.")
    footer()


def main():
    a = artifacts()
    with st.sidebar:
        st.markdown("<div class='eyebrow'>AstroShield</div><div style='font:600 1.2rem Fraunces;color:#F3F5F9'>Planetary Defense<br>Intelligence</div>", unsafe_allow_html=True)
        st.markdown("\n")
        page = st.radio("Navigation", ["Mission Control", "Asteroid Analyzer", "Analysis Workspace", "Cluster Explorer", "Data Quality", "Threshold Calibration Lab"], label_visibility="collapsed")
        st.divider()
        st.caption("HISTORICAL SURVEY · LOCAL SPARK RUN")
        st.caption("No live telemetry")
    if page == "Mission Control": page_mission(a)
    elif page == "Asteroid Analyzer": page_analyzer()
    elif page == "Analysis Workspace": page_analysis(a)
    elif page == "Cluster Explorer": page_clusters(a)
    elif page == "Data Quality": page_quality(a)
    else: page_threshold(a)


if __name__ == "__main__":
    main()
