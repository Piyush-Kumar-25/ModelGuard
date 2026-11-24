"""Visual vocabulary and shared result renderers."""
from html import escape
import math

import pandas as pd
import plotly.express as px
import streamlit as st

MINT, PEACH, LAVENDER, BLUE, LEMON, ROSE = "#b7f285", "#ffd3aa", "#e4dbff", "#c9e8fc", "#f9eb9b", "#ffdaeb"
PALETTE = ["#0d7e61", "#a14cc1", "#da6a33", "#367ed0", "#977118", "#c24576"]
MODULES = {
    "DataDoctor": ("01", PEACH, "Audit the reference dataset", "Inspect quality, leakage warnings, and target setup before training.", "data"),
    "Model Bench": ("02", MINT, "Train and compare candidates", "Compare validation results, then review the frozen model’s held-out metrics.", "bench"),
    "ModelShield": ("03", LAVENDER, "Inspect failure regions", "Find slices with elevated error and check whether the evidence holds on test data.", "shield"),
    "DataTwin": ("04", BLUE, "Simulate changed inputs", "Perturb validation inputs while keeping the selected model frozen.", "twin"),
    "ExperimentLab": ("05", LEMON, "Test proposed improvements", "Run stress checks or compare a separate challenger before approval.", "lab"),
    "DriftWatch": ("06", ROSE, "Monitor incoming batches", "Compare new inputs, predictions, and confirmed outcomes with reference evidence.", "drift"),
    "Reports & exports": ("07", MINT, "Review and export evidence", "Read the seven reliability dimensions and download an eligible deployment bundle.", "report"),
}
ICONS = {
    "data": '<ellipse cx="12" cy="5" rx="7" ry="3"/><path d="M5 5v14c0 4 14 4 14 0V5M5 12c0 4 14 4 14 0"/>',
    "bench": '<path d="M4 20h16M7 17v-6m5 6V4m5 13V8"/>',
    "shield": '<path d="M12 2 4 6v5c0 6 4 9 8 11 4-2 8-5 8-11V6z"/><path d="m8 12 3 3 5-6"/>',
    "twin": '<rect x="4" y="4" width="11" height="11" rx="2"/><path d="M10 19h8a2 2 0 0 0 2-2V9"/>',
    "lab": '<path d="M9 3h6m-5 0v7L5 18a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-8V3M8 15h8"/>',
    "drift": '<path d="M3 17h18M3 17l5-6 4 2 7-7m-4 0h4v4"/>',
    "report": '<path d="M5 3h10l4 4v14H5zm10 0v5h4M8 12h8m-8 4h6"/>',
}
MODEL_LABELS = {
    "linear": "Linear / logistic", "decision_tree": "Decision tree", "random_forest": "Random forest",
    "extra_trees": "Extra Trees", "hist_gradient_boosting": "Histogram gradient boosting",
    "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost",
}
METRIC_LABELS = {"macro_f1": "Macro F1", "weighted_f1": "Weighted F1", "f1": "F1",
                 "pr_auc": "PR-AUC (average precision)", "roc_auc": "ROC-AUC", "accuracy": "Accuracy",
                 "log_loss": "Log loss", "brier_score": "Brier score", "rmse": "RMSE", "mae": "MAE",
                 "r2": "R²", "median_absolute_error": "Median absolute error", "ece": "Calibration error"}


def icon(name):
    return f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">{ICONS[name]}</svg>'


def human(s):
    return str(s).replace("_", " ").capitalize()


def model_name(name):
    return " + ".join(MODEL_LABELS.get(n, human(n)) for n in str(name).split("+")) if name else "Not trained"


def metric_name(key):
    return METRIC_LABELS.get(key, human(key))


def value(v, digits=3):
    return f"{v:.{digits}f}" if isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) else "—"


def percent(v):
    return f"{v:.1%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def badge(status):
    s = str(status or "Not evaluated")
    lower = s.lower()
    cls = ("good" if lower in {"pass", "completed", "compatible", "incumbent", "confirmed"} else
           "bad" if lower in {"critical", "incompatible", "failed", "rejected"} else
           "warn" if lower in {"monitor", "needs attention", "compatible with warnings", "partial"} else "info")
    return f'<span class="mg-status {cls}">{escape(s)}</span>'


def title(name):
    no, tint, summary, help_text, _ = MODULES[name]
    st.html(f'<div class="mg-page-title" style="--tint:{tint}"><div class="mg-kicker">WORKSPACE / {no} / {escape(name)}</div>'
            f'<h1>{escape(summary)}</h1><p>{escape(help_text)}</p></div>')


def topbar(page, online):
    cls = "" if online else " off"
    st.html(f'<div class="mg-top"><div class="mg-path">ModelGuard <span aria-hidden="true">/</span><b>{escape(page)}</b></div>'
            f'<div class="mg-connection{cls}"><span class="mg-dot"></span>{"API ONLINE" if online else "API OFFLINE"}</div></div>')


def metric(label, content, sub="", accent=MINT):
    st.html(f'<div class="mg-metric" style="--accent:{accent}"><div class="mg-label">{escape(str(label))}</div>'
            f'<div class="mg-value">{escape(str(content))}</div><div class="mg-sub">{escape(str(sub))}</div></div>')


def metrics(items):
    for col, item in zip(st.columns(len(items)), items):
        with col:
            metric(*item)


def template_card(name):
    no, tint, summary, _, symbol = MODULES[name]
    st.html(f'<article class="mg-module" style="background:{tint}"><div class="mg-module-top">'
            f'<span class="mg-icon">{icon(symbol)}</span><span class="mg-serial">/{no}</span></div>'
            f'<h3>{escape(name)}</h3><p>{escape(summary)}</p></article>')


def section(title_text, label):
    st.html(f'<div class="mg-section-head"><h2>{escape(title_text)}</h2><span>{escape(label)}</span></div>')


def show_metric_table(before, after=None):
    before, after = before or {}, after if after is not None else None
    rows = []
    for key in dict.fromkeys([*before, *(after or {})]):
        a, b = before.get(key), (after or {}).get(key)
        if key in {"class_order", "positive_class", "confusion_matrix"} or not any(
                isinstance(v, (int, float, dict)) and not isinstance(v, bool) for v in (a, b)):
            continue
        row = {"Metric": metric_name(key), "Value" if after is None else "Reference": value(a)}
        if after is not None:
            row["Compared"] = value(b)
            row["Change"] = f"{b-a:+.3f}" if isinstance(a, (int, float)) and isinstance(b, (int, float)) else "—"
        if isinstance(a, dict) or isinstance(b, dict):
            row["Unavailable reason"] = next((v.get("reason") for v in (a, b) if isinstance(v, dict)), "")
        rows.append(row)
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.caption("No measured metrics are available.")


def chart(fig, *, height=285):
    fig.update_layout(height=height, margin=dict(l=15, r=18, t=24, b=15),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      font=dict(color="#1e3b31", size=12, family="Arial, sans-serif"),
                      legend=dict(orientation="h", y=1.12, title_text=""))
    fig.update_xaxes(showgrid=True, gridcolor="#edf0eb")
    fig.update_yaxes(showgrid=True, gridcolor="#edf0eb")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})


def bar(frame, *, x, y, color=None, horizontal=False, height=275):
    if frame.empty:
        return
    fig = px.bar(frame, x=x, y=y, color=color, orientation="h" if horizontal else "v",
                 color_discrete_sequence=PALETTE, text_auto=".3g")
    fig.update_traces(marker_line_width=0)
    chart(fig, height=height)


def hero():
    st.html("""
<div class="mg-hero">
 <div class="mg-hero-copy">
  <div class="mg-kicker">MODEL RELIABILITY WORKBENCH</div>
  <h1>Know where your<br>model <span>breaks.</span></h1>
  <p>Audit training data, test model weaknesses, and track what changes after deployment.</p>
 </div>
 <div class="mg-hero-art" aria-hidden="true">
  <svg class="mg-radar" viewBox="0 0 420 302" fill="none">
   <defs>
    <pattern id="mg-grid" width="18" height="18" patternUnits="userSpaceOnUse"><path d="M18 0H0v18" stroke="#a5d7a4" stroke-opacity=".10"/></pattern>
    <radialGradient id="mg-fade"><stop offset="0" stop-color="#173d2b"/><stop offset="1" stop-color="#112f28"/></radialGradient>
    <linearGradient id="mg-beam" x1="207" y1="151" x2="303" y2="70" gradientUnits="userSpaceOnUse"><stop stop-color="#c4fa94" stop-opacity=".68"/><stop offset="1" stop-color="#c4fa94" stop-opacity=".03"/></linearGradient>
   </defs>
   <rect x="10" y="16" width="394" height="270" rx="9" fill="url(#mg-fade)" stroke="#96c296" stroke-opacity=".25"/>
   <rect x="10" y="16" width="394" height="270" rx="9" fill="url(#mg-grid)"/>
   <g stroke="#9fc89b" stroke-opacity=".36">
    <circle cx="207" cy="151" r="105"/><circle cx="207" cy="151" r="79"/>
    <circle cx="207" cy="151" r="54"/><circle cx="207" cy="151" r="28"/>
    <path d="M72 151h270M207 27v248M123 67l168 168M123 235 291 67" stroke-dasharray="3 6"/>
   </g>
   <g class="mg-sweep">
    <path d="M207 151 207 46a105 105 0 0 1 95 60Z" fill="url(#mg-beam)" opacity=".8"/>
    <path d="m207 151 95-45" stroke="#d1ff9f" stroke-opacity=".75"/>
   </g>
   <g stroke="#d2ff9c">
    <circle cx="207" cy="151" r="5" fill="#d2ff9c"/><circle cx="207" cy="151" r="11" stroke-opacity=".46"/>
    <circle class="mg-signal" cx="158" cy="91" r="11" stroke="#fcd78e"/><circle cx="158" cy="91" r="4" fill="#fcd78e" stroke="none"/>
    <circle class="mg-signal delay" cx="270" cy="186" r="11" stroke="#dacaef"/><circle cx="270" cy="186" r="4" fill="#dacaef" stroke="none"/>
    <circle cx="181" cy="218" r="4" fill="#9fdbff" stroke="none"/>
    <circle cx="251" cy="70" r="3" fill="#fbc5a5" stroke="none"/>
   </g>
   <path d="m158 91-23-23H74m196 118 24 24h63" stroke="#dbece1" stroke-opacity=".46"/>
   <text x="26" y="38" fill="#b4d2bf" font-family="monospace" font-size="9" letter-spacing="1.2">SIGNAL MAP / ILLUSTRATION</text>
   <text x="26" y="265" fill="#b4d2bf" font-family="monospace" font-size="10" letter-spacing="1">DETECT  /  COMPARE  /  MONITOR</text>
   <path d="M359 37h28m-14-7v14" stroke="#d2ff9c" stroke-opacity=".5"/>
  </svg>
 </div>
</div>
""")
