"""Remaining reliability modules, all backed by the real API."""
import json
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st

from design import (BLUE, LAVENDER, LEMON, MINT, MODEL_LABELS, PEACH, ROSE, badge, bar, chart,
                    human, metric_name, metrics, model_name, percent, section, show_metric_table, title, value)
from workspace import flash, wine_data


def needs_model(work):
    model = work.incumbent()
    if not model:
        st.info("Train an incumbent model in Model Bench to unlock this tool.")
    return model


def modelshield(work, report):
    title("ModelShield")
    model = needs_model(work)
    if not model:
        return
    with st.form("shield_form"):
        x, y, z = st.columns(3)
        minimum = x.number_input("Minimum rows per region", 10, 100000, 10)
        support = y.slider("Minimum support (%)", 1, 50, 5)
        depth = z.slider("Tree depth", 1, 5, 3)
        run = st.form_submit_button("Find failure regions", type="primary", disabled=work.busy)
    st.caption("Rules are discovered on validation data and checked only once on held-out test data for this model.")
    if run:
        work.start_job("/modelshield/analyze", {"min_samples": int(minimum), "min_support": support / 100,
                                                "max_depth": depth, "bootstrap_iterations": 150})
    analyses = report.get("modelshield") or []
    if not analyses:
        return
    out = analyses[-1]
    regions = out.get("failure_regions") or []
    metrics([("Result", out.get("status", "—"), "Held-out confirmation", LAVENDER),
             ("Discovered regions", len(regions), "Validation partition", BLUE),
             ("Confirmed regions", sum(bool(r.get("confirmed")) for r in regions), "Test partition", MINT)])
    if not regions:
        st.info(out.get("unavailable_reason") or "No supported failure regions were found.")
    for i, region in enumerate(regions, 1):
        with st.expander(f"Region {i} · {region.get('status', 'Not evaluated')}", expanded=i == 1):
            st.code(region["rule"], language=None)
            a, b = region.get("discovery") or {}, region.get("confirmation") or {}
            st.caption(f"Rows in discovery: {a.get('sample_count', 0)} · Rows in confirmation: {b.get('sample_count', 0)}")
            show_metric_table(a.get("metrics"), b.get("metrics") or {})
            if b.get("drop_ci"):
                st.caption(f"Bootstrap interval for absolute error increase: {b['drop_ci'][0]:.3f} to {b['drop_ci'][1]:.3f}.")


SCENARIOS = {
    "missingness": "Inject missing values", "numeric_shift": "Shift a numeric feature",
    "noise": "Add numeric noise", "numeric_scaling": "Scale a numeric feature",
    "extreme_values": "Inject extreme values", "categorical_shift": "Shift category proportions",
    "class_prevalence": "Shift class prevalence", "input_corruption": "Corrupt an input",
    "combined": "Combine multiple scenarios",
}


def json_field(label, initial, key, expected):
    raw = st.text_area(label, json.dumps(initial, indent=2), key=key, height=115)
    try:
        result = json.loads(raw)
        if not isinstance(result, expected):
            raise ValueError()
    except ValueError:
        st.caption(f"Enter a valid JSON {'object' if expected is dict else 'array'}.")
        return None
    return result


def datatwin(work, report):
    title("DataTwin")
    model = needs_model(work)
    if not model:
        return
    schema, card = work.feature_schema(model)
    choices = {k: v for k, v in SCENARIOS.items()
               if k != "class_prevalence" or card["task"] == "classification"}
    kind = st.selectbox("Scenario", list(choices), format_func=choices.get)
    numeric = [f for f, v in schema.items() if v.get("kind") == "numeric"]
    categorical = [f for f in schema if f not in numeric]
    features = (numeric if kind in {"numeric_shift", "noise", "numeric_scaling", "extreme_values"} else
                categorical if kind == "categorical_shift" else list(schema))
    feature, params = None, {}
    left, right = st.columns(2)
    if kind not in {"class_prevalence", "combined"}:
        feature = left.selectbox("Feature to change", features, index=0 if features else None)
    default_magnitude = .15 if kind in {"missingness", "input_corruption"} else .5
    magnitude = right.slider("Magnitude", 0.0, 1.0 if kind in {
        "missingness", "categorical_shift", "class_prevalence", "input_corruption"} else 4.0,
        default_magnitude, .05, key=f"twin-magnitude-{kind}")
    if kind in {"numeric_shift", "extreme_values"}:
        params["direction"] = left.selectbox("Direction", ["increase", "decrease"])
    if kind == "numeric_shift":
        params["units"] = right.selectbox("Units", ["standard_deviations", "absolute"], format_func=human)
    if kind == "numeric_scaling":
        params["factor"] = left.number_input("Scale factor", 0.0, 6.0, 1.2, .1)
    if kind == "extreme_values":
        params["fraction"] = right.slider("Fraction affected", 0.0, 1.0, .1, .05)
    valid = bool(feature) or kind in {"class_prevalence", "combined"}
    if kind in {"categorical_shift", "class_prevalence"}:
        keys = ((schema.get(feature, {}).get("categories") or [])[:8] if kind == "categorical_shift"
                else card.get("class_order") or [])
        distribution = json_field("Desired proportions (JSON, must sum to 1)",
                                  {str(k): 1 / len(keys) for k in keys}, f"dist-{kind}-{feature}", dict)
        params["distribution"] = distribution
        valid = valid and bool(distribution)
    if kind == "combined":
        specs = json_field("Scenario definitions (JSON)", [
            {"type": "missingness", "magnitude": .15, "feature": next(iter(schema), None)}
        ], "combined-specs", list)
        params["scenarios"] = specs
        valid = bool(specs) and all(isinstance(item, dict) for item in specs)
    labels = st.checkbox("Use reference labels for comparative metrics", value=True,
                        disabled=kind == "class_prevalence")
    sweep = st.checkbox("Compare three intensity levels (0, 0.5, 1)", value=True)
    if st.button("Run simulation", type="primary", disabled=work.busy or not valid):
        work.start_job("/datatwin/simulate", {"scenarios": [{"type": kind, "feature": feature,
                      "magnitude": magnitude, "parameters": params}], "include_labels": labels or kind == "class_prevalence",
                      "intensities": [0, .5, 1] if sweep else [1]})
    st.caption("A simulation measures sensitivity to the chosen change. It does not forecast future ground truth.")
    outputs = report.get("datatwin") or []
    if not outputs:
        return
    index = st.selectbox("Simulation run", list(range(len(outputs))), index=len(outputs)-1,
                         format_func=lambda i: f"Run {i+1} · {outputs[i].get('generated_at', '')[:19].replace('T', ' ')}")
    results = outputs[index]["results"]
    section("Scenario comparison", "FROZEN MODEL / VALIDATION DATA")
    points = pd.DataFrame([{"Intensity": r["scenario_definition"].get("intensity", 1),
                            "Relative primary metric drop": r.get("relative_primary_drop")} for r in results])
    measured = points.dropna()
    if not measured.empty:
        fig = px.line(measured, x="Intensity", y="Relative primary metric drop", markers=True,
                      color_discrete_sequence=["#2869b5"])
        fig.update_yaxes(tickformat=".0%")
        chart(fig)
    for r in results:
        scenario = r["scenario_definition"]
        with st.expander(f"{human(scenario['type'])} · intensity {scenario.get('intensity', 1):g} · {r['status']}"):
            st.caption(r["label"])
            if r.get("baseline_performance") is not None:
                show_metric_table(r["baseline_performance"], r["performance_metrics"])
            st.json({"prediction_comparison": r["prediction_comparison"], "changed_features": r["changed_features"]},
                    expanded=False)


EXPERIMENTS = {
    "increased_missingness": "Stress · Increased missingness", "added_noise": "Stress · Added noise",
    "distribution_shift": "Stress · Distribution shift", "extreme_values": "Stress · Extreme values",
    "input_corruption": "Stress · Input corruption", "unavailable_features": "Stress · Unavailable inputs",
    "feature_removal": "Challenger · Remove features", "subgroup_reweighting": "Challenger · Reweight a region",
    "subgroup_oversampling": "Challenger · Oversample a region", "class_weighting": "Challenger · Class weights",
    "reduced_training_size": "Challenger · Reduce training rows", "increased_class_imbalance": "Challenger · Increase imbalance",
    "threshold_adjustment": "Challenger · Adjust decision threshold",
    "probability_recalibration": "Challenger · Recalibrate probabilities",
    "alternative_model": "Challenger · One model family", "alternative_ensemble": "Challenger · Candidate subset",
    "additional_labelled_data": "Challenger · Add labelled data", "model_retraining": "Challenger · Retrain with Auto",
}


def experimentlab(work, report):
    title("ExperimentLab")
    model = needs_model(work)
    if not model:
        return
    schema, card = work.feature_schema(model)
    task_class = card.get("task") == "classification"
    choices = [k for k in EXPERIMENTS
               if task_class or k not in {"class_weighting", "increased_class_imbalance", "probability_recalibration", "threshold_adjustment"}]
    if len(card.get("class_order") or []) != 2 and "threshold_adjustment" in choices:
        choices.remove("threshold_adjustment")
    kind = st.selectbox("Experiment type", choices, format_func=EXPERIMENTS.get)
    params, valid = {}, True
    if EXPERIMENTS[kind].startswith("Stress"):
        numeric = kind in {"added_noise", "distribution_shift", "extreme_values"}
        candidates = [c for c, v in schema.items() if not numeric or v["kind"] == "numeric"]
        c1, c2 = st.columns(2)
        params["feature"] = c1.selectbox("Input feature", candidates, index=0 if candidates else None)
        valid = bool(params["feature"])
        if kind != "unavailable_features":
            top = 1.0 if kind in {"increased_missingness", "input_corruption"} else 4.0
            params["magnitude"] = c2.slider("Magnitude", 0.0, top, .2, .05, key=f"exp-mag-{kind}")
        if kind == "distribution_shift":
            params["direction"] = c1.selectbox("Shift direction", ["increase", "decrease"])
        if kind == "extreme_values":
            params["fraction"] = c1.slider("Fraction affected", 0.0, 1.0, .1, .05)
    elif kind == "feature_removal":
        params["features"] = st.multiselect("Features to remove", list(schema))
        valid = 0 < len(params["features"]) < len(schema)
    elif kind in {"subgroup_reweighting", "subgroup_oversampling"}:
        regions = {r["region_id"]: r["rule"] for a in report.get("modelshield", []) for r in a["failure_regions"]}
        params["region_id"] = st.selectbox("ModelShield region", list(regions), index=0 if regions else None, format_func=regions.get)
        params["factor"] = st.slider("Weight multiplier", 1.0, 10.0, 2.0, .5)
        valid = bool(params["region_id"])
        if not valid:
            st.caption("Find a failure region in ModelShield first.")
    elif kind == "class_weighting":
        st.caption("With no manual weights, the backend uses inverse class frequency.")
        if st.checkbox("Set custom weights"):
            params["weights"] = json_field("Class weights (JSON)", {str(k): 1 for k in card["class_order"]}, "cls_weights", dict)
            valid = params["weights"] is not None
    elif kind in {"reduced_training_size", "increased_class_imbalance"}:
        params["fraction"] = st.slider("Fraction retained", .1, 1.0, .7, .05)
        if kind == "increased_class_imbalance":
            params["class"] = st.selectbox("Class to downsample", card["class_order"])
    elif kind == "threshold_adjustment":
        params["threshold"] = st.slider("Decision threshold", .01, .99, .5, .01)
    elif kind == "probability_recalibration":
        params["method"] = st.selectbox("Calibration method", ["isotonic", "sigmoid"])
    elif kind == "alternative_model":
        params["models"] = [st.selectbox("Model family", list(MODEL_LABELS), format_func=MODEL_LABELS.get)]
    elif kind in {"alternative_ensemble", "model_retraining"}:
        members = st.multiselect("Limit candidate families", list(MODEL_LABELS), format_func=MODEL_LABELS.get, max_selections=4)
        if members:
            params["models"] = members
        valid = kind == "model_retraining" or len(members) >= 2
    elif kind == "additional_labelled_data":
        batches = {b["id"]: b for b in work.get("/monitoring/batches").get("batches", [])
                   if b.get("label_availability") in {"confirmed", "partial"}}
        params["dataset_id"] = st.selectbox("Labelled batch", list(batches), index=0 if batches else None,
                                            format_func=lambda k: f"{batches[k]['original_name']} · {k[:8]}")
        valid = bool(params["dataset_id"])
        if not valid:
            st.caption("Upload and confirm labels for a batch in DriftWatch first.")
    if st.button("Run experiment", type="primary", disabled=work.busy or not valid):
        work.start_job("/experiments", {"experiment_type": kind, "parameters": params, "random_seed": 42})
    section("Experiment history", "SCOPED TO THE INCUMBENT VERSION")
    for entry in reversed(report.get("experimentlab", [])):
        out = entry["result"]
        with st.expander(f"{human(entry['type'])} · {entry['id'][:8]}"):
            for result in out.get("results", []):
                st.html(badge(result["status"]))
                show_metric_table(result.get("baseline_performance"), result.get("performance_metrics"))
            comparison = out.get("comparison") or {}
            if comparison:
                st.caption("Validation comparison on the same records")
                show_metric_table(comparison.get("before"), comparison.get("after") or {})
                st.caption(comparison.get("adoption_recommendation", ""))
    section("Challenger lifecycle", "NO AUTOMATIC PROMOTION")
    challengers = {m["id"]: m for m in work.models() if m.get("parent_id")}
    if not challengers:
        st.caption("No challenger models yet.")
        return
    mid = st.selectbox("Challenger version", list(challengers),
                       format_func=lambda k: f"v{challengers[k]['version']} · {model_name(challengers[k]['selected_model'])} · {human(challengers[k]['status'])}")
    m = challengers[mid]
    d = m.get("details") or {}
    if d.get("final_comparison"):
        with st.expander("Final holdout comparison"):
            final = d["final_comparison"]
            show_metric_table(final.get("before"), final.get("after") or {})
    status = m["status"]
    actions = []
    if status == "experimental":
        actions.append("approve" if d.get("finalized") else "finalize")
        actions.append("reject")
    elif status == "approved_candidate":
        actions = ["promote", "reject"]
    if actions:
        with st.form(f"lifecycle-{mid}"):
            action = st.selectbox("Lifecycle action", actions, format_func=human)
            st.caption("Finalizing uses the one holdout comparison allowed for this reference dataset. Promotion changes the active model.")
            checked = st.checkbox("I understand and want to apply this action.")
            clicked = st.form_submit_button("Apply lifecycle action", disabled=work.busy)
        if clicked and checked:
            work.api.post(work.base + f"/models/{mid}/lifecycle", {"action": action})
            work.invalidate()
            flash(f"Challenger action applied: {action}.")
            st.rerun()
        if clicked and not checked:
            st.warning("Confirm the action before applying it.")


def driftwatch(work, report):
    title("DriftWatch")
    incumbent = needs_model(work)
    if not incumbent:
        return
    models = {m["id"]: m for m in work.models() if m["status"] in {"incumbent", "superseded", "approved_candidate"}}
    mid = st.selectbox("Model version to monitor", list(models), index=list(models).index(incumbent["id"]),
                       format_func=lambda k: f"v{models[k]['version']} · {model_name(models[k]['selected_model'])}")
    _, card = work.feature_schema(models[mid])
    with st.form(f"batch-upload-{mid}"):
        file = st.file_uploader("Production batch (CSV)", type="csv", help="New input records; labels can be confirmed later.")
        a, b = st.columns(2)
        date = a.text_input("Batch timestamp (optional, ISO 8601)", placeholder="2026-11-18T09:00:00Z")
        rid = b.text_input("Stable record ID (optional override)", placeholder="Use model configuration")
        submitted = st.form_submit_button("Upload production batch", type="primary", disabled=work.busy)
    if (submitted and file) or (work.state.get("demo") and st.button("Use held-out Wine batch", disabled=work.busy)):
        if submitted and file:
            fname, payload = file.name, file.getvalue()
        else:
            _, held_out = wine_data()
            fname, payload = "wine-monitoring.csv", held_out.to_csv(index=False).encode()
            date = datetime.now(timezone.utc).isoformat()
        result = work.api.upload(work.base + "/monitoring/batches", fname, payload,
                                 model_id=mid, batch_timestamp=date.strip(), record_id_column=rid.strip())
        work.state["preferred_batch"] = result["id"]
        work.invalidate()
        flash("Identical batch already existed; reused it." if result["duplicate_upload"] else "Batch uploaded. Check schema and run drift analysis.")
        st.rerun()
    if submitted and not file:
        st.warning("Choose a production CSV first.")
    batches = {b["id"]: b for b in work.get("/monitoring/batches").get("batches", []) if b.get("model_id") == mid}
    if not batches:
        st.info("Upload an independent batch to start monitoring this model.")
        return
    ids = list(reversed(batches))
    preferred = work.state.get("preferred_batch")
    aid = st.selectbox("Batch to inspect", ids, index=ids.index(preferred) if preferred in ids else 0,
                       key=f"current-batch-{mid}-{len(ids)}",
                       format_func=lambda k: f"{batches[k]['original_name']} · {batches[k]['batch_timestamp'][:10]} · {k[:8]}")
    batch = batches[aid]
    current = batch.get("schema_compatibility") or {}
    saved = batch.get("mapping") or {}
    base = f"/monitoring/batches/{aid}"
    metrics([("Schema", current.get("status", "—"), "Compared before preprocessing", BLUE),
             ("Batch rows", batch.get("rows", "—"), "Immutable upload", ROSE),
             ("Labels", human(batch["label_availability"]), "Confirmed labels required for performance metrics", LEMON)])
    with st.expander("Review schema and confirm columns", expanded=current.get("status") == "Incompatible"):
        st.json(current, expanded=False)
        expected = batch.get("target_column") or card.get("target")
        source_summary = work.get(f"/datasets/{aid}/summary")
        original_columns = source_summary["columns"]
        with st.form(f"map-{aid}"):
            features = {}
            for dest in card.get("feature_columns", []):
                if dest in original_columns:
                    continue
                options = ["—", *[c for c in original_columns if c not in card["feature_columns"] and c not in {expected, batch.get("record_id_column")}]]
                old = next((src for src, dst in saved.get("features", {}).items() if dst == dest), None)
                src = st.selectbox(f"Input for {dest}", options, index=options.index(old) if old in options else 0)
                if src != "—":
                    features[src] = dest
            label_options = ["—", *[c for c in original_columns if c not in card.get("feature_columns", [])
                                    and c != batch.get("record_id_column") and not c.lower().startswith(("predict", "probability"))]]
            target = st.selectbox("Ground-truth column", label_options,
                                 index=label_options.index(expected) if expected in label_options else 0)
            confirm = st.checkbox("Confirm that this column contains actual outcomes.")
            mapping = st.form_submit_button("Save schema mapping", disabled=work.busy)
        if mapping:
            if confirm and target == "—":
                st.warning("Select the actual outcome column.")
            else:
                work.api.post(work.base + base + "/mapping", {"feature_mapping": features, "confirm_labels": confirm,
                                                               "target_column": target if confirm else None})
                work.invalidate()
                flash("Batch mapping updated. Rerun drift analysis to refresh the evidence.")
                st.rerun()
    with st.expander("Attach delayed labels"):
        with st.form(f"labels-{aid}"):
            label_csv = st.file_uploader("Labels CSV", type="csv")
            target_override = st.text_input("Label column name (optional)", placeholder=batch.get("target_column") or "")
            upload = st.form_submit_button("Merge labels", disabled=work.busy or not batch.get("record_id_column"))
        if not batch.get("record_id_column"):
            st.caption("A stable record ID must be set at batch upload to merge delayed labels.")
        if upload:
            if not label_csv:
                st.warning("Choose a labels CSV first.")
            else:
                result = work.api.upload(work.base + base + "/labels", label_csv.name, label_csv.getvalue(),
                                         target_column=target_override.strip())
                work.invalidate()
                flash(f"Added {result['new_labels']} labels; {result['total_labelled_records']} records now labelled.")
                st.rerun()
    if st.button("Run drift analysis", type="primary", disabled=work.busy):
        work.start_job(base + "/analyze")
    history = work.get("/monitoring/history", params={"model_id": mid}).get("batches", [])
    analysis = next((d for d in history if d["batch_id"] == aid), None)
    if not analysis:
        return
    section("Batch evidence", "RAW DATA / PREDICTIONS / CONFIRMED LABELS")
    if analysis.get("analysis_stale"):
        st.warning("Labels or mappings changed after this analysis. Rerun it before relying on the findings.")
    rec = analysis.get("recommendation") or {}
    st.info(f"{rec.get('action', 'Review')} — {rec.get('reason', '')}")
    raw = analysis.get("raw_feature_drift") or {}
    rows = [{"Feature": feature, "Practical": bool(r.get("practically_significant")),
             "Statistical": bool(r.get("statistically_significant")), "PSI": r.get("psi"),
             "JS distance": r.get("js_distance"), "Missingness delta": r.get("missingness_change")}
            for feature, r in raw.items()]
    if rows:
        st.dataframe(pd.DataFrame(rows).sort_values("Practical", ascending=False), width="stretch", hide_index=True)
    distribution = analysis.get("prediction_distributions") or {}
    if distribution and all(isinstance(v, float) for v in distribution.get("reference", {}).values()):
        data = pd.DataFrame([{"Class": k, "Share": v, "Source": human(label)}
                             for label, counts in distribution.items() for k, v in counts.items()])
        if not data.empty:
            fig = px.bar(data, x="Class", y="Share", color="Source", barmode="group",
                         color_discrete_sequence=["#3172bd", "#a64175"])
            fig.update_yaxes(tickformat=".0%")
            chart(fig)
    perf = analysis.get("performance")
    if perf:
        with st.expander(f"Measured performance · {perf['label_count']} confirmed labels"):
            show_metric_table(perf["reference_metrics"], perf["production_metrics"])
    else:
        st.caption("No confirmed outcomes: performance cannot be evaluated for this batch.")
