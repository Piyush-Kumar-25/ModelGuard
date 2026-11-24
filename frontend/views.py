"""Workspace pages for ingestion, training and the reliability report."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from design import (BLUE, LAVENDER, LEMON, MINT, MODULES, PALETTE, PEACH, ROSE, bar, badge, chart,
                    hero, human, metric_name, metrics, model_name, percent, section, show_metric_table,
                    template_card, title, value)
from workspace import create_form, flash, go, wine_data


def overview(work, report):
    hero()
    a, b, c = st.columns([1.1, 1.2, 2])
    with a:
        if st.button("Start an audit", type="primary", width="stretch", disabled=work.busy):
            go("DataDoctor")
    with b:
        if st.button("Load Wine demo", width="stretch", disabled=work.busy):
            reference, _ = wine_data()
            work.create("Wine cultivar · demo", demo=True)
            d = work.upload_dataset("wine-reference.csv", reference.to_csv(index=False).encode("utf-8"))
            work.configure({"dataset_id": d["id"], "target_column": "cultivar", "task": "classification",
                            "record_id_column": "record_id", "primary_metric": "macro_f1",
                            "feature_availability_confirmed": True, "max_trials": 5,
                            "minimum_monitoring_labels": 25})
            flash("Wine reference data loaded. Start the audit, then train a model in Model Bench.")
            go("DataDoctor")
    with c:
        if work.pid:
            st.caption("The demo opens a separate project; it won’t change this one.")
        else:
            st.caption("Use your own labelled CSV, or try the built-in demo on real data.")
    section("Workspace status", "LIVE PROJECT EVIDENCE")
    data = work.current_data(report)
    incumbent = report.get("selected_incumbent") or {}
    rel = report.get("reliability") or {}
    evidence = rel.get("evidence_coverage") or {}
    metrics([
        ("Reference rows", f"{data['rows']:,}" if data else "—", "Uploaded dataset", PEACH),
        ("Selected model", model_name(incumbent.get("name")), "Frozen incumbent", MINT),
        ("Evidence reviewed", f"{evidence['evaluated']} / {evidence['applicable']}" if evidence else "—",
         "Reliability dimensions", LAVENDER),
        ("Production stability", (rel.get("production_stability") or {}).get("status", "Not evaluated"),
         "Latest independent batch", ROSE),
    ])
    section("The workbench", "EXPLORE BY TASK")
    groups = [list(MODULES)[:4], list(MODULES)[4:]]
    for group in groups:
        for col, name in zip(st.columns(4), group):
            with col:
                template_card(name)
                if st.button(f"Open {name}", key=f"tile-{name}", width="stretch"):
                    go(name)


def dataset_setup(work, report):
    title("DataDoctor")
    if not work.pid:
        st.subheader("Create a project to get started")
        create_form(work, key="data_create")
        return
    data = work.current_data(report)
    if not data:
        with st.form("reference_upload"):
            csv = st.file_uploader("Reference dataset (CSV)", type="csv", help="Provide a UTF-8 CSV with the actual target values.")
            uploaded = st.form_submit_button("Upload reference dataset", type="primary", disabled=work.busy)
        if uploaded:
            if not csv:
                st.warning("Choose a CSV first.")
            else:
                work.upload_dataset(csv.name, csv.getvalue())
                st.rerun()
        return
    did = data["dataset_id"]
    configured = work.state.get("config") or (report.get("target_and_task") if report.get("dataset_profile", {}).get("dataset_id") == did else None)
    observed_model = (report.get("selected_incumbent") or {}).get("id")
    locked = bool(observed_model and configured)
    schema = data.get("inferred_schema") or {}
    metrics([
        ("Rows", f"{data['rows']:,}", "Reference records", PEACH),
        ("Columns", len(schema), "Including target and IDs", BLUE),
        ("Target", (configured or {}).get("target_column", "Not confirmed"), "Ground-truth column", MINT),
    ])
    if not locked:
        opened = not configured
        with st.expander("Confirm the target and set up training", expanded=opened):
            suggestions = work.get(f"/datasets/{did}/target-suggestions")["suggestions"]
            names = [r["column"] for r in suggestions]
            cfg = configured or {}
            default_target = cfg.get("target_column")
            col, side = st.columns(2)
            target = col.selectbox("Target column", names, index=names.index(default_target) if default_target in names else 0,
                                   key=f"t-{did}", help="The first option is the backend suggestion. Confirm or choose a different target.")
            rest = [name for name in names if name != target]
            inferred = next(r["suggested_task"] for r in suggestions if r["column"] == target)
            tasks = ["auto", "classification", "regression"]
            default_task = cfg.get("task") or "auto"
            task = side.selectbox("Task", tasks, index=tasks.index(default_task), key=f"task-{did}",
                                  format_func=lambda t: f"Auto · suggests {inferred}" if t == "auto" else human(t))
            task_used = inferred if task == "auto" else task
            allowed = (["macro_f1", "pr_auc", "roc_auc", "weighted_f1", "accuracy", "log_loss"]
                       if task_used == "classification" else ["rmse", "mae", "r2", "median_absolute_error"])
            with st.form(f"config-{did}-{target}-{task}"):
                c1, c2, c3 = st.columns(3)
                def optional(col, label, key):
                    vals = ["—", *rest]
                    current = cfg.get(key)
                    return col.selectbox(label, vals, index=vals.index(current) if current in vals else 0)
                rec = optional(c1, "Stable record ID", "record_id_column")
                time_col = optional(c2, "Time column", "time_column")
                group = optional(c3, "Group column", "group_column")
                c1, c2, c3 = st.columns(3)
                default_metric = cfg.get("primary_metric")
                primary = c1.selectbox("Selection metric", allowed, index=allowed.index(default_metric) if default_metric in allowed else 0,
                                       format_func=metric_name)
                trials = c2.number_input("Training trials", 1, 64, int(cfg.get("max_trials", 16)), 1)
                seed = c3.number_input("Random seed", 0, 2**31-1, int(cfg.get("random_seed", 42)), 1)
                exclude = st.multiselect("Exclude features", rest, [x for x in cfg.get("excluded_features", []) if x in rest])
                availability = st.checkbox("I checked that these features are available at prediction time.",
                                           value=cfg.get("feature_availability_confirmed", False))
                confirmed = st.form_submit_button("Confirm configuration", type="primary", disabled=work.busy)
            if confirmed:
                work.configure({"dataset_id": did, "target_column": target, "task": task, "primary_metric": primary,
                                "record_id_column": None if rec == "—" else rec, "time_column": None if time_col == "—" else time_col,
                                "group_column": None if group == "—" else group, "max_trials": int(trials), "random_seed": int(seed),
                                "excluded_features": exclude, "feature_availability_confirmed": availability})
                flash("Configuration saved. The reference file is unchanged.")
                st.rerun()
    else:
        st.caption("This model version’s configuration is frozen. Create a separate project to audit another dataset.")
    if configured:
        a, b = st.columns([1, 1])
        if a.button("Run data audit", type="primary", disabled=work.busy, width="stretch"):
            work.start_job("/audit")
        if b.button("Go to Model Bench", disabled=work.busy, width="stretch"):
            go("Model Bench")
    audit = report.get("data_doctor") if configured else None
    if isinstance(audit, list):
        audit = audit[-1] if audit else None
    if audit:
        section("Audit findings", "OBSERVED & HEURISTIC CHECKS")
        records = audit.get("findings", [])
        level = st.selectbox("Filter by status", ["All", *sorted({f["status"] for f in records})], key="mg_find_filter")
        for entry in records:
            if level != "All" and entry["status"] != level:
                continue
            with st.expander(f"{entry['check_name']} · {entry['status']}"):
                st.html(badge(entry["status"]))
                st.write(entry.get("recommendation", ""))
                st.caption(entry.get("limitations", ""))
                st.json(entry, expanded=False)
    with st.expander("Reference schema"):
        st.dataframe(pd.DataFrame([{"Column": k, "Type": v["kind"], "Missing": percent(v.get("missing_fraction")),
                                    "Unique values": v.get("unique")} for k, v in schema.items()]),
                     width="stretch", hide_index=True)


def model_bench(work, report):
    title("Model Bench")
    if not report.get("target_and_task") and not work.state.get("config"):
        st.info("Confirm the target in DataDoctor first.")
        return
    incumbent = work.incumbent()
    if not incumbent:
        if not report.get("data_doctor"):
            st.warning("Run DataDoctor first to review possible quality or leakage problems.")
            if st.button("Open DataDoctor for audit"):
                go("DataDoctor")
        st.caption("Background training compares candidates on validation data and checks the selected model on the held-out test set.")
        if st.button("Train models", type="primary", disabled=work.busy or not report.get("data_doctor")):
            work.start_job("/models/train")
        return
    meta = incumbent.get("details") or {}
    candidates = meta.get("candidates") or (meta.get("search") or {}).get("candidates") or []
    chosen = meta.get("selected") or (meta.get("search") or {}).get("selected") or {}
    task = report.get("target_and_task") or {}
    primary = task.get("primary_metric", "macro_f1")
    final = incumbent.get("metrics") or {}
    manifest = (meta.get("evaluation") or {}).get("manifest") or {}
    metrics([
        ("Selected model", model_name(incumbent.get("selected_model")), f"Version {incumbent.get('version', '—')}", MINT),
        (metric_name(primary), value(final.get(primary)), "Held-out test", BLUE),
        ("Test rows", len(manifest.get("test", [])), "Excluded from selection", LAVENDER),
    ])
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        section("Candidate comparison", f"VALIDATION / {metric_name(primary)}")
        best = {}
        for record in candidates:
            if record.get("status") == "completed":
                name = record["model"]
                if name not in best or record["utility"] > best[name]["utility"]:
                    best[name] = record
        rows = [{"Model": model_name(k), "Validation score": v["validation_metrics"].get(primary)}
                for k, v in best.items() if isinstance(v["validation_metrics"].get(primary), (float, int))]
        if rows:
            bar(pd.DataFrame(rows), x="Validation score", y="Model", color="Model", horizontal=True)
        else:
            st.info("No validation candidate table is available for this version.")
    with c2:
        section("Model composition", "FROZEN WEIGHTS")
        members = chosen.get("members") or []
        weights = chosen.get("weights") or []
        if members and weights:
            composition = pd.DataFrame({"Model": [model_name(n) for n in members], "Weight": weights})
            fig = px.pie(composition, names="Model", values="Weight", hole=.63, color_discrete_sequence=PALETTE)
            fig.update_traces(textinfo="percent")
            chart(fig)
        else:
            st.info("No ensemble metadata is available for this model.")
    with st.expander("Held-out test metrics", expanded=True):
        show_metric_table(final)
        cm, order = final.get("confusion_matrix"), final.get("class_order")
        if cm and order:
            axis = [str(c) for c in order]
            fig = px.imshow(cm, x=axis, y=axis, labels={"x": "Prediction", "y": "Actual", "color": "Rows"},
                            text_auto=True, color_continuous_scale=["#f1faef", "#127754"], aspect="auto")
            chart(fig, height=330)
    with st.expander("Candidate trials and skip reasons"):
        if candidates:
            st.dataframe(pd.DataFrame([{"Model": model_name(r["model"]), "Status": r["status"],
                                        "Trial": r.get("trial"), "Reason": r.get("reason", "")}
                                       for r in candidates]), width="stretch", hide_index=True)
    if st.button("Open reliability report", type="primary"):
        go("Reports & exports")


def reports(work, project_report):
    title("Reports & exports")
    if not project_report:
        st.info("Confirm a reference dataset in DataDoctor to see a reliability report.")
        return
    models = [m for m in work.models() if m["status"] != "legacy"]
    incumbent = work.incumbent()
    m = None
    if models:
        by_id = {m["id"]: m for m in models}
        chosen = st.selectbox("Report version", list(by_id), index=list(by_id).index(incumbent["id"]) if incumbent else 0,
                              format_func=lambda mid: f"v{by_id[mid]['version']} · {model_name(by_id[mid]['selected_model'])} · {human(by_id[mid]['status'])}")
        m = by_id[chosen]
    current = project_report if not m or incumbent and m["id"] == incumbent["id"] else work.get(f"/models/{m['id']}/report")
    rel = current["reliability"]
    coverage = rel.get("evidence_coverage", {})
    metrics([
        ("Pre-deployment readiness", rel["pre_deployment_readiness"]["status"], "Offline assessment", MINT),
        ("Production stability", rel["production_stability"]["status"], "Monitoring assessment", ROSE),
        ("Evidence reviewed", f'{coverage.get("evaluated", 0)} / {coverage.get("applicable", 7)}',
         "No synthetic overall score", LAVENDER),
    ])
    section("Reliability dimensions", "EVIDENCE, NOT A SINGLE SCORE")
    col1, col2 = st.columns(2, gap="medium")
    for i, dim in enumerate(rel["dimensions"]):
        with (col1 if i % 2 == 0 else col2):
            with st.expander(dim["dimension"]):
                st.html(badge(dim["status"]))
                st.caption(dim.get("decision_rule", ""))
                if dim.get("evidence") not in (None, [], {}):
                    st.json(dim["evidence"], expanded=False)
    section("Recommended actions", "PRIORITIZED BY THE BACKEND")
    for category, entries in current.get("prioritized_recommendations", {}).items():
        if entries:
            with st.expander(f"{category} · {len(entries)}", expanded=category == "Immediate"):
                for item in entries:
                    st.write((item.get("dimension", "") + ": " if item.get("dimension") else "") + item["recommendation"])
    if not m:
        st.info("Train a model to enable model-card and bundle downloads.")
        return
    _, card = work.feature_schema(m)
    base = f"/models/{m['id']}"
    section("Download or predict", f"MODEL VERSION {m['version']}")
    docs, scoring = st.tabs(["Reports and model bundle", "CSV inference"])
    with docs:
        left, right, bundle_col = st.columns(3)
        left.download_button("Download report", data=json.dumps(current, indent=2),
                             file_name=f"modelguard-report-v{m['version']}.json", mime="application/json", on_click="ignore")
        right.download_button("Download model card", data=json.dumps(card, indent=2),
                              file_name=f"modelguard-card-v{m['version']}.json", mime="application/json", on_click="ignore")
        stored = work.state["downloads"].get(m["id"])
        eligible = card.get("deployment_export_allowed", False)
        if stored and eligible:
            payload, name = stored
            bundle_col.download_button("Download model bundle", data=payload, file_name=name or "modelguard-bundle.zip",
                                       mime="application/zip", on_click="ignore", type="primary")
        elif bundle_col.button("Prepare model bundle", disabled=not eligible, type="primary"):
            with st.spinner("Building the deployment bundle…"):
                work.state["downloads"][m["id"]] = work.api.get(work.base + base + "/export", binary=True)
            st.rerun()
        if not eligible:
            st.info("This model can be evaluated but cannot be exported for deployment in its current lifecycle state.")
    with scoring:
        csv = st.file_uploader("CSV for prediction", type="csv", key=f"predict-{m['id']}")
        if st.button("Generate predictions", disabled=not csv, key=f"submit-predict-{m['id']}"):
            try:
                frame = pd.read_csv(csv, nrows=10001)
            except (ValueError, OSError) as exc:
                st.error(f"Could not read that CSV: {exc}")
                return
            if frame.empty or len(frame) > 10000:
                st.warning("Provide 1 to 10,000 input rows.")
                return
            result = work.api.post(work.base + base + "/predict", {"records": json.loads(frame.to_json(orient="records"))})
            output = pd.DataFrame({"Prediction": result["predictions"]})
            for name, scores in zip(result.get("class_order", []), zip(*result.get("probabilities", []))):
                output[f"Probability · {name}"] = scores
            st.dataframe(output, width="stretch", hide_index=True)
            st.download_button("Download predictions", data=output.to_csv(index=False),
                               mime="text/csv", file_name="modelguard-predictions.csv", on_click="ignore")
    with st.expander("Reproducibility and limits"):
        st.json(current["reproducibility"])
        for item in current.get("limitations", []):
            st.caption(item)
