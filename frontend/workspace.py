"""Per-browser workspace state plus FastAPI job orchestration."""
import os
from pathlib import Path
from uuid import UUID

import pandas as pd
import streamlit as st

from api import API, APIError
from design import badge, human

BASE = os.getenv("MODELGUARD_API_URL", "http://127.0.0.1:8000")
TERMINAL = {"completed", "failed", "cancelled", "timed_out", "interrupted"}
JOB_NAMES = {"audit": "DataDoctor audit", "model_training": "Model training", "modelshield": "ModelShield analysis",
             "datatwin": "DataTwin simulation", "experiment": "ExperimentLab run", "drift": "DriftWatch analysis"}


@st.cache_data(ttl=8, show_spinner=False)
def api_online(base):
    try:
        return API(base).get("/health").get("status") == "ok"
    except APIError:
        return False


def uuid_or_none(value):
    try:
        return str(UUID(value))
    except (ValueError, TypeError, AttributeError):
        return None


@st.cache_data(show_spinner=False)
def wine_data():
    names = ["alcohol", "malic_acid", "ash", "ash_alkalinity", "magnesium", "phenols",
             "flavonoids", "nonflavonoid_phenols", "proanthocyanins", "color_intensity", "hue",
             "dilution_ratio", "proline", "cultivar"]
    data = pd.read_csv(Path(__file__).parent / "assets" / "wine_data.csv", skiprows=1, names=names)
    data.insert(0, "record_id", data.index + 1)
    data["cultivar"] = data["cultivar"].map(lambda v: f"Cultivar {int(v)+1}")
    monitor = data.groupby("cultivar", group_keys=False).sample(frac=.25, random_state=21)
    return data.drop(index=monitor.index).sort_index(), monitor.sort_index()


class Work:
    def __init__(self):
        self.api = API(BASE)
        if "mg_work" not in st.session_state:
            project = uuid_or_none(st.query_params.get("project"))
            self.state = {"pid": project, "name": "Resumed project" if project else "",
                          "did": uuid_or_none(st.query_params.get("dataset")),
                          "data": None, "config": None, "job": None, "cache": {}, "downloads": {}}
            st.session_state.mg_work = self.state
            job_id = uuid_or_none(st.query_params.get("job"))
            if project and job_id:
                try:
                    job = self.api.get(f"/jobs/{job_id}")
                    if job.get("project_id") == project:
                        self.state["job"] = job
                except APIError:
                    pass
        else:
            self.state = st.session_state.mg_work

    @property
    def pid(self):
        return self.state["pid"]

    @property
    def did(self):
        return self.state["did"]

    @property
    def base(self):
        return f"/projects/{self.pid}"

    @property
    def busy(self):
        job = self.state.get("job")
        return bool(job and job["status"] not in TERMINAL)

    def reset(self, pid=None, name="", *, demo=False):
        self.state = {"pid": pid, "name": name, "did": None, "data": None, "config": None,
                      "job": None, "cache": {}, "downloads": {}, "demo": demo}
        st.session_state.mg_work = self.state
        st.query_params.clear()
        if pid:
            st.query_params["project"] = pid

    def create(self, name, *, demo=False):
        result = self.api.post("/projects", {"name": name})
        self.reset(result["id"], result["name"], demo=demo)

    def invalidate(self):
        self.state["cache"] = {}
        self.state["downloads"] = {}

    def get(self, suffix, **kw):
        key = (suffix, repr(kw))
        cache = self.state["cache"]
        if key not in cache:
            cache[key] = self.api.get(self.base + suffix, **kw)
        return cache[key]

    def report(self):
        if not self.pid:
            return {}
        try:
            return self.get("/report")
        except APIError as exc:
            if exc.code == "project_not_configured":
                return {}
            raise

    def models(self):
        return self.get("/models/results").get("models", []) if self.pid else []

    def incumbent(self):
        return next((m for m in self.models() if m.get("status") == "incumbent"), None)

    def upload_dataset(self, name, content):
        dataset = self.api.upload(self.base + "/datasets", name, content)
        self.state.update(did=dataset["id"], data={
            "dataset_id": dataset["id"], "rows": dataset["rows"], "columns": list(dataset["schema"]),
            "inferred_schema": dataset["schema"]}, config=None, filename=name)
        st.query_params["dataset"] = dataset["id"]
        self.invalidate()
        return dataset

    def configure(self, payload):
        self.state["config"] = self.api.post(self.base + "/configure", payload)
        self.invalidate()

    def current_data(self, report=None):
        if self.state["data"]:
            return self.state["data"]
        if self.did:
            return self.get(f"/datasets/{self.did}/summary")
        return (report or {}).get("dataset_profile") or {}

    def feature_schema(self, model=None):
        if model:
            card = self.get(f"/models/{model['id']}/card")
            return card.get("feature_schema", {}), card
        return {}, {}

    def start_job(self, suffix, payload=None):
        result = self.api.post(self.base + suffix, payload)
        self.state["job"] = result
        st.query_params["job"] = result["job_id"]
        st.rerun()


def go(page):
    st.session_state.mg_next = page
    st.rerun()


def flash(text):
    st.session_state.mg_flash = text


def render_error(exc):
    st.error(exc.message)
    if exc.details:
        with st.expander("Backend response details"):
            st.json(exc.details, expanded=False)


def create_form(work, *, key="create"):
    with st.form(key):
        name = st.text_input("Project name", value="", placeholder="e.g. Customer retention", max_chars=120)
        submitted = st.form_submit_button("Create project", type="primary", disabled=work.busy)
    if submitted:
        if not name.strip():
            st.warning("Enter a name for the project.")
        else:
            work.create(name.strip())
            flash("Project created. Upload a reference CSV to continue.")
            go("DataDoctor")


def job_panel(work):
    if not work.state.get("job"):
        return

    @st.fragment(run_every=1.0 if work.busy else None)
    def panel():
        info = work.state.get("job") or {}
        if info.get("status") not in TERMINAL:
            try:
                info = work.api.get(f"/jobs/{info['job_id']}")
            except APIError as exc:
                st.warning(f"Job status unavailable. Retrying. {exc.message}")
                return
            work.state["job"] = info
            if info["status"] in TERMINAL:
                work.invalidate()
                st.rerun()
        status = info.get("status")
        label = JOB_NAMES.get(info.get("kind"), human(info.get("kind", "job")))
        if status not in TERMINAL:
            col, button = st.columns([5, 1])
            with col:
                progress = int(info.get("progress") or 0)
                st.progress(min(100, max(0, progress)), text=f"{label} · {human(info.get('stage', status))}")
            if button.button("Cancel job", key="cancel_job"):
                try:
                    work.state["job"] = work.api.post(f"/jobs/{info['job_id']}/cancel")
                    work.invalidate()
                    st.rerun()
                except APIError as exc:
                    render_error(exc)
        elif status == "completed":
            st.html(f'<div aria-live="polite">{badge("Completed")} &nbsp; {label}</div>')
        else:
            st.warning(f"{label}: {status}. {(info.get('error') or {}).get('message', '')}")
            if (info.get("error") or {}).get("details"):
                with st.expander("Job details"):
                    st.json(info["error"]["details"], expanded=False)
    panel()
