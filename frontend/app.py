"""Run from this directory with: python -m streamlit run app.py"""
from html import escape
from pathlib import Path

import streamlit as st

from analysis_views import datatwin, driftwatch, experimentlab, modelshield
from api import APIError
from design import MODULES, icon, topbar
from views import dataset_setup, model_bench, overview, reports
from workspace import BASE, Work, api_online, flash, go, job_panel, render_error, uuid_or_none

st.set_page_config(page_title="ModelGuard · Reliability Workbench", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="auto")
st.html(Path(__file__).with_name("style.css"))

if "mg_next" in st.session_state:
    st.session_state.mg_nav = st.session_state.pop("mg_next")

online = api_online(BASE)
work = Work()
pages = {"Overview": overview, "DataDoctor": dataset_setup, "Model Bench": model_bench,
         "ModelShield": modelshield, "DataTwin": datatwin, "ExperimentLab": experimentlab,
         "DriftWatch": driftwatch, "Reports & exports": reports}

with st.sidebar:
    st.html(f'<div class="mg-brand"><span class="mg-logo">{icon("shield")}</span><strong>ModelGuard</strong></div>'
            '<div class="mg-side-meta">RELIABILITY WORKBENCH</div><div class="mg-side-rule"></div>')
    def nav_label(name):
        return f'{MODULES[name][0]}  ·  {name}' if name in MODULES else "00  ·  Overview"
    page = st.radio("Workspace navigation", list(pages), format_func=nav_label,
                    key="mg_nav", label_visibility="collapsed")
    st.html(f'<div class="mg-context"><small>ACTIVE PROJECT</small>'
            f'<b>{escape(work.state["name"] or "No project selected")}</b></div>')
    with st.expander("Switch or create project"):
        with st.form("sidebar-project"):
            name = st.text_input("New project name", max_chars=120, placeholder="e.g. Renewal prediction")
            submit = st.form_submit_button("Create new project", disabled=work.busy or not online)
        if submit:
            if name.strip():
                try:
                    work.create(name.strip())
                    flash("Project created. Upload a reference CSV to continue.")
                    go("DataDoctor")
                except APIError as exc:
                    render_error(exc)
            else:
                st.warning("Enter a project name.")
        with st.form("sidebar-resume"):
            project_id = st.text_input("Existing project ID")
            resume = st.form_submit_button("Resume project", disabled=work.busy or not online)
        if resume:
            pid = uuid_or_none(project_id.strip())
            if not pid:
                st.warning("Enter a valid project ID.")
            else:
                try:
                    work.api.get(f"/projects/{pid}/report")
                    work.reset(pid, "Resumed project")
                    go("Overview")
                except APIError as exc:
                    if exc.code == "project_not_configured":
                        work.reset(pid, "Resumed project")
                        go("DataDoctor")
                    else:
                        render_error(exc)
    if work.pid:
        with st.expander("Project ID"):
            st.code(work.pid, language=None)
        if st.button("Refresh evidence", width="stretch", disabled=not online):
            work.invalidate()
            st.rerun()
    st.html('<div class="mg-side-meta" style="margin-top:.6rem">LOCAL WORKSPACE • V1.0.1 API</div>')

topbar(page, online)
message = st.session_state.pop("mg_flash", None)
if message:
    st.success(message)
if not online:
    if page == "Overview" and not work.pid:
        from design import hero
        hero()
    st.error("FastAPI is offline. Start the backend and reload this page.")
    st.code(BASE, language=None)
    if st.button("Retry connection"):
        api_online.clear()
        st.rerun()
else:
    job_panel(work)
    try:
        report = work.report()
        pages[page](work, report)
    except APIError as exc:
        render_error(exc)
        if exc.status == 404 and work.pid and st.button("Clear project from view", disabled=work.busy):
            work.reset()
            go("Overview")

st.html('<div class="mg-foot"><span>ModelGuard / Reliability Workbench</span><span>Local evidence workspace</span></div>')
