"""
app.py — the ProcessIQ interface (Streamlit).

Run it with:   streamlit run app.py
Streamlit re-runs this whole file top-to-bottom every time you click something;
st.session_state keeps results between those re-runs.
"""
import pandas as pd
import streamlit as st

from processiq import config, explain, matlab_bridge, plots, rag, scheduler, spc

st.set_page_config(page_title="ProcessIQ", page_icon="🏭", layout="wide")


# ---------- Cached loaders (run once, then reused) ----------
@st.cache_resource(show_spinner="Loading document index...")
def get_index():
    return rag.load_index()


@st.cache_data
def get_machines():
    return scheduler.load_machines()


@st.cache_data
def get_prices():
    return scheduler.load_prices()


@st.cache_data
def get_sensor_data():
    return spc.load_sensor_data()


SENSOR_LABELS = {"temperature_c": "temperature", "vibration_mm_s": "vibration"}


def sensor_label(name):
    return SENSOR_LABELS.get(name, name.replace("_", " "))


def money(x):
    return f"${x:,.2f}"


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s.number}] {s.file}, page {s.page}** (match {s.score})")
            st.caption(s.text[:600] + ("..." if len(s.text) > 600 else ""))


machines, prices = get_machines(), get_prices()
_names = dict(zip(machines["machine_id"], machines["name"]))


def mname(mid):
    return _names.get(mid, mid)

# ---------- Sidebar: system status ----------
with st.sidebar:
    st.title("🏭 ProcessIQ")
    st.caption("Offline AI for manufacturing operations.\nWords: local LLM · Numbers: optimization + SPC")
    status = rag.ollama_status()
    if status["running"]:
        have = " ".join(status["models"])
        for m in (config.LLM_MODEL, config.EMBED_MODEL):
            st.write(("✅ " if m in have else "❌ missing: ") + m)
    else:
        st.error("Ollama isn't running. Start the Ollama app, then refresh.")
    st.divider()
    st.subheader("📄 Manuals & SOPs")
    doc_files = sorted(p.name for p in config.DOCS_DIR.iterdir() if p.is_file())
    with st.expander(f"{len(doc_files)} documents loaded"):
        for name in doc_files:
            st.caption(name)
    new_docs = st.file_uploader("Add your own (PDF, Word, TXT, MD)", type=["pdf", "docx", "txt", "md"],
                                accept_multiple_files=True, key="doc_upload")
    if new_docs and st.button("Add to knowledge base", type="primary"):
        for f in new_docs:
            (config.DOCS_DIR / f.name).write_bytes(f.getbuffer())   # save into docs/
        with st.spinner(f"Reading and indexing {len(new_docs)} new file(s)..."):
            _, n = rag.build_index()
        get_index.clear()
        st.success(f"Added. Index now covers {n} pages/sections.")
    if st.button("Rebuild document index", help="Use after adding or deleting files in docs/ by hand"):
        with st.spinner("Reading and embedding documents..."):
            _, n = rag.build_index()
        get_index.clear()
        st.success(f"Indexed {n} pages/sections.")
    st.divider()
    st.subheader("📈 Sensor data")
    sensor_file = st.file_uploader("Upload a sensor CSV (timestamp, machine_id, sensor columns)",
                                   type="csv", key="sensor_upload")
    sensor_df, sensor_error = get_sensor_data(), None
    if sensor_file:
        try:
            sensor_df = spc.validate_sensor_df(pd.read_csv(sensor_file))
            st.caption(f"Using {sensor_file.name}: {len(sensor_df):,} rows, "
                       f"{sensor_df['machine_id'].nunique()} machines")
        except ValueError as e:
            sensor_error = str(e)
            st.error(f"{e} Using the sample data instead.")
    else:
        st.caption("Using the sample data (Press 3 fault at 02:15).")
    st.divider()
    solver_choice = st.radio("Optimization solver", ["Python (SciPy)", "MATLAB (intlinprog)"],
                             disabled=not matlab_bridge.available(),
                             help="MATLAB option needs the MATLAB Engine for Python (see README)")
    SOLVER = "matlab" if solver_choice.startswith("MATLAB") else "python"
    if not matlab_bridge.available():
        st.caption("MATLAB Engine not installed, using Python.")
    elif SOLVER == "matlab":
        st.caption("First MATLAB solve takes ~20 s while MATLAB starts.")
    st.divider()
    st.subheader("🏭 Plant settings")
    TARGET = st.number_input("Daily production target (parts)", 50, 100_000,
                             config.PRODUCTION_TARGET, 50)
    CAP = st.number_input("Plant power cap (kW)", 10, 100_000, config.POWER_CAP_KW, 5)
    st.caption("Edit machines and electricity prices on the ⚡ Energy Schedule tab.")
    st.caption("🔒 100% local — no data leaves this computer.")

tab_down, tab_ask, tab_spc, tab_sched = st.tabs(
    ["🚨 Machine Down", "💬 Ask the Manuals", "📈 Line Health (SPC)", "⚡ Energy Schedule"])

# =====================================================================
# TAB 1 — the combined workflow: detect -> diagnose -> reschedule -> explain
# =====================================================================
with tab_down:
    st.header("Machine down → diagnose → reschedule")
    sensor_cols = [c for c in sensor_df.columns if c not in ("timestamp", "machine_id")]
    results = spc.check_all(sensor_df, sensor_cols)
    problem = spc.first_problem(results)

    if problem:
        st.error(f"**Step 1 · Detected:** {mname(problem.machine_id)} — "
                 f"{sensor_label(problem.sensor)} out of control since "
                 f"**{problem.first_signal_time:%H:%M}** ({problem.rule}).")
        default_hour = problem.first_signal_time.hour
        default_machine = (problem.machine_id if problem.machine_id in set(machines["machine_id"])
                           else machines["machine_id"].iloc[0])
        if problem.machine_id not in set(machines["machine_id"]):
            st.warning(f"Machine '{problem.machine_id}' from the sensor file isn't in the machine "
                       "list. Add it on the ⚡ Energy Schedule tab so it can be rescheduled.")
    else:
        st.success("All machines in statistical control. You can still simulate a breakdown below.")
        default_machine, default_hour = machines["machine_id"].iloc[0], 8

    c1, c2, c3, c4 = st.columns(4)
    ids = list(machines["machine_id"])
    machine = c1.selectbox("Machine", ids, index=ids.index(default_machine),
                           format_func=lambda m: mname(m))
    alarm = c2.text_input("Alarm code on HMI", "E-47")
    start = c3.number_input("Down from hour", 0, 23, default_hour)
    repair = c4.number_input("Repair time (hours)", 1, 24, 4,
                             help="Check the diagnosis below and adjust to the manual's estimate")

    if st.button("Diagnose & reschedule", type="primary"):
        downtime = {machine: (int(start), int(start + repair))}
        sensor_note = ""
        if problem and problem.machine_id == machine:
            sensor_note = (f" Its {sensor_label(problem.sensor)} has been rising above "
                           f"normal control limits since {problem.first_signal_time:%H:%M}.")
        question = (f"{mname(machine)} is showing alarm {alarm}.{sensor_note} What is the most "
                    f"likely cause, what are the corrective steps, and what is the estimated repair time?")
        with st.spinner("Step 2 · Searching the manuals (this can take a minute on CPU)..."):
            try:
                diagnosis = rag.ask(question, index=get_index())
            except Exception as e:
                diagnosis = rag.Answer(f"⚠️ Couldn't reach the local AI ({e}). "
                                       "Scheduling still works below.", [])
        with st.spinner("Step 3 · Re-optimizing the schedule..."):
            normal = scheduler.optimize(target=TARGET, power_cap=CAP, solver=SOLVER)
            new = scheduler.optimize(target=TARGET, power_cap=CAP, downtime=downtime, solver=SOLVER)
            naive = scheduler.baseline(target=TARGET, power_cap=CAP, downtime=downtime)
        st.session_state["down"] = dict(diagnosis=diagnosis, normal=normal, new=new,
                                        naive=naive, downtime=downtime, machine=machine,
                                        alarm=alarm, explanation=None)

    d = st.session_state.get("down")
    if d:
        st.subheader("Step 2 · Diagnosis from the manuals")
        st.markdown(d["diagnosis"].text)
        if d["diagnosis"].sources:
            show_sources(d["diagnosis"].sources)

        st.subheader("Step 3 · Re-optimized production plan")
        new, normal, naive = d["new"], d["normal"], d["naive"]
        if not new.ok:
            st.error(new.message + " Try a shorter repair time or a lower target.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Parts produced", f"{new.units:.0f}", f"target {TARGET}",
                      delta_color="off")
            m2.metric("Energy cost (new plan)", money(new.cost),
                      f"{money(new.cost - normal.cost)} vs normal day", delta_color="inverse")
            m3.metric("Saved vs. unoptimized plan", money(naive.cost - new.cost),
                      f"{(naive.cost - new.cost) / naive.cost * 100:.1f}%")
            st.caption(new.message)
            st.pyplot(plots.gantt(new.plan, prices, machines, d["downtime"],
                                  title=f"New plan with {mname(d['machine'])} down"))

            st.subheader("Step 4 · Shift lead summary")
            s, e = d["downtime"][d["machine"]]
            facts = {
                "Machine": mname(d["machine"]),
                "Alarm code": d["alarm"],
                "Problem detected at": (f"{problem.first_signal_time:%H:%M}"
                                        if problem and problem.machine_id == d["machine"] else "n/a"),
                "Planned downtime": f"{s:02d}:00 to {min(e, 24):02d}:00",
                "Production target (parts)": f"{TARGET} parts",
                "Parts produced (new plan)": f"{new.units:.0f} parts",
                "Electricity cost (new plan)": money(new.cost),
                "Electricity used (new plan)": f"{new.energy_kwh:,.0f} kWh",
                "Electricity cost (normal day, optimized)": money(normal.cost),
                "Extra electricity cost caused by the breakdown": f"{money(new.cost - normal.cost)} "
                                                 f"({(new.cost - normal.cost) / normal.cost * 100:+.1f}%)",
                "Electricity cost if planned without optimization": money(naive.cost),
            }
            if d["explanation"] is None:
                with st.spinner("Writing summary..."):
                    d["explanation"] = explain.explain_reschedule(facts, d["diagnosis"].text)
            text, used_ai = d["explanation"]
            st.info(text)
            st.caption("Written by the local AI from the computed numbers above." if used_ai
                       else "Template summary (local AI unavailable).")
            with st.expander("Exact numbers given to the AI"):
                st.table(pd.Series(facts, name="value").astype(str))

# =====================================================================
# TAB 2 — document Q&A
# =====================================================================
with tab_ask:
    st.header("Ask the manuals")
    st.caption("Answers come only from files in `docs/`, with citations. Try: "
               "*What's the lockout/tagout procedure?* · *How often do I grease the main bearing?*")
    if "chat" not in st.session_state:
        st.session_state["chat"] = []
    for msg in st.session_state["chat"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg.get("sources"):
                show_sources(msg["sources"])
    if q := st.chat_input("Ask about an SOP, alarm code, or procedure..."):
        st.session_state["chat"].append({"role": "user", "text": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                try:
                    ans = rag.ask(q, index=get_index())
                    st.markdown(ans.text)
                    show_sources(ans.sources)
                    st.session_state["chat"].append(
                        {"role": "assistant", "text": ans.text, "sources": ans.sources})
                except Exception as e:
                    st.error(f"Local AI error: {e}. Is Ollama running with the models pulled?")

# =====================================================================
# TAB 3 — SPC
# =====================================================================
with tab_spc:
    st.header("Line health — statistical process control")
    st.caption("X-bar charts on 15-minute averages. Limits come from the start of the data "
               "(first 2 hours, assumed healthy). A signal = 2 averages in a row outside the limits.")
    st.caption("Upload your own sensor CSV in the sidebar.")
    df, sensors = sensor_df, sensor_cols
    res = spc.check_all(df, sensors=sensors)
    table = spc.summary_table(res)
    st.dataframe(table.style.apply(
        lambda r: ["background-color:#ffebee" if r["Status"] != "In control" else ""] * len(r),
        axis=1), hide_index=True, width="stretch")
    pick = st.selectbox("Show chart", range(len(res)),
                        format_func=lambda i: f"{res[i].machine_id} · {res[i].sensor}",
                        index=next((i for i, r in enumerate(res) if not r.in_control), 0))
    st.pyplot(plots.control_chart(res[pick]))

# =====================================================================
# TAB 4 — energy scheduling
# =====================================================================
with tab_sched:
    st.header("Energy-optimized production schedule")
    st.caption(f"Target {TARGET} parts/day · power cap {CAP} kW (change these in the sidebar)")
    out = scheduler.compare(target=TARGET, power_cap=CAP, solver=SOLVER)
    opt, base = out["optimized"], out["baseline"]
    if not opt.ok:
        st.error(opt.message + " Lower the target, raise the power cap, or add machine hours below.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Optimized cost", money(opt.cost))
        m2.metric("Unoptimized cost (start 6 AM, run flat-out)", money(base.cost))
        m3.metric("Savings", f"{out['savings_pct']:.1f}%", money(base.cost - opt.cost))
        st.caption(opt.message)
        st.pyplot(plots.gantt(opt.plan, prices, machines, title="Optimized schedule"))
        with st.expander("Compare with the unoptimized schedule"):
            st.pyplot(plots.gantt(base.plan, prices, machines, title="Unoptimized schedule"))
        st.pyplot(plots.cost_bars(["Unoptimized", "Optimized"], [base.cost, opt.cost]))
    st.subheader("Your plant")
    if st.session_state.pop("plant_saved", False):
        st.success("Saved. Every tab now uses your plant data.")
    st.caption("Edit cells, add or delete rows, then click Save. "
               "Machine IDs must match the machine_id column in your sensor CSV.")
    e1, e2 = st.columns([3, 2])
    new_machines = e1.data_editor(machines, num_rows="dynamic", hide_index=True, key="edit_machines",
                                  column_config={
                                      "power_kw": st.column_config.NumberColumn("Power (kW)", min_value=0),
                                      "units_per_hour": st.column_config.NumberColumn("Parts/hour", min_value=0),
                                      "max_hours": st.column_config.NumberColumn("Max hours/day", min_value=0, max_value=24)})
    new_prices = e2.data_editor(prices, hide_index=True, key="edit_prices", disabled=["hour"],
                                column_config={
                                    "tier": st.column_config.SelectboxColumn(
                                        "Tier", options=["off-peak", "mid-peak", "peak"]),
                                    "price_per_kwh": st.column_config.NumberColumn("$/kWh", min_value=0, format="%.3f")})
    if st.button("Save plant data", type="primary"):
        problems = scheduler.validate_plant(new_machines, new_prices)
        if problems:
            for msg in problems:
                st.error(msg)
        else:
            new_machines.to_csv(config.DATA_DIR / "machines.csv", index=False)
            new_prices.to_csv(config.DATA_DIR / "prices.csv", index=False)
            get_machines.clear(); get_prices.clear()
            st.session_state["plant_saved"] = True
            st.rerun()
