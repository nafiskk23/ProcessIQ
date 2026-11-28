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
names = dict(zip(machines["machine_id"], machines["name"]))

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
    st.write(f"📄 Documents folder: `docs/` ({len(list(config.DOCS_DIR.glob('*')))} files)")
    if st.button("Rebuild document index", help="Run after adding or changing documents"):
        with st.spinner("Reading and embedding documents..."):
            _, n = rag.build_index()
        get_index.clear()
        st.success(f"Indexed {n} pages.")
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
    st.caption(f"Target: {config.PRODUCTION_TARGET} units/day · Power cap: {config.POWER_CAP_KW} kW")
    st.caption("🔒 100% local — no data leaves this computer.")

tab_down, tab_ask, tab_spc, tab_sched = st.tabs(
    ["🚨 Machine Down", "💬 Ask the Manuals", "📈 Line Health (SPC)", "⚡ Energy Schedule"])

# =====================================================================
# TAB 1 — the combined workflow: detect -> diagnose -> reschedule -> explain
# =====================================================================
with tab_down:
    st.header("Machine down → diagnose → reschedule")
    results = spc.check_all(get_sensor_data())
    problem = spc.first_problem(results)

    if problem:
        st.error(f"**Step 1 · Detected:** {names[problem.machine_id]} — "
                 f"{sensor_label(problem.sensor)} out of control since "
                 f"**{problem.first_signal_time:%H:%M}** ({problem.rule}).")
        default_machine, default_hour = problem.machine_id, problem.first_signal_time.hour
    else:
        st.success("All machines in statistical control. You can still simulate a breakdown below.")
        default_machine, default_hour = machines["machine_id"].iloc[0], 8

    c1, c2, c3, c4 = st.columns(4)
    ids = list(machines["machine_id"])
    machine = c1.selectbox("Machine", ids, index=ids.index(default_machine),
                           format_func=lambda m: names[m])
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
        question = (f"{names[machine]} is showing alarm {alarm}.{sensor_note} What is the most "
                    f"likely cause, what are the corrective steps, and what is the estimated repair time?")
        with st.spinner("Step 2 · Searching the manuals (this can take a minute on CPU)..."):
            try:
                diagnosis = rag.ask(question, index=get_index())
            except Exception as e:
                diagnosis = rag.Answer(f"⚠️ Couldn't reach the local AI ({e}). "
                                       "Scheduling still works below.", [])
        with st.spinner("Step 3 · Re-optimizing the schedule..."):
            normal = scheduler.optimize(solver=SOLVER)
            new = scheduler.optimize(downtime=downtime, solver=SOLVER)
            naive = scheduler.baseline(downtime=downtime)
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
            m1.metric("Units produced", f"{new.units:.0f}", f"target {config.PRODUCTION_TARGET}",
                      delta_color="off")
            m2.metric("Energy cost (new plan)", money(new.cost),
                      f"{money(new.cost - normal.cost)} vs normal day", delta_color="inverse")
            m3.metric("Saved vs. unoptimized plan", money(naive.cost - new.cost),
                      f"{(naive.cost - new.cost) / naive.cost * 100:.1f}%")
            st.caption(new.message)
            st.pyplot(plots.gantt(new.plan, prices, machines, d["downtime"],
                                  title=f"New plan with {names[d['machine']]} down"))

            st.subheader("Step 4 · Shift lead summary")
            s, e = d["downtime"][d["machine"]]
            facts = {
                "Machine": names[d["machine"]],
                "Alarm code": d["alarm"],
                "Problem detected at": (f"{problem.first_signal_time:%H:%M}"
                                        if problem and problem.machine_id == d["machine"] else "n/a"),
                "Planned downtime": f"{s:02d}:00 to {min(e, 24):02d}:00",
                "Production target (parts)": f"{config.PRODUCTION_TARGET} parts",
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
    st.caption("X-bar charts on 15-minute averages. Limits come from the first 2 hours "
               "(healthy baseline). A signal = 2 averages in a row outside the limits.")
    uploaded = st.file_uploader("Optional: upload your own sensor CSV "
                                "(columns: timestamp, machine_id, then sensor columns)", type="csv")
    df = pd.read_csv(uploaded, parse_dates=["timestamp"]) if uploaded else get_sensor_data()
    sensors = [c for c in df.columns if c not in ("timestamp", "machine_id")]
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
    c1, c2 = st.columns(2)
    target = c1.slider("Daily production target (units)", 300, 1400, config.PRODUCTION_TARGET, 50)
    cap = c2.slider("Plant power cap (kW)", 60, 160, config.POWER_CAP_KW, 5)
    out = scheduler.compare(target=target, power_cap=cap, solver=SOLVER)
    opt, base = out["optimized"], out["baseline"]
    if not opt.ok:
        st.error(opt.message)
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
    with st.expander("Machines and electricity prices (edit data/machines.csv and data/prices.csv)"):
        st.dataframe(machines, hide_index=True)
        st.dataframe(prices, hide_index=True)
