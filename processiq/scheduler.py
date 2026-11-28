"""
scheduler.py — the "numbers" brain for production planning.

Problem: we have several machines, 24 hours, and electricity that costs more
at peak times. Decide which machine runs in which hour so that we:
  * make at least the production target,
  * never draw more than the plant's power cap at once,
  * respect each machine's max running hours,
  * skip hours a machine is down for repair,
while paying the LEAST for electricity.

That is a Mixed-Integer Linear Program (MILP). Each decision is a yes/no:
x[m, t] = 1 means "machine m runs during hour t".
The MATLAB version of the same model is matlab/energy_scheduler.m (intlinprog).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from . import config

HOURS = 24


def load_machines(path=None) -> pd.DataFrame:
    """Read the machine list: id, name, power_kw, units_per_hour, max_hours."""
    return pd.read_csv(path or config.DATA_DIR / "machines.csv")


def load_prices(path=None) -> pd.DataFrame:
    """Read the 24 hourly electricity prices ($/kWh) and their tier names."""
    return pd.read_csv(path or config.DATA_DIR / "prices.csv")


def validate_plant(machines: pd.DataFrame, prices: pd.DataFrame) -> list[str]:
    """Check user-edited plant data. Returns a list of problems (empty = OK)."""
    problems = []
    need = ["machine_id", "name", "power_kw", "units_per_hour", "max_hours"]
    if list(machines.columns[:5]) != need:
        problems.append(f"Machine table needs columns {need}.")
        return problems
    m = machines.dropna(how="all")
    if m.empty:
        problems.append("Add at least one machine.")
    if m["machine_id"].isna().any() or (m["machine_id"].astype(str).str.strip() == "").any():
        problems.append("Every machine needs a machine_id.")
    if m["machine_id"].duplicated().any():
        problems.append("machine_id values must be unique.")
    for col in ["power_kw", "units_per_hour", "max_hours"]:
        vals = pd.to_numeric(m[col], errors="coerce")
        if vals.isna().any() or (vals < 0).any():
            problems.append(f"'{col}' must be a number of 0 or more for every machine.")
    if (pd.to_numeric(m["max_hours"], errors="coerce") > 24).any():
        problems.append("max_hours can't be more than 24.")
    if len(prices) != HOURS or sorted(prices["hour"]) != list(range(HOURS)):
        problems.append("The price table must have exactly one row for each hour 0-23.")
    p = pd.to_numeric(prices["price_per_kwh"], errors="coerce")
    if p.isna().any() or (p < 0).any():
        problems.append("Every hour needs a price of 0 or more.")
    return problems


@dataclass
class ScheduleResult:
    ok: bool                      # did the solver find a plan?
    message: str                  # human-readable status
    plan: pd.DataFrame | None     # rows = machines, columns = hours 0..23, values 0/1
    cost: float                   # electricity cost of the plan ($)
    units: float                  # units produced by the plan
    energy_kwh: float


def _summarize(plan: np.ndarray, machines: pd.DataFrame, prices: np.ndarray):
    """Given a 0/1 plan matrix, work out its cost, units, and energy."""
    power = machines["power_kw"].to_numpy()[:, None]          # column vector (machines x 1)
    rate = machines["units_per_hour"].to_numpy()[:, None]
    energy_per_cell = plan * power                             # kWh used in each (machine, hour)
    cost = float((energy_per_cell * prices[None, :]).sum())    # kWh x $/kWh, summed
    units = float((plan * rate).sum())
    return cost, units, float(energy_per_cell.sum())


def availability(machines: pd.DataFrame, downtime: dict | None) -> np.ndarray:
    """
    Build a machines x 24 matrix of 1 (available) / 0 (down).
    downtime = {"M3": (2, 6)} means M3 is down from hour 2 up to (not incl.) hour 6.
    """
    avail = np.ones((len(machines), HOURS))
    for i, mid in enumerate(machines["machine_id"]):
        if downtime and mid in downtime:
            start, end = downtime[mid]
            avail[i, max(0, start):min(HOURS, end)] = 0
    return avail


def optimize(machines=None, prices=None, target=None, power_cap=None,
             downtime=None, solver="python") -> ScheduleResult:
    """
    Find the cheapest schedule that meets every constraint.
    solver="python" uses SciPy here; solver="matlab" sends the same problem to
    matlab/schedule_milp.m (intlinprog) through the MATLAB Engine.
    """
    machines = load_machines() if machines is None else machines
    prices_df = load_prices() if prices is None else prices
    target = config.PRODUCTION_TARGET if target is None else target
    power_cap = config.POWER_CAP_KW if power_cap is None else power_cap

    p = prices_df["price_per_kwh"].to_numpy()

    if solver == "matlab":
        from . import matlab_bridge
        plan = matlab_bridge.solve(machines["power_kw"], machines["units_per_hour"],
                                   machines["max_hours"], p, target, power_cap,
                                   availability(machines, downtime))
        return _result(plan, machines, p, "MATLAB intlinprog")

    n_m = len(machines)
    n_vars = n_m * HOURS          # one variable per (machine, hour)
    # Variable index for machine i, hour t is i*24 + t (row-major order).

    power = machines["power_kw"].to_numpy()
    rate = machines["units_per_hour"].to_numpy()

    # Objective: minimize sum of power[i] * price[t] * x[i,t]
    c = np.outer(power, p).ravel()

    rows, lower, upper = [], [], []

    # 1) Production: sum of rate[i] * x[i,t] >= target
    rows.append(np.repeat(rate, HOURS).astype(float))
    lower.append(target); upper.append(np.inf)

    # 2) Power cap: in every hour t, sum of power[i] * x[i,t] <= cap
    for t in range(HOURS):
        row = np.zeros(n_vars)
        row[np.arange(n_m) * HOURS + t] = power
        rows.append(row); lower.append(-np.inf); upper.append(power_cap)

    # 3) Max hours: for each machine, sum over t of x[i,t] <= max_hours[i]
    for i, max_h in enumerate(machines["max_hours"]):
        row = np.zeros(n_vars)
        row[i * HOURS:(i + 1) * HOURS] = 1
        rows.append(row); lower.append(-np.inf); upper.append(max_h)

    constraints = LinearConstraint(np.vstack(rows), lower, upper)

    # 4) Downtime: an unavailable cell gets upper bound 0, so x must be 0 there.
    avail = availability(machines, downtime).ravel()
    bounds = Bounds(np.zeros(n_vars), avail)

    # integrality=1 means "this variable must be a whole number" -> with bounds 0..1, binary.
    res = milp(c, constraints=constraints, bounds=bounds,
               integrality=np.ones(n_vars))

    plan = np.round(res.x).reshape(n_m, HOURS) if (res.success and res.x is not None) else None
    return _result(plan, machines, p, "Python SciPy milp")


def _result(plan, machines, p, solver_name) -> ScheduleResult:
    """Package a solved plan (or None = infeasible) into a ScheduleResult."""
    if plan is None:
        return ScheduleResult(False, "No feasible schedule: the target can't be met "
                              "with these machines, hours, and power cap.",
                              None, 0.0, 0.0, 0.0)
    cost, units, energy = _summarize(plan, machines, p)
    plan_df = pd.DataFrame(plan.astype(int), index=machines["machine_id"],
                           columns=range(HOURS))
    return ScheduleResult(True, f"Optimal schedule found ({solver_name}).",
                          plan_df, cost, units, energy)


def baseline(machines=None, prices=None, target=None, power_cap=None,
             downtime=None, start_hour=6) -> ScheduleResult:
    """
    The "unoptimized" plan a plant might use without thinking about energy prices:
    starting at 6 AM, every hour turn on machines (biggest output first) until the
    power cap is hit, and keep going hour by hour until the target is met.
    """
    machines = load_machines() if machines is None else machines
    prices_df = load_prices() if prices is None else prices
    target = config.PRODUCTION_TARGET if target is None else target
    power_cap = config.POWER_CAP_KW if power_cap is None else power_cap
    p = prices_df["price_per_kwh"].to_numpy()

    avail = availability(machines, downtime)
    plan = np.zeros((len(machines), HOURS))
    hours_used = np.zeros(len(machines))
    order = np.argsort(-machines["units_per_hour"].to_numpy())   # fastest machine first
    units = 0.0

    for step in range(HOURS):
        t = (start_hour + step) % HOURS          # 6, 7, ..., 23, 0, 1, ... 5
        load = 0.0
        for i in order:
            m = machines.iloc[i]
            if units >= target:
                break
            if (avail[i, t] and hours_used[i] < m["max_hours"]
                    and load + m["power_kw"] <= power_cap):
                plan[i, t] = 1
                load += m["power_kw"]
                hours_used[i] += 1
                units += m["units_per_hour"]
        if units >= target:
            break

    ok = units >= target
    cost, units, energy = _summarize(plan, machines, p)
    plan_df = pd.DataFrame(plan.astype(int), index=machines["machine_id"],
                           columns=range(HOURS))
    msg = "Baseline schedule built." if ok else "Baseline could not reach the target."
    return ScheduleResult(ok, msg, plan_df, cost, units, energy)


def compare(downtime=None, target=None, power_cap=None, solver="python") -> dict:
    """Run both plans and return the headline numbers the app (and the AI) report."""
    opt = optimize(target=target, power_cap=power_cap, downtime=downtime, solver=solver)
    base = baseline(target=target, power_cap=power_cap, downtime=downtime)
    savings = (base.cost - opt.cost) / base.cost * 100 if (opt.ok and base.cost) else None
    return {"optimized": opt, "baseline": base, "savings_pct": savings}
