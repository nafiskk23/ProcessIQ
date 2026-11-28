"""
spc.py — Statistical Process Control: "is this machine behaving normally?"

We use an X-bar control chart, a standard IE/quality tool:
  1. The first 2 hours of readings (machine known healthy) are the BASELINE.
  2. Center line = average of the baseline readings.
  3. Sigma (normal noise) is estimated from the average moving range:
     sigma = MR-bar / 1.128  (textbook method for individual readings).
  4. Readings are grouped into 15-minute SUBGROUPS and averaged. Averaging cancels
     random noise, so real shifts stand out and false alarms drop.
     The average of n readings has sigma / sqrt(n) noise, so the
     control limits are: center +/- 3 * sigma / sqrt(n), where n is however many
     readings fall in 15 minutes for this data (15 for 1-minute data).
Then we scan the subgroup averages for a CONFIRMED signal:
  2 averages in a row outside the 3-sigma limits, on the same side.
A single point outside the limits happens by pure chance about 1 time in 370;
two in a row almost never does. Requiring confirmation is standard alarm-management
practice to avoid "nuisance alarms" that operators learn to ignore.
The MATLAB version is matlab/spc_check.m.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

D2 = 1.128          # statistical constant for moving ranges of 2 points
CONFIRM = 2         # consecutive out-of-limit averages needed to raise a signal
SUBGROUP = "15min"  # subgroup size in time


def validate_sensor_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean an uploaded sensor table, or raise ValueError with a readable message."""
    if "timestamp" not in df.columns or "machine_id" not in df.columns:
        raise ValueError("The CSV needs 'timestamp' and 'machine_id' columns.")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df["machine_id"] = df["machine_id"].astype(str)
    sensors = [c for c in df.columns if c not in ("timestamp", "machine_id")]
    for c in sensors:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    sensors = [c for c in sensors if df[c].notna().sum() > 0]
    if not sensors:
        raise ValueError("No numeric sensor columns found.")
    df = df[["timestamp", "machine_id"] + sensors]
    return df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)


def load_sensor_data(path=None) -> pd.DataFrame:
    return validate_sensor_df(pd.read_csv(path or config.DATA_DIR / "sensor_data.csv"))


@dataclass
class SPCResult:
    machine_id: str
    sensor: str
    center: float
    ucl: float                       # upper control limit (for subgroup averages)
    lcl: float                       # lower control limit
    in_control: bool
    first_signal_time: pd.Timestamp | None
    rule: str | None                 # which rule fired first
    values: pd.Series                # raw readings (index = timestamp)
    means: pd.Series                 # 15-minute averages (index = subgroup start time)


def check_machine(df: pd.DataFrame, machine_id: str, sensor: str,
                  baseline_n: int | None = None) -> SPCResult:
    raw = df[df["machine_id"] == machine_id].set_index("timestamp")[sensor].dropna()
    if len(raw) < 6:   # too little data to judge -> report as in control, with no chart
        nan = float("nan")
        return SPCResult(machine_id, sensor, nan, nan, nan, True, None,
                         "Not enough data", raw, raw)
    # Baseline = first 2 hours' worth of readings, but never more than a third of the data
    # (so uploaded files with fewer or slower readings still work).
    n = min(baseline_n or config.SPC_BASELINE_POINTS, max(len(raw) // 3, 2))

    # --- Steps 1-3: baseline statistics from the first n raw readings ---
    base = raw.iloc[:n].to_numpy()
    center = base.mean()
    sigma = np.abs(np.diff(base)).mean() / D2

    # --- Step 4: subgroup averages and limits ---
    means = raw.resample(SUBGROUP).mean().dropna()
    counts = raw.resample(SUBGROUP).count()
    per_group = max(float(counts[counts > 0].median()), 1.0)   # readings per 15 min in THIS data
    half_width = 3 * sigma / np.sqrt(per_group)
    ucl, lcl = center + half_width, center - half_width

    # Only judge subgroups AFTER the baseline period.
    baseline_end = raw.index[n - 1]
    to_check = means[means.index > baseline_end]

    signal_time, rule = None, None
    streak_side, streak = 0, 0
    for i, (t, x) in enumerate(to_check.items()):
        side = 1 if x > ucl else (-1 if x < lcl else 0)    # +1 above, -1 below, 0 inside
        streak = streak + 1 if (side != 0 and side == streak_side) else (1 if side else 0)
        streak_side = side
        if streak >= CONFIRM:
            # report when the streak started = when the problem first showed
            signal_time = to_check.index[i - CONFIRM + 1]
            direction = "above upper" if side > 0 else "below lower"
            rule = f"{CONFIRM} averages in a row {direction} control limit"
            break

    return SPCResult(machine_id, sensor, center, ucl, lcl, signal_time is None,
                     signal_time, rule, raw, means)


def check_all(df: pd.DataFrame | None = None, sensors=("temperature_c", "vibration_mm_s")):
    """Check every machine and sensor. Returns a list of SPCResult."""
    df = load_sensor_data() if df is None else df
    return [check_machine(df, m, s) for m in sorted(df["machine_id"].unique()) for s in sensors]


def summary_table(results) -> pd.DataFrame:
    return pd.DataFrame([{
        "Machine": r.machine_id,
        "Sensor": r.sensor,
        "Status": "In control" if r.in_control else "OUT OF CONTROL",
        "First signal": r.first_signal_time.strftime("%H:%M") if r.first_signal_time is not None else "-",
        "Rule": r.rule or "-",
        "Center": round(r.center, 2),
        "UCL": round(r.ucl, 2),
        "LCL": round(r.lcl, 2),
    } for r in results])


def first_problem(results):
    """The earliest out-of-control signal across all machines (or None)."""
    bad = [r for r in results if not r.in_control]
    return min(bad, key=lambda r: r.first_signal_time) if bad else None
