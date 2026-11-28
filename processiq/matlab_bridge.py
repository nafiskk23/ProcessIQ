"""
matlab_bridge.py — lets ProcessIQ run the scheduler in real MATLAB.

Python sends the machine data to matlab/schedule_milp.m through the
MATLAB Engine API for Python, MATLAB solves it with intlinprog, and the
plan comes back to Python for the charts and the AI summary.

Setup (one time): see README, "Use MATLAB as the solver".
If the engine isn't installed, ProcessIQ just uses the Python solver.
"""
import numpy as np

from . import config

_engine = None   # starting MATLAB takes ~10-30 s, so we start it once and reuse it


def available() -> bool:
    """True if the MATLAB Engine package is installed in this Python environment."""
    try:
        import matlab.engine  # noqa: F401
        return True
    except Exception:
        return False


def _get_engine():
    global _engine
    if _engine is None:
        import matlab.engine
        _engine = matlab.engine.start_matlab()
        _engine.addpath(str(config.ROOT / "matlab"), nargout=0)   # so MATLAB finds schedule_milp.m
    return _engine


def solve(power, rate, max_hours, price, target, cap, avail):
    """Run schedule_milp.m. Returns a machines x 24 numpy 0/1 array, or None if infeasible."""
    import matlab
    eng = _get_engine()
    col = lambda v: matlab.double([[float(x)] for x in v])        # Python list -> MATLAB column
    plan, cost, flag = eng.schedule_milp(
        col(power), col(rate), col(max_hours), col(price),
        float(target), float(cap), matlab.double(np.asarray(avail, dtype=float).tolist()),
        nargout=3)
    if flag <= 0:
        return None
    return np.round(np.array(plan))
