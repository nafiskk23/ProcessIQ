"""
Tests for the "numbers" side. Run with:  python -m pytest -q
(They don't need Ollama.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processiq import scheduler, spc  # noqa: E402


def test_optimized_plan_meets_every_constraint():
    m, p = scheduler.load_machines(), scheduler.load_prices()
    r = scheduler.optimize(downtime={"M3": (2, 6)})
    assert r.ok
    assert r.units >= 900                                           # production target
    hourly_kw = (r.plan.T * m.set_index("machine_id")["power_kw"]).sum(axis=1)
    assert (hourly_kw <= 120).all()                                 # power cap
    assert (r.plan.sum(axis=1).values <= m["max_hours"].values).all()   # max hours
    assert r.plan.loc["M3", 2:5].sum() == 0                         # downtime respected


def test_optimized_beats_baseline():
    out = scheduler.compare()
    assert out["optimized"].cost < out["baseline"].cost
    assert out["savings_pct"] > 30


def test_impossible_target_is_reported():
    assert not scheduler.optimize(target=10_000).ok


def test_spc_finds_press3_and_nothing_else():
    results = spc.check_all()
    bad = {(r.machine_id, r.sensor) for r in results if not r.in_control}
    assert bad == {("M3", "temperature_c"), ("M3", "vibration_mm_s")}
    first = spc.first_problem(results)
    assert first.first_signal_time.strftime("%H:%M") == "02:15"
