"""
plots.py — the charts: production Gantt chart and SPC control chart (matplotlib).
"""
import matplotlib

matplotlib.use("Agg")   # draw to images, not windows (needed inside Streamlit/Docker)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

TIER_COLORS = {"off-peak": "#e8f5e9", "mid-peak": "#fff8e1", "peak": "#ffebee"}
RUN_COLOR, DOWN_COLOR = "#1565c0", "#c62828"


def gantt(plan, prices, machines, downtime=None, title="Production schedule"):
    """plan: DataFrame (machines x 24 hours) of 0/1. Background shading = price tier."""
    fig, ax = plt.subplots(figsize=(11, 0.8 + 0.7 * len(plan)))
    # Shade each hour by its electricity price tier.
    for _, row in prices.iterrows():
        ax.axvspan(row["hour"], row["hour"] + 1, color=TIER_COLORS[row["tier"]], zorder=0)
    names = dict(zip(machines["machine_id"], machines["name"]))
    for y, (mid, hours) in enumerate(plan.iterrows()):
        # Turn the 0/1 row into (start, length) bars.
        bars = [(h, 1) for h, on in hours.items() if on]
        ax.broken_barh(bars, (y - 0.3, 0.6), color=RUN_COLOR, zorder=2)
        if downtime and mid in downtime:
            s, e = downtime[mid]
            ax.broken_barh([(s, min(e, 24) - s)], (y - 0.3, 0.6), facecolor="none",
                           edgecolor=DOWN_COLOR, hatch="///", lw=1.5, zorder=3)
    ax.set_yticks(range(len(plan)))
    ax.set_yticklabels([names.get(m, m) for m in plan.index])
    ax.set_xticks(range(0, 25, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)], fontsize=8)
    ax.set_xlim(0, 24)
    ax.invert_yaxis()
    ax.set_title(title)
    legend = [Patch(color=RUN_COLOR, label="Running")]
    legend += [Patch(color=c, label=t) for t, c in TIER_COLORS.items()]
    if downtime:
        legend.append(Patch(facecolor="none", edgecolor=DOWN_COLOR, hatch="///", label="Down for repair"))
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=len(legend), fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def cost_bars(labels, costs, title="Electricity cost per day"):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    colors = ["#9e9e9e", "#1565c0", "#c62828"][:len(labels)]
    bars = ax.bar(labels, costs, color=colors)
    ax.bar_label(bars, labels=[f"${c:,.2f}" for c in costs])
    ax.set_ylabel("$ per day")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def control_chart(r):
    """r: an SPCResult. Raw readings in light grey, 15-min averages in blue."""
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.plot(r.values.index, r.values.values, color="#bdbdbd", lw=0.6, label="1-min readings")
    ax.plot(r.means.index, r.means.values, "o-", color="#1565c0", ms=3, lw=1.2,
            label="15-min average")
    ax.axhline(r.center, color="#2e7d32", lw=1, label="Center")
    ax.axhline(r.ucl, color=DOWN_COLOR, ls="--", lw=1, label="Control limits")
    ax.axhline(r.lcl, color=DOWN_COLOR, ls="--", lw=1)
    if r.first_signal_time is not None:
        ax.axvline(r.first_signal_time, color=DOWN_COLOR, lw=1.5)
        ax.annotate(f"Signal {r.first_signal_time:%H:%M}", (r.first_signal_time, r.ucl),
                    xytext=(5, 8), textcoords="offset points", color=DOWN_COLOR, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title(f"{r.machine_id} - {r.sensor}")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
