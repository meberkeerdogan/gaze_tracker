"""
debrief.py – Post-flight analysis and matplotlib debrief window.

Loads a saved session JSON and renders:
  • Summary statistics table
  • Pie chart  – inside vs outside time
  • Timeline   – zone colour bar over session duration
  • Gaze heatmap (x,y scatter density)
"""

from __future__ import annotations

import json
import os
from typing import Dict, Any, List, Optional

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

from src.config import ZONE_OUTSIDE, ZONE_INSIDE, ZONE_UNKNOWN

# Try a GUI backend; fall back gracefully so headless imports don't crash.
for _backend in ("TkAgg", "Qt5Agg", "WXAgg", "Agg"):
    try:
        matplotlib.use(_backend)
        break
    except Exception:
        continue


# ─── Color palette (matplotlib RGB 0-1) ──────────────────────────────────────
OUTSIDE_COLOR  = (0.31, 0.78, 1.00)   # sky blue
INSIDE_COLOR   = (0.20, 0.90, 0.47)   # green
UNKNOWN_COLOR  = (0.55, 0.55, 0.55)   # grey


# ─── Public API ───────────────────────────────────────────────────────────────

def show_debrief(session_path: str) -> None:
    """Load session JSON and display the debrief window."""
    try:
        with open(session_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"[debrief] Cannot load session: {exc}")
        return

    _render(data)


def show_debrief_from_stats(stats_dict: Dict[str, Any],
                             session_id: str = "Live Session",
                             events: Optional[List[Dict]] = None) -> None:
    """Display debrief directly from in-memory stats (no file needed)."""
    data = {
        "session_id": session_id,
        "mode":       "test",
        "duration_sec": stats_dict.get("elapsed_sec", 0.0),
        "statistics": {
            "outside_sec":              stats_dict.get("outside_sec", 0.0),
            "inside_sec":               stats_dict.get("inside_sec", 0.0),
            "unknown_sec":              stats_dict.get("unknown_sec", 0.0),
            "outside_pct":              stats_dict.get("outside_pct", 0.0),
            "inside_pct":               stats_dict.get("inside_pct", 0.0),
            "transitions":              stats_dict.get("transitions", 0),
            "blink_count":              stats_dict.get("blink_count", 0),
            "max_outside_fixation_sec": stats_dict.get("max_outside_fixation_sec", 0.0),
            "max_inside_fixation_sec":  stats_dict.get("max_inside_fixation_sec", 0.0),
        },
        "events": events or [],
    }
    _render(data)


# ─── Internal rendering ──────────────────────────────────────────────────────

def _render(data: Dict[str, Any]) -> None:
    st  = data.get("statistics", {})
    evs = data.get("events", [])

    fig = plt.figure(figsize=(16, 9), facecolor="#141414")
    fig.canvas.manager.set_window_title("Flight Debrief")

    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        left=0.06, right=0.97,
        top=0.88,  bottom=0.08,
        hspace=0.55, wspace=0.38,
    )

    # ── Title ─────────────────────────────────────────────────────────────
    duration    = data.get("duration_sec", 0.0)
    session_id  = data.get("session_id", "")
    d_mins      = int(duration) // 60
    d_secs      = int(duration) % 60
    title_str   = (f"FLIGHT DEBRIEF  ·  Session: {session_id}  ·  "
                   f"Duration: {d_mins:02d}:{d_secs:02d}")
    fig.suptitle(title_str, color="white", fontsize=13, fontweight="bold",
                 y=0.95)

    # ── Pie chart ─────────────────────────────────────────────────────────
    ax_pie = fig.add_subplot(gs[0:2, 0])
    _draw_pie(ax_pie, st)

    # ── Timeline ──────────────────────────────────────────────────────────
    ax_tl = fig.add_subplot(gs[0, 1:])
    _draw_timeline(ax_tl, evs, duration)

    # ── Heatmap ───────────────────────────────────────────────────────────
    ax_heat = fig.add_subplot(gs[1, 1:])
    _draw_heatmap(ax_heat, evs)

    # ── Stats table ───────────────────────────────────────────────────────
    ax_tbl = fig.add_subplot(gs[2, :])
    _draw_stats_table(ax_tbl, st, duration)

    plt.show()


# ─── Sub-plots ────────────────────────────────────────────────────────────────

def _draw_pie(ax: plt.Axes, st: Dict) -> None:
    out_s  = st.get("outside_sec", 0.0)
    in_s   = st.get("inside_sec",  0.0)
    unk_s  = st.get("unknown_sec", 0.0)

    sizes  = []
    labels = []
    colors = []

    for label, val, color in [
        ("Outside\nCockpit", out_s, OUTSIDE_COLOR),
        ("Inside\nCockpit",  in_s,  INSIDE_COLOR),
        ("Unknown",          unk_s, UNKNOWN_COLOR),
    ]:
        if val > 0.1:
            sizes.append(val)
            labels.append(label)
            colors.append(color)

    if not sizes:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                color="grey", transform=ax.transAxes)
        ax.set_facecolor("#1e1e1e")
        return

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.75,
        wedgeprops=dict(edgecolor="#141414", linewidth=2),
    )
    for t in texts:
        t.set_color("white")
        t.set_fontsize(9)
    for at in autotexts:
        at.set_color("#141414")
        at.set_fontsize(8)
        at.set_fontweight("bold")

    ax.set_facecolor("#1e1e1e")
    ax.set_title("Gaze Distribution", color="white", fontsize=10, pad=8)


def _draw_timeline(ax: plt.Axes, evs: List[Dict], duration: float) -> None:
    """Colour bar showing zone over time."""
    ax.set_facecolor("#1e1e1e")
    ax.set_title("Gaze Timeline", color="white", fontsize=10)
    ax.set_xlabel("Time (s)", color="grey", fontsize=8)
    ax.tick_params(colors="grey", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    if not evs or duration < 0.1:
        ax.text(0.5, 0.5, "No events recorded",
                ha="center", va="center", color="grey",
                transform=ax.transAxes)
        return

    times = [e["timestamp"] for e in evs]
    zones = [e["zone"]      for e in evs]

    zone_to_y = {ZONE_OUTSIDE: 0.5, ZONE_INSIDE: 0.5, ZONE_UNKNOWN: 0.5}
    zone_colors = {ZONE_OUTSIDE: OUTSIDE_COLOR,
                   ZONE_INSIDE:  INSIDE_COLOR,
                   ZONE_UNKNOWN: UNKNOWN_COLOR}

    # Build segments
    prev_t = 0.0
    for i, (t, z) in enumerate(zip(times, zones)):
        seg_t = t - prev_t
        if seg_t > 0:
            ax.barh(0, seg_t, left=prev_t, height=0.8,
                    color=zone_colors.get(z, UNKNOWN_COLOR), linewidth=0)
        prev_t = t

    # Legend
    patches = [
        mpatches.Patch(color=OUTSIDE_COLOR, label="Outside"),
        mpatches.Patch(color=INSIDE_COLOR,  label="Inside"),
        mpatches.Patch(color=UNKNOWN_COLOR, label="Unknown"),
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=7,
              framealpha=0.3, labelcolor="white")
    ax.set_xlim(0, max(duration, 1.0))
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])


def _draw_heatmap(ax: plt.Axes, evs: List[Dict]) -> None:
    """2-D density scatter of gaze positions (normalised coords)."""
    ax.set_facecolor("#1e1e1e")
    ax.set_title("Gaze Heatmap (screen coords)", color="white", fontsize=10)
    ax.set_xlabel("X (left->right)", color="grey", fontsize=8)
    ax.set_ylabel("Y (top->bottom)", color="grey", fontsize=8)
    ax.tick_params(colors="grey", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    xs = [e["gaze_x"] for e in evs if e["zone"] != ZONE_UNKNOWN]
    ys = [e["gaze_y"] for e in evs if e["zone"] != ZONE_UNKNOWN]

    if len(xs) < 10:
        ax.text(0.5, 0.5, "Insufficient data",
                ha="center", va="center", color="grey",
                transform=ax.transAxes)
        return

    xs_arr = np.array(xs)
    ys_arr = np.array(ys)

    # Kernel-density-ish: use 2D histogram as background
    h, xe, ye = np.histogram2d(xs_arr, ys_arr, bins=30,
                                range=[[0, 1], [0, 1]])
    h = np.log1p(h.T)
    ax.imshow(h, extent=[0, 1, 1, 0], aspect="auto",
              cmap="inferno", interpolation="bilinear", alpha=0.85)

    # Divider line between zones
    from src.config import PANEL_START_NORM
    ax.axhline(PANEL_START_NORM, color="cyan", linewidth=0.8,
               linestyle="--", alpha=0.6)
    ax.text(0.01, PANEL_START_NORM - 0.03, "↑ Outside",
            color="cyan", fontsize=7, alpha=0.8)
    ax.text(0.01, PANEL_START_NORM + 0.05, "↓ Inside",
            color="cyan", fontsize=7, alpha=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)


def _draw_stats_table(ax: plt.Axes, st: Dict, duration: float) -> None:
    """Key statistics as a text table."""
    ax.set_facecolor("#1e1e1e")
    ax.axis("off")
    ax.set_title("Session Statistics", color="white", fontsize=10,
                 loc="left", pad=6)

    out_s  = st.get("outside_sec", 0.0)
    in_s   = st.get("inside_sec",  0.0)
    out_p  = st.get("outside_pct", 0.0)
    in_p   = st.get("inside_pct",  0.0)
    trans  = st.get("transitions", 0)
    blinks = st.get("blink_count", 0)
    max_out = st.get("max_outside_fixation_sec", 0.0)
    max_in  = st.get("max_inside_fixation_sec",  0.0)

    tpm = trans / (duration / 60) if duration > 0 else 0.0

    rows = [
        ("Total duration",           f"{int(duration)//60:02d}:{int(duration)%60:02d}"),
        ("Time outside cockpit",     f"{out_s:.1f} s  ({out_p:.1f}%)"),
        ("Time inside cockpit",      f"{in_s:.1f} s  ({in_p:.1f}%)"),
        ("Zone transitions",         f"{trans}  ({tpm:.1f}/min)"),
        ("Max outside fixation",     f"{max_out:.1f} s"),
        ("Max inside fixation",      f"{max_in:.1f} s"),
        ("Blinks detected",          f"{blinks}"),
    ]

    col_x  = [0.0, 0.22, 0.44, 0.66, 0.88]
    # Split into two columns of rows
    half   = (len(rows) + 1) // 2
    col1   = rows[:half]
    col2   = rows[half:]

    def _draw_rows(col: list, x_off: float) -> None:
        for i, (lbl, val) in enumerate(col):
            y = 0.82 - i * 0.22
            ax.text(x_off,        y, lbl, color="grey",  fontsize=8,
                    transform=ax.transAxes, va="top")
            ax.text(x_off + 0.18, y, val, color="white", fontsize=9,
                    fontweight="bold", transform=ax.transAxes, va="top")

    _draw_rows(col1, 0.02)
    _draw_rows(col2, 0.52)
