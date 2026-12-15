"""Animated GIF of a few demo trips (same content as the viewer).

python make_gif.py demo.json out.gif [n_trips]
"""

import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

SEA, LAND, COAST, INK, MUTE, ACC, TRUE = (
    "#0b1d2e",
    "#1f3a4f",
    "#3d6a86",
    "#e8f1f7",
    "#8fa9bd",
    "#ffb547",
    "#4fe3a1",
)
D = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3
C = {c["id"]: c for c in D["classes"]}
KX = np.cos(np.radians(56))


def name(c):
    if c["kind"] == "other":
        return "elsewhere"
    return (
        c["name"].split("(")[-1].rstrip(")")
        if c["kind"] == "berth"
        else c["name"]
    )


def story(t):
    """Trips where the model's confidence grows: rising p_true, to a port."""
    p = [s["p_true"] for s in t["steps"]]
    return (p[-1] - p[0]) + 0.3 * (C[t["dst"]]["kind"] == "berth") if p else -9


trips = sorted(D["trips"], key=story, reverse=True)[:N]
SUB = 4  # sub-frames between two cuts
frames = [
    (ti, si, f)
    for ti, t in enumerate(trips)
    for si in range(len(t["steps"]))
    for f in range(SUB)
]

fig = plt.figure(figsize=(9.6, 5.4), dpi=90, facecolor=SEA)
ax = fig.add_axes([0, 0, 0.62, 1], facecolor=SEA)
bx = fig.add_axes([0.66, 0.45, 0.31, 0.36], facecolor=SEA)
tx = fig.add_axes([0.66, 0.08, 0.31, 0.25], facecolor=SEA)
land = (
    D["land"]["coordinates"]
    if D["land"]["type"] == "MultiPolygon"
    else [D["land"]["coordinates"]]
)


def base():
    ax.clear()
    ax.set_facecolor(SEA)
    for poly in land:
        ring = np.array(poly[0])
        ax.add_patch(
            Polygon(
                np.c_[ring[:, 0] * KX, ring[:, 1]], fc=LAND, ec=COAST, lw=0.4
            )
        )
    for c in D["classes"]:
        if c["lat"] is not None:
            ax.plot(
                c["lon"] * KX,
                c["lat"],
                "o",
                ms=3,
                color="#5b86a6" if c["kind"] == "gate" else "#9fc3dc",
            )
    ax.set_xlim(2.8 * KX, 16.2 * KX)
    ax.set_ylim(53.4, 59.2)
    ax.set_aspect("equal")
    ax.axis("off")


def frame(i):
    ti, si, f = frames[i]
    t = trips[ti]
    s = t["steps"][si]
    nxt = t["steps"][min(si + 1, len(t["steps"]) - 1)]
    h = s["t"] + f / SUB * (nxt["t"] - s["t"])
    base()
    tr = np.array(t["track"])
    past, fut = tr[tr[:, 2] <= h], tr[tr[:, 2] >= h]
    ax.plot(fut[:, 1] * KX, fut[:, 0], "--", color=TRUE, lw=1, alpha=0.5)
    ax.plot(past[:, 1] * KX, past[:, 0], color=INK, lw=1.8)
    if len(past):
        x, y = past[-1, 1] * KX, past[-1, 0]
        for k, p in s["top"]:
            c = C[k]
            if c["lat"] is None or p < 0.03:
                continue
            ax.annotate(
                "",
                (c["lon"] * KX, c["lat"]),
                (x, y),
                arrowprops=dict(
                    arrowstyle="-",
                    color=ACC,
                    lw=0.5 + 7 * p,
                    alpha=0.35 + 0.65 * p,
                    connectionstyle="arc3,rad=.15",
                ),
            )
        ax.plot(x, y, "o", ms=7, color="white")
    d = C[t["dst"]]
    if d["lat"] is not None:
        ax.plot(d["lon"] * KX, d["lat"], "o", ms=7, color=TRUE)
        ax.text(
            d["lon"] * KX + 0.08,
            d["lat"] + 0.08,
            name(d),
            color=TRUE,
            fontsize=9,
        )
    for txt in list(fig.texts):
        txt.remove()
    fig.text(0.66, 0.965, "Where and when?", color=INK, fontsize=14,
             weight="bold", va="top")
    fig.text(0.66, 0.915, f"{t['ship_type']} ship, {s['t']:.1f} h sailed, "
             f"{s['hours_left']:.1f} h to go", color=MUTE, fontsize=9.5,
             va="top")
    # where
    bx.clear()
    bx.set_facecolor(SEA)
    top = s["top"][:5]
    if t["dst"] not in [k for k, _ in top]:  # always show the truth
        top = top[:4] + [[t["dst"], s["p_true"]]]
    names = [name(C[k]) for k, _ in top][::-1]
    vals = [p for _, p in top][::-1]
    cols = [TRUE if k == t["dst"] else ACC for k, _ in top][::-1]
    bx.barh(names, vals, color=cols)
    bx.set_xlim(0, 1)
    bx.set_title("Where: next stop", color=MUTE, fontsize=10, loc="left")
    bx.tick_params(colors=MUTE, labelsize=8.5)
    for sp in bx.spines.values():
        sp.set_visible(False)
    # when
    tx.clear()
    tx.set_facecolor(SEA)
    e = D["time_edges"]
    q = np.array(s["when_true"])
    tb = max(i for i in range(len(q)) if s["hours_left"] >= e[i])
    tx.bar(
        range(len(q)),
        q,
        color=[TRUE if i == tb else ACC for i in range(len(q))],
    )
    tx.set_xticks(range(0, len(q), 2))
    tx.set_xticklabels([f"{e[i]:g}" for i in range(0, len(q), 2)])
    tx.set_yticks([])
    tx.set_title(
        "When: hours left (green: truth)", color=MUTE, fontsize=10, loc="left"
    )
    tx.tick_params(colors=MUTE, labelsize=8)
    for sp in tx.spines.values():
        sp.set_visible(False)
    return []


anim = FuncAnimation(fig, frame, frames=len(frames), blit=False)
anim.save(OUT, writer=PillowWriter(fps=10))
print(OUT, len(frames), "frames")
