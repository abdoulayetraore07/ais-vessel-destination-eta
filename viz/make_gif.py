"""Animated GIF of a few demo trips: the 25 scenarios as the ship sails
(same content as the viewer).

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


def name(c):
    if c["kind"] == "other":
        return "elsewhere"
    return (
        c["name"].split("(")[-1].rstrip(")")
        if c["kind"] == "berth"
        else c["name"]
    )


def spread(st):
    p = np.array(st["scen"])[:, -1]
    return float(np.linalg.norm(p - p.mean(0), axis=1).mean())


def story(t):
    """Trips that show the point: wide clouds early, that tighten, to a
    port."""
    if len(t["steps"]) < 6:
        return -9
    sp = [spread(st) for st in t["steps"]]
    berth = C[t["dst"]]["kind"] == "berth"
    return np.mean(sp[:5]) - np.mean(sp[-5:]) + 30 * berth


trips = sorted(D["trips"], key=story, reverse=True)[:N]
SUB = 2  # frames per cut
frames = [(ti, si) for ti, t in enumerate(trips)
          for si in range(len(t["steps"])) for _ in range(SUB)]
fig = plt.figure(figsize=(9.6, 5.4), dpi=80, facecolor=SEA)
ax = fig.add_axes([0, 0, 0.64, 1], facecolor=SEA)
bx = fig.add_axes([0.69, 0.12, 0.28, 0.45], facecolor=SEA)
land = D["land"]["coordinates"]
HZ = D["horizons"]


def box(t):
    pts = [p for st in t["steps"] for sc in st["scen"] for p in sc]
    pts += [p for st in t["steps"] for p in st["truth"]]
    pts += [[x, y] for x, y, _ in t["track"]]
    a = np.array(pts)
    lo, hi = a.min(0) - 20, a.max(0) + 20
    c, r = (lo + hi) / 2, max((hi - lo).max() / 2, 60)
    return c[0] - r * 1.1, c[0] + r * 1.1, c[1] - r, c[1] + r


BOX = [box(t) for t in trips]


def frame(i):
    ti, si = frames[i]
    t, s = trips[ti], trips[ti]["steps"][si]
    ax.clear()
    ax.set_facecolor(SEA)
    for poly in land:
        ax.add_patch(Polygon(np.array(poly[0]), fc=LAND, ec=COAST, lw=0.4))
    for c in D["classes"]:
        if c["x"] is not None:
            ax.plot(c["x"], c["y"], "o", ms=3,
                    color="#5b86a6" if c["kind"] == "gate" else "#9fc3dc")
    tr = np.array(t["track"])
    past = tr[tr[:, 2] <= s["t"]]
    if len(past):
        ax.plot(past[:, 0], past[:, 1], color=INK, lw=1.8)
        x0 = past[-1, :2]
    else:
        x0 = tr[0, :2]
    for sc in s["scen"]:
        sc = np.array(sc)
        ax.plot(np.r_[x0[0], sc[:, 0]], np.r_[x0[1], sc[:, 1]], color=ACC,
                lw=0.9, alpha=0.45)
        ax.plot(sc[-1, 0], sc[-1, 1], "o", ms=3, color=ACC)
    tt = np.array(s["truth"])
    ax.plot(np.r_[x0[0], tt[:, 0]], np.r_[x0[1], tt[:, 1]], "o-", color=TRUE,
            lw=2, ms=3.5)
    ax.plot(*x0, "o", ms=7, color="white")
    b = BOX[ti]
    ax.set_xlim(b[0], b[1])
    ax.set_ylim(b[2], b[3])
    ax.set_aspect("equal")
    ax.axis("off")
    for txt in list(fig.texts):
        txt.remove()
    fig.text(0.69, 0.965, "Port Oracle", color=INK, fontsize=14,
             weight="bold", va="top")
    fig.text(0.69, 0.915, "Where will it be in 1 to 24 h?", color=MUTE,
             fontsize=10, va="top")
    fig.text(0.69, 0.84, f"{t['ship_type']} ship, {s['t']:.1f} h sailed\n"
             f"to {name(C[t['dst']])}, {s['hours_left']:.1f} h to go",
             color=INK, fontsize=9.5, va="top")
    fig.text(0.69, 0.69, "orange: 25 scenarios (B5)\ngreen: where it went\n"
             "(straight segments between the 6 horizons)",
             color=MUTE, fontsize=8.5, va="top")
    bx.clear()
    bx.set_facecolor(SEA)
    sc = np.array(s["scen"])
    d = np.linalg.norm(sc - tt[None], axis=2)
    bx.boxplot(d, showfliers=False, widths=0.6,
               medianprops=dict(color=TRUE, lw=2),
               boxprops=dict(color=ACC), whiskerprops=dict(color=ACC),
               capprops=dict(color=ACC))
    bx.set_xticks(range(1, len(HZ) + 1), [f"+{h}" for h in HZ])
    bx.set_title("km to the truth, by horizon (h)", color=MUTE, fontsize=9,
                 loc="left")
    bx.tick_params(colors=MUTE, labelsize=8)
    for sp in bx.spines.values():
        sp.set_visible(False)
    return []


anim = FuncAnimation(fig, frame, frames=len(frames), blit=False)
anim.save(OUT, writer=PillowWriter(fps=4))
print(OUT, len(frames), "frames")
