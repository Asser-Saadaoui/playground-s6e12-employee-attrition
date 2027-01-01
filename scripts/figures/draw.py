"""Draws the README figures from figures/numbers.json and scores.csv, each one for the light and the dark theme of GitHub: python scripts/figures/draw.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
D = json.load(open(ROOT / "figures/numbers.json"))
S = pd.read_csv(ROOT / "scores.csv")
S["n"] = S["file"].str[:2].astype(int)
S = S.set_index("n")
THEMES = {"light": dict(bg="#ffffff", ink="#191919", soft="#666666", grid="#e7e7e7", mute="#c2c2c2", blue="#257de0", orange="#f47230"),
          "dark": dict(bg="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#262c36", mute="#4b5563", blue="#338ced", orange="#e76624")}
FLAWED = [4, 5, 6]


def page(title, sub, h, w=9.0, **kw):
    """One figure with a title and a line under it. Returns the axes."""
    fig, ax = plt.subplots(figsize=(w, h), **kw)
    top = 1 - 0.95 / h
    fig.subplots_adjust(left=0.09, right=0.975, top=top, bottom=0.62 / h)
    fig.text(0.015, 1 - 0.20 / h, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.015, 1 - 0.50 / h, sub, fontsize=10, color=T["soft"], va="top")
    return fig, ax


def dots(ax, x, y, color, s=70, **kw):
    ax.scatter(x, y, s=s, color=color, edgecolor=T["bg"], linewidth=1.6, zorder=3, **kw)


def note(ax, text, xy, dxy, strong=False, **kw):
    ax.annotate(text, xy, xytext=dxy, textcoords="offset points", fontsize=9, color=T["ink"] if strong else T["soft"], fontweight="bold" if strong else None, **kw)


def score_path():
    fig, ax = page("From the first file to the final", "Private score of files 01 to 18, in the order they were sent. Orange: files whose CV was too high.", 4.3)
    s = S.loc[1:18]
    ax.grid(axis="y")
    ax.plot(s.index, s["private"], color=T["blue"], lw=2, zorder=2)
    ok = ~s.index.isin(FLAWED)
    dots(ax, s.index[ok], s["private"][ok], T["blue"])
    dots(ax, s.index[~ok], s["private"][~ok], T["orange"])
    for n, text, d, ha in ((1, "three simple models", (9, -3), "left"), (2, "+ 16 public models", (9, -5), "left"), (3, "+ 26 more", (0, 10), "center"), (7, "small networks alone", (8, -12), "left"),
                           (8, "only our own models", (9, -5), "left"), (13, "+ 19 GPT-2 readers", (-4, 11), "right"), (17, "+ two networks\non a GAM", (4, -32), "center")):
        note(ax, text, (n, s["private"][n]), d, ha=ha)
    note(ax, "the final  0.83908", (18, s["private"][18]), (-10, 2), True, ha="right")
    ax.set_xticks(s.index, [f"{i:02d}" for i in s.index])
    ax.set_ylim(0.8374, 0.8392)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_xlabel("file")
    return fig


def drivers():
    names = {"engagement_score": "engagement score", "burnout_score": "burnout score", "manager_support_score": "manager support score", "work_life_balance_score": "work-life balance score",
             "overtime_hours_per_week": "overtime, hours per week", "salary_hike_pct": "last salary raise, %"}
    fig, axes = page("Who leaves?", "Share of leavers in ten groups of about 70,000 employees, for six strong columns. Dashed: all employees, 17.8 %.", 5.6, nrows=2, ncols=3, sharey=True)
    fig.subplots_adjust(hspace=0.52, wspace=0.10)
    for ax, (c, name) in zip(axes.flat, names.items()):
        r = np.array(D["rates"][c])
        ax.grid(axis="y")
        ax.axhline(D["share_yes"], color=T["soft"], lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.plot(r[:, 0], r[:, 1], color=T["blue"], lw=2, zorder=2)
        dots(ax, r[:, 0], r[:, 1], T["blue"], 34)
        ax.set_title(name, loc="left", fontsize=10.5, color=T["ink"])
        ax.set_ylim(0, 0.58)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    return fig


def employee():
    e = D["employee"]
    rows = sorted(e["columns"], key=lambda t: -abs(t[2]))
    top, rest = rows[:12], rows[12:]
    top = sorted(top, key=lambda t: t[2])
    names = [f"{c.replace('_', ' ')} = {v}" for c, v, _ in top]
    val = [v for *_, v in top]
    names.insert(0, f"the other {len(rest)} columns together")
    val.insert(0, sum(v for *_, v in rest))
    fig, ax = page("How the GPT-2 readers judge one employee", f"Evidence of every column, mean of the readers. The sum is {e['score']:+.2f}, higher than for {e['higher_than']:.0%} of all employees. This one did leave.", 5.0)
    fig.subplots_adjust(left=0.30)
    ax.grid(axis="x")
    ax.barh(range(len(val)), val, height=0.62, color=[T["orange"] if v > 0 else T["blue"] for v in val], zorder=2)
    ax.axvline(0, color=T["mute"], lw=1, zorder=3)
    for i, v in enumerate(val):
        ax.annotate(f"{v:+.2f}", (v, i), xytext=(5 if v > 0 else -5, 0), textcoords="offset points", ha="left" if v > 0 else "right", va="center", fontsize=9, color=T["soft"])
    ax.set_yticks(range(len(val)), names)
    ax.set_xlim(-0.33, 0.37)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.1f}" if abs(v) > 0.01 else "0")
    ax.set_xlabel("log P(value | Yes) − log P(value | No):  left speaks for staying, right for leaving")
    return fig


def readers():
    fig, ax = page("Many readers are better than one, up to a point", "CV of the mean of k networks, each with its own column order. Line: average of ten random draws, band: lowest to highest.", 4.2)
    ax.grid(axis="y")
    for name, color, label in (("gpt2", T["blue"], "GPT-2 readers"), ("small", T["orange"], "small networks")):
        k, m, lo, hi = np.array(D["curves"][name]).T
        ax.fill_between(k, lo, hi, color=color, alpha=0.15, lw=0, zorder=1)
        ax.plot(k, m, color=color, lw=2, zorder=2, label=label)
        dots(ax, k, m, color, 40)
        note(ax, f"{label}  {m[-1]:.5f}", (k[-1], m[-1]), (0, -18), True, ha="right" if name == "gpt2" else "center")
        note(ax, f"one alone  {m[0]:.5f}", (k[0], m[0]), (-10, -3), ha="right")
    note(ax, "19 readers, used in the final", (19, dict((a[0], a[1]) for a in D["curves"]["gpt2"])[19]), (0, 12), ha="center")
    ax.set_xlim(-10, 52.5)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_ylim(0.8358, 0.83785)
    ax.set_yticks([0.8360, 0.8364, 0.8368, 0.8372, 0.8376])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_xlabel("number of networks in the mean")
    return fig


# "highest jump" of every source and the jumps of the files left out, from the output of notebook 06
CLEAN = {"ours": 0.0, "mamarin": 19.7, "dimitrios": 13.9, "vedant": 8.1, "next2060": 13.1, "yekenot": 7.5, "samet": 14.6, "giraffe": 20.2, "jinusun": 18.4, "goodpjw": 21.3}
TENFOLD = [909, 490, 302, 350, 994, 940, 863, 833, 747, 435, 409, 2297, 3555, 2764, 644, 760, 117, 166, 383, 47]


def fold_check():
    fig, ax = page("20 public files had seen part of the answers", "The jump between the two halves of a fold. Around 10 is normal, a file made on 10 folds stands out.", 2.9)
    fig.subplots_adjust(left=0.24)
    clean = [v for v in CLEAN.values() if v > 0]
    ax.grid(axis="x")
    dots(ax, clean, [1] * len(clean), T["blue"])
    dots(ax, TENFOLD, [0] * len(TENFOLD), T["orange"])
    ax.set_xscale("log")
    ax.set_xlim(5, 5000)
    ax.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([0, 1], ["left out, 20 files", "kept, the highest\nof each public source"])
    ax.set_xlabel("jump (log scale)")
    return fig


def cv_private():
    fig, ax = page("A clean CV predicts the private score", "Rank correlation 0.64, without the three orange files 0.99. Files 01 and 07 are further down, outside the picture.", 4.6)
    ax.grid()
    s = S.loc[1:18].dropna(subset=["cv"]).drop([1, 7])
    ok = ~s.index.isin(FLAWED)
    dots(ax, s["cv"][ok], s["private"][ok], T["blue"], label="passed the fold check")
    dots(ax, s["cv"][~ok], s["private"][~ok], T["orange"], label="10-fold files or a label leak inside")
    for n, text, d, ha in ((2, "02  16 public models + our three", (10, -4), "left"), (3, "03  46 models", (-10, -4), "right"), (10, "09 to 12  62 and 122 models", (-10, 0), "right"), (8, "08  only our own models", (0, 10), "center"),
                           (14, "13 to 15  + our GPT-2 readers", (-10, 2), "right"), (17, "17  our best stack", (-10, 4), "right"), (4, "04", (10, -4), "left"), (5, "05", (0, -17), "center"), (6, "06", (-10, -12), "right")):
        note(ax, text, (s["cv"][n], s["private"][n]), d, ha=ha)
    note(ax, "18  the final", (s["cv"][18], s["private"][18]), (-10, -3), True, ha="right")
    ax.set_xlim(0.83728, 0.83812)
    ax.set_ylim(0.83845, 0.83915)
    ax.set_xticks([0.8374, 0.8376, 0.8378, 0.8380])
    ax.set_yticks([0.8386, 0.8388, 0.8390])
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_xlabel("CV (ROC AUC, 5 folds)")
    ax.set_ylabel("private score")
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=T["soft"], handletextpad=0.3)
    return fig


GAINS = [("mix with two public stacks", 11.7), ("two public networks that start from a GAM", 4.8), ("mean of 19 own GPT-2 readers", 4.1), ("first public GPT-2 reader", 4.0), ("a second one with the same recipe", 1.8),
         ("our DistilGPT-2 reader, columns reversed", 1.4), ("one penalty per family of models", 1.4), ("mean of 51 GPT-2 readers instead of 19", 0.3), ("a transformer that fills in hidden values", 0.2),
         ("trees that see how surprising each value is", 0.0), ("60 more public models of known kinds", -0.8), ("a stacker trained with a ranking loss", -3.0)]


def gains():
    fig, ax = page("What moved the score", "Gain in CV when the step was added to the stack, in units of 0.00001 AUC.", 4.7)
    fig.subplots_adjust(left=0.36)
    names, v = zip(*GAINS[::-1])
    ax.grid(axis="x")
    ax.barh(range(len(v)), v, height=0.62, color=[T["blue"] if x > 0 else T["orange"] for x in v], zorder=2)
    ax.axvline(0, color=T["mute"], lw=1, zorder=3)
    for i, x in enumerate(v):
        ax.annotate(f"{x:+.1f}" if x else "0.0", (x, i), xytext=(5 if x >= 0 else -5, 0), textcoords="offset points", ha="left" if x >= 0 else "right", va="center", fontsize=9, color=T["soft"])
    ax.set_yticks(range(len(v)), names)
    ax.set_xlim(-4.2, 13)
    return fig


def teams():
    t = np.array(D["teams"])
    fig, ax = page("A high public score was often a fitted one", f"Every dot is a team. Of the 333 other teams above 0.8405 on public (dashed), 327 finished below us.", 4.8)
    ax.grid()
    ax.scatter(t[:, 0], t[:, 1], s=13, color=T["soft"], alpha=0.35, lw=0, zorder=2, rasterized=True)
    ax.axvline(0.8405, color=T["soft"], lw=1.2, ls=(0, (6, 4)), zorder=1)
    for n, color, text, d, ha in ((18, T["blue"], "file 18, our final\n0.83920 public, 0.83908 private", (-8, 12), "right"), (19, T["orange"], "file 19, fitted to the public score\n0.84639 public, 0.83257 private", (-12, -34), "right")):
        dots(ax, [S["public"][n]], [S["private"][n]], color, 110)
        note(ax, text, (S["public"][n], S["private"][n]), d, True, ha=ha)
    ax.set_xlim(0.8300, 0.8490)
    ax.set_xticks([0.830, 0.834, 0.838, 0.842, 0.846])
    ax.set_ylim(0.8290, 0.8410)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xlabel("public score")
    ax.set_ylabel("private score")
    return fig


def groups():
    g = D["groups"]
    fig, ax = page("What an AUC of 0.838 looks like", "Train rows in 20 equal groups, ordered by the prediction of file 18 for rows it did not see. Dashed: all employees, 17.8 %.", 3.9)
    ax.grid(axis="y")
    ax.bar(range(1, 21), g, width=0.72, color=T["blue"], zorder=2)
    ax.axhline(D["share_yes"], color=T["soft"], lw=1.2, ls=(0, (6, 4)), zorder=3)
    for i in (0, 19):
        ax.annotate(f"{g[i]:.1%}", (i + 1, g[i]), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks([1, 5, 10, 15, 20], ["1\nlowest risk", "5", "10", "15", "20\nhighest risk"])
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_ylabel("share of leavers")
    return fig


for theme, T in THEMES.items():
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 10, "figure.facecolor": T["bg"], "axes.facecolor": T["bg"], "text.color": T["ink"], "axes.labelcolor": T["soft"], "xtick.color": T["soft"],
                         "ytick.color": T["soft"], "axes.edgecolor": T["mute"], "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False, "xtick.bottom": False,
                         "ytick.left": False, "grid.color": T["grid"], "grid.linewidth": 1, "axes.axisbelow": True})
    for f in (score_path, drivers, employee, readers, fold_check, cv_private, gains, teams, groups):
        fig = f()
        fig.savefig(ROOT / f"figures/{f.__name__}_{theme}.png", dpi=170)
        plt.close(fig)
