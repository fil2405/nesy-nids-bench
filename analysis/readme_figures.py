"""Figures of the README, from the values of the thesis tables.

    python analysis/readme_figures.py [--out docs/figures]

macro_f1.png: test macro-F1 of the final runs, mean and sample deviation over seeds 0-9 (Table 10.1).
e13_cost.png: time per epoch of LTN-full against added axiom copies, ratio to the base (Table C.9).
The cost curve of NSL-KDD is converted from thesis/Images/cost_nslkdd.pdf with pdftoppm.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ("#257de0", "#f47230", "#00b894")
OTHER = "#9a9a9a"

ARMS = ("MLP-CE, no weights", "MLP-CE, weights", "1D-CNN", "LTN-sup", "LTN-full", "Random Forest", "XGBoost")
MACRO_F1 = {  # (mean, sd) per arm, in the order of ARMS
    "NSL-KDD": ((0.5664, 0.0278), (0.6033, 0.0169), (0.5791, 0.0271), (0.5670, 0.0128), (0.5678, 0.0180),
                (0.5690, 0.0070), (0.5333, 0.0209)),
    "CIC-IDS2017": ((0.9480, 0.0214), (0.9541, 0.0138), (0.9578, 0.0093), (0.9324, 0.0077), (0.9431, 0.0138),
                    (0.9748, 0.0001), (0.9656, 0.0045)),
    "CIC-DDoS2019": ((0.9886, 0.0027), (0.9912, 0.0013), (0.9901, 0.0049), (0.9914, 0.0021), (0.9933, 0.0011),
                     (0.9878, 0.0021), (0.9693, 0.0095)),
}
COPIES = (0, 2, 4, 6, 8)
E13_RATIO = {
    "NSL-KDD": (1.000, 1.072, 1.111, 1.076, 1.249),
    "CIC-IDS2017": (1.000, 1.042, 1.052, 1.121, 1.154),
    "CIC-DDoS2019": (1.000, 1.089, 1.273, 1.364, 1.292),
}


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def macro_f1(out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (ds, vals) in zip(axes, MACRO_F1.items()):
        for i, (arm, (m, sd)) in enumerate(zip(ARMS, vals)):
            color = SERIES[1] if arm == "LTN-full" else SERIES[0] if arm == "LTN-sup" else OTHER
            ax.errorbar(m, i, xerr=sd, fmt="o", ms=7, color=color, ecolor=color, elinewidth=2, capsize=0,
                        mec="white", mew=1.5)
        lo = min(m - sd for m, sd in vals)
        hi = max(m + sd for m, sd in vals)
        pad = (hi - lo) * 0.15
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(ds, color=INK, fontsize=11, loc="left")
        style(ax)
    axes[0].set_yticks(range(len(ARMS)), ARMS)
    axes[0].invert_yaxis()
    for label in axes[0].get_yticklabels():
        label.set_color(INK if label.get_text().startswith("LTN") else MUTED)
    fig.supxlabel("Test macro-F1, mean ± sample deviation over 10 seeds (x axis zoomed per dataset)",
                  color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "macro_f1.png", dpi=160, facecolor="white")
    plt.close(fig)


def e13_cost(out):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for color, (ds, ratio) in zip(SERIES, E13_RATIO.items()):
        ax.plot(COPIES, ratio, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=ds)
        ax.annotate(ds, (COPIES[-1], ratio[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9)
    ax.set_xticks(COPIES)
    ax.set_xlim(-0.3, 10.5)
    ax.set_xlabel("Axiom copies added to the knowledge base", color=MUTED, fontsize=9)
    ax.set_ylabel("Time per epoch / base", color=MUTED, fontsize=9)
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "e13_cost.png", dpi=160, facecolor="white")
    plt.close(fig)


def cost_curve(out):
    pdf = ROOT / "thesis/Images/cost_nslkdd.pdf"
    if not shutil.which("pdftoppm"):
        print("pdftoppm not found, cost_nslkdd.png skipped")
        return
    subprocess.run(["pdftoppm", "-png", "-r", "160", "-singlefile", str(pdf), str(out / "cost_nslkdd")], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "docs/figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    macro_f1(out)
    e13_cost(out)
    cost_curve(out)
    print(out)


if __name__ == "__main__":
    main()
