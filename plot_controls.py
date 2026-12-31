"""Plot the measured gain curves and paired rescaling changes using Matplotlib."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from analyze import read
from analyze_controls import DEFAULT, SCALAR, SPATIAL
from protocol import DATA, OIL_30


OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "axes.axisbelow": True, "axes.grid": True, "grid.linewidth": 0.7,
    "grid.color": "#DEE6ED", "axes.titleweight": "bold", "axes.titlepad": 9,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
    "font.size": 11, "axes.titlesize": 12, "text.color": "#142C40",
    "axes.labelcolor": "#142C40", "xtick.color": "#142C40", "ytick.color": "#142C40",
})
records = {(r["style"], r["arm"], r["sample_id"]): [float(r["clip_img"]), float(r["edge_f1"])]
           for r in read(DATA / "per_image.csv") + read(DATA / "followup.csv")}


def points(style, arm):
    return np.array([records[style, arm, i] for i in OIL_30])


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.06,
                metadata={"Author": "", "Title": name})
    plt.close(fig)


def curves():
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.8))
    fig.subplots_adjust(top=.87, bottom=.105, left=.09, right=.97, hspace=.54, wspace=.24)
    for col, style in enumerate(("oil", "pastel")):
        x0, x1, y0, y1 = (.601, .632, .581, .648) if not col else (.571, .613, .554, .626)
        for row, ax in enumerate(axes[:, col]):
            for arms, color, mark, label in ((SCALAR, "#15558A", "o", "Scalar"),
                                              (SPATIAL, "#078572", "s", "Spatial")):
                x, y = np.array([points(style, a).mean(0) for a in arms]).T
                ax.plot(x, y, color=color, marker=mark, ms=6.7, mec="white", mew=.6,
                        label=label, lw=1.6)
                for i, xy in enumerate(zip(x, y)):
                    if arms is SCALAR and not row:
                        offset = (-4, -11) if i < 5 else (-10, -9)
                        if not col and i == 2:
                            offset = (-14, -10)
                        if i == 3:
                            offset = (-7, -8) if not col else (-17, -9)
                        ax.annotate(f"{.5 + .1*i:.1f}", xy, xytext=offset, ha="right",
                                    textcoords="offset points", color=color, fontsize=10)
                    if arms is SPATIAL and row:
                        dx, dy = [(-7, 5), (8, 2), (8, 2)][i]
                        ax.annotate(f"{1 + .1*i:.1f}", xy, xytext=(dx, dy),
                                    ha="right" if dx < 0 else "left", color=color,
                                    textcoords="offset points", fontsize=10)
            for arm, c, mark, legend in (
                (DEFAULT, "#BE4D16", "D", "Default CRR"),
                ("crr_lam10_g10", "#69509A", "^", "Full retention"),
                ("ramp06_10", "#172B3C", "X", "Ramp"),
                ("no_rescale", "#A43565", "P", "No rescaling"),
            ):
                ax.plot(*points(style, arm).mean(0), c=c, marker=mark, ms=8.6, lw=0,
                        mec="white", mew=.6, label=legend)
            letter = "abcd"[row * 2 + col]
            title = style.capitalize() + ("  /  detail" if row else "")
            ax.set_title(f"({letter})  {title}", loc="left")
            if not col:
                ax.set_ylabel("Edge-F1")
            if row:
                ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="CLIP-Im")
                ax.set_xticks([.605, .615, .625] if not col else [.58, .59, .60, .61])
            else:
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, lw=1.0, ls="--",
                                       ec="#788996", fill=False, zorder=1))
                ax.set(ylim=(.510, .71), yticks=[.52, .56, .60, .64, .68])
                if col:
                    ax.set(xlim=(.355, .65), xticks=[.4, .46, .52, .58, .64])
                else:
                    ax.set(xlim=(.515, .646), xticks=[.52, .55, .58, .61, .64])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=6,
               frameon=False, handletextpad=.1, columnspacing=.7, fontsize=10.2)
    save(fig, "controls")


def rescaling():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.55), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=.11)
    for j, (ax, style, color) in enumerate(zip(axes, ("oil", "pastel"), ("#BD5019", "#08776A"))):
        y, x = (points(style, DEFAULT) - points(style, "no_rescale")).T
        ax.set(xticks=[-.2, -.1, 0, .1], yticks=[0, .1, .2, .3], xlim=(-.25, .15),
               ylim=(-.057, .36), xlabel="Change in Edge-F1")
        ax.axvline(0, lw=1, c="#6C8798")
        ax.axhline(0, lw=1, c="#6C8798")
        ax.scatter(x, y, facecolor=color, alpha=.8, s=35, edgecolor="white", lw=.5)
        ax.scatter(x.mean(), y.mean(), marker="D", s=75, c="#132B40", edgecolor="white", lw=.9, zorder=5)
        ax.set_title(["(a)  Oil", "(b)  Pastel"][j], loc="left")
        ax.text(.03, .92, str(sum((x < 0) & (y > 0))) + "/30", fontweight="bold",
                color=color, transform=ax.transAxes)
    axes[0].set_ylabel("Change in CLIP-Im")
    save(fig, "rescaling")


if __name__ == "__main__":
    curves()
    rescaling()
