"""Create all per-feature baseline figures; run from the repository root."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import gaussian_kde

DATASETS = ("tumor_neuron", "nontumor_neuron")
LABELS = ("Tumor", "Nontumor")
COLORS = ("#C64B4B", "#347BB5")
OUTPUT = Path("figures/per_feature")
FEATURES = (
    ("gc_content", "GC content", "Fraction"),
    ("at_skew", "AT skew", "(A − T) / (A + T)"),
    ("gc_skew", "GC skew", "(G − C) / (G + C)"),
    ("poly_a_length", "Longest poly-A run", "Length (bp)"),
    ("cpg_density", "CpG density", "CpG sites / 100 bp"),
)


def save_figure(fig, name):
    fig.savefig(OUTPUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {OUTPUT / (name + '.png')}", flush=True)


def plot_scalar(frames, column, title, unit):
    values = [frame[column].dropna().to_numpy() for frame in frames]
    if column == "cpg_density":
        values = [v * 100 for v in values]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.15, top=0.78, wspace=0.25)
    fig.suptitle(title, x=0.11, y=0.96, ha="left", fontsize=24, fontweight="bold")
    for ax, kind in zip(axes, ("box", "violin")):
        if kind == "box":
            artists = ax.boxplot(
                values, positions=[1, 2], widths=0.45, patch_artist=True,
                whis=1.5, medianprops={"color": "#202B38", "linewidth": 1.8},
                flierprops={"marker": "o", "markersize": 3, "alpha": 0.45},
            )
            for i, color in enumerate(COLORS):
                artists["boxes"][i].set(facecolor=color, edgecolor=color, alpha=0.75)
                artists["fliers"][i].set(markeredgecolor=color, markerfacecolor="none")
                for line in artists["whiskers"][2*i:2*i+2] + artists["caps"][2*i:2*i+2]:
                    line.set(color=color)
        else:
            if column == "cpg_density":
                grid = np.linspace(0, max(v.max() for v in values), 300)
                estimates = [gaussian_kde(v) for v in values]
                densities = [estimate(grid) + estimate(-grid) for estimate in estimates]
                peak = max(d.max() for d in densities)
                artists = {"bodies": [ax.fill_betweenx(grid, i + 1 - d / peak * 0.375,
                                                      i + 1 + d / peak * 0.375)
                                      for i, d in enumerate(densities)]}
            else:
                artists = ax.violinplot(
                    values, positions=[1, 2], widths=0.75, points=300,
                    bw_method="scott", showmeans=False,
                    showmedians=False, showextrema=False,
                )
            for body, color in zip(artists["bodies"], COLORS):
                body.set(facecolor=color, edgecolor=color, alpha=0.75)

        pooled = np.concatenate(values)
        pad = 0.07 * (pooled.max() - pooled.min())
        ax.set_ylim(pooled.min() - pad, pooled.max() + pad)
        ax.set_xlim(0.4, 2.6)
        ax.set_xticks([1, 2], LABELS)
        ax.set_title(kind.title() + " plot", loc="left", fontsize=18, fontweight="bold", pad=14)
        ax.set_ylabel(unit)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E7EBEF", linewidth=0.8)
        ax.tick_params(length=0, pad=7)
        if column.endswith("skew"):
            ax.axhline(0, color="#9CA6B2", linewidth=0.8, linestyle="--", zorder=0)
        if column == "poly_a_length":
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylim(bottom=0)
        if column == "cpg_density":
            ax.set_ylim(bottom=0)
    save_figure(fig, column)


def plot_motif(frames):
    compositions = [
        np.array(frame.motif_composition.map(json.loads).tolist(), dtype=float)
        for frame in frames
    ]
    # Polygraph clusters pooled NMF weights before normalizing for display.
    sequence_ids = pd.concat(frames, ignore_index=True).sequence_id
    weights = pd.read_csv(Path("data/feature_details/motif_weights.csv"), index_col="sequence_id")
    weights = weights.loc[sequence_ids]
    order = dendrogram(linkage(weights.to_numpy(), "ward"), no_plot=True)["leaves"]
    ordered_ids = weights.index[order]
    factor_colors = ("#614124", "#CC704B", "#E8C07D", "#9FC088", "#657B8A")
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.3))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.17, top=0.74, wspace=0.35)
    mean_ax, *sequence_axes = axes
    fig.suptitle("Motif composition", x=0.08, y=0.96,
                 ha="left", fontsize=24, fontweight="bold")

    means = np.array([values.mean(axis=0) for values in compositions]) * 100
    bottom = np.zeros(2)
    for i, color in enumerate(factor_colors):
        heights = means[:, i]
        mean_ax.bar([0, 1], heights, bottom=bottom, width=0.6,
                    color=color, edgecolor="white", linewidth=0.8, label=f"Factor {i + 1}")
        for x, (height, base) in enumerate(zip(heights, bottom)):
            mean_ax.text(x, base + height / 2, f"{height:.1f}%", ha="center",
                         va="center", color="white" if i == 0 else "black", fontsize=14)
        bottom += heights
    mean_ax.set_title("Mean composition", loc="left", fontsize=18, fontweight="bold", pad=14)
    mean_ax.set_xticks([0, 1], ["Tumor", "Nontumor"])
    mean_ax.set_xlim(-0.6, 1.6)
    mean_ax.set_ylabel("Mean proportion (%)")

    for ax, frame, values, label in zip(sequence_axes, frames, compositions, LABELS):
        ids = pd.Index(frame.sequence_id)
        panel_ids = ordered_ids[ordered_ids.isin(ids)]
        values = values[ids.get_indexer(panel_ids)]
        positions = np.arange(1, len(values) + 1)
        bottom = np.zeros(len(values))
        for i, color in enumerate(factor_colors):
            heights = values[:, i] * 100
            ax.bar(positions, heights, bottom=bottom, width=1,
                   color=color, linewidth=0, antialiased=False)
            bottom += heights
        ax.set_title(label,
                     loc="left", fontsize=18, fontweight="bold", pad=14)
        ax.set_xlim(0.5, len(values) + 0.5)
        ax.set_ylabel("Proportion (%)")
        ax.set_xticks(np.linspace(1, len(values), 5, dtype=int))
        ax.set_xlabel("Sequence index")
    for ax in [mean_ax, *sequence_axes]:
        ax.set_ylim(0, 100)
        ax.set_box_aspect(1)
        ax.tick_params(length=0, pad=7)
    handles, labels = mean_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.07, 0.89),
               ncols=5, frameon=False, fontsize=14)
    save_figure(fig, "motif_composition")


def plot_kmer(frames):
    from umap import UMAP

    # Fit once to both datasets; keep these coordinates for subsequent views.
    data = pd.concat(frames, ignore_index=True)
    kmers = np.array(data.kmer_composition.map(json.loads).tolist(), dtype=float)
    print("Fitting shared k-mer UMAP...", flush=True)
    coordinates = UMAP(
        n_components=2, n_neighbors=15, min_dist=0.1,
        metric="euclidean", random_state=42, n_jobs=1,
        compatibility_layout=True,
    ).fit_transform(kmers)
    pd.DataFrame({
        "sequence_id": data.sequence_id,
        "umap_1": coordinates[:, 0], "umap_2": coordinates[:, 1],
    }).to_csv(Path("data") / "kmer_umap.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6.7))
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.13, top=0.77)
    fig.suptitle("K-mer composition", x=0.12, y=0.96,
                 ha="left", fontsize=24, fontweight="bold")
    colors = np.concatenate([
        np.tile(to_rgba(color), (len(frame), 1)) for frame, color in zip(frames, COLORS)
    ])
    # Mix drawing order so neither dataset is consistently drawn on top.
    order = np.random.default_rng(42).permutation(len(data))
    ax.scatter(*coordinates[order].T, c=colors[order], s=12, alpha=0.55, linewidths=0)
    fig.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", color=color,
               label=label)
        for label, color in zip(LABELS, COLORS)
    ], loc="upper left", bbox_to_anchor=(0.11, 0.89), ncols=2, frameon=False, fontsize=14)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_aspect("equal", adjustable="datalim")
    ax.tick_params(length=0, pad=7)
    save_figure(fig, "kmer_composition")


def main():
    choices = [feature[0] for feature in FEATURES] + ["motif_composition", "kmer_composition"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature", choices=["all", *choices], default="all",
                        help="Feature to plot (default: all seven).")
    args = parser.parse_args()
    selected = choices if args.feature == "all" else [args.feature]
    frames = [
        pd.read_csv(Path("data") / f"{name}_with_features.csv",
                    usecols=["sequence_id", *selected])
        for name in DATASETS
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14,
        "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#BBC1C9", "axes.labelcolor": "#394350",
        "text.color": "#202B38", "xtick.color": "#394350",
        "ytick.color": "#394350",
    })
    for column, title, unit in FEATURES:
        if column in selected:
            plot_scalar(frames, column, title, unit)
    if "motif_composition" in selected:
        plot_motif(frames)
    if "kmer_composition" in selected:
        plot_kmer(frames)


if __name__ == "__main__":
    main()
