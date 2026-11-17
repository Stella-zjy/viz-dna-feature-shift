"""Create five combined-feature PNGs and an interactive view; run from the repo root."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage

DATASETS = ("tumor_neuron", "nontumor_neuron")
LABELS = ("Tumor", "Nontumor")
SCALARS = ("gc_content", "at_skew", "gc_skew", "poly_a_length")
TITLES = ("GC content", "AT skew", "GC skew", "Longest poly-A run (bp)")
COLORS = ("#DBA024", "#E65A20", "#9C273D", "#37AAA0", "#2D7BC3", "#41348C")
MOTIF_COLORS = ("#614124", "#CC704B", "#E8C07D", "#9FC088", "#657B8A")
ALPHA = 0.5
MARKER_RADIUS = 1.8  # CSS pixels; PNG marker diameter is converted to points.
OUTPUT = Path("figures/joint")


def load_data():
    frames = [
        pd.read_csv(Path("data") / f"{name}_with_features.csv",
                    usecols=["sequence_id", *SCALARS, "motif_composition"]).assign(dataset=group)
        for group, name in enumerate(DATASETS)
    ]
    data = pd.concat(frames, ignore_index=True)
    coordinates = pd.read_csv("data/kmer_umap.csv")
    if (not data.sequence_id.is_unique or not coordinates.sequence_id.is_unique
            or set(data.sequence_id) != set(coordinates.sequence_id)):
        raise ValueError("UMAP coordinates must match the feature CSV sequence IDs exactly.")
    data = data.merge(coordinates, on="sequence_id", validate="one_to_one", sort=False)
    data["motif_composition"] = data.motif_composition.map(json.loads)
    motifs = np.array(data.motif_composition.tolist(), dtype=float)
    if (motifs.shape != (len(data), 5) or not np.isfinite(motifs).all()
            or (motifs < 0).any() or not np.allclose(motifs.sum(axis=1), 1)):
        raise ValueError("Linked plots require five finite motif proportions per sequence.")
    # Preserve the baseline plot's pooled Ward ordering when filtering sequences.
    weights = pd.read_csv("data/feature_details/motif_weights.csv", index_col="sequence_id")
    order = dendrogram(linkage(weights.loc[data.sequence_id].to_numpy(), "ward"),
                       no_plot=True)["leaves"]
    data["motif_rank"] = np.argsort(order)
    return data


def bin_definition(values, feature):
    if feature == "poly_a_length":
        return [4, 6], ["≤ 3 bp", "4–5 bp", "≥ 6 bp"]
    # Shared pooled tertiles, rounded before assignment so legend bounds are exact.
    edges = np.round(np.quantile(values, [1/3, 2/3]), 3).tolist()
    labels = [f"{value * 100:.1f}%" if feature == "gc_content" else f"{value:.3f}"
              for value in edges]
    return edges, [f"< {labels[0]}", f"{labels[0]}–< {labels[1]}", f"≥ {labels[1]}"]


def plot_definitions(data):
    xy = data[["umap_1", "umap_2"]].to_numpy()
    centers = (xy.min(axis=0) + xy.max(axis=0)) / 2
    half_span = np.ptp(xy, axis=0).max() * 0.55
    umap_limits = [[float(c - half_span), float(c + half_span)] for c in centers]
    plots = [{
        "id": "three_scalar_features", "title": "GC content, AT skew, and poly-A",
        "x": "gc_content", "y": "at_skew", "color": "poly_a_length",
        "xLabel": "GC content", "yLabel": "AT skew",
        "limits": [[0.18, 0.86], [-0.9, 1.05]],
    }]
    plots.extend({
        "id": f"kmer_{feature}", "title": f"K-mer composition · {title}",
        "x": "umap_1", "y": "umap_2", "color": feature,
        "xLabel": "UMAP 1", "yLabel": "UMAP 2", "limits": umap_limits,
    } for feature, title in zip(SCALARS, TITLES))
    for plot in plots:
        plot["edges"], plot["binLabels"] = bin_definition(data[plot["color"]], plot["color"])
        plot["colorLabel"] = TITLES[SCALARS.index(plot["color"])]
    return plots


def save_png(data, plot):
    groups = data.dataset.to_numpy()
    bins = np.searchsorted(plot["edges"], data[plot["color"]], side="right")
    colors = np.array(COLORS)[groups * 3 + bins]
    order = np.random.default_rng(42).permutation(len(data))
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.29, top=0.79, wspace=0.20)
    fig.suptitle(plot["title"], x=0.065, y=0.96, ha="left", fontsize=24, fontweight="bold")
    for ax, group, title in zip(axes, (None, 0, 1), ("Overlay", *LABELS)):
        indices = order if group is None else order[groups[order] == group]
        ax.scatter(data[plot["x"]].iloc[indices], data[plot["y"]].iloc[indices],
                   c=colors[indices], s=(2 * MARKER_RADIUS * 72 / 96)**2,
                   alpha=ALPHA, linewidths=0)
        ax.set(xlim=plot["limits"][0], ylim=plot["limits"][1], xlabel=plot["xLabel"])
        ax.set_box_aspect(1)
        ax.set_title(title, loc="left", fontsize=18, fontweight="bold", pad=14)
        ax.tick_params(length=0, pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if plot["x"] == "gc_content":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.axhline(0, color="#CCD1D7", linewidth=0.8, zorder=0)
    axes[0].set_ylabel(plot["yLabel"])
    legend = fig.add_axes([0.23, 0.025, 0.58, 0.15])
    legend.set_axis_off()
    legend.text(0, 1.02, plot["colorLabel"], fontsize=16, va="bottom")
    for j, label in enumerate(plot["binLabels"]):
        legend.text(0.34 + j * 0.27, 0.77, label, ha="center", va="center")
    for group, label in enumerate(LABELS):
        y = 0.44 - group * 0.30
        legend.text(0, y, label, va="center", fontweight="bold")
        for j in range(3):
            legend.scatter([0.34 + j * 0.27], [y], c=[COLORS[group * 3 + j]],
                           s=110, alpha=ALPHA, linewidths=0)
    legend.set(xlim=(-0.01, 1.02), ylim=(0, 1.1))
    fig.savefig(OUTPUT / f"{plot['id']}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {OUTPUT / (plot['id'] + '.png')}", flush=True)


def main():
    data = load_data()
    if not np.isfinite(data[[*SCALARS, "umap_1", "umap_2"]].to_numpy()).all():
        raise ValueError("Combined-feature plots require finite scalar values and UMAP coordinates.")
    plots = plot_definitions(data)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14, "axes.labelsize": 16,
        "xtick.labelsize": 14, "ytick.labelsize": 14,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#A6ABB2", "text.color": "#202B38",
        "axes.labelcolor": "#202B38",
    })
    for plot in plots:
        save_png(data, plot)
    columns = ["sequence_id", "dataset", *SCALARS, "umap_1", "umap_2",
               "motif_composition", "motif_rank"]
    order = np.random.default_rng(42).permutation(len(data))
    payload = {"columns": columns, "rows": data.iloc[order][columns].values.tolist(),
               "plots": plots, "colors": COLORS, "motifColors": MOTIF_COLORS,
               "alpha": ALPHA, "radius": MARKER_RADIUS}
    template = Path("scripts/feature_shift_template.html").read_text()
    html = template.replace("__PLOT_DATA__", json.dumps(payload, separators=(",", ":"),
                                                       allow_nan=False).replace("<", "\\u003c"))
    (OUTPUT / "feature_shift.html").write_text(html)
    print(f"Saved {OUTPUT / 'feature_shift.html'}", flush=True)


if __name__ == "__main__":
    main()
