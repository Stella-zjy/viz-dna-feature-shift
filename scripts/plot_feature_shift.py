"""Create the pairwise matrix, standalone k-mer UMAP, offline linked dashboard, and its upload variant."""

import base64
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import gaussian_kde

from extract_features import MOTIF_FILE, integer_pssms, read_motifs

DATASETS = ("tumor_neuron", "nontumor_neuron")
LABELS = ("Tumor", "Nontumor")
SCALARS = ("gc_content", "at_skew", "gc_skew", "poly_a_length", "cpg_density")
TITLES = ("GC content", "AT skew", "GC skew", "Poly-A length",
          "CpG density (sites / 100 bp)")
COLORS = ("#D97732", "#347BB5")
NEUTRAL = "#A8ADB5"
SELECTED = "#D92336"
MOTIF_COLORS = ("#614124", "#CC704B", "#E8C07D", "#9FC088", "#657B8A")
ALPHA = 0.5
MARKER_RADIUS = 1.15  # Main-panel marker radius in CSS pixels.
OUTPUT = Path("figures/joint")
# Same settings as plot_feature_baselines.plot_kmer; umap-js stands in for umap-learn.
UMAP_SETTINGS = {"nNeighbors": 15, "minDist": 0.1, "seed": 42,
                 "script": "https://cdn.jsdelivr.net/npm/umap-js@1.4.0/lib/umap-js.min.js"}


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


def feature_definitions(data):
    features = []
    for feature, title in zip(SCALARS, TITLES):
        values = data[feature].to_numpy()
        low, high = float(values.min()), float(values.max())
        pad = (high - low) * 0.06
        limits = [max(0, low - pad) if feature in ("poly_a_length", "cpg_density") else low - pad,
                  high + pad]
        grid = np.linspace(low, high, 100)
        if feature == "cpg_density":
            # Reflect the density at zero to respect the nonnegative domain.
            estimates = [gaussian_kde(data.loc[data.dataset == group, feature])
                         for group in range(2)]
            densities = [estimate(grid) + estimate(-grid) for estimate in estimates]
        else:
            densities = [gaussian_kde(data.loc[data.dataset == group, feature])(grid)
                         for group in range(2)]
        peak = max(density.max() for density in densities)
        features.append({"id": feature, "title": title,
                         "shortTitle": {"cpg_density": "CpG density"}.get(feature, title),
                         "limits": limits, "violinValues": grid.tolist(),
                         "violinDensity": [(density / peak).tolist() for density in densities]})
    return features


def plot_definitions(data, features):
    plots = [{"id": f"{x['id']}__{y['id']}", "title": f"{x['shortTitle']} × {y['shortTitle']}",
              "x": x["id"], "y": y["id"], "xLabel": x["title"], "yLabel": y["title"],
              "limits": [x["limits"], y["limits"]]}
             for x, y in combinations(features, 2)]
    xy = data[["umap_1", "umap_2"]].to_numpy()
    centers = (xy.min(axis=0) + xy.max(axis=0)) / 2
    half_span = np.ptp(xy, axis=0).max() * 0.55
    plots.append({"id": "kmer_umap", "title": "K-mer frequency",
                  "x": "umap_1", "y": "umap_2", "xLabel": "UMAP 1", "yLabel": "UMAP 2",
                  "limits": [[float(c - half_span), float(c + half_span)] for c in centers]})
    return plots


def save_pngs(data, features, plots):
    order = np.random.default_rng(42).permutation(len(data))
    rows = data.iloc[order]
    colors = np.array(COLORS)[rows.dataset.to_numpy()]
    fig, axes = plt.subplots(len(features), len(features), figsize=(14, 14))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.06, top=0.84, hspace=0.18, wspace=0.18)
    fig.suptitle("Scalar feature matrix", fontsize=22)
    fig.text(0.10, 0.94, "Tumor (orange), nontumor (blue), unselected (grey)")
    for r, y in enumerate(features):
        for c, x in enumerate(features):
            ax = axes[r, c]
            ax.set_box_aspect(1)
            if r == c:
                ax.set_xlim(0.4, 2.6)
                for group in range(2):
                    density = np.array(y["violinDensity"][group]) * 0.38
                    ax.fill_betweenx(y["violinValues"], group + 1 - density, group + 1 + density,
                                     color=COLORS[group], alpha=0.75)
                ax.set_xticks([1, 2], LABELS)
            else:
                ax.scatter(rows[x["id"]], rows[y["id"]], c=colors if r > c else NEUTRAL,
                           s=1.5, alpha=ALPHA, linewidths=0, rasterized=True)
                ax.set_xlim(x["limits"])
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=x["id"] == "poly_a_length"))
                if x["id"] == "gc_content":
                    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                elif x["id"] == "cpg_density":
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}"))
            ax.set_ylim(y["limits"])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=y["id"] == "poly_a_length"))
            if y["id"] == "gc_content":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            elif y["id"] == "cpg_density":
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}"))
            ax.tick_params(labelsize=9, length=0, labelbottom=False, labelleft=c == 0)
            if c == 0:
                ax.set_ylabel(y["title"] if y["id"] == "cpg_density" else y["shortTitle"])
    # Shared x scales sit directly below the column headers, above the matrix.
    for c, feature in enumerate(features):
        box = axes[0, c].get_position()
        axis = fig.add_axes([box.x0, box.y1 + 0.01, box.width, 0.001], frameon=False)
        axis.set_xlim(feature["limits"])
        axis.yaxis.set_visible(False)
        axis.xaxis.tick_top()
        axis.xaxis.set_label_position("top")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=feature["id"] == "poly_a_length"))
        if feature["id"] == "gc_content":
            axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        elif feature["id"] == "cpg_density":
            axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}"))
        axis.tick_params(axis="x", labelsize=9, length=3)
        axis.set_xlabel(feature["shortTitle"])
    fig.savefig(OUTPUT / "scalar_matrix.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, color, title in zip(axes, (colors, NEUTRAL), ("By dataset", "Linked selection")):
        ax.scatter(rows.umap_1, rows.umap_2, c=color, s=2.5, alpha=ALPHA, linewidths=0)
        ax.set(xlim=plots[-1]["limits"][0], ylim=plots[-1]["limits"][1],
               xlabel="UMAP 1", ylabel="UMAP 2", title=title)
        ax.set_aspect("equal")
    fig.suptitle("K-mer frequency")
    fig.tight_layout()
    fig.savefig(OUTPUT / "kmer_umap.png", dpi=200)
    plt.close(fig)


def browser_resources():
    """Default sequences, FIMO-equivalent motif matrices, and the NMF settings used for the cached
    factors, which the page refits to whichever datasets it is given."""
    motifs = read_motifs(MOTIF_FILE)
    nmf = json.loads(Path("data/feature_details/metadata.json").read_text())["nmf"]
    if nmf["init"] != "nndsvda":
        raise ValueError("The upload page reproduces NMF with init='nndsvda' only.")
    matrices, cutoffs = integer_pssms(motifs)
    return {
        "defaults": [{"name": f"{name}.csv", "label": label,
                      "sequences": pd.read_csv(Path("data") / f"{name}.csv").sequence.tolist()}
                     for name, label in zip(DATASETS, LABELS)],
        "motifWidths": [len(matrix) for matrix in matrices], "motifCutoffs": cutoffs,
        "motifMatrix": base64.b64encode(np.concatenate(matrices).astype("<u2").tobytes()).decode(),
        "nmf": {"components": nmf["components"], "seed": nmf["seed"],
                "maxIter": nmf["max_iter"], "tol": nmf["tol"]},
        "umap": UMAP_SETTINGS,
    }


def dynamic_payload(payload):
    """Upload-page data: CpG density is plotted per base there, so its label has no unit."""
    features = [{**feature, "title": feature["shortTitle"]} if feature["id"] == "cpg_density"
                else feature for feature in payload["features"]]
    titles = {feature["id"]: feature["title"] for feature in features}
    plots = [{**plot, "xLabel": titles.get(plot["x"], plot["xLabel"]),
              "yLabel": titles.get(plot["y"], plot["yLabel"])} for plot in payload["plots"]]
    return {**payload, "features": features, "plots": plots, "labels": LABELS}


def to_script_json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def main():
    data = load_data()
    if not np.isfinite(data[[*SCALARS, "umap_1", "umap_2"]].to_numpy()).all():
        raise ValueError("Linked plots require finite scalar values and UMAP coordinates.")
    features = feature_definitions(data)
    plots = plot_definitions(data, features)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    save_pngs(data, features, plots)
    columns = ["sequence_id", "dataset", *SCALARS, "umap_1", "umap_2",
               "motif_composition", "motif_rank"]
    order = np.random.default_rng(42).permutation(len(data))
    payload = {"columns": columns, "rows": data.iloc[order][columns].values.tolist(),
               "plots": plots, "features": features, "defaultPlot": "gc_content__at_skew",
               "colors": COLORS, "neutralColor": NEUTRAL, "selectedColor": SELECTED,
               "motifColors": MOTIF_COLORS,
               "alpha": ALPHA, "radius": MARKER_RADIUS}
    template = Path("scripts/feature_shift_template.html").read_text()
    html = template.replace("__PLOT_DATA__", to_script_json(payload))
    (OUTPUT / "feature_shift.html").write_text(html)
    print(f"Saved {OUTPUT / 'feature_shift.html'}", flush=True)
    # The upload variant has its own template so the static dashboard stays unchanged.
    dynamic = (f'<script type="application/json" id="dynamic-resources">'
               f'{to_script_json(browser_resources())}</script>\n'
               f'<script>\n{Path("scripts/feature_shift_dynamic.js").read_text()}</script>\n')
    template = Path("scripts/feature_shift_dynamic_template.html").read_text()
    html = template.replace("__PLOT_DATA__", to_script_json(dynamic_payload(payload)))
    (OUTPUT / "feature_shift_dynamic.html").write_text(html.replace("__DYNAMIC__\n", dynamic))
    print(f"Saved {OUTPUT / 'feature_shift_dynamic.html'}", flush=True)


if __name__ == "__main__":
    main()
