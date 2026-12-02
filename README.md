# Regulatory DNA distribution shift

`scripts/` contains feature extraction, plotting, and tests. `data/` contains input and
feature CSVs, with supporting results in `feature_details/` and motifs in `resources/`.

## Data preparation

| File | Context | Activity column | Sequences | Length |
| --- | --- | --- | --- | --- |
| `tumor_neuron.csv` | SK-N-SH | `sknsh_mean` | 2,000 | 200 bp |
| `nontumor_neuron.csv` | WTC11-NGN2 neurons | `log2_rna_dna` | 2,000 | 270 bp |

Original releases: [Gosai et al.](https://zenodo.org/records/10698014) and
[Kosicki et al.](https://doi.org/10.5281/zenodo.15353561).
The tumor input uses `human_enhancers/01_data_processing/data.csv` from the
[regLM processed release](https://zenodo.org/records/12668907).

For each dataset independently:

1. Pool available splits and retain the top 10% by activity.
2. Sample 2,000 sequences without replacement using seed 42.
3. Export one column, `sequence`.

Both CSVs contain unique, nonempty A/C/G/T sequences. Original activity values
and extraction code are not included.

## DNA sequence features

Seven feature columns; `A`, `C`, `G`, `T` are base counts and `L` is sequence length.

| Type | Column | Definition |
| --- | --- | --- |
| Scalar | `gc_content` | `(G + C) / L` |
| Scalar | `at_skew` | `(A - T) / (A + T)` |
| Scalar | `gc_skew` | `(G - C) / (G + C)` |
| Scalar | `poly_a_length` | Longest consecutive A-run in bp; 0 if absent |
| Scalar | `cpg_density` | Number of adjacent `CG` pairs divided by `L` (not `L - 1`) |
| Low-dimensional | `motif_composition` | JSON array of **5** shared NMF factor proportions |
| High-dimensional | `kmer_composition` | JSON array of **256** overlapping 4-mer frequencies, `count / (L - 3)` |

CpG density is distinct from GC content: `CGCG` and `GGCC` both have GC content 1,
but CpG densities 0.5 and 0. The stored density is in sites per base; plots display
100 times this value as **CpG sites / 100 bp**. No CpG count column is stored.

Motifs use FIMO:
JASPAR 2026 CORE vertebrate motifs, both strands, uniform background, p ≤ 0.001.
One shared five-factor NMF fits motif matches per 100 bp across both datasets
(seed 42). Factor scaling preserves reconstruction before conversion to proportions.

Arrays use factor 1–5 and lexicographic 4-mer order (`AAAA`, `AAAC`, …, `TTTT`).
Skews and k-mers use the supplied orientation. Undefined skews are blank;
undefined motif proportions are JSON `null`.

Sequence length still affects variability and opportunities for long A-runs;
these features do not eliminate length differences between datasets.

## Run

Use Python 3.11; run commands from the repository root.

### Setup

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s scripts -v
```

### Feature calculation

```bash
.venv/bin/python scripts/extract_features.py
```

Outputs in `data/` are `tumor_neuron_with_features.csv` and
`nontumor_neuron_with_features.csv`: original sequences/order, `sequence_id`,
`sequence_length`, and seven feature columns. No `dataset` column.
All features, including CpG density, are calculated together in this single run.
The existing cached CSVs received only an appended `cpg_density` column; all
previous values, motif artifacts, and cached UMAP coordinates were preserved.

`data/feature_details/` contains motif counts, weights, loadings, names, and metadata
with settings, checksums, and array ordering. `data/resources/` contains the motif catalog.

### Per-feature plots

```bash
.venv/bin/python scripts/plot_feature_baselines.py
```

Saves seven PNGs to `figures/per_feature/`: scalar box/violin plots, motif stacked bars, and k-mer UMAP.
Use `--feature gc_content` to plot a single feature.

### Linked distribution-shift dashboard

```bash
.venv/bin/python scripts/plot_feature_shift.py
```

Saves `scalar_matrix.png`, `kmer_umap.png`, and the offline dashboard
`figures/joint/feature_shift.html`. Both datasets and the existing shared k-mer
UMAP coordinates are embedded; no network connection is needed.

- The 5×5 scalar matrix uses square cells and shows all ten feature pairs. The lower triangle uses
  dataset colors; the upper triangle starts grey and highlights selected samples
  in red. Diagonal cells contain separate tumor and nontumor violins. Shared numeric
  axes sit outside the matrix, directly below the column headers and to the left
  of each row. CpG uses a linear scale over the full range, with tick labels in sites per
  100 bp. CpG violin densities are estimated with reflection at zero. Cached values
  remain the original CG count divided by sequence length.
- Two standalone k-mer UMAPs show the same embedding: dataset colors on the left,
  grey/red linked selection on the right. K-mers are never paired with scalars.
- Click either triangle, either UMAP, or use the dropdown to choose the enlarged
  main panel. GC content × AT skew is the fixed opening pair.
- Drag an X band, Y band, or box on the main panel to select sequences from both
  datasets. Each drag replaces the selection. Switching panels preserves the
  selected sequence IDs and clears the old selection geometry. **All sequences**
  resets the selection and removes red highlights.
- Motif means and stacked per-sequence bars remain separate for each dataset.
  They show all samples initially and selected samples after interaction,
  preserving the pooled Ward sequence ordering. Empty selections are shown
  explicitly rather than falling back to the full dataset.

The three-column layout fits a 1366×768 laptop viewport; narrower windows stack
panels so plots and controls remain usable.

### Upload variant

The same run also saves `figures/joint/feature_shift_dynamic.html`: the dashboard
above plus a **Datasets** panel. It has its own template
(`scripts/feature_shift_dynamic_template.html`, a copy that can redraw with new data),
so `feature_shift.html` is unaffected. It opens with `tumor_neuron.csv` and
`nontumor_neuron.csv` (the cached results above, embedded). Drop a CSV with a
`sequence` column onto either dataset, or choose one, then click **Generate plots**;
everything is recomputed in the browser in a few seconds and the sequences stay
on your computer.

- Scalars, CpG density, and 4-mer frequencies use the same definitions and match
  the Python values exactly.
- Motif matches use FIMO's integer score matrices and p ≤ 0.001 score cutoffs,
  exported from pymemesuite (`integer_pssms`), so counts equal FIMO's. Five NMF
  factors are then refitted to both datasets together, using the settings recorded
  in `metadata.json` (scikit-learn's `nndsvda` start and coordinate-descent solver,
  ported to JavaScript). On the default datasets this reproduces `motif_weights.csv`
  and `motif_loadings.csv`. Each upload gets its own factors, so factor numbers are
  not comparable across uploads or with `feature_shift.html`. Per-sequence bars use
  the same pooled Ward ordering.
- The k-mer UMAP is refit with umap-js (same neighbours, minimum distance, and
  seed), downloaded from jsDelivr when needed. Layouts differ from umap-learn's.
- Dataset names come from the file names. Sequences are upper-cased and must
  contain only A/C/G/T.
- CpG density is plotted per base, as stored (`N_CG / L`, labelled "CpG density"),
  rather than per 100 bp as in `feature_shift.html`.
