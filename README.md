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

Six feature columns; `A`, `C`, `G`, `T` are base counts and `L` is sequence length.

| Type | Column | Definition |
| --- | --- | --- |
| Scalar | `gc_content` | `(G + C) / L` |
| Scalar | `at_skew` | `(A - T) / (A + T)` |
| Scalar | `gc_skew` | `(G - C) / (G + C)` |
| Scalar | `poly_a_length` | Longest consecutive A-run in bp; 0 if absent |
| Low-dimensional | `motif_composition` | JSON array of **5** shared NMF factor proportions |
| High-dimensional | `kmer_composition` | JSON array of **256** overlapping 4-mer frequencies, `count / (L - 3)` |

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
`sequence_length`, and six feature columns. No `dataset` column.

`data/feature_details/` contains motif counts, weights, loadings, names, and metadata
with settings, checksums, and array ordering. `data/resources/` contains the motif catalog.

### Per-feature plots

```bash
.venv/bin/python scripts/plot_feature_baselines.py
```

Saves six PNGs to `figures/per_feature/`: scalar box/violin plots, motif stacked bars, and k-mer UMAP.
Use `--feature gc_content` to plot a single feature.

### Combined-feature plots

```bash
.venv/bin/python scripts/plot_feature_shift.py
```

Saves five PNGs and `feature_shift.html` to `figures/joint/`, with an overlay/side-by-side toggle:
one three-scalar plot and four k-mer/scalar plots using `data/kmer_umap.csv`.
Shared bins use pooled tertiles rounded to 0.001; poly-A uses ≤3, 4–5, and ≥6 bp.

Open `figures/joint/feature_shift.html` in a browser; it works offline with both datasets embedded.
Motif means and per-sequence bars show all sequences by default. Drag an X band, Y band,
or box to filter both datasets; **All sequences** resets the selection. Sequence ordering stays fixed.
