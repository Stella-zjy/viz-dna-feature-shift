"""Extract sequence features using Polygraph's FIMO + shared NMF approach."""

import hashlib
import json
import platform
import re
import warnings
from collections import Counter
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from pymemesuite.common import Alphabet, Background, MotifFile, Sequence
from pymemesuite.fimo import FIMO
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

DATA_DIR = Path("data")
DATASETS = ("tumor_neuron", "nontumor_neuron")
MOTIF_FILE = DATA_DIR / "resources/JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt"
MOTIF_URL = (
    "https://jaspar.elixir.no/download/data/2026/CORE/"
    "JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt"
)
KMERS = ["".join(word) for word in product("ACGT", repeat=4)]
P_VALUE_THRESHOLD = 1e-3
N_FACTORS = 5
FACTORS = [f"motif_factor_{i}" for i in range(1, N_FACTORS + 1)]


def scalar_features(sequence):
    counts = Counter(sequence)
    a, c, g, t = (counts[base] for base in "ACGT")
    return {
        "gc_content": (g + c) / len(sequence),
        "at_skew": (a - t) / (a + t) if a + t else np.nan,
        "gc_skew": (g - c) / (g + c) if g + c else np.nan,
        "poly_a_length": max(
            (len(run) for run in re.findall("A+", sequence)), default=0
        ),
        "cpg_density": sequence.count("CG") / len(sequence),
    }


def kmer_features(sequence):
    counts = Counter(sequence[i:i + 4] for i in range(len(sequence) - 3))
    return [counts[word] / (len(sequence) - 3) for word in KMERS]


def read_motifs(path):
    with MotifFile(str(path), pseudocount=0.1) as reader:
        motifs = []
        while (motif := reader.read()) is not None:
            motifs.append(motif)
    return motifs


def scan_motifs(sequences, motifs):
    # pymemesuite 0.1.0a4 skips the terminal window. An unscorable N sentinel
    # restores it without changing any biological window (covered by a test).
    inputs = [
        Sequence(seq + "N", name=str(i).encode())
        for i, seq in enumerate(sequences)
    ]
    background = Background.from_uniform(Alphabet.dna())
    scanner = FIMO(
        both_strands=True,
        threshold=P_VALUE_THRESHOLD,
        max_stored_scores=2 * sum(len(seq) for seq in sequences),
    )
    counts = np.zeros((len(sequences), len(motifs)), dtype=np.int32)
    for j, motif in enumerate(motifs):
        matches = scanner.score_motif(motif, inputs, background).matched_elements
        for match in matches:
            counts[int(match.source.accession), j] += 1
        if (j + 1) % 100 == 0 or j + 1 == len(motifs):
            print(f"Scanned {j + 1}/{len(motifs)} motifs", flush=True)
    return counts


def integer_pssms(motifs):
    """Return FIMO's forward score matrices and, per motif, the lowest passing score.

    FIMO sums integer-scaled log-odds and looks up a p-value that never rises
    with the score, so a window matches exactly when its sum reaches the cutoff.
    The reverse strand uses the matrix flipped along both axes.
    """
    background = Background.from_uniform(Alphabet.dna())
    matrices, cutoffs = [], []
    for motif in motifs:
        pssm = motif.build_pssm(background)  # The arguments FIMO.score_motif uses.
        matrix, pvalues = np.array(pssm.matrix), np.array(pssm.pvalues)
        if (not np.array_equal(matrix, np.round(matrix)) or matrix.min() < 0
                or np.any(np.diff(pvalues) > 0) or not np.array_equal(
                    np.array(pssm.reverse_complement().matrix), matrix[::-1, ::-1])):
            raise ValueError(f"{motif.accession.decode()}: unexpected FIMO score scaling")
        passing = np.flatnonzero(pvalues < P_VALUE_THRESHOLD)
        cutoffs.append(int(passing[0]) if passing.size else int(matrix.max(axis=1).sum()) + 1)
        matrices.append(matrix.astype(np.int64))
    return matrices, cutoffs


def factorize(densities):
    model = NMF(
        n_components=N_FACTORS, init="nndsvda", random_state=42,
        max_iter=2000, tol=1e-4,
    )
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        weights = model.fit_transform(densities)
    loadings = model.components_.copy()
    # Put factors on the same scale while preserving W @ H exactly.
    scales = loadings.sum(axis=1)
    scales[scales == 0] = 1
    loadings /= scales[:, None]
    weights *= scales
    totals = weights.sum(axis=1, keepdims=True)
    composition = np.divide(
        weights, totals, out=np.full_like(weights, np.nan), where=totals > 0
    )
    return weights, loadings, composition, model.n_iter_


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frames = []
    for dataset in DATASETS:
        frame = pd.read_csv(DATA_DIR / f"{dataset}.csv")
        if list(frame.columns) != ["sequence"] or not frame.sequence.str.fullmatch(
            r"[ACGT]{4,}", na=False
        ).all():
            raise ValueError(
                f"{dataset}: expected one sequence column with A/C/G/T sequences "
                "of length >= 4"
            )
        frame["sequence_id"] = [
            f"{dataset}_{i:04d}" for i in range(1, len(frame) + 1)
        ]
        frame["dataset"] = dataset
        frame["sequence_length"] = frame.sequence.str.len()
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    sequences = data.sequence.tolist()
    scalars = pd.DataFrame([scalar_features(seq) for seq in sequences])
    kmers = [kmer_features(seq) for seq in sequences]

    motifs = read_motifs(MOTIF_FILE)
    motif_ids = [motif.accession.decode() for motif in motifs]
    print(f"Extracting {len(sequences)} sequences with {len(motifs)} motifs", flush=True)
    counts = scan_motifs(sequences, motifs)
    densities = 100 * counts / data.sequence_length.to_numpy()[:, None]
    weights, loadings, composition, iterations = factorize(densities)
    result = pd.concat([data, scalars], axis=1)
    result["motif_composition"] = [
        json.dumps(
            [None if np.isnan(v) else float(v) for v in row],
            separators=(",", ":"), allow_nan=False,
        )
        for row in composition
    ]
    result["kmer_composition"] = [json.dumps(row, separators=(",", ":")) for row in kmers]

    for dataset in DATASETS:
        subset = result[result.dataset == dataset].drop(columns="dataset")
        subset.to_csv(DATA_DIR / f"{dataset}_with_features.csv", index=False)

    output = DATA_DIR / "feature_details"
    output.mkdir(exist_ok=True)
    ids = pd.Index(data.sequence_id, name="sequence_id")
    pd.DataFrame(counts, index=ids, columns=motif_ids).to_csv(
        output / "motif_counts.csv.gz"
    )
    pd.DataFrame(weights, index=ids, columns=FACTORS).to_csv(
        output / "motif_weights.csv"
    )
    pd.DataFrame(
        loadings, index=pd.Index(FACTORS, name="factor"), columns=motif_ids
    ).to_csv(output / "motif_loadings.csv")
    pd.DataFrame({
        "motif_id": motif_ids,
        "name": [motif.name.decode() for motif in motifs],
        "width": [motif.width for motif in motifs],
    }).to_csv(output / "motifs.csv", index=False)

    reconstruction = weights @ loadings
    relative_error = float(
        np.linalg.norm(densities - reconstruction) / np.linalg.norm(densities)
    )
    metadata = {
        "inputs_sha256": {f"{d}.csv": sha256(DATA_DIR / f"{d}.csv") for d in DATASETS},
        "script_sha256": sha256(Path(__file__)),
        "motif_source": MOTIF_URL, "motif_file_sha256": sha256(MOTIF_FILE),
        "motif_count": len(motifs), "motif_pvalue_threshold": P_VALUE_THRESHOLD,
        "both_strands": True, "scan_background": dict.fromkeys("ACGT", 0.25),
        "motif_reader_pseudocount": 0.1,
        "terminal_window_fix": "Append one unscorable N for pymemesuite 0.1.0a4",
        "motif_density": "100 * strand-specific match count / original sequence length",
        "nmf": {"components": N_FACTORS, "init": "nndsvda", "seed": 42, "max_iter": 2000,
                "tol": 0.0001, "iterations": int(iterations),
                "relative_frobenius_error": relative_error,
                "scaling": "L1-normalize H rows and compensate W; then normalize W rows for composition"},
        "cpg_density": "Number of adjacent CG pairs / original sequence length",
        "kmer": {"k": 4, "overlapping": True, "reverse_complements_merged": False},
        "feature_vector_order": {"motif_composition": FACTORS, "kmer_composition": KMERS},
        "rows": {d: int((data.dataset == d).sum()) for d in DATASETS},
        "no_motif_matches": int((counts.sum(axis=1) == 0).sum()),
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in ("numpy", "pandas", "scikit-learn", "pymemesuite")
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"Saved both feature CSVs. NMF: {iterations} iterations, "
        f"relative error {relative_error:.3f}", flush=True,
    )


if __name__ == "__main__":
    main()
