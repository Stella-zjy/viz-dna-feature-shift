import unittest

import numpy as np

from extract_features import (
    KMERS, MOTIF_FILE, factorize, integer_pssms, kmer_features, read_motifs, scalar_features,
    scan_motifs,
)


class FeatureTests(unittest.TestCase):
    def test_scalar_definitions(self):
        values = scalar_features("AAACCGTT")
        self.assertEqual(values["gc_content"], 3 / 8)
        self.assertEqual(values["at_skew"], 1 / 5)
        self.assertEqual(values["gc_skew"], -1 / 3)
        self.assertEqual(values["poly_a_length"], 3)
        self.assertEqual(scalar_features("TTTTTT")["poly_a_length"], 0)
        self.assertTrue(np.isnan(scalar_features("AAAA")["gc_skew"]))
        self.assertTrue(np.isnan(scalar_features("GGCC")["at_skew"]))

    def test_cpg_density(self):
        for sequence, expected in (("CGCG", 2 / 4), ("GGCC", 0), ("AACG", 1 / 4),
                                   ("CGATCG", 2 / 6), ("AAAA", 0),
                                   ("CG" + "A" * 198, 1 / 200),
                                   ("CG" + "A" * 268, 1 / 270)):
            with self.subTest(sequence=sequence):
                self.assertEqual(scalar_features(sequence)["cpg_density"], expected)
        # Identical GC content does not imply identical CpG density.
        self.assertEqual(scalar_features("CGCG")["gc_content"], 1)
        self.assertEqual(scalar_features("GGCC")["gc_content"], 1)

    def test_overlapping_kmers_and_orientation(self):
        values = kmer_features("AAAAAC")
        self.assertEqual(values[KMERS.index("AAAA")], 2 / 3)
        self.assertEqual(values[KMERS.index("AAAC")], 1 / 3)
        self.assertEqual(values[KMERS.index("TTTT")], 0)
        self.assertAlmostEqual(sum(values), 1)

    def test_motif_terminal_window_both_strands_and_zero_matches(self):
        motif = read_motifs(MOTIF_FILE)[0]
        self.assertEqual(motif.accession, b"MA0004.1")
        # Arnt's CACGTG match is palindromic: one match on each strand.
        counts = scan_motifs(["CACGTG", "ACACGTG", "CACGTGCACGTG", "TTTTTTTT"], [motif])
        np.testing.assert_array_equal(counts[:, 0], [2, 2, 4, 0])

    def test_integer_pssm_cutoffs_reproduce_fimo(self):
        # feature_shift_dynamic.html scans with these matrices and cutoffs.
        motifs = read_motifs(MOTIF_FILE)
        rng = np.random.default_rng(0)
        sequences = ["".join(rng.choice(list("ACGT"), 200)) for _ in range(8)] + ["CACGTG"]
        matrices, cutoffs = integer_pssms(motifs)
        counts = np.zeros((len(sequences), len(motifs)), dtype=np.int64)
        for i, sequence in enumerate(sequences):
            codes = np.array(["ACGT".index(base) for base in sequence])
            for j, (matrix, cutoff) in enumerate(zip(matrices, cutoffs)):
                width = len(matrix)
                if width > len(codes):
                    continue
                windows = codes[np.arange(len(codes) - width + 1)[:, None] + np.arange(width)]
                for strand in (matrix, matrix[::-1, ::-1]):
                    counts[i, j] += (strand[np.arange(width), windows].sum(axis=1) >= cutoff).sum()
        self.assertGreater(counts.sum(), 1000)
        np.testing.assert_array_equal(counts, scan_motifs(sequences, motifs))

    def test_nmf_scaling_and_zero_rows(self):
        # Five disjoint motif programs have a known exact nonnegative model.
        densities = np.vstack([np.eye(5), 2 * np.eye(5), np.zeros((1, 5))])
        weights, loadings, composition, _ = factorize(densities)
        np.testing.assert_allclose(weights @ loadings, densities, atol=1e-3)
        np.testing.assert_allclose(loadings.sum(axis=1), 1)
        np.testing.assert_allclose(composition[:-1].sum(axis=1), 1)
        self.assertTrue(np.isnan(composition[-1]).all())


if __name__ == "__main__":
    unittest.main()
