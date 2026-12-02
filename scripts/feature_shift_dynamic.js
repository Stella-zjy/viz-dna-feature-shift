// In-browser counterpart of extract_features.py and plot_feature_shift.py, embedded in
// figures/joint/feature_shift_dynamic.html. Two sequence CSVs go in; every dashboard input
// is recomputed and drawn with renderDashboard() from feature_shift_template.html.
(() => {
  const resources = JSON.parse(document.getElementById('dynamic-resources').textContent);
  const defaultPayload = JSON.parse(document.getElementById('plot-data').textContent);
  const SCALARS = defaultPayload.features.map(feature => feature.id);
  const N_FACTORS = resources.nmf.components;
  const N_MOTIFS = resources.motifWidths.length;
  const KMER_DIM = 256;
  const BASE_CODES = {A: 0, C: 1, G: 2, T: 3};

  // Motif matrices arrive as little-endian uint16 rows (A, C, G, T), one block per motif.
  const motifMatrix = new Uint16Array(Uint8Array.from(atob(resources.motifMatrix), c => c.charCodeAt(0)).buffer);
  const motifOffsets = new Int32Array(N_MOTIFS + 1);
  resources.motifWidths.forEach((width, m) => { motifOffsets[m + 1] = motifOffsets[m] + width; });
  const motifCutoffs = Int32Array.from(resources.motifCutoffs);

  function mulberry32(seed) {
    return () => {
      seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  // ---------- Input ----------
  function parseCsv(text) {
    const rows = [];
    let row = [], field = '', quoted = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (quoted) {
        if (ch !== '"') field += ch;
        else if (text[i + 1] === '"') { field += '"'; i++; }
        else quoted = false;
      } else if (ch === '"') quoted = true;
      else if (ch === ',') { row.push(field); field = ''; }
      else if (ch === '\n' || ch === '\r') {
        if (ch === '\r' && text[i + 1] === '\n') i++;
        row.push(field); rows.push(row); row = []; field = '';
      } else field += ch;
    }
    if (field || row.length) { row.push(field); rows.push(row); }
    return rows;
  }

  function readSequences(text, fileName) {
    const rows = parseCsv(text.replace(/^﻿/, '')).filter(row => row.some(value => value.trim()));
    if (!rows.length) throw new Error(`${fileName} is empty.`);
    const column = rows[0].findIndex(name => name.trim().toLowerCase() === 'sequence');
    if (column < 0) throw new Error(`${fileName} needs a column named "sequence".`);
    const sequences = rows.slice(1).map(row => (row[column] ?? '').trim().toUpperCase());
    if (sequences.length < 2) throw new Error(`${fileName} needs at least 2 sequences.`);
    const bad = sequences.findIndex(sequence => !/^[ACGT]{4,}$/.test(sequence));
    if (bad >= 0) throw new Error(`${fileName}, sequence ${bad + 1}: use only A, C, G and T, at least 4 bases.`);
    return sequences;
  }

  // ---------- Per-sequence features (extract_features.scalar_features / kmer_features) ----------
  function sequenceFeatures(sequences) {
    const n = sequences.length, starts = new Int32Array(n + 1);
    sequences.forEach((sequence, i) => { starts[i + 1] = starts[i] + sequence.length; });
    const codes = new Uint8Array(starts[n]), kmers = new Float64Array(n * KMER_DIM);
    const scalars = SCALARS.map(() => new Float64Array(n));
    sequences.forEach((sequence, i) => {
      const counts = [0, 0, 0, 0], length = sequence.length;
      let run = 0, longestA = 0, cpg = 0, previous = -1;
      for (let p = 0; p < length; p++) {
        const code = BASE_CODES[sequence[p]];
        codes[starts[i] + p] = code;
        counts[code]++;
        run = code === 0 ? run + 1 : 0;
        if (run > longestA) longestA = run;
        if (previous === 1 && code === 2) cpg++;
        previous = code;
      }
      for (let p = 0; p + 4 <= length; p++) {
        const at = starts[i] + p;
        kmers[i * KMER_DIM + 64 * codes[at] + 16 * codes[at + 1] + 4 * codes[at + 2] + codes[at + 3]]++;
      }
      for (let k = 0; k < KMER_DIM; k++) kmers[i * KMER_DIM + k] /= length - 3;
      const [a, c, g, t] = counts;
      const values = {
        gc_content: (g + c) / length, at_skew: a + t ? (a - t) / (a + t) : NaN,
        gc_skew: g + c ? (g - c) / (g + c) : NaN, poly_a_length: longestA, cpg_density: cpg / length,
      };
      SCALARS.forEach((id, s) => { scalars[s][i] = values[id]; });
    });
    return {codes, starts, kmers, scalars};
  }

  // ---------- Workers ----------
  const activeWorkers = new Set();
  function startWorker(source, message, onMessage) {
    const url = URL.createObjectURL(new Blob([source], {type: 'text/javascript'}));
    const worker = new Worker(url);
    URL.revokeObjectURL(url);
    activeWorkers.add(worker);
    return new Promise((resolve, reject) => {
      const finish = () => { worker.terminate(); activeWorkers.delete(worker); };
      worker.onmessage = ({data}) => {
        if (data.type === 'done') { finish(); resolve(data); }
        else if (data.type === 'error') { finish(); reject(new Error(data.message)); }
        else onMessage(data);
      };
      worker.onerror = event => { event.preventDefault(); finish(); reject(new Error(event.message || 'A background worker failed.')); };
      worker.postMessage(message);
    });
  }
  function stopWorkers() { activeWorkers.forEach(worker => worker.terminate()); activeWorkers.clear(); }

  // Integer FIMO scan (extract_features.integer_pssms): a window matches when its score reaches
  // the motif's cutoff. Each worker returns the nonzero match counts of its motifs, motif by motif.
  const SCAN_WORKER = `onmessage = ({data: d}) => {
    const {codes, starts, matrix, offsets, cutoffs, nMotifs} = d;
    const n = starts.length - 1, rows = [], counts = [], ends = [0];
    let unreported = 0;
    for (let m = d.first; m < nMotifs; m += d.step) {
      const row0 = offsets[m], w = offsets[m + 1] - row0, cutoff = cutoffs[m];
      const fwd = new Int32Array(w * 4), rev = new Int32Array(w * 4);
      for (let k = 0; k < w; k++) for (let c = 0; c < 4; c++) {
        fwd[k * 4 + c] = matrix[(row0 + k) * 4 + c];
        rev[k * 4 + c] = matrix[(row0 + w - 1 - k) * 4 + 3 - c];
      }
      // best[k]: highest score still reachable from position k; windows that cannot reach the cutoff stop early.
      const bestF = new Int32Array(w + 1), bestR = new Int32Array(w + 1);
      for (let k = w - 1; k >= 0; k--) {
        bestF[k] = bestF[k + 1] + Math.max(fwd[k * 4], fwd[k * 4 + 1], fwd[k * 4 + 2], fwd[k * 4 + 3]);
        bestR[k] = bestR[k + 1] + Math.max(rev[k * 4], rev[k * 4 + 1], rev[k * 4 + 2], rev[k * 4 + 3]);
      }
      for (let i = 0; i < n; i++) {
        const start = starts[i], end = starts[i + 1];
        let count = 0;
        for (let p = start; p + w <= end; p++) {
          let score = 0, k = 0;
          while (k < w && score + bestF[k] >= cutoff) score += fwd[k * 4 + codes[p + k++]];
          if (k === w && score >= cutoff) count++;
          score = 0; k = 0;
          while (k < w && score + bestR[k] >= cutoff) score += rev[k * 4 + codes[p + k++]];
          if (k === w && score >= cutoff) count++;
        }
        if (count) { rows.push(i); counts.push(count); }
      }
      ends.push(rows.length);
      if (++unreported === 4) { postMessage({type: 'progress', motifs: unreported}); unreported = 0; }
    }
    postMessage({type: 'progress', motifs: unreported});
    const sequence = Int32Array.from(rows), matches = Int32Array.from(counts), motifEnds = Int32Array.from(ends);
    postMessage({type: 'done', sequence, matches, motifEnds}, [sequence.buffer, matches.buffer, motifEnds.buffer]);
  };`;

  // Returns motif matches per 100 bp (extract_features.main's NMF input) as a sparse
  // sequences × motifs matrix stored by motif, plus each sequence's total match count.
  async function scanMotifs(codes, starts, onProgress) {
    const threads = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
    const n = starts.length - 1;
    let scanned = 0;
    const parts = await Promise.all(Array.from({length: threads}, (_, first) => startWorker(SCAN_WORKER, {
      codes, starts, matrix: motifMatrix, offsets: motifOffsets, cutoffs: motifCutoffs, nMotifs: N_MOTIFS, first, step: threads,
    }, ({motifs}) => { scanned += motifs; onProgress(scanned / N_MOTIFS); })));
    // Motif m was the (m / threads | 0)-th motif of worker m % threads.
    const part = m => parts[m % threads], local = m => m / threads | 0;
    const colPtr = new Int32Array(N_MOTIFS + 1);
    for (let m = 0; m < N_MOTIFS; m++) {
      const {motifEnds} = part(m), l = local(m);
      colPtr[m + 1] = colPtr[m] + motifEnds[l + 1] - motifEnds[l];
    }
    const rowIdx = new Int32Array(colPtr[N_MOTIFS]), values = new Float64Array(colPtr[N_MOTIFS]), totals = new Int32Array(n);
    for (let m = 0; m < N_MOTIFS; m++) {
      const {sequence, matches, motifEnds} = part(m), l = local(m);
      for (let p = motifEnds[l], q = colPtr[m]; p < motifEnds[l + 1]; p++, q++) {
        const i = sequence[p];
        rowIdx[q] = i;
        totals[i] += matches[p];
        values[q] = 100 * matches[p] / (starts[i + 1] - starts[i]);
      }
    }
    return {matrix: {colPtr, rowIdx, values, n, m: N_MOTIFS}, totals};
  }

  // Shared k-mer UMAP with plot_feature_baselines.plot_kmer's settings, via umap-js. The library
  // is fetched as text and prepended to the worker, which also works for pages opened from disk.
  const UMAP_WORKER = `onmessage = ({data: d}) => {
    let seed = d.seed;
    const random = () => {
      seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
    const rows = Array.from({length: d.n}, (_, i) => Array.from(d.kmers.subarray(i * d.dim, (i + 1) * d.dim)));
    const umap = new UMAP.UMAP({nComponents: 2, nNeighbors: d.nNeighbors, minDist: d.minDist, random});
    const epochs = umap.initializeFit(rows);
    for (let epoch = 1; epoch <= epochs; epoch++) {
      umap.step();
      if (epoch % 10 === 0 || epoch === epochs) postMessage({type: 'progress', epoch, epochs});
    }
    const coords = Float64Array.from(umap.getEmbedding().flat());
    postMessage({type: 'done', coords}, [coords.buffer]);
  };`;

  let umapLibrary = null;
  async function embedKmers(kmers, n, onProgress) {
    const {nNeighbors, minDist, seed, script} = resources.umap;
    if (!umapLibrary) {
      try {
        const response = await fetch(script);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        umapLibrary = await response.text();
      } catch (error) {
        throw new Error(`Could not download the UMAP library from ${script} (${error.message}). Computing a new k-mer UMAP needs an internet connection.`);
      }
    }
    const result = await startWorker(`${umapLibrary}\n;${UMAP_WORKER}`, {kmers, n, dim: KMER_DIM, nNeighbors, minDist, seed},
      ({epoch, epochs}) => onProgress(epoch, epochs));
    return result.coords;
  }

  // ---------- Motif factors ----------
  // extract_features.factorize in JavaScript: scikit-learn's NMF with init="nndsvda", its default
  // coordinate-descent solver and no regularisation, then the same rescaling. X (sequences ×
  // motifs, matches per 100 bp) is sparse and stored by motif. Self-contained, so it runs in a worker.
  function fitNmf({colPtr, rowIdx, values, n, m}, {components: k, seed, maxIter, tol}, onProgress = () => {}) {
    // X·a for a (m × c) and Xᵀ·b for b (n × c); all matrices are row-major Float64Arrays.
    const times = (a, c) => {
      const out = new Float64Array(n * c);
      for (let j = 0; j < m; j++) for (let p = colPtr[j]; p < colPtr[j + 1]; p++) {
        const i = rowIdx[p], v = values[p];
        for (let r = 0; r < c; r++) out[i * c + r] += v * a[j * c + r];
      }
      return out;
    };
    const timesT = (b, c) => {
      const out = new Float64Array(m * c);
      for (let j = 0; j < m; j++) for (let p = colPtr[j]; p < colPtr[j + 1]; p++) {
        const i = rowIdx[p], v = values[p];
        for (let r = 0; r < c; r++) out[j * c + r] += v * b[i * c + r];
      }
      return out;
    };
    const gram = (a, rows, c) => {  // aᵀa
      const out = new Float64Array(c * c);
      for (let i = 0; i < rows; i++) for (let r = 0; r < c; r++) for (let s = 0; s < c; s++) out[r * c + s] += a[i * c + r] * a[i * c + s];
      return out;
    };

    // numpy.random.RandomState(seed).normal(size=count): MT19937 and the legacy polar method.
    function numpyNormal(count) {
      const mt = new Uint32Array(624), out = new Float64Array(count);
      let index = 624, spare = null;
      mt[0] = seed >>> 0;
      for (let i = 1; i < 624; i++) mt[i] = Math.imul(1812433253, mt[i - 1] ^ mt[i - 1] >>> 30) + i;
      const next = () => {
        if (index === 624) {
          for (let i = 0; i < 624; i++) {
            const y = mt[i] & 0x80000000 | mt[(i + 1) % 624] & 0x7fffffff;
            mt[i] = mt[(i + 397) % 624] ^ y >>> 1 ^ (y & 1 ? 0x9908b0df : 0);
          }
          index = 0;
        }
        let y = mt[index++];
        y ^= y >>> 11; y ^= y << 7 & 0x9d2c5680; y ^= y << 15 & 0xefc60000; y ^= y >>> 18;
        return y >>> 0;
      };
      const uniform = () => ((next() >>> 5) * 67108864 + (next() >>> 6)) / 9007199254740992;
      for (let c = 0; c < count; c++) {
        if (spare !== null) { out[c] = spare; spare = null; continue; }
        let x1, x2, r2;
        do { x1 = 2 * uniform() - 1; x2 = 2 * uniform() - 1; r2 = x1 * x1 + x2 * x2; } while (r2 >= 1 || r2 === 0);
        const f = Math.sqrt(-2 * Math.log(r2) / r2);
        spare = f * x1; out[c] = f * x2;
      }
      return out;
    }

    // Orthonormal basis (rows × min(rows, c)) for the columns of a, by Householder QR.
    function orth(a, rows, c) {
      const p = Math.min(rows, c), work = Float64Array.from(a), reflectors = [];
      for (let j = 0; j < p; j++) {
        let norm = 0;
        for (let i = j; i < rows; i++) norm += work[i * c + j] ** 2;
        norm = Math.sqrt(norm);
        if (norm === 0) { reflectors.push(null); continue; }
        const h = new Float64Array(rows - j);
        for (let i = j; i < rows; i++) h[i - j] = work[i * c + j];
        h[0] += h[0] < 0 ? -norm : norm;
        let hh = 0;
        for (const v of h) hh += v * v;
        for (let col = j + 1; col < c; col++) {
          let dot = 0;
          for (let i = j; i < rows; i++) dot += h[i - j] * work[i * c + col];
          const f = 2 * dot / hh;
          for (let i = j; i < rows; i++) work[i * c + col] -= f * h[i - j];
        }
        reflectors.push([h, hh]);
      }
      const q = new Float64Array(rows * p);
      for (let i = 0; i < p; i++) q[i * p + i] = 1;
      for (let j = p - 1; j >= 0; j--) {
        if (!reflectors[j]) continue;
        const [h, hh] = reflectors[j];
        for (let col = 0; col < p; col++) {
          let dot = 0;
          for (let i = j; i < rows; i++) dot += h[i - j] * q[i * p + col];
          const f = 2 * dot / hh;
          for (let i = j; i < rows; i++) q[i * p + col] -= f * h[i - j];
        }
      }
      return q;
    }

    // Eigenpairs of a small symmetric matrix by cyclic Jacobi rotations, largest first.
    function symmetricEigen(matrix, p) {
      const a = Float64Array.from(matrix), vectors = new Float64Array(p * p);
      for (let i = 0; i < p; i++) vectors[i * p + i] = 1;
      let scale = 0;
      for (const v of a) scale += v * v;
      const rotate = (array, x0, y0, stride, cos, sin) => {
        for (let r = 0; r < p; r++) {
          const x = array[x0 + r * stride], y = array[y0 + r * stride];
          array[x0 + r * stride] = cos * x - sin * y; array[y0 + r * stride] = sin * x + cos * y;
        }
      };
      for (let sweep = 0; sweep < 100; sweep++) {
        let off = 0;
        for (let i = 0; i < p; i++) for (let j = i + 1; j < p; j++) off += a[i * p + j] ** 2;
        if (off <= 1e-32 * scale) break;
        for (let i = 0; i < p - 1; i++) for (let j = i + 1; j < p; j++) {
          const aij = a[i * p + j];
          if (aij === 0) continue;
          const theta = (a[j * p + j] - a[i * p + i]) / (2 * aij);
          const t = (theta < 0 ? -1 : 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
          const cos = 1 / Math.sqrt(t * t + 1), sin = t * cos;
          rotate(a, i, j, p, cos, sin);            // columns i and j
          rotate(a, i * p, j * p, 1, cos, sin);    // rows i and j
          rotate(vectors, i, j, p, cos, sin);
        }
      }
      const order = [...Array(p).keys()].sort((x, y) => a[y * p + y] - a[x * p + x]);
      return order.map(i => ({value: a[i * p + i], vector: Float64Array.from({length: p}, (_, r) => vectors[r * p + i])}));
    }

    // Start: NNDSVD of scikit-learn's randomized_svd(X, k, random_state=seed): 10 oversamples,
    // LU-normalised power iterations, and Xᵀ in place of X when there are fewer sequences than
    // motifs. Normalising only changes the basis, not the subspace, so QR is used throughout.
    const transpose = n < m, rowsA = transpose ? m : n, colsA = transpose ? n : m;
    const timesA = (b, c) => transpose ? timesT(b, c) : times(b, c);
    const timesAt = (b, c) => transpose ? times(b, c) : timesT(b, c);
    let width = k + 10, q = numpyNormal(colsA * width);
    for (let it = k < 0.1 * Math.min(n, m) ? 7 : 4; it > 0; it--) {
      q = orth(timesA(q, width), rowsA, width); width = Math.min(rowsA, width);
      q = orth(timesAt(q, width), colsA, width); width = Math.min(colsA, width);
    }
    q = orth(timesA(q, width), rowsA, width); width = Math.min(rowsA, width);
    const atq = timesAt(q, width);  // (QᵀA)ᵀ, colsA × width
    const triplets = symmetricEigen(gram(atq, colsA, width), width).slice(0, k).map(({value, vector}) => {
      const s = Math.sqrt(Math.max(value, 0));
      const left = Float64Array.from({length: rowsA}, (_, i) => vector.reduce((sum, u, a) => sum + q[i * width + a] * u, 0));
      const right = Float64Array.from({length: colsA}, (_, c) => s > 0 ? vector.reduce((sum, u, a) => sum + atq[c * width + a] * u, 0) / s : 0);
      return transpose ? {s, u: right, v: left} : {s, u: left, v: right};
    });
    const W = new Float64Array(n * k), H = new Float64Array(k * m);
    const norm = v => Math.sqrt(v.reduce((sum, z) => sum + z * z, 0));
    triplets.forEach(({s, u, v}, j) => {
      let wCol, hRow, scale;
      if (j === 0) { wCol = u.map(Math.abs); hRow = v.map(Math.abs); scale = Math.sqrt(s); }
      else {
        const pos = x => x.map(z => Math.max(z, 0)), neg = x => x.map(z => Math.max(-z, 0));
        const [up, vp, un, vn] = [pos(u), pos(v), neg(u), neg(v)];
        const mp = norm(up) * norm(vp), mn = norm(un) * norm(vn);
        const [us, vs, sigma] = mp > mn ? [up, vp, mp] : [un, vn, mn];
        const nu = norm(us), nv = norm(vs);
        wCol = us.map(z => z / nu); hRow = vs.map(z => z / nv); scale = Math.sqrt(s * sigma);
      }
      for (let i = 0; i < n; i++) W[i * k + j] = scale * wCol[i];
      for (let c = 0; c < m; c++) H[j * m + c] = scale * hRow[c];
    });
    // nndsvda: entries below 1e-6 become the mean of X.
    let sum = 0;
    for (const v of values) sum += v;
    const mean = sum / (n * m);
    for (const array of [W, H]) for (let i = 0; i < array.length; i++) if (!(array[i] >= 1e-6)) array[i] = mean;

    // Coordinate descent (sklearn _update_cdnmf_fast) on W, then on Hᵀ, until the projected-
    // gradient violation falls to tol times the first iteration's.
    const Ht = new Float64Array(m * k);
    for (let t = 0; t < k; t++) for (let c = 0; c < m; c++) Ht[c * k + t] = H[t * m + c];
    function update(w, rows, hht, xht) {
      let violation = 0;
      for (let t = 0; t < k; t++) {
        const hess = hht[t * k + t];
        for (let i = 0; i < rows; i++) {
          let grad = -xht[i * k + t];
          for (let r = 0; r < k; r++) grad += hht[t * k + r] * w[i * k + r];
          const value = w[i * k + t];
          violation += Math.abs(value === 0 ? Math.min(0, grad) : grad);
          if (hess !== 0) w[i * k + t] = Math.max(value - grad / hess, 0);
        }
      }
      return violation;
    }
    let iterations = 0, first = 0, ratio = 1;
    while (iterations < maxIter) {
      iterations++;
      const violation = update(W, n, gram(Ht, m, k), times(Ht, k)) + update(Ht, m, gram(W, n, k), timesT(W, k));
      if (iterations === 1) first = violation;
      if (first === 0) break;
      ratio = violation / first;
      if (iterations % 5 === 0) onProgress(Math.min(1, Math.max(0, Math.log(ratio) / Math.log(tol))));
      if (ratio <= tol) break;
    }

    // Loadings sum to 1 per factor, with weights scaled to keep W·H unchanged.
    const loadings = new Float64Array(k * m);
    for (let t = 0; t < k; t++) {
      let scale = 0;
      for (let c = 0; c < m; c++) scale += Ht[c * k + t];
      if (scale === 0) scale = 1;
      for (let c = 0; c < m; c++) loadings[t * m + c] = Ht[c * k + t] / scale;
      for (let i = 0; i < n; i++) W[i * k + t] *= scale;
    }
    return {weights: W, loadings, iterations, converged: first === 0 || ratio <= tol};
  }

  const NMF_WORKER = `${fitNmf}
  onmessage = ({data: d}) => {
    const result = fitNmf(d.matrix, d.settings, fraction => postMessage({type: 'progress', fraction}));
    postMessage({type: 'done', ...result}, [result.weights.buffer, result.loadings.buffer]);
  };`;

  // Leaf order of scipy dendrogram(linkage(points, "ward")): nearest-neighbour chain, merges
  // sorted by height, relabelled with union-find, then a left-to-right leaf walk.
  function wardLeafOrder(points, dim) {
    const n = points.length / dim;
    if (n < 2) return [0];
    const centroid = Float64Array.from(points), size = new Float64Array(n).fill(1);
    const distance = (a, b) => {
      let sum = 0;
      for (let k = 0; k < dim; k++) { const d = centroid[a * dim + k] - centroid[b * dim + k]; sum += d * d; }
      return Math.sqrt(2 * size[a] * size[b] / (size[a] + size[b]) * sum);
    };
    const chain = new Int32Array(n), merges = [];
    let length = 0;
    for (let step = 0; step < n - 1; step++) {
      if (!length) { let i = 0; while (!size[i]) i++; chain[0] = i; length = 1; }
      let x, y, best;
      for (;;) {
        x = chain[length - 1];
        // Prefer the previous chain element on ties, as scipy does, to avoid cycles.
        if (length > 1) { y = chain[length - 2]; best = distance(x, y); } else best = Infinity;
        for (let i = 0; i < n; i++) {
          if (!size[i] || i === x) continue;
          const d = distance(x, i);
          if (d < best) { best = d; y = i; }
        }
        if (length > 1 && y === chain[length - 2]) break;
        chain[length++] = y;
      }
      length -= 2;
      if (x > y) [x, y] = [y, x];
      const nx = size[x], ny = size[y];
      merges.push([x, y, best]);
      for (let k = 0; k < dim; k++) centroid[y * dim + k] = (nx * centroid[x * dim + k] + ny * centroid[y * dim + k]) / (nx + ny);
      size[x] = 0; size[y] = nx + ny;
    }
    const parent = Int32Array.from({length: 2 * n - 1}, (_, i) => i), children = [];
    const find = x => { while (parent[x] !== x) x = parent[x] = parent[parent[x]]; return x; };
    merges.map((merge, i) => [merge, i]).sort((a, b) => a[0][2] - b[0][2] || a[1] - b[1]).forEach(([[x, y]]) => {
      const rx = find(x), ry = find(y), label = n + children.length;
      children.push([Math.min(rx, ry), Math.max(rx, ry)]);
      parent[rx] = parent[ry] = label;
    });
    const leaves = [], stack = [2 * n - 2];
    while (stack.length) {
      const node = stack.pop();
      if (node < n) leaves.push(node);
      else stack.push(children[node - n][1], children[node - n][0]);
    }
    return leaves;
  }

  // ---------- Plot definitions (plot_feature_shift.feature_definitions / plot_definitions) ----------
  function gaussianKde(sample, fallbackVariance) {
    const n = sample.length, mean = sample.reduce((a, b) => a + b, 0) / n;
    const variance = sample.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (n - 1);
    // scipy's Scott factor n^(-1/5) scales the sample covariance.
    const bandwidth2 = (variance > 0 ? variance : fallbackVariance) * n ** -0.4;
    const norm = 1 / (n * Math.sqrt(2 * Math.PI * bandwidth2));
    return x => { let sum = 0; for (const v of sample) sum += Math.exp(-((x - v) ** 2) / (2 * bandwidth2)); return sum * norm; };
  }

  function featureDefinitions(scalars, groups) {
    return defaultPayload.features.map(({id, title, shortTitle}, s) => {
      const values = scalars[s];
      let low = Infinity, high = -Infinity;
      values.forEach(v => { low = Math.min(low, v); high = Math.max(high, v); });
      const pad = (high - low) * 0.06 || Math.max(Math.abs(high) * 0.06, 1e-3);
      const limits = [id === 'poly_a_length' || id === 'cpg_density' ? Math.max(0, low - pad) : low - pad, high + pad];
      const step = (high - low) / 99;
      const grid = Array.from({length: 100}, (_, i) => i === 99 ? high : i * step + low);
      const densities = [0, 1].map(g => {
        const estimate = gaussianKde(values.filter((_, i) => groups[i] === g), ((limits[1] - limits[0]) / 50) ** 2);
        // Reflect CpG density at zero to respect its nonnegative domain.
        return grid.map(v => id === 'cpg_density' ? estimate(v) + estimate(-v) : estimate(v));
      });
      const peak = Math.max(...densities.flat());
      return {id, title, shortTitle, limits, violinValues: grid,
        violinDensity: densities.map(density => density.map(v => v / peak))};
    });
  }

  function plotDefinitions(features, coords) {
    const plots = [];
    features.forEach((x, i) => features.slice(i + 1).forEach(y => plots.push({
      id: `${x.id}__${y.id}`, title: `${x.shortTitle} × ${y.shortTitle}`, x: x.id, y: y.id,
      xLabel: x.title, yLabel: y.title, limits: [x.limits, y.limits],
    })));
    const lows = [Infinity, Infinity], highs = [-Infinity, -Infinity];
    coords.forEach((v, i) => { lows[i % 2] = Math.min(lows[i % 2], v); highs[i % 2] = Math.max(highs[i % 2], v); });
    const halfSpan = Math.max(highs[0] - lows[0], highs[1] - lows[1]) * 0.55;
    plots.push({id: 'kmer_umap', title: 'K-mer frequency', x: 'umap_1', y: 'umap_2', xLabel: 'UMAP 1', yLabel: 'UMAP 2',
      limits: [0, 1].map(a => [(lows[a] + highs[a]) / 2 - halfSpan, (lows[a] + highs[a]) / 2 + halfSpan])});
    return plots;
  }

  // ---------- Pipeline ----------
  async function buildPayload(datasets, onProgress = () => {}) {
    const sequences = datasets.flatMap(d => d.sequences);
    const groups = datasets.flatMap((d, g) => d.sequences.map(() => g));
    const ids = datasets.flatMap(d => d.sequences.map((_, i) => `${d.prefix}_${String(i + 1).padStart(4, '0')}`));
    const n = sequences.length;
    if (n <= resources.umap.nNeighbors) throw new Error(`The k-mer UMAP needs more than ${resources.umap.nNeighbors} sequences in total.`);
    const {codes, starts, kmers, scalars} = sequenceFeatures(sequences);
    SCALARS.forEach((id, s) => {
      const bad = scalars[s].reduce((count, v) => count + !Number.isFinite(v), 0);
      if (bad) {
        const bases = id === 'at_skew' ? 'A or T' : 'G or C';
        throw new Error(`${bad.toLocaleString()} sequence(s) have no ${bases} bases, so ${id === 'at_skew' ? 'AT' : 'GC'} skew is undefined.`);
      }
    });
    const progress = {motifs: 0, factors: 0, epoch: 0, epochs: 0};
    const report = () => onProgress({...progress});
    let fit, coords;
    try {
      [fit, coords] = await Promise.all([
        // The factors are fitted to both datasets together once the motif scan is done.
        scanMotifs(codes, starts, fraction => { progress.motifs = fraction; report(); }).then(({matrix, totals}) => {
          const unmatched = totals.reduce((count, v) => count + !v, 0);
          if (unmatched) throw new Error(`${unmatched.toLocaleString()} sequence(s) have no motif matches, so their motif composition is undefined.`);
          return startWorker(NMF_WORKER, {matrix, settings: resources.nmf}, ({fraction}) => { progress.factors = fraction; report(); });
        }),
        embedKmers(kmers, n, (epoch, epochs) => { progress.epoch = epoch; progress.epochs = epochs; report(); }),
      ]);
    } finally { stopWorkers(); }
    const {weights} = fit, composition = [];
    for (let i = 0; i < n; i++) {
      const w = Array.from(weights.subarray(i * N_FACTORS, (i + 1) * N_FACTORS)), total = w.reduce((a, b) => a + b, 0);
      composition.push(w.map(v => v / total));
    }
    const empty = composition.reduce((count, w) => count + !w.every(Number.isFinite), 0);
    if (empty) throw new Error(`${empty.toLocaleString()} sequence(s) have no weight on any motif factor, so their motif composition is undefined.`);
    const rank = new Array(n);
    wardLeafOrder(weights, N_FACTORS).forEach((sequence, position) => { rank[sequence] = position; });
    const features = featureDefinitions(scalars, groups);
    const plots = plotDefinitions(features, coords);
    // Draw order is shuffled so neither dataset sits on top, as in plot_feature_shift.py.
    const order = [...Array(n).keys()], random = mulberry32(42);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const columns = ['sequence_id', 'dataset', ...SCALARS, 'umap_1', 'umap_2', 'motif_composition', 'motif_rank'];
    const rows = order.map(i => [ids[i], groups[i], ...scalars.map(values => values[i]), coords[2 * i], coords[2 * i + 1], composition[i], rank[i]]);
    const {colors, neutralColor, selectedColor, motifColors, alpha, radius, defaultPlot} = defaultPayload;
    return {columns, rows, plots, features, defaultPlot, colors, neutralColor, selectedColor, motifColors,
      alpha, radius, labels: datasets.map(d => d.label), factorFit: {iterations: fit.iterations, converged: fit.converged}};
  }

  // Exposed for checking the browser pipeline against the Python outputs.
  window.featureShiftDynamic = {buildPayload, readSequences, sequenceFeatures, scanMotifs, fitNmf, nmfSettings: resources.nmf, wardLeafOrder, featureDefinitions};

  // ---------- Upload panel ----------
  const style = document.createElement('style');
  style.textContent = `
    .loader {margin-bottom:12px}
    .loader p {font-size:14px;color:#596575;margin:0}
    .slots {display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0}
    .slot {display:flex;align-items:center;gap:10px;border:1.5px dashed #B5BCC5;border-radius:8px;padding:10px 12px;background:#FAFBFD;min-width:0}
    .slot.dragover {border-color:#202B38;background:#EEF2F6}
    .slot .swatch {flex:none;margin:0}
    .slot-text {flex:1;min-width:0;font-size:14px;line-height:1.4}
    .slot-text strong {display:block;overflow-wrap:anywhere}
    .slot-file {color:#596575;overflow-wrap:anywhere}
    .slot-error {display:block;color:#B4232F}
    .slot button,.loader-actions button {font-size:14px;padding:7px 10px;border:1px solid #B5BCC5;border-radius:5px;background:#fff;flex:none}
    .loader-actions {display:flex;flex-wrap:wrap;align-items:center;gap:8px}
    #loader-run {background:#202B38;color:#fff;border-color:#202B38}
    .loader button:disabled {opacity:.45;cursor:default}
    #loader-status {font-size:14px;color:#596575}
    #loader-status.error {color:#B4232F}
    #loader-progress {display:block;width:100%;height:6px;margin-top:10px;accent-color:#202B38}
    #loader-progress[hidden] {display:none}
    @media(max-width:720px){.slots{grid-template-columns:1fr}.slot{flex-wrap:wrap}}`;
  document.head.append(style);

  const panel = document.createElement('section');
  panel.className = 'loader card';
  panel.setAttribute('aria-labelledby', 'loader-title');
  panel.innerHTML = `<h2 id="loader-title">Datasets</h2>
    <p>Upload a CSV with a <code>sequence</code> column for each dataset, or use the provided defaults. Features, motif factors (five factors fitted to both datasets together) and the k-mer UMAP are recomputed locally; uploaded data never leaves your machine.</p>
    <div class="slots"></div>
    <div class="loader-actions">
      <button type="button" id="loader-run" disabled>Generate plots</button>
      <button type="button" id="loader-defaults" disabled>Restore defaults</button>
      <span id="loader-status" role="status" aria-live="polite"></span>
    </div>
    <progress id="loader-progress" max="1" value="0" hidden></progress>`;
  document.querySelector('header').after(panel);

  const runButton = panel.querySelector('#loader-run'), defaultsButton = panel.querySelector('#loader-defaults');
  const status = panel.querySelector('#loader-status'), progressBar = panel.querySelector('#loader-progress');
  const defaults = resources.defaults.map(d => ({label: d.label, fileName: d.name, prefix: d.name.replace(/\.[^.]+$/, ''), sequences: d.sequences, key: 'default'}));
  const slots = defaults.map(d => ({...d}));
  let shownKey = 'default|default', busy = false, uploads = 0;

  const slotViews = slots.map((_, g) => {
    const view = document.createElement('div');
    view.className = 'slot';
    view.innerHTML = `<i class="swatch" style="background:${defaultPayload.colors[g]}"></i>
      <div class="slot-text"><strong></strong><span class="slot-file"></span><span class="slot-error" hidden></span></div>
      <button type="button" class="slot-choose">Choose CSV…</button>
      <button type="button" class="slot-default">Use default</button>
      <input type="file" accept=".csv,text/csv,text/plain" hidden>`;
    const input = view.querySelector('input');
    view.querySelector('.slot-choose').addEventListener('click', () => input.click());
    input.addEventListener('change', () => { if (input.files.length) acceptFiles([...input.files], g); input.value = ''; });
    view.querySelector('.slot-default').addEventListener('click', () => { slots[g] = {...defaults[g]}; refresh(); });
    view.addEventListener('dragover', event => { event.preventDefault(); if (!busy) view.classList.add('dragover'); });
    view.addEventListener('dragleave', () => view.classList.remove('dragover'));
    view.addEventListener('drop', event => {
      event.preventDefault(); event.stopPropagation(); view.classList.remove('dragover');
      acceptFiles([...event.dataTransfer.files], g);
    });
    panel.querySelector('.slots').append(view);
    return view;
  });

  // A file dropped elsewhere would otherwise replace the page.
  window.addEventListener('dragover', event => event.preventDefault());
  window.addEventListener('drop', event => {
    event.preventDefault();
    const files = [...event.dataTransfer.files];
    if (files.length >= 2) acceptFiles(files, 0);
    else if (files.length) setStatus('Drop the file onto one of the two datasets.');
  });

  function setStatus(text, isError = false) { status.textContent = text; status.classList.toggle('error', isError); }

  async function acceptFiles(files, first) {
    if (busy) return;
    const targets = files.slice(0, 2).map((file, k) => [file, (first + k) % 2]);
    await Promise.all(targets.map(async ([file, g]) => {
      const view = slotViews[g], error = view.querySelector('.slot-error');
      try {
        const sequences = readSequences(await file.text(), file.name);
        const stem = file.name.replace(/\.[^.]+$/, '') || `dataset_${g + 1}`;
        slots[g] = {label: stem, fileName: file.name, prefix: stem.replace(/[^A-Za-z0-9_-]+/g, '_'), sequences, key: `upload${++uploads}`};
        error.hidden = true;
      } catch (e) {
        error.textContent = e.message; error.hidden = false;
      }
    }));
    refresh();
  }

  function currentKey() { return slots.map(slot => slot.key).join('|'); }

  function refresh() {
    slots.forEach((slot, g) => {
      const view = slotViews[g];
      view.querySelector('strong').textContent = slot.label;
      view.querySelector('.slot-file').textContent = `${slot.fileName} · ${slot.sequences.length.toLocaleString()} sequences${slot.key === 'default' ? ' (default)' : ''}`;
      view.querySelector('.slot-default').hidden = slot.key === 'default';
      view.querySelectorAll('button').forEach(button => { button.disabled = busy; });
    });
    runButton.disabled = busy || currentKey() === shownKey;
    defaultsButton.disabled = busy || (currentKey() === 'default|default' && shownKey === 'default|default');
    if (!busy && currentKey() !== shownKey) setStatus('Ready: click Generate plots.');
  }

  function datasetsForRun() {
    const datasets = slots.map(slot => ({...slot}));
    if (datasets[0].prefix === datasets[1].prefix) datasets.forEach((d, g) => { d.prefix += `_${g + 1}`; });
    if (datasets[0].label === datasets[1].label) datasets.forEach((d, g) => { d.label += ` (${g + 1})`; });
    return datasets;
  }

  async function generate() {
    const key = currentKey();
    slotViews.forEach(view => { view.querySelector('.slot-error').hidden = true; });
    if (key === 'default|default') { renderDashboard(defaultPayload); shownKey = key; setStatus('Showing the default datasets.'); refresh(); return; }
    busy = true; refresh();
    progressBar.hidden = false; progressBar.value = 0;
    const started = performance.now();
    setStatus('Computing sequence features…');
    try {
      const payload = await buildPayload(datasetsForRun(), ({motifs, factors, epoch, epochs}) => {
        progressBar.value = (motifs + factors + (epochs ? epoch / epochs : 0)) / 3;
        const motifStep = motifs < 1 ? `Motif scan ${Math.round(motifs * 100)}%` : factors < 1 ? 'Fitting motif factors…' : 'Motif factors done';
        setStatus(`${motifStep} · K-mer UMAP ${epochs ? `epoch ${epoch} of ${epochs}` : 'finding neighbours…'}`);
      });
      renderDashboard(payload);
      shownKey = key;
      const {iterations, converged} = payload.factorFit;
      setStatus(`Plots generated in ${Math.round((performance.now() - started) / 1000)} s.` + (converged ? ''
        : ` The motif factor fit stopped after ${iterations.toLocaleString()} iterations without converging, so the factors are approximate.`));
    } catch (e) {
      setStatus(e.message, true);
    } finally {
      busy = false; progressBar.hidden = true; refresh();
    }
  }

  runButton.addEventListener('click', generate);
  defaultsButton.addEventListener('click', () => {
    slots.forEach((_, g) => { slots[g] = {...defaults[g]}; });
    generate();
  });
  refresh();
  setStatus('Showing the default datasets.');
})();
