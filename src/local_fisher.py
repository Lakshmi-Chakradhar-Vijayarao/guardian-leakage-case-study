"""
GUARDIAN — Local Fisher J via FAISS KNN
Core mechanism: compute Fisher separability in the KNN neighborhood of each query.
Solves the global F-ratio collapse problem from FAIL-CHAIN (F = 0.007 at step 2).

Flaw 2 fix — Curse of dimensionality:
Raw hidden states are 4096-dim. With 400 training points this gives 0.098
samples/dimension. At that ratio, KNN distances converge to a constant (Beyer
et al. 1999) and nearest-neighbor search is meaningless. We apply PCA to reduce
to pca_components=256 before building the FAISS index, giving 1.56 samples/dimension.
KNN search and Fisher J computation both happen in the PCA-reduced space.
The PCA transform is fitted once on the training set and applied to all queries.
"""
import numpy as np
import faiss
from sklearn.decomposition import PCA

# Minimum samples-per-dimension ratio below which KNN is unreliable
_MIN_SAMPLES_PER_DIM = 0.5


class LocalFisherIndex:
    """
    FAISS KNN index for local Fisher J computation with PCA pre-projection.
    Built once on training set. Queries are projected before search.
    """

    def __init__(self, H_train, y_train, k=50, pca_components=256):
        """
        H_train:        np.array [n_train, d_raw]
        y_train:        np.array [n_train] — binary labels (0=correct, 1=hallucinated)
        k:              number of nearest neighbors for local J
        pca_components: target dimensionality after PCA (default 256).
                        Set to None to skip PCA (only safe if n_train >> d).
        """
        n_train, d_raw = H_train.shape
        self.k = k
        self.d_raw = d_raw
        self.pca_components = pca_components

        # ── Dimensionality check ──
        spd_raw = n_train / d_raw
        if spd_raw < _MIN_SAMPLES_PER_DIM and pca_components is None:
            raise ValueError(
                f"samples/dim = {spd_raw:.3f} < {_MIN_SAMPLES_PER_DIM}. "
                f"KNN distances are unreliable at this ratio. "
                f"Set pca_components (e.g. 256) to fix this."
            )

        # ── PCA projection ──
        if pca_components is not None:
            n_components = min(pca_components, n_train - 1, d_raw)
            self.pca = PCA(n_components=n_components, random_state=42)
            H_proj = self.pca.fit_transform(H_train).astype('float32')
            self.d = n_components
            spd_proj = n_train / self.d
            print(f"PCA: {d_raw}d → {self.d}d | "
                  f"variance retained: {self.pca.explained_variance_ratio_.sum():.3f} | "
                  f"samples/dim: {spd_raw:.2f} → {spd_proj:.2f}")
        else:
            self.pca = None
            H_proj = H_train.astype('float32')
            self.d = d_raw

        # Store projected training hiddens for Fisher J computation
        self.H_train_proj = H_proj
        self.y_train = y_train
        self._build_index()

    def _project(self, h):
        """Project a single query vector to PCA space. Returns float32 [1, d]."""
        if self.pca is not None:
            return self.pca.transform(h.reshape(1, -1).astype('float64')).astype('float32')
        return h.astype('float32').reshape(1, -1)

    def _build_index(self):
        H_norm = self.H_train_proj.copy()
        faiss.normalize_L2(H_norm)
        self.index = faiss.IndexFlatIP(self.d)
        self.index.add(H_norm)

    def compute_local_j(self, h_query):
        """
        Compute Fisher J in the k-NN neighborhood of h_query.
        KNN search and Fisher J both operate in PCA-reduced space.
        Returns float (0.0 if neighborhood is degenerate).
        """
        h_proj = self._project(h_query)
        faiss.normalize_L2(h_proj)
        _, neighbor_idx = self.index.search(h_proj, self.k)
        neighbor_idx = neighbor_idx[0]

        nbr_labels  = self.y_train[neighbor_idx]
        nbr_hiddens = self.H_train_proj[neighbor_idx]   # PCA space

        n_c = (nbr_labels == 0).sum()
        n_h = (nbr_labels == 1).sum()

        if n_c < 5 or n_h < 5:
            return 0.0   # degenerate neighborhood → LOW reliability zone

        X_c = nbr_hiddens[nbr_labels == 0]
        X_h = nbr_hiddens[nbr_labels == 1]

        delta = X_c.mean(0) - X_h.mean(0)
        within_var = X_c.var(0).mean() + X_h.var(0).mean()

        return float(np.linalg.norm(delta) ** 2 / (within_var + 1e-8))

    def compute_batch_local_j(self, H_queries):
        """Vectorized local J for a batch of queries. Returns np.array [n]."""
        return np.array([self.compute_local_j(h) for h in H_queries])
