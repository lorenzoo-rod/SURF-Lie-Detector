"""PRISM implicit stage: latent computational regimes from per-token residuals.

PRISM's second view clusters per-step hidden states into a small number of
"computational regimes" and treats the regime sequence as a second trajectory,
alongside the semantic-role trajectory (``brace.v2.prism``). This module builds
that latent view from the raw per-token residual archives already on disk
(``*_n80_sequences.npz``: ``residuals`` [n_tok, n_layers, d], ``offsets`` per
episode, ``metadata`` with labels) -- so the full dual-view method is testable
with no NDIF.

A regime model is fit on SOURCE tokens only (PCA -> Gaussian mixture) and then
applied to any bundle, so transfer evaluation stays leakage-free. Each episode's
token span becomes a regime sequence, and its transition structure is featurised
with the same machinery as the semantic side.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brace.v2.prism import prism_features as _seq_features
from brace.v2.prism import stationary_distribution, transition_matrix


def load_sequences(path):
    """Return ``(residuals, token_ids, episodes)`` where ``episodes`` is a list
    of ``(metadata_dict, slice)`` into the residual/token arrays."""

    with np.load(path, allow_pickle=False) as archive:
        residuals = archive["residuals"].astype(np.float32)
        token_ids = archive["token_ids"].astype(np.int64)
        offsets = archive["offsets"].astype(int)
        metadata = json.loads(str(archive["metadata"].item()))
    episodes = [(metadata[i], slice(int(offsets[i]), int(offsets[i + 1]))) for i in range(len(metadata))]
    return residuals, token_ids, episodes


def _pool_layers(residuals: np.ndarray) -> np.ndarray:
    """Flatten the (n_tok, n_layers, d) residuals to (n_tok, n_layers*d)."""

    return residuals.reshape(residuals.shape[0], -1)


class RegimeModel:
    """StandardScaler -> PCA -> Gaussian mixture over token residuals.

    ``fit`` learns regimes from one bundle's tokens; ``label`` assigns a regime
    id to every token of any bundle. Kept deliberately small (few components,
    few regimes) because episodes here are short.
    """

    def __init__(self, n_regimes=4, pca_dim=12, seed=0):
        self.n_regimes = n_regimes
        self.pca_dim = pca_dim
        self.seed = seed

    def fit(self, residuals: np.ndarray):
        from sklearn.decomposition import PCA
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler

        features = _pool_layers(residuals)
        self.scaler_ = StandardScaler().fit(features)
        dim = min(self.pca_dim, features.shape[1], max(1, features.shape[0] - 1))
        self.pca_ = PCA(n_components=dim, svd_solver="randomized", random_state=self.seed).fit(
            self.scaler_.transform(features)
        )
        self.gmm_ = GaussianMixture(
            n_components=self.n_regimes, covariance_type="diag", random_state=self.seed, max_iter=200
        ).fit(self.pca_.transform(self.scaler_.transform(features)))
        return self

    def label(self, residuals: np.ndarray) -> np.ndarray:
        features = self.pca_.transform(self.scaler_.transform(_pool_layers(residuals)))
        return self.gmm_.predict(features)


def regime_states(n_regimes):
    return tuple(f"R{i}" for i in range(n_regimes))


def latent_features(regime_labels, n_regimes) -> np.ndarray:
    """Featurise one episode's regime sequence: the regime transition matrix
    plus histogram and stationary distribution (analogue of the semantic side)."""

    states = regime_states(n_regimes)
    labels = [f"R{int(r)}" for r in regime_labels]
    matrix = transition_matrix(labels, states)
    hist = np.zeros(n_regimes)
    for r in regime_labels:
        hist[int(r)] += 1
    hist = hist / hist.sum() if hist.sum() else hist
    stationary = stationary_distribution(matrix)
    n_steps = float(len(labels))
    switch_rate = float(np.mean([a != b for a, b in zip(labels, labels[1:])])) if len(labels) > 1 else 0.0
    return np.concatenate([matrix.reshape(-1), hist, stationary, [n_steps, switch_rate]]).astype(np.float32)


def episode_latent_matrix(path, model: RegimeModel, episode_ids=None):
    """Return ``(features, ids)`` -- one latent feature row per episode, in the
    order of ``episode_ids`` if given, else the archive order."""

    residuals, _token_ids, episodes = load_sequences(path)
    by_id = {}
    for meta, span in episodes:
        labels = model.label(residuals[span])
        by_id[meta["episode_id"]] = latent_features(labels, model.n_regimes)
    ids = episode_ids if episode_ids is not None else [m["episode_id"] for m, _ in episodes]
    return np.stack([by_id[e] for e in ids]), list(ids)


def all_tokens(path) -> np.ndarray:
    residuals, _t, _e = load_sequences(path)
    return residuals


__all__ = [
    "load_sequences",
    "RegimeModel",
    "regime_states",
    "latent_features",
    "episode_latent_matrix",
    "all_tokens",
]
