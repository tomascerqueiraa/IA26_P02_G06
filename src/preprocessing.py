"""
Módulo de pré-processamento e validação implementado de raiz (apenas NumPy).
Projeto 02 — Inteligência Artificial (ESI, EST IPCA, 2026/27) — Grupo 06
"""

import numpy as np


def train_test_split_stratified(X, y, test_size=0.2, random_state=42):
    """Divide X e y em treino e teste preservando a proporção das classes."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    train_idx = []
    test_idx = []

    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_size)))
        test_idx.extend(cls_indices[:n_test])
        train_idx.extend(cls_indices[n_test:])

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def stratified_kfold_indices(y, n_splits=5, random_state=42):
    """Gera índices (train_idx, val_idx) para validação cruzada estratificada."""
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    folds = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        for i, idx in enumerate(cls_indices):
            folds[i % n_splits].append(idx)

    splits = []
    for k in range(n_splits):
        val_idx = np.array(folds[k], dtype=int)
        train_idx = np.concatenate([np.array(folds[j], dtype=int) for j in range(n_splits) if j != k])
        splits.append((train_idx, val_idx))
    return splits


class StandardScalerScratch:
    """Estandardização Z-score: (x - média) / desvio_padrão."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled):
        X_scaled = np.asarray(X_scaled, dtype=float)
        return X_scaled * self.std_ + self.mean_


class MinMaxScalerScratch:
    """Normalização Min-Max para o intervalo [0, 1]."""

    def __init__(self):
        self.min_ = None
        self.max_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.min_ = np.min(X, axis=0)
        self.max_ = np.max(X, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        denom = np.where((self.max_ - self.min_) == 0, 1.0, self.max_ - self.min_)
        return (X - self.min_) / denom

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class PCA2DScratch:
    """PCA a 2 componentes via SVD (NumPy) para visualização de clusters."""

    def __init__(self, n_components=2):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        _, s, vt = np.linalg.svd(X_centered, full_matrices=False)
        explained_var = (s ** 2) / (X.shape[0] - 1)
        total_var = np.sum(explained_var)
        self.components_ = vt[:self.n_components]
        self.explained_variance_ratio_ = explained_var[:self.n_components] / total_var
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
