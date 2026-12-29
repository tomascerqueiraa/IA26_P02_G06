"""
Implementação de raiz do algoritmo K-Means (com inicialização K-Means++ e aleatória)
sem recurso a bibliotecas de Machine Learning.

Projeto 02 — Inteligência Artificial (ESI, EST IPCA, 2026/27) — Grupo 06
"""

import numpy as np


class KMeansScratch:
    """
    Algoritmo K-Means implementado de raiz apenas com NumPy.

    Parâmetros:
    - n_clusters (K): número de clusters
    - init: 'kmeans++' ou 'random'
    - max_iter: número máximo de iterações por execução
    - tol: tolerância de deslocação dos centróides para convergência
    - n_init: número de reinicializações independentes (mantém a menor inércia/WCSS)
    - random_state: semente aleatória para reprodutibilidade
    """

    def __init__(
        self,
        n_clusters=3,
        init="kmeans++",
        max_iter=300,
        tol=1e-4,
        n_init=10,
        random_state=42,
    ):
        if init not in ("kmeans++", "random"):
            raise ValueError("init deve ser 'kmeans++' ou 'random'.")
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state

        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0
        self.inertia_history_ = []

    def _init_centroids(self, X, rng):
        n_samples = X.shape[0]
        if self.init == "random":
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        # Inicialização K-Means++
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        first_idx = rng.integers(0, n_samples)
        centroids[0] = X[first_idx]

        for c in range(1, self.n_clusters):
            # Distância quadrática mínima de cada ponto aos centróides já escolhidos
            dists_sq = np.min(
                np.sum((X[:, None, :] - centroids[None, :c, :]) ** 2, axis=2),
                axis=1,
            )
            total = np.sum(dists_sq)
            if total <= 0:
                next_idx = rng.integers(0, n_samples)
            else:
                probs = dists_sq / total
                next_idx = rng.choice(n_samples, p=probs)
            centroids[c] = X[next_idx]

        return centroids

    @staticmethod
    def _assign_clusters(X, centroids):
        # Distância quadrática euclidiana de cada ponto a cada centróide
        dists_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists_sq, axis=1)
        min_dists_sq = dists_sq[np.arange(X.shape[0]), labels]
        inertia = float(np.sum(min_dists_sq))
        return labels, inertia

    def _fit_single(self, X, rng):
        centroids = self._init_centroids(X, rng)
        history = []
        n_iter = 0

        for it in range(1, self.max_iter + 1):
            n_iter = it
            labels, inertia = self._assign_clusters(X, centroids)
            history.append(inertia)

            new_centroids = np.empty_like(centroids)
            for k in range(self.n_clusters):
                pts = X[labels == k]
                if len(pts) == 0:
                    # Reatribui cluster vazio ao ponto mais distante
                    new_centroids[k] = X[rng.integers(0, X.shape[0])]
                else:
                    new_centroids[k] = np.mean(pts, axis=0)

            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            if shift <= self.tol:
                break

        labels, inertia = self._assign_clusters(X, centroids)
        return centroids, labels, inertia, n_iter, history

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        best_inertia = np.inf
        best_result = None

        for _ in range(self.n_init):
            res = self._fit_single(X, rng)
            if res[2] < best_inertia:
                best_inertia = res[2]
                best_result = res

        self.centroids_, self.labels_, self.inertia_, self.n_iter_, self.inertia_history_ = best_result
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        labels, _ = self._assign_clusters(X, self.centroids_)
        return labels

    def fit_predict(self, X):
        return self.fit(X).labels_
