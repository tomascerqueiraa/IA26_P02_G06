"""
Métricas de avaliação para Classificação e Clustering implementadas de raiz (NumPy).
Projeto 02 — Inteligência Artificial (ESI, EST IPCA, 2026/27) — Grupo 06
"""

import numpy as np


# ==============================================================================
# MÉTRICAS DE CLASSIFICAÇÃO BINÁRIA (classes 0 e 1)
# ==============================================================================

def confusion_matrix_binary(y_true, y_pred):
    """Retorna (tn, fp, fn, tp) para classificação binária (0/1)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return tn, fp, fn, tp


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision_score(y_true, y_pred):
    _, fp, _, tp = confusion_matrix_binary(y_true, y_pred)
    return float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0


def recall_score(y_true, y_pred):
    _, _, fn, tp = confusion_matrix_binary(y_true, y_pred)
    return float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0


def specificity_score(y_true, y_pred):
    tn, fp, _, _ = confusion_matrix_binary(y_true, y_pred)
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def f1_score(y_true, y_pred):
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def balanced_accuracy_score(y_true, y_pred):
    return 0.5 * (recall_score(y_true, y_pred) + specificity_score(y_true, y_pred))


def classification_metrics(y_true, y_pred, y_proba=None):
    """Calcula um dicionário completo de métricas de classificação binária."""
    tn, fp, fn, tp = confusion_matrix_binary(y_true, y_pred)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "specificity": specificity_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    if y_proba is not None:
        _, _, _, auc = roc_curve_and_auc(y_true, y_proba)
        metrics["roc_auc"] = auc
    return metrics


def roc_curve_and_auc(y_true, y_proba):
    """Calcula a curva ROC (FPR, TPR, thresholds) e a área AUC (regra do trapézio)."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    thresholds = np.unique(y_proba)[::-1]
    thresholds = np.concatenate([[np.inf], thresholds, [-np.inf]])

    positives = np.sum(y_true == 1)
    negatives = np.sum(y_true == 0)

    fprs = []
    tprs = []
    for thr in thresholds:
        preds = (y_proba >= thr).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        fp = np.sum((preds == 1) & (y_true == 0))
        tprs.append(tp / positives if positives > 0 else 0.0)
        fprs.append(fp / negatives if negatives > 0 else 0.0)

    fprs = np.array(fprs, dtype=float)
    tprs = np.array(tprs, dtype=float)
    # Área sob a curva (regra do trapézio)
    order = np.argsort(fprs)
    auc = float(np.trapezoid(tprs[order], fprs[order])) if hasattr(np, "trapezoid") else float(np.trapz(tprs[order], fprs[order]))
    return fprs, tprs, thresholds, auc


# ==============================================================================
# MÉTRICAS DE CLUSTERING (não supervisionado)
# ==============================================================================

def _pairwise_euclidean(X):
    """Matriz de distâncias euclidianas par-a-par."""
    X = np.asarray(X, dtype=float)
    sq_norms = np.sum(X ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (X @ X.T), 0.0)
    return np.sqrt(dist_sq)


def silhouette_samples_scratch(X, labels):
    """Calcula o coeficiente de silhueta s(i) para cada amostra."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)
    n_samples = X.shape[0]

    if len(unique_labels) < 2 or len(unique_labels) >= n_samples:
        return np.zeros(n_samples, dtype=float)

    dist_matrix = _pairwise_euclidean(X)
    sil = np.zeros(n_samples, dtype=float)

    cluster_indices = {lbl: np.where(labels == lbl)[0] for lbl in unique_labels}

    for i in range(n_samples):
        own_lbl = labels[i]
        own_idx = cluster_indices[own_lbl]
        if len(own_idx) <= 1:
            sil[i] = 0.0
            continue
        # Distância média intra-cluster a(i)
        a_i = np.sum(dist_matrix[i, own_idx]) / (len(own_idx) - 1)
        # Menor distância média para outro cluster b(i)
        b_i = np.inf
        for other_lbl, other_idx in cluster_indices.items():
            if other_lbl == own_lbl:
                continue
            mean_d = np.mean(dist_matrix[i, other_idx])
            if mean_d < b_i:
                b_i = mean_d
        denom = max(a_i, b_i)
        sil[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return sil


def silhouette_score_scratch(X, labels):
    """Coeficiente de Silhueta médio (maior é melhor, intervalo [-1, 1])."""
    return float(np.mean(silhouette_samples_scratch(X, labels)))


def davies_bouldin_score_scratch(X, labels):
    """Índice de Davies-Bouldin (menor é melhor)."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)
    k = len(unique_labels)
    if k < 2:
        return float("inf")

    centroids = np.array([X[labels == lbl].mean(axis=0) for lbl in unique_labels])
    dispersions = np.array([
        np.mean(np.linalg.norm(X[labels == lbl] - centroids[idx], axis=1))
        for idx, lbl in enumerate(unique_labels)
    ])

    db_vals = []
    for i in range(k):
        max_ratio = 0.0
        for j in range(k):
            if i == j:
                continue
            dist_ij = np.linalg.norm(centroids[i] - centroids[j])
            if dist_ij > 0:
                ratio = (dispersions[i] + dispersions[j]) / dist_ij
                if ratio > max_ratio:
                    max_ratio = ratio
        db_vals.append(max_ratio)

    return float(np.mean(db_vals))


def calinski_harabasz_score_scratch(X, labels):
    """Índice de Calinski-Harabasz / Variance Ratio Criterion (maior é melhor)."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)
    n_samples = X.shape[0]
    k = len(unique_labels)
    if k < 2 or k >= n_samples:
        return 0.0

    overall_mean = X.mean(axis=0)
    bgss = 0.0  # Between-group sum of squares
    wgss = 0.0  # Within-group sum of squares

    for lbl in unique_labels:
        cluster_pts = X[labels == lbl]
        n_c = cluster_pts.shape[0]
        c_mean = cluster_pts.mean(axis=0)
        bgss += n_c * np.sum((c_mean - overall_mean) ** 2)
        wgss += np.sum((cluster_pts - c_mean) ** 2)

    if wgss == 0.0:
        return float("inf")
    return float((bgss / (k - 1)) / (wgss / (n_samples - k)))
