"""
Implementação de raiz do algoritmo Decision Tree Classifier (CART) sem bibliotecas de ML.
Suporta 7 hiperparâmetros configuráveis, importância de features, probabilidades
e pesquisa em grelha com validação cruzada estratificada.

Projeto 02 — Inteligência Artificial (ESI, EST IPCA, 2026/27) — Grupo 06
"""

from itertools import product
import numpy as np

from .preprocessing import stratified_kfold_indices
from .metrics import accuracy_score, f1_score, balanced_accuracy_score, precision_score, recall_score


class _TreeNode:
    """Nó interno ou folha da árvore de decisão."""

    def __init__(
        self,
        *,
        feature_index=None,
        threshold=None,
        left=None,
        right=None,
        value=None,
        proba=None,
        impurity=0.0,
        n_samples=0,
        class_counts=None,
    ):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.proba = proba
        self.impurity = impurity
        self.n_samples = n_samples
        self.class_counts = class_counts

    @property
    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifierScratch:
    """
    Árvore de Decisão (CART) implementada de raiz apenas com NumPy.

    Hiperparâmetros suportados:
    - criterion: 'gini' ou 'entropy' (critério de impureza)
    - max_depth: profundidade máxima da árvore (int ou None)
    - min_samples_split: número mínimo de amostras para dividir um nó
    - min_samples_leaf: número mínimo de amostras em cada folha
    - min_impurity_decrease: ganho mínimo de impureza para aceitar uma divisão
    - max_features: número/fração/'sqrt'/'log2' de atributos avaliados por divisão
    - class_weight: None ou 'balanced' (ponderação inversa à frequência das classes)
    - random_state: semente aleatória para reprodutibilidade
    """

    def __init__(
        self,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_impurity_decrease=0.0,
        max_features=None,
        class_weight=None,
        random_state=42,
    ):
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion deve ser 'gini' ou 'entropy'.")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.class_weight = class_weight
        self.random_state = random_state

        self.root_ = None
        self.n_features_ = 0
        self.classes_ = None
        self.feature_names_ = None
        self.feature_importances_ = None
        self._class_weights_vec = None
        self._total_weight = 0.0

    def _compute_impurity(self, weighted_counts):
        total = np.sum(weighted_counts)
        if total <= 0:
            return 0.0
        probs = weighted_counts / total
        if self.criterion == "gini":
            return float(1.0 - np.sum(probs ** 2))
        # Entropy
        nonzero = probs[probs > 0]
        return float(-np.sum(nonzero * np.log2(nonzero)))

    def _resolve_max_features(self, n_features):
        if self.max_features is None:
            return n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, float):
            return max(1, int(round(self.max_features * n_features)))
        return max(1, min(int(self.max_features), n_features))

    def _best_split(self, X, y_idx, sample_weights, parent_impurity, rng):
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        total_weight = np.sum(sample_weights)

        k_features = self._resolve_max_features(n_features)
        if k_features < n_features:
            feature_indices = rng.choice(n_features, size=k_features, replace=False)
        else:
            feature_indices = np.arange(n_features)

        best_gain = -1.0
        best_feature = None
        best_threshold = None

        # Matriz one-hot ponderada das classes: shape (n_samples, n_classes)
        one_hot_w = np.zeros((n_samples, n_classes), dtype=float)
        one_hot_w[np.arange(n_samples), y_idx] = sample_weights
        total_class_w = np.sum(one_hot_w, axis=0)

        for feat in feature_indices:
            col = X[:, feat]
            order = np.argsort(col)
            col_sorted = col[order]
            oh_sorted = one_hot_w[order]

            # Somas cumulativas à esquerda para cada ponto de corte possível
            left_counts_w = np.cumsum(oh_sorted, axis=0)[:-1]  # shape (n_samples-1, n_classes)
            right_counts_w = total_class_w - left_counts_w

            # Pontos onde o valor do atributo muda (evita cortar entre valores iguais)
            diff_mask = col_sorted[:-1] != col_sorted[1:]
            # Respeita min_samples_leaf em ambos os lados
            left_n = np.arange(1, n_samples)
            right_n = n_samples - left_n
            valid_mask = diff_mask & (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)

            if not np.any(valid_mask):
                continue

            valid_positions = np.where(valid_mask)[0]
            lc = left_counts_w[valid_positions]
            rc = right_counts_w[valid_positions]

            lw = np.sum(lc, axis=1)
            rw = np.sum(rc, axis=1)

            # Impureza vetorizada
            p_left = lc / lw[:, None]
            p_right = rc / rw[:, None]

            if self.criterion == "gini":
                imp_left = 1.0 - np.sum(p_left ** 2, axis=1)
                imp_right = 1.0 - np.sum(p_right ** 2, axis=1)
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_l = np.where(p_left > 0, np.log2(p_left), 0.0)
                    log_r = np.where(p_right > 0, np.log2(p_right), 0.0)
                imp_left = -np.sum(p_left * log_l, axis=1)
                imp_right = -np.sum(p_right * log_r, axis=1)

            weighted_imp = (lw / total_weight) * imp_left + (rw / total_weight) * imp_right
            gains = parent_impurity - weighted_imp

            best_local_idx = int(np.argmax(gains))
            local_gain = float(gains[best_local_idx])

            if local_gain > best_gain:
                best_gain = local_gain
                best_feature = int(feat)
                pos = valid_positions[best_local_idx]
                best_threshold = float(0.5 * (col_sorted[pos] + col_sorted[pos + 1]))

        return best_feature, best_threshold, best_gain

    def _build_tree(self, X, y_idx, sample_weights, depth, rng):
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        weighted_counts = np.bincount(y_idx, weights=sample_weights, minlength=n_classes)
        raw_counts = np.bincount(y_idx, minlength=n_classes)
        node_weight = float(np.sum(weighted_counts))
        impurity = self._compute_impurity(weighted_counts)
        proba = weighted_counts / node_weight if node_weight > 0 else np.ones(n_classes) / n_classes
        predicted_class = self.classes_[int(np.argmax(weighted_counts))]

        # Critérios de paragem
        stop_depth = self.max_depth is not None and depth >= self.max_depth
        stop_samples = n_samples < self.min_samples_split
        stop_pure = impurity <= 1e-12

        if stop_depth or stop_samples or stop_pure:
            return _TreeNode(
                value=predicted_class,
                proba=proba,
                impurity=impurity,
                n_samples=n_samples,
                class_counts=raw_counts,
            )

        best_feat, best_thr, best_gain = self._best_split(X, y_idx, sample_weights, impurity, rng)

        # Ganho ponderado global (critério padrão CART para min_impurity_decrease)
        weighted_gain = (node_weight / self._total_weight) * best_gain if self._total_weight > 0 else 0.0

        if best_feat is None or best_gain <= 1e-12 or weighted_gain < self.min_impurity_decrease:
            return _TreeNode(
                value=predicted_class,
                proba=proba,
                impurity=impurity,
                n_samples=n_samples,
                class_counts=raw_counts,
            )

        # Acumular importância da feature
        self._raw_importances[best_feat] += node_weight * best_gain

        left_mask = X[:, best_feat] <= best_thr
        right_mask = ~left_mask

        left_node = self._build_tree(X[left_mask], y_idx[left_mask], sample_weights[left_mask], depth + 1, rng)
        right_node = self._build_tree(X[right_mask], y_idx[right_mask], sample_weights[right_mask], depth + 1, rng)

        return _TreeNode(
            feature_index=best_feat,
            threshold=best_thr,
            left=left_node,
            right=right_node,
            impurity=impurity,
            n_samples=n_samples,
            class_counts=raw_counts,
        )

    def fit(self, X, y, feature_names=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.n_features_ = X.shape[1]
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.feature_names_ = (
            list(feature_names) if feature_names is not None else [f"X[{i}]" for i in range(self.n_features_)]
        )

        # Pesos de classe
        n_samples = len(y)
        n_classes = len(self.classes_)
        if self.class_weight == "balanced":
            counts = np.bincount(y_idx, minlength=n_classes)
            cw = n_samples / (n_classes * np.maximum(counts, 1))
            sample_weights = cw[y_idx]
        else:
            sample_weights = np.ones(n_samples, dtype=float)

        self._total_weight = float(np.sum(sample_weights))
        self._raw_importances = np.zeros(self.n_features_, dtype=float)

        rng = np.random.default_rng(self.random_state)
        self.root_ = self._build_tree(X, y_idx, sample_weights, depth=0, rng=rng)

        imp_sum = np.sum(self._raw_importances)
        self.feature_importances_ = (
            self._raw_importances / imp_sum if imp_sum > 0 else np.zeros(self.n_features_, dtype=float)
        )
        return self

    def _predict_row(self, row, node):
        while not node.is_leaf:
            if row[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_row(row, self.root_).proba for row in X], dtype=float)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_row(row, self.root_).value for row in X])

    def get_depth(self):
        def _depth(node):
            if node is None or node.is_leaf:
                return 0
            return 1 + max(_depth(node.left), _depth(node.right))
        return _depth(self.root_)

    def get_n_leaves(self):
        def _leaves(node):
            if node is None:
                return 0
            if node.is_leaf:
                return 1
            return _leaves(node.left) + _leaves(node.right)
        return _leaves(self.root_)

    def get_n_nodes(self):
        def _nodes(node):
            if node is None:
                return 0
            return 1 + _nodes(node.left) + _nodes(node.right)
        return _nodes(self.root_)

    def export_text(self, max_depth=None):
        """Exporta as regras aprendidas pela árvore em formato legível."""
        lines = []

        def _recurse(node, depth, prefix=""):
            if node is None:
                return
            if node.is_leaf or (max_depth is not None and depth >= max_depth):
                pred = node.value if node.is_leaf else self.classes_[int(np.argmax(node.class_counts))]
                lines.append(
                    f"{prefix}--> Classe: {pred} (n={node.n_samples}, dist={node.class_counts.tolist()}, imp={node.impurity:.3f})"
                )
                return
            fname = self.feature_names_[node.feature_index]
            lines.append(
                f"{prefix}[{fname} <= {node.threshold:.3f}] (n={node.n_samples}, imp={node.impurity:.3f})"
            )
            _recurse(node.left, depth + 1, prefix + "  | Sim: ")
            _recurse(node.right, depth + 1, prefix + "  | Não: ")

        _recurse(self.root_, 0)
        return "\n".join(lines)


def grid_search_cv_tree(X, y, param_grid, n_splits=5, scoring="f1", random_state=42, feature_names=None):
    """
    Pesquisa em grelha (Grid Search) com validação cruzada estratificada de raiz.
    Retorna (best_params, best_score, results_list).
    """
    scorers = {
        "accuracy": accuracy_score,
        "f1": f1_score,
        "balanced_accuracy": balanced_accuracy_score,
        "precision": precision_score,
        "recall": recall_score,
    }
    if scoring not in scorers:
        raise ValueError(f"Métrica desconhecida: {scoring}")
    score_fn = scorers[scoring]

    splits = stratified_kfold_indices(y, n_splits=n_splits, random_state=random_state)
    keys = list(param_grid.keys())
    combinations = list(product(*(param_grid[k] for k in keys)))

    results = []
    best_score = -1.0
    best_params = None

    for values in combinations:
        params = dict(zip(keys, values))
        fold_scores = []
        fold_acc = []
        fold_f1 = []
        fold_bal = []

        for train_idx, val_idx in splits:
            clf = DecisionTreeClassifierScratch(**params, random_state=random_state)
            clf.fit(X[train_idx], y[train_idx], feature_names=feature_names)
            preds = clf.predict(X[val_idx])
            fold_scores.append(score_fn(y[val_idx], preds))
            fold_acc.append(accuracy_score(y[val_idx], preds))
            fold_f1.append(f1_score(y[val_idx], preds))
            fold_bal.append(balanced_accuracy_score(y[val_idx], preds))

        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores))
        row = {
            **params,
            f"mean_{scoring}": mean_score,
            f"std_{scoring}": std_score,
            "mean_accuracy": float(np.mean(fold_acc)),
            "mean_f1": float(np.mean(fold_f1)),
            "mean_balanced_accuracy": float(np.mean(fold_bal)),
        }
        results.append(row)

        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return best_params, best_score, results
