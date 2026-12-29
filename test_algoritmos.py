"""
Testes unitários para validar todas as implementações de raiz do Projeto 02.
Executar com: python test_algoritmos.py
"""

import numpy as np
from src import (
    DecisionTreeClassifierScratch,
    grid_search_cv_tree,
    KMeansScratch,
    apriori_frequent_itemsets,
    generate_association_rules,
    StandardScalerScratch,
    MinMaxScalerScratch,
    PCA2DScratch,
    train_test_split_stratified,
    classification_metrics,
    roc_curve_and_auc,
    silhouette_score_scratch,
    davies_bouldin_score_scratch,
    calinski_harabasz_score_scratch,
)


def test_decision_tree():
    rng = np.random.default_rng(42)
    X0 = rng.normal(loc=-2.0, scale=0.8, size=(60, 3))
    X1 = rng.normal(loc=2.0, scale=0.8, size=(60, 3))
    X = np.vstack([X0, X1])
    y = np.array([0] * 60 + [1] * 60)

    X_tr, X_te, y_tr, y_te = train_test_split_stratified(X, y, test_size=0.25, random_state=42)

    for crit in ("gini", "entropy"):
        clf = DecisionTreeClassifierScratch(
            criterion=crit,
            max_depth=4,
            min_samples_split=4,
            min_samples_leaf=2,
            min_impurity_decrease=0.001,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_tr, y_tr, feature_names=["f1", "f2", "f3"])
        preds = clf.predict(X_te)
        proba = clf.predict_proba(X_te)[:, 1]
        m = classification_metrics(y_te, preds, y_proba=proba)
        assert m["accuracy"] >= 0.90, f"Accuracy baixa ({crit}): {m['accuracy']}"
        assert m["roc_auc"] >= 0.90, f"AUC baixa ({crit}): {m['roc_auc']}"
        assert clf.get_depth() <= 4
        assert np.isclose(np.sum(clf.feature_importances_), 1.0, atol=1e-6)
        assert len(clf.export_text()) > 0

    best_params, best_score, res = grid_search_cv_tree(
        X_tr, y_tr,
        {"criterion": ["gini", "entropy"], "max_depth": [2, 4]},
        n_splits=3, scoring="f1", random_state=42,
    )
    assert best_score >= 0.90
    assert len(res) == 4
    print("[OK] test_decision_tree")


def test_kmeans_and_metrics():
    rng = np.random.default_rng(0)
    c0 = rng.normal(loc=[0, 0], scale=0.3, size=(40, 2))
    c1 = rng.normal(loc=[5, 5], scale=0.3, size=(40, 2))
    c2 = rng.normal(loc=[0, 6], scale=0.3, size=(40, 2))
    X = np.vstack([c0, c1, c2])

    scaler = StandardScalerScratch()
    X_sc = scaler.fit_transform(X)
    assert np.allclose(scaler.inverse_transform(X_sc), X, atol=1e-6)

    for init in ("kmeans++", "random"):
        km = KMeansScratch(n_clusters=3, init=init, n_init=5, random_state=42)
        labels = km.fit_predict(X_sc)
        sil = silhouette_score_scratch(X_sc, labels)
        db = davies_bouldin_score_scratch(X_sc, labels)
        ch = calinski_harabasz_score_scratch(X_sc, labels)
        assert sil > 0.75, f"Silhueta baixa ({init}): {sil}"
        assert db < 0.5, f"DB alto ({init}): {db}"
        assert ch > 100.0, f"CH baixo ({init}): {ch}"

    pca = PCA2DScratch(n_components=2)
    X_pca = pca.fit_transform(X_sc)
    assert X_pca.shape == (120, 2)
    assert np.isclose(np.sum(pca.explained_variance_ratio_), 1.0, atol=1e-6)
    print("[OK] test_kmeans_and_metrics")


def test_apriori():
    txs = [
        {"A", "B", "C"},
        {"A", "B"},
        {"A", "B", "D"},
        {"A", "B", "C"},
        {"D", "E"},
        {"E", "F"},
        {"D", "F"},
        {"E", "F"},
    ]
    df_freq, sup_map = apriori_frequent_itemsets(txs, min_support=0.4, max_len=3)
    assert not df_freq.empty
    assert frozenset(["A", "B"]) in sup_map
    assert np.isclose(sup_map[frozenset(["A", "B"])], 4 / 8)

    df_rules = generate_association_rules(sup_map, min_confidence=0.8, min_lift=1.5)
    assert not df_rules.empty
    assert all(df_rules["confidence"] >= 0.8)
    assert all(df_rules["lift"] >= 1.5)
    print("[OK] test_apriori")


if __name__ == "__main__":
    test_decision_tree()
    test_kmeans_and_metrics()
    test_apriori()
    print("\nTodos os testes unitários passaram com sucesso!")
