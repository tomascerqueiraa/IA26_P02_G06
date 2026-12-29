"""Pacote src com implementações de raiz para o Projeto 02 de IA (Grupo 06)."""

from .preprocessing import (
    train_test_split_stratified,
    stratified_kfold_indices,
    StandardScalerScratch,
    MinMaxScalerScratch,
    PCA2DScratch,
)
from .metrics import (
    confusion_matrix_binary,
    accuracy_score,
    precision_score,
    recall_score,
    specificity_score,
    f1_score,
    balanced_accuracy_score,
    classification_metrics,
    roc_curve_and_auc,
    silhouette_samples_scratch,
    silhouette_score_scratch,
    davies_bouldin_score_scratch,
    calinski_harabasz_score_scratch,
)
from .decision_tree import DecisionTreeClassifierScratch, grid_search_cv_tree
from .kmeans import KMeansScratch
from .apriori import apriori_frequent_itemsets, generate_association_rules
