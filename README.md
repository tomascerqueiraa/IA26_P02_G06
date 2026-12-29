# Projeto 02 — Inteligência Artificial 2026/27 — Grupo 06 (`IA26_P02_G06`)

**Aprendizagem Automática Aplicada aos Domínios *Home Credit* e *Housing***  
**Unidade Curricular:** Inteligência Artificial — Licenciatura em Engenharia de Sistemas Informáticos (ESI)  
**Instituição:** EST / IPCA  
**Repositório GitHub:** https://github.com/tomascerqueiraa/IA26_P02_G06

---

## Grupo 06

| Nome | Número |
| :--- | :---: |
| Guilherme Araujo | 30146 |
| Rodrigo Lopes | 31525 |
| Tomas Gomes | 31501 |
| João Loureiro | 31551 |

---

## Conteúdo do Projeto

* `00_projeto02.ipynb` — Introdução, identificação do grupo, contribuições individuais, arquitetura, verificação de integridade e conclusões globais.
* `01_eda.ipynb` — Fontes, metadados e Análise Exploratória de Dados (EDA) de ambos os datasets (`home_credit_loans.csv` e `housing_prices.csv`).
* `02_classify.ipynb` — Aprendizagem Supervisionada: Classificação automática de pedidos de crédito habitação (*Home Credit*) com **Decision Tree implementada de raiz** (7 hiperparâmetros, validação cruzada estratificada 5-Fold, otimização em grelha, curvas ROC e análise de interpretabilidade).
* `03_clusters.ipynb` — Aprendizagem Não Supervisionada: Segmentação do mercado imobiliário (*Housing*) com **K-Means implementado de raiz** (K-Means++ vs aleatório, escolha do melhor K via Cotovelo, Silhueta, Davies-Bouldin e Calinski-Harabasz, projeção PCA 2D e caracterização dos clusters).
* `04_assoc_rules.ipynb` — Regras de Associação: Extração de padrões de comodidades e faixas de preço (*Housing*) com **Apriori** (análise de sensibilidade de suporte/confiança e regras com Support, Confidence, Lift, Leverage e Conviction).
* `src/` — Implementações modulares de raiz (sem bibliotecas externas de ML):
  * `src/decision_tree.py` — `DecisionTreeClassifierScratch` (CART) e `grid_search_cv_tree`
  * `src/kmeans.py` — `KMeansScratch` (`kmeans++` e `random`)
  * `src/apriori.py` — `apriori_frequent_itemsets` e `generate_association_rules`
  * `src/metrics.py` — Métricas de classificação (Confusion Matrix, Accuracy, Precision, Recall, Specificity, F1, Balanced Accuracy, ROC-AUC) e clustering (Silhouette, Davies-Bouldin, Calinski-Harabasz)
  * `src/preprocessing.py` — Divisão estratificada, K-Fold estratificado, StandardScaler, MinMaxScaler e PCA 2D
* `data/` — Datasets públicos utilizados:
  * `data/home_credit_loans.csv` (Kaggle: *Loan Prediction Problem Dataset — Dream Housing Finance*)
  * `data/housing_prices.csv` (Kaggle: *Housing Prices Dataset*)
* `test_algoritmos.py` — Testes unitários de validação dos algoritmos implementados de raiz.

---

## Execução

### Requisitos
Python 3.10+ e as bibliotecas em `requirements.txt` (apenas `numpy`, `pandas`, `matplotlib` e `jupyter` — **nenhuma biblioteca de Machine Learning externa é necessária**):

```bash
pip install -r requirements.txt
```

### Executar os testes unitários
```bash
python test_algoritmos.py
```

### Executar os notebooks
Abrir os notebooks a partir da raiz desta pasta e executar por ordem:
1. `00_projeto02.ipynb`
2. `01_eda.ipynb`
3. `02_classify.ipynb`
4. `03_clusters.ipynb`
5. `04_assoc_rules.ipynb`
