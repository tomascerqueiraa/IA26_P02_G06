"""
Implementação do algoritmo Apriori e extração de Regras de Associação
(Support, Confidence, Lift, Leverage e Conviction) em Python puro + Pandas.

Projeto 02 — Inteligência Artificial (ESI, EST IPCA, 2026/27) — Grupo 06
"""

from itertools import combinations
import pandas as pd


def apriori_frequent_itemsets(transactions, min_support=0.1, max_len=None):
    """
    Executa o algoritmo Apriori nível a nível com poda (propriedade Apriori).

    Parâmetros:
    - transactions: lista de conjuntos (set/frozenset) ou listas de itens por transação
    - min_support: suporte mínimo em [0, 1]
    - max_len: comprimento máximo dos itemsets frequentes (int ou None)

    Retorna:
    - DataFrame com colunas ['itemset', 'length', 'count', 'support']
    - dict {frozenset: support}
    """
    tx_sets = [frozenset(t) for t in transactions]
    n_tx = len(tx_sets)
    if n_tx == 0:
        return pd.DataFrame(columns=["itemset", "length", "count", "support"]), {}

    min_count = min_support * n_tx

    # Nível k = 1
    item_counts = {}
    for tx in tx_sets:
        for item in tx:
            fs = frozenset([item])
            item_counts[fs] = item_counts.get(fs, 0) + 1

    current_freq = {
        fs: cnt for fs, cnt in item_counts.items() if cnt >= min_count
    }
    all_freq_counts = dict(current_freq)

    k = 2
    while current_freq and (max_len is None or k <= max_len):
        prev_itemsets = sorted(current_freq.keys(), key=lambda s: sorted(s))
        prev_set = set(prev_itemsets)

        # Geração de candidatos C_k (join step)
        candidates = set()
        n_prev = len(prev_itemsets)
        for i in range(n_prev):
            for j in range(i + 1, n_prev):
                union_fs = prev_itemsets[i] | prev_itemsets[j]
                if len(union_fs) == k:
                    # Poda (prune step): todos os subconjuntos de tamanho k-1 têm de ser frequentes
                    all_subsets_freq = all(
                        frozenset(sub) in prev_set
                        for sub in combinations(union_fs, k - 1)
                    )
                    if all_subsets_freq:
                        candidates.add(union_fs)

        if not candidates:
            break

        # Contagem de suporte nas transações
        cand_counts = {c: 0 for c in candidates}
        for tx in tx_sets:
            if len(tx) < k:
                continue
            for c in candidates:
                if c.issubset(tx):
                    cand_counts[c] += 1

        current_freq = {
            fs: cnt for fs, cnt in cand_counts.items() if cnt >= min_count
        }
        all_freq_counts.update(current_freq)
        k += 1

    support_map = {fs: cnt / n_tx for fs, cnt in all_freq_counts.items()}
    rows = [
        {
            "itemset": fs,
            "itemset_str": ", ".join(sorted(fs)),
            "length": len(fs),
            "count": cnt,
            "support": cnt / n_tx,
        }
        for fs, cnt in all_freq_counts.items()
    ]
    df_freq = pd.DataFrame(rows)
    if not df_freq.empty:
        df_freq = df_freq.sort_values(by=["support", "length"], ascending=[False, True]).reset_index(drop=True)
    return df_freq, support_map


def generate_association_rules(support_map, min_confidence=0.6, min_lift=1.0):
    """
    Gera regras de associação A -> B a partir dos itemsets frequentes.

    Calcula:
    - antecedent_support, consequent_support, support
    - confidence = support(A U B) / support(A)
    - lift = confidence / support(B)
    - leverage = support(A U B) - support(A) * support(B)
    - conviction = (1 - support(B)) / (1 - confidence)
    """
    rules = []
    for itemset, sup_ab in support_map.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for r in range(1, len(items)):
            for ant_tuple in combinations(items, r):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                sup_a = support_map.get(ant, 0.0)
                sup_b = support_map.get(cons, 0.0)
                if sup_a <= 0 or sup_b <= 0:
                    continue
                conf = sup_ab / sup_a
                lift = conf / sup_b
                if conf >= min_confidence and lift >= min_lift:
                    leverage = sup_ab - (sup_a * sup_b)
                    conviction = (1.0 - sup_b) / (1.0 - conf) if conf < 1.0 else float("inf")
                    rules.append(
                        {
                            "antecedents": ", ".join(sorted(ant)),
                            "consequents": ", ".join(sorted(cons)),
                            "antecedent_len": len(ant),
                            "consequent_len": len(cons),
                            "antecedent_support": sup_a,
                            "consequent_support": sup_b,
                            "support": sup_ab,
                            "confidence": conf,
                            "lift": lift,
                            "leverage": leverage,
                            "conviction": conviction,
                        }
                    )

    df_rules = pd.DataFrame(rules)
    if not df_rules.empty:
        df_rules = df_rules.sort_values(
            by=["lift", "confidence", "support"], ascending=[False, False, False]
        ).reset_index(drop=True)
    return df_rules
