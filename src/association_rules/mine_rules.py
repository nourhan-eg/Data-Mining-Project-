"""
mine_rules.py - Member 7 (Association Rules - Mining & Evaluation)

Works on the 0/1 basket matrix built by member 6 (row = invoice, column = product).

  mine_frequent_itemsets -> Apriori
  mine_rules             -> support / confidence / lift, sorted by lift (F)
  plot_rules             -> support vs confidence, colour = lift (E/G)
  split_baskets, evaluate_on_holdout -> train/test validation of the rules (C/E)
  compare_thresholds     -> effect of min_support / min_confidence (G)
"""
import inspect

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

import config

RULE_COLUMNS = ["antecedents", "consequents", "antecedent support",
                "consequent support", "support", "confidence", "lift"]

# Fees and bookkeeping lines that are not real products
NON_PRODUCTS = {"POSTAGE", "DOTCOM POSTAGE", "CARRIAGE", "MANUAL",
                "BANK CHARGES", "CRUK COMMISSION"}


def drop_non_products(basket: pd.DataFrame) -> pd.DataFrame:
    """Remove fee columns (POSTAGE etc.) and any invoice left empty."""
    cols = [c for c in basket.columns if str(c).strip().upper() not in NON_PRODUCTS]
    out = basket[cols]
    out = out[(out > 0).any(axis=1)]
    print(f"[drop_non_products] removed {basket.shape[1] - len(cols)} columns -> {out.shape}")
    return out


def mine_frequent_itemsets(basket: pd.DataFrame, min_support: float = 0.02) -> pd.DataFrame:
    """Frequent itemsets with Apriori.

    Returns columns [support, itemsets]; empty if nothing reaches min_support.
    The number of transactions is kept in .attrs["n_transactions"].
    """
    if not 0 < min_support <= 1:
        raise ValueError("min_support must be in (0, 1]")

    empty = pd.DataFrame(columns=["support", "itemsets"])
    if basket is None or basket.empty:
        print("[mine_frequent_itemsets] empty basket")
        return empty

    onehot = basket.fillna(0) > 0  # boolean matrix: faster and what mlxtend expects
    itemsets = apriori(onehot, min_support=min_support, use_colnames=True, low_memory=True)
    if itemsets.empty:
        print(f"[mine_frequent_itemsets] no itemsets at min_support={min_support}")
        return empty

    itemsets = itemsets.sort_values("support", ascending=False).reset_index(drop=True)
    itemsets.attrs["n_transactions"] = len(onehot)
    print(f"[mine_frequent_itemsets] {len(itemsets)} itemsets at min_support={min_support}")
    return itemsets


def mine_rules(itemsets: pd.DataFrame, min_confidence: float = 0.3) -> pd.DataFrame:
    """Association rules with support, confidence and lift, sorted by lift (descending)."""
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0, 1]")

    empty = pd.DataFrame(columns=RULE_COLUMNS)
    # Rules need at least one itemset with two or more products
    if itemsets is None or itemsets.empty or itemsets["itemsets"].map(len).max() < 2:
        print("[mine_rules] no itemsets with 2+ items, so no rules")
        return empty

    kwargs = {"metric": "confidence", "min_threshold": min_confidence}
    # some mlxtend versions require num_itemsets
    if "num_itemsets" in inspect.signature(association_rules).parameters:
        kwargs["num_itemsets"] = itemsets.attrs.get("n_transactions", 1)

    rules = association_rules(itemsets, **kwargs)
    if rules.empty:
        print(f"[mine_rules] no rules at min_confidence={min_confidence}")
        return empty

    rules = (rules[RULE_COLUMNS]
             .sort_values(["lift", "confidence", "support"], ascending=False)
             .reset_index(drop=True))
    print(f"[mine_rules] {len(rules)} rules at min_confidence={min_confidence}")
    return rules


def format_rules(rules: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Readable copy of the first top_n rules (frozensets -> text)."""
    out = rules.head(top_n)[["antecedents", "consequents",
                             "support", "confidence", "lift"]].copy()
    for col in ["antecedents", "consequents"]:
        out[col] = [" + ".join(sorted(map(str, s))) for s in out[col]]
    return out.round({"support": 4, "confidence": 3, "lift": 2})


def _finish(fig, save_path=None) -> None:
    """Save the figure if a path is given, otherwise show it."""
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[mine_rules] saved {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_rules(rules: pd.DataFrame, save_path: str = None) -> None:
    """Scatter plot: support vs confidence, colour = lift (E/G)."""
    if rules is None or rules.empty:
        print("[plot_rules] no rules to plot")
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    ordered = rules.sort_values("lift")  # draw high-lift points on top
    points = ax.scatter(ordered["support"].astype(float), ordered["confidence"].astype(float),
                        c=ordered["lift"].astype(float), cmap="viridis", s=40, alpha=0.8)
    fig.colorbar(points, ax=ax, label="Lift")
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title(f"Association rules (n = {len(rules)})")
    _finish(fig, save_path)


def split_baskets(basket: pd.DataFrame, test_size: float = config.TEST_SIZE,
                  random_state: int = config.RANDOM_STATE) -> tuple:
    """Random split of whole invoices into (train, test)."""
    test = basket.sample(frac=test_size, random_state=random_state)
    train = basket.drop(index=test.index)
    print(f"[split_baskets] train {train.shape}, test {test.shape}")
    return train, test


def evaluate_on_holdout(rules: pd.DataFrame, test_basket: pd.DataFrame) -> pd.DataFrame:
    """Recompute support / confidence / lift of the TRAIN rules on unseen invoices.

    Confidence and lift are NaN when the antecedent never occurs in the test set.
    """
    onehot = test_basket.fillna(0) > 0
    n = len(onehot)
    columns = {c: onehot[c].to_numpy() for c in onehot.columns}

    def mask(items):
        result = np.ones(n, dtype=bool)
        for item in items:
            result &= columns.get(item, np.zeros(n, dtype=bool))
        return result

    rows = []
    for a, c in zip(rules["antecedents"], rules["consequents"]):
        ma, mc = mask(a), mask(c)
        support = (ma & mc).sum() / n if n else np.nan
        confidence = (ma & mc).sum() / ma.sum() if ma.sum() else np.nan
        lift = confidence / mc.mean() if ma.sum() and mc.sum() else np.nan
        rows.append((support, confidence, lift))

    test = pd.DataFrame(rows, columns=["test_support", "test_confidence", "test_lift"],
                        index=rules.index)
    return pd.concat([rules[["antecedents", "consequents", "support",
                             "confidence", "lift"]], test], axis=1)


def compare_thresholds(basket: pd.DataFrame, supports=(0.015, 0.02, 0.03),
                       confidences=(0.2, 0.3, 0.5, 0.7)) -> pd.DataFrame:
    """Number of itemsets / rules and rule quality for each threshold pair."""
    rows = []
    for s in supports:
        itemsets = mine_frequent_itemsets(basket, min_support=s)  # mine once per support
        for c in confidences:
            rules = mine_rules(itemsets, min_confidence=c)
            rows.append({
                "min_support": s,
                "min_confidence": c,
                "itemsets": len(itemsets),
                "rules": len(rules),
                "mean_confidence": rules["confidence"].mean() if len(rules) else np.nan,
                "mean_lift": rules["lift"].mean() if len(rules) else np.nan,
            })
    return pd.DataFrame(rows)


def plot_threshold_effect(results: pd.DataFrame, save_path: str = None) -> None:
    """Number of rules and mean lift against min_confidence, one line per min_support (G)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for support, group in results.groupby("min_support"):
        for ax, col in zip(axes, ["rules", "mean_lift"]):
            ax.plot(group["min_confidence"], group[col], marker="o",
                    label=f"min_support={support}")
    for ax, title in zip(axes, ["Number of rules", "Mean lift"]):
        ax.set_xlabel("min_confidence")
        ax.set_title(title)
        ax.legend()
    _finish(fig, save_path)
