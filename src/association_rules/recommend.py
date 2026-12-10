"""
recommend.py - Member 7 (Association Rules - Recommendation, D)

A rule A -> C applies to a cart when every product in A is already in the cart.
Each product in C that is not in the cart is a candidate, scored by its best
applicable rule: highest confidence first, then lift.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

import config

RESULT_COLUMNS = ["item", "confidence", "lift", "support", "because_of"]


@lru_cache(maxsize=None)
def _normalise(name: str) -> str:
    """Ignore case and extra spaces ('LUNCH BAG  BLACK SKULL.' has two spaces)."""
    return " ".join(name.split()).upper()


def explain_recommendations(cart_items: list, rules: pd.DataFrame, top_n: int = 5,
                            min_lift: float = 1.0) -> pd.DataFrame:
    """Recommendations together with the rule that produced each one.

    Only rules with lift > min_lift are used (lift <= 1 means no positive link).
    Returns an empty table for an empty cart, no rules or no matching rule.
    """
    empty = pd.DataFrame(columns=RESULT_COLUMNS)
    if isinstance(cart_items, str):  # a single product passed without a list
        cart_items = [cart_items]
    if not cart_items or rules is None or rules.empty or top_n <= 0:
        return empty

    cart = {_normalise(str(i)) for i in cart_items if pd.notna(i)}
    best = {}
    for a, c, conf, lift, sup in zip(rules["antecedents"], rules["consequents"],
                                     rules["confidence"], rules["lift"], rules["support"]):
        if lift <= min_lift or not all(_normalise(str(x)) in cart for x in a):
            continue
        for item in c:
            key = _normalise(str(item))
            if key in cart:
                continue
            if key not in best or (conf, lift) > (best[key][1], best[key][2]):
                best[key] = (item, conf, lift, sup, " + ".join(sorted(map(str, a))))

    if not best:
        return empty
    return (pd.DataFrame(list(best.values()), columns=RESULT_COLUMNS)
            .sort_values(["confidence", "lift", "item"], ascending=[False, False, True])
            .head(top_n)
            .reset_index(drop=True))


def recommend_items(cart_items: list, rules: pd.DataFrame, top_n: int = 5) -> list:
    """Return up to top_n products to suggest for the cart (highest confidence, then lift)."""
    return explain_recommendations(cart_items, rules, top_n)["item"].tolist()


def evaluate_recommender(test_basket: pd.DataFrame, train_basket: pd.DataFrame,
                         rules: pd.DataFrame, top_n: int = 5,
                         random_state: int = config.RANDOM_STATE) -> dict:
    """Hide one product from each test invoice and try to predict it.

    Compared with a baseline that always suggests the most popular training products.
    Invoices with fewer than 2 products are skipped.
    """
    rng = np.random.default_rng(random_state)
    popular = (train_basket > 0).sum().sort_values(ascending=False).index.tolist()
    names = test_basket.columns.to_numpy()

    total = covered = hits = base_hits = 0
    for row in test_basket.to_numpy() > 0:
        items = names[row].tolist()
        if len(items) < 2:
            continue
        hidden = items.pop(int(rng.integers(len(items))))
        suggested = recommend_items(items, rules, top_n)
        in_cart = set(items)
        baseline = [p for p in popular if p not in in_cart][:top_n]
        total += 1
        covered += bool(suggested)
        hits += hidden in suggested
        base_hits += hidden in baseline

    return {
        "invoices_tested": total,
        "coverage": covered / total if total else 0.0,
        "hit_rate": hits / total if total else 0.0,
        "hit_rate_when_covered": hits / covered if covered else 0.0,
        "popularity_hit_rate": base_hits / total if total else 0.0,
    }
