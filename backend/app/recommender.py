"""Hybrid (CF + content) recommender with sentiment and price-aware ranking."""
import math
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_WEIGHTS = dict(alpha=0.5, beta=0.3, gamma=0.2, lam=0.6)
PRIOR_STRENGTH = 10  # m in the smoothed sentiment formula

def sentiment_scores(probs_by_product, m=PRIOR_STRENGTH):
    """(n*s + m*s0) / (n + m); s0 is the mean over all reviews."""
    all_p = [p for v in probs_by_product.values() for p in v]
    s0 = float(np.mean(all_p)) if all_p else 0.5
    return {pid: (sum(v) + m*s0) / (len(v) + m) for pid, v in probs_by_product.items()}

def price_fit(price, budget):
    """1 within budget, decays towards 0 above it."""
    if not budget or price <= budget:
        return 1.0
    return math.exp(-(price - budget) / (0.25 * budget))

class HybridRecommender:
    def __init__(self, products, interactions):
        self.products = products
        self.ids = [p["id"] for p in products]
        self.col = {pid: i for i, pid in enumerate(self.ids)}
        users = sorted({x["user_id"] for x in interactions})
        row = {u: i for i, u in enumerate(users)}
        R = np.zeros((len(users), len(self.ids)))
        self.history = {}
        for x in interactions:
            R[row[x["user_id"]], self.col[x["product_id"]]] = 1
            self.history.setdefault(x["user_id"], set()).add(x["product_id"])
        self.item_sim = cosine_similarity(R.T)
        np.fill_diagonal(self.item_sim, 0)
        text = [f'{p["category"]} {p["description"]}' for p in products]
        self.content_sim = cosine_similarity(TfidfVectorizer().fit_transform(text))

    @staticmethod
    def _norm(v):
        return v / v.max() if v.max() > 0 else v

    def relevance(self, liked, lam):
        n = len(self.ids)
        idx = [self.col[p] for p in liked if p in self.col]
        if not idx:  # cold start: no history, everything is equally relevant
            return np.full(n, 0.5), np.zeros(n), np.zeros(n)
        cf = self._norm(self.item_sim[:, idx].mean(axis=1))
        cb = self._norm(self.content_sim[:, idx].mean(axis=1))
        return lam*cf + (1-lam)*cb, cf, cb

    def recommend(self, liked, budget, sentiment, weights=None, category=None, n=8):
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        rel, cf, cb = self.relevance(liked, w["lam"])
        out = []
        for i, p in enumerate(self.products):
            if p["id"] in liked or (category and p["category"] != category):
                continue
            s = sentiment.get(p["id"], 0.5)
            fit = price_fit(p["price"], budget)
            score = w["alpha"]*rel[i] + w["beta"]*s + w["gamma"]*fit
            why = []
            if liked and cf[i] >= 0.5: why.append("liked by buyers with similar taste")
            if liked and cb[i] >= 0.5: why.append("similar to items you viewed")
            if s >= 0.75: why.append("mostly positive reviews")
            why.append("within your budget" if fit == 1 else "above your budget")
            out.append(dict(p, score=round(float(score),4), relevance=round(float(rel[i]),4),
                            sentiment=round(float(s),4), price_fit=round(fit,4),
                            reason=", ".join(why).capitalize()))
        return sorted(out, key=lambda x: (-x["score"], x["id"]))[:n]
