"""Precision@5 / Recall@5: hide 2 items per user, recommend from the rest."""
import json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"backend"))
from app.recommender import HybridRecommender

def main(k=5):
    d = json.load(open(ROOT/"data/catalog.json"))
    random.seed(7)
    hist = {}
    for x in d["interactions"]: hist.setdefault(x["user_id"], []).append(x["product_id"])
    test = {u: set(random.sample(v, 2)) for u, v in hist.items()}
    train = [x for x in d["interactions"] if x["product_id"] not in test[x["user_id"]]]
    rec = HybridRecommender(d["products"], train)
    pop = {}
    for x in train: pop[x["product_id"]] = pop.get(x["product_id"], 0) + 1
    methods = {"Popularity": None, "Content-based only": 0.0, "Collaborative only": 1.0, "Hybrid": 0.6}
    out = {}
    for name, lam in methods.items():
        P = R = 0
        for u, hidden in test.items():
            liked = rec.history[u]
            if lam is None:
                top = sorted((p for p in rec.ids if p not in liked), key=lambda p: -pop.get(p,0))[:k]
            else:  # relevance only
                top = [r["id"] for r in rec.recommend(liked, 0, {}, dict(alpha=1,beta=0,gamma=0,lam=lam), n=k)]
            hit = len(hidden & set(top)); P += hit/k; R += hit/len(hidden)
        out[name] = {"precision@5": round(P/len(test),4), "recall@5": round(R/len(test),4)}
        print(f"{name:20s} P@5={out[name]['precision@5']:.3f}  R@5={out[name]['recall@5']:.3f}")
    json.dump(out, open(ROOT/"ml/artifacts/recommender_metrics.json","w"), indent=2)

if __name__ == "__main__":
    main()
