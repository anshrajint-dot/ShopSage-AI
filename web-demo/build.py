"""Bundles template.html + data + baseline model weights into index.html."""
import json
from pathlib import Path
import joblib
ROOT = Path(__file__).resolve().parents[1]
d = json.load(open(ROOT/"data/catalog.json"))
vec, clf = joblib.load(ROOT/"ml/artifacts/baseline.joblib").steps[0][1], joblib.load(ROOT/"ml/artifacts/baseline.joblib").steps[1][1]
terms = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
probs = joblib.load(ROOT/"ml/artifacts/baseline.joblib").predict_proba([r["text"] for r in d["reviews"]])[:,1]
for r, p in zip(d["reviews"], probs): r["p"] = round(float(p), 4)
# content similarity, same TF-IDF as the backend
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
cs = cosine_similarity(TfidfVectorizer().fit_transform([f'{p["category"]} {p["description"]}' for p in d["products"]]))
d["contentSim"] = [[round(float(x),4) for x in row] for row in cs]
d["model"] = dict(terms=terms, idf=[round(float(x),5) for x in vec.idf_], coef=[round(float(x),5) for x in clf.coef_[0]], b=float(clf.intercept_[0]))
d["sm"] = json.load(open(ROOT/"ml/artifacts/sentiment_metrics.json"))
d["rm"] = json.load(open(ROOT/"ml/artifacts/recommender_metrics.json"))
html = (ROOT/"web-demo/template.html").read_text().replace("/*DATA*/null", json.dumps(d, separators=(",",":")).replace("</","<\\/"))
(ROOT/"web-demo/index.html").write_text(html)
print(len(html)//1024, "KB")
