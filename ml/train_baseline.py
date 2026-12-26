"""TF-IDF + Logistic Regression baseline (used by the live demo and as API fallback)."""
import json
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]

def load():
    X, y = [], []
    for line in (ROOT/"data/amazon_cells_labelled.txt").read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            t, l = line.rsplit("\t", 1); X.append(t.strip()); y.append(int(l))
    return X, y

def main():
    X, y = load()
    model = make_pipeline(TfidfVectorizer(ngram_range=(1,2)), LogisticRegression(C=10, max_iter=2000))
    pred = cross_val_predict(model, X, y, cv=StratifiedKFold(10, shuffle=True, random_state=42))
    metrics = dict(n=len(y), accuracy=round(accuracy_score(y,pred),4), f1=round(f1_score(y,pred),4),
                   method="10-fold cross-validation")
    model.fit(X, y)
    (ROOT/"ml/artifacts").mkdir(exist_ok=True)
    joblib.dump(model, ROOT/"ml/artifacts/baseline.joblib")
    json.dump(metrics, open(ROOT/"ml/artifacts/sentiment_metrics.json","w"), indent=2)
    print(metrics)

if __name__ == "__main__":
    main()
