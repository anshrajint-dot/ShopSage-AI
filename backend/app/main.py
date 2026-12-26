import json, os
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from . import db
from .recommender import DEFAULT_WEIGHTS, HybridRecommender, sentiment_scores
from .sentiment import ART, Sentiment

state = {}
ADMIN_KEY = os.getenv("ADMIN_KEY")  # admin changes are disabled until this is set

@asynccontextmanager
async def lifespan(app):
    state["model"] = Sentiment()
    db.init(state["model"])
    state["weights"] = dict(DEFAULT_WEIGHTS)
    yield

app = FastAPI(title="Review Based Product Recommendation API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_methods=["*"], allow_headers=["*"],
                   allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","))

def session():
    with db.Session() as s:
        yield s

def load(s):
    products = [dict(id=p.id, name=p.name, category=p.category, price=p.price, description=p.description)
                for p in s.query(db.Product).order_by(db.Product.id)]
    probs, ratings = {p["id"]: [] for p in products}, {p["id"]: [] for p in products}
    for r in s.query(db.Review):
        probs[r.product_id].append(r.positive_prob); ratings[r.product_id].append(r.rating)
    sent = sentiment_scores(probs)
    for p in products:
        v, rt = probs[p["id"]], ratings[p["id"]]
        p.update(reviews=len(v), positive_pct=round(100*sum(x >= .5 for x in v)/len(v)) if v else 0,
                 rating=round(sum(rt)/len(rt), 1) if rt else None, sentiment=round(sent.get(p["id"], .5), 4))
    return products, sent

@app.get("/products")
def products(s=Depends(session)):
    return load(s)[0]

@app.get("/users")
def users(s=Depends(session)):
    return [dict(id=u.id, name=u.name, budget=u.budget) for u in s.query(db.User).limit(20)]

@app.get("/recommendations/{user_id}")
def recommend(user_id: int, budget: int | None = None, category: str | None = None, n: int = 8, s=Depends(session)):
    """user_id 0 = new user (content/sentiment/price only)."""
    products, sent = load(s)
    inter = [dict(user_id=x.user_id, product_id=x.product_id) for x in s.query(db.Interaction)]
    rec = HybridRecommender(products, inter)
    user = s.get(db.User, user_id)
    budget = budget if budget is not None else (user.budget if user else None)
    items = rec.recommend(rec.history.get(user_id, set()), budget, sent, state["weights"], category, max(1, min(n, 30)))
    s.add(db.Recommendation(user_id=user_id, items=[i["id"] for i in items])); s.commit()
    return dict(budget=budget, weights=state["weights"], items=items)

class ReviewIn(BaseModel):
    product_id: int
    text: str = Field(min_length=3, max_length=2000)
    rating: int = Field(ge=1, le=5)

@app.post("/reviews")
def add_review(r: ReviewIn, s=Depends(session)):
    if not s.get(db.Product, r.product_id):
        raise HTTPException(404, "Product not found")
    before = load(s)[1].get(r.product_id, .5)
    p = state["model"].positive_probs([r.text])[0]
    s.add(db.Review(**r.model_dump(), positive_prob=p)); s.commit()
    return dict(label="Positive" if p >= .5 else "Negative", confidence=round(max(p, 1-p), 4),
                before=round(before, 4), after=round(load(s)[1][r.product_id], 4), model=state["model"].name)

@app.get("/reports")
def reports(s=Depends(session)):
    products, _ = load(s)
    total = s.query(db.Review).count()
    pos = s.query(db.Review).filter(db.Review.positive_prob >= .5).count()
    metrics = lambda f: json.load(open(f)) if f.exists() else None
    bert = metrics(ART/"bert_bigru/metrics.json")
    return dict(products=sorted(products, key=lambda p: -p["sentiment"]), reviews=total,
                positive_pct=round(100*pos/total) if total else 0, model=state["model"].name,
                sentiment_metrics=bert or metrics(ART/"sentiment_metrics.json"),
                recommender_metrics=metrics(ART/"recommender_metrics.json"), weights=state["weights"])

class Weights(BaseModel):
    alpha: float = Field(ge=0, le=1); beta: float = Field(ge=0, le=1); gamma: float = Field(ge=0, le=1)

@app.put("/admin/weights")
def set_weights(w: Weights, x_admin_key: str | None = Header(None)):
    if not ADMIN_KEY or x_admin_key != ADMIN_KEY:
        raise HTTPException(401, "Set ADMIN_KEY on the server and send it as X-Admin-Key")
    total = w.alpha + w.beta + w.gamma
    if total <= 0:
        raise HTTPException(422, "At least one weight must be above 0")
    state["weights"].update({k: round(v/total, 3) for k, v in w.model_dump().items()})
    return state["weights"]
