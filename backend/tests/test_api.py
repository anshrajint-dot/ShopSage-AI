import os, tempfile
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/t.db"
os.environ["ADMIN_KEY"] = "test-key"
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.recommender import price_fit

@pytest.fixture(scope="module")
def c():
    with TestClient(app) as client:
        yield client

def test_price_fit():
    assert price_fit(500, 1000) == 1
    assert price_fit(3000, 1000) < price_fit(1200, 1000) < 1

def test_recommendations_sorted_and_new_user(c):
    for uid in (1, 0):
        items = c.get(f"/recommendations/{uid}?budget=2000").json()["items"]
        assert len(items) == 8
        assert [i["score"] for i in items] == sorted((i["score"] for i in items), reverse=True)

def test_review_moves_score(c):
    good = c.post("/reviews", json=dict(product_id=1, rating=5, text="Great sound quality, works excellent")).json()
    bad = c.post("/reviews", json=dict(product_id=1, rating=1, text="Terrible product, stopped working, waste of money")).json()
    assert good["label"] == "Positive" and good["after"] > good["before"]
    assert bad["label"] == "Negative" and bad["after"] < bad["before"]

def test_bad_input(c):
    assert c.post("/reviews", json=dict(product_id=999, rating=5, text="nice one")).status_code == 404
    assert c.post("/reviews", json=dict(product_id=1, rating=9, text="nice one")).status_code == 422

def test_admin_needs_key(c):
    w = dict(alpha=1, beta=1, gamma=0)
    assert c.put("/admin/weights", json=w).status_code == 401
    assert c.put("/admin/weights", json=w, headers={"X-Admin-Key": "test-key"}).json()["alpha"] == 0.5
    assert c.get("/reports").json()["reviews"] > 800
