"""Browser test; also checks JS sentiment matches Python."""
from pathlib import Path
import joblib
from playwright.sync_api import sync_playwright
H = Path(__file__).resolve().parent
m = joblib.load(H.parent/"ml/artifacts/baseline.joblib")
texts = ["Great sound and the battery is excellent", "not good, stopped working in a week", "Don't buy this. Waste of money!"]
with sync_playwright() as p:
    b = p.chromium.launch(); g = b.new_page(viewport=dict(width=1280, height=900)); errs = []
    g.on("pageerror", lambda e: errs.append(str(e)))
    url = (H/"index.html").as_uri()
    g.goto(url); assert g.locator(".grid .card").count() == 8
    g.screenshot(path="/tmp/s1.png")
    for t, want in zip(texts, m.predict_proba(texts)[:, 1]):
        got = g.evaluate("t=>predict(t).p", t); assert abs(got-want) < 1e-3, (t, got, want)
    g.select_option("#u", "0"); assert "No history" in g.inner_text("#view")
    g.goto(url+"#reviews"); g.fill("#t", texts[0]); g.click("#go")
    assert "Positive" in g.inner_text("#view"); g.screenshot(path="/tmp/s2.png")
    g.goto(url+"#reports"); g.click("#apply"); g.screenshot(path="/tmp/s3.png")
    g.set_viewport_size(dict(width=390, height=800))
    for h in ["home","recommendations","reviews","reports"]:
        g.goto(url+"#"+h); assert g.evaluate("document.documentElement.scrollWidth") <= 390, h
    assert not errs, errs
    b.close()
print("demo OK")
