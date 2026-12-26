"use client";
import { useEffect, useState } from "react";
import { api, rs } from "../../lib/api";

export default function Reviews() {
  const [products, setProducts] = useState([]);
  const [form, setForm] = useState({ product_id: 1, rating: 5, text: "" });
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { api("/products").then(setProducts).catch((e) => setError(e.message)); }, []);
  async function submit(e) {
    e.preventDefault(); setBusy(true); setError("");
    try { setResult(await api("/reviews", { method: "POST", body: JSON.stringify(form) })); }
    catch (err) { setError(err.message); }
    setBusy(false);
  }
  const set = (k, v) => setForm({ ...form, [k]: v });
  return (<div className="grid gap-4 md:grid-cols-2">
    <form onSubmit={submit} className="space-y-3 rounded-lg bg-white p-4 shadow">
      <h1 className="text-xl font-bold text-[#1f2a5a]">Write a review</h1>
      <select className="w-full rounded border p-2" value={form.product_id} onChange={(e) => set("product_id", +e.target.value)}>
        {products.map((p) => <option key={p.id} value={p.id}>{p.name} ({rs(p.price)})</option>)}
      </select>
      <select className="rounded border p-2" value={form.rating} onChange={(e) => set("rating", +e.target.value)}>
        {[5, 4, 3, 2, 1].map((n) => <option key={n} value={n}>{n} stars</option>)}
      </select>
      <textarea className="h-32 w-full rounded border p-2" required minLength={3} maxLength={2000} value={form.text} onChange={(e) => set("text", e.target.value)} />
      <button disabled={busy} className="rounded bg-[#c81e3c] px-4 py-2 font-semibold text-white disabled:opacity-50">Submit review</button>
      {error && <p className="text-red-700">{error}</p>}
    </form>
    {result && <div className="rounded-lg bg-white p-4 shadow">
      <h2 className="text-xl font-bold text-[#1f2a5a]">Sentiment result</h2>
      <p>Label: <b className={result.label === "Positive" ? "text-green-700" : "text-red-700"}>{result.label}</b></p>
      <p>Confidence: {Math.round(result.confidence * 100)}%</p>
      <p className="text-2xl font-bold">{result.before.toFixed(3)} → {result.after.toFixed(3)}</p>
      <p className="text-sm text-slate-500">Model: {result.model}</p>
    </div>}
  </div>);
}
