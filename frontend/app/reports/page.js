"use client";
import { useEffect, useState } from "react";
import { api, rs } from "../../lib/api";

export default function Reports() {
  const [data, setData] = useState(null);
  const [w, setW] = useState({ alpha: 0.5, beta: 0.3, gamma: 0.2 });
  const [key, setKey] = useState("");
  const [msg, setMsg] = useState("");
  useEffect(() => { api("/reports").then((d) => { setData(d); setW(d.weights); }).catch((e) => setMsg(e.message)); }, []);
  async function save() {
    try {
      const { alpha, beta, gamma } = w;
      const saved = await api("/admin/weights", { method: "PUT", headers: { "X-Admin-Key": key }, body: JSON.stringify({ alpha, beta, gamma }) });
      setW(saved); setMsg("Weights updated");
    } catch (e) { setMsg(e.message); }
  }
  if (!data) return <p>{msg || "Loading..."}</p>;
  return (<>
    <h1 className="text-2xl font-bold text-[#1f2a5a]">Product sentiment report</h1>
    <p className="my-2">{data.reviews} reviews | {data.positive_pct}% positive | {data.model} | accuracy {data.sentiment_metrics && ((data.sentiment_metrics.accuracy ?? data.sentiment_metrics.test_accuracy) * 100).toFixed(1)}%</p>
    <div className="my-4 space-y-2 rounded-lg bg-white p-4 shadow">
      {["alpha", "beta", "gamma"].map((k) => (
        <label key={k} className="block">{k}: {w[k].toFixed(2)}
          <input className="w-full" type="range" min="0" max="1" step="0.05" value={w[k]} onChange={(e) => setW({ ...w, [k]: +e.target.value })} />
        </label>))}
      <input className="rounded border p-2" type="password" placeholder="Admin key" value={key} onChange={(e) => setKey(e.target.value)} />{" "}
      <button onClick={save} className="rounded bg-[#c81e3c] px-4 py-2 font-semibold text-white">Update model</button> <span>{msg}</span>
    </div>
    <div className="overflow-x-auto"><table className="w-full bg-white text-left text-sm">
      <thead className="bg-[#1f2a5a] text-white"><tr>{["Product", "Price", "Rating", "Positive", "Sentiment"].map((h) => <th key={h} className="p-2">{h}</th>)}</tr></thead>
      <tbody>{data.products.map((p) => <tr key={p.id} className="border-b"><td className="p-2">{p.name}</td><td>{rs(p.price)}</td><td>{p.rating}</td><td>{p.positive_pct}%</td><td>{p.sentiment.toFixed(2)}</td></tr>)}</tbody>
    </table></div>
  </>);
}
