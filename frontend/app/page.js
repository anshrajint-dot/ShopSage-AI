"use client";
import { useEffect, useState } from "react";
import { api, rs } from "../lib/api";

export default function Recommendations() {
  const [users, setUsers] = useState([]);
  const [user, setUser] = useState(1);
  const [budget, setBudget] = useState("");
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { api("/users").then(setUsers).catch((e) => setError(e.message)); }, []);
  useEffect(() => {
    let live = true;
    api(`/recommendations/${user}${budget ? `?budget=${budget}` : ""}`)
      .then((d) => { if (live) { setData(d); setError(""); } })
      .catch((e) => live && setError(e.message));
    return () => { live = false; };
  }, [user, budget]);
  return (<>
    <h1 className="text-2xl font-bold text-[#1f2a5a]">Recommended for you</h1>
    <div className="my-4 flex flex-wrap gap-3">
      <select className="rounded border bg-white p-2" value={user} onChange={(e) => setUser(+e.target.value)}>
        <option value={0}>New user</option>
        {users.map((u) => <option key={u.id} value={u.id}>{u.name}</option>)}
      </select>
      <input className="rounded border bg-white p-2" type="number" min="100" placeholder="Maximum budget" value={budget} onChange={(e) => setBudget(e.target.value)} />
    </div>
    {error && <p className="text-red-700">Could not reach the API: {error}</p>}
    <div className="grid gap-4 md:grid-cols-2">
      {data?.items.map((p, i) => (
        <article key={p.id} className="rounded-lg bg-white p-4 shadow">
          <div className="flex justify-between font-bold"><span>#{i + 1} {p.name}</span><span>{rs(p.price)}</span></div>
          <p className="text-sm text-slate-500">{p.category} | Rating {p.rating}/5 | {p.positive_pct}% positive</p>
          <div className="my-2 h-2 rounded bg-slate-200"><div className="h-2 rounded bg-green-700" style={{ width: `${p.positive_pct}%` }} /></div>
          <p className="text-sm">Sentiment {p.sentiment.toFixed(2)} | Score {p.score.toFixed(2)} | {p.price_fit === 1 ? "Within budget" : "Above budget"}</p>
          <p className="mt-2 text-sm"><b>Why:</b> {p.reason}</p>
        </article>))}
    </div>
  </>);
}
