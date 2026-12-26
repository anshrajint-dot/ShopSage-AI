const BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
export async function api(path, options) {
  const res = await fetch(BASE + path, { ...options, headers: { "Content-Type": "application/json", ...options?.headers } });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail?.toString() || res.statusText);
  return res.json();
}
export const rs = (n) => "Rs. " + n.toLocaleString("en-IN");
