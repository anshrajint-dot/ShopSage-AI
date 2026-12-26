import Link from "next/link";
import "./globals.css";
export const metadata = { title: "Review Based Product Recommendation System" };
export default function Layout({ children }) {
  return (
    <html lang="en"><body className="bg-slate-100 text-slate-800">
      <header className="flex flex-wrap justify-between gap-4 bg-[#1f2a5a] px-6 py-4 text-white">
        <b className="text-xl">ShopSage AI</b>
        <nav className="flex gap-5"><Link href="/">Recommendations</Link><Link href="/reviews">My Reviews</Link><Link href="/reports">Reports</Link></nav>
      </header>
      <main className="mx-auto max-w-5xl p-6">{children}</main>
    </body></html>
  );
}
