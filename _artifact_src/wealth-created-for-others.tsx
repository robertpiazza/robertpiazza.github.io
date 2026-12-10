import React, { useState, useMemo } from "react";
// Standalone build: the AI-powered "Update live" feature (updateOne/updateTop, which called Claude's API) was removed; its buttons are disabled.

// ---------------------------------------------------------------------------
// "Wealth created for everyone else"
// created = (market value of companies a person founded) - (what they personally keep)
// Snapshot: market caps ~Jul 13-14 2026; net worths from Forbes Real-Time /
// Bloomberg Billionaires Index, Jul 14 2026. Private-company values are estimates.
// All figures in USD billions.
// ---------------------------------------------------------------------------

const PEOPLE = [
  { name: "Jensen Huang", co: "Nvidia", yr: 1993, mc: 4740, nw: 180, coNW: 185, nF: 3, region: "US", sector: "Semiconductors" },
  { name: "Sergey Brin", co: "Alphabet (Google)", yr: 1998, mc: 4340, nw: 270, coNW: 563, nF: 2, region: "US", sector: "Internet" },
  { name: "Larry Page", co: "Alphabet (Google)", yr: 1998, mc: 4340, nw: 293, coNW: 563, nF: 2, region: "US", sector: "Internet" },
  { name: "Bill Gates", co: "Microsoft", yr: 1975, mc: 2830, nw: 117, coNW: 117, nF: 2, region: "US", sector: "Software", note: "Gave away most of his Microsoft stake — so almost all of Microsoft's value now sits with other people. That's exactly what this metric rewards, and why he outranks founders who kept their shares." },
  { name: "Elon Musk", co: "Tesla + SpaceX", yr: 2003, mc: 3600, nw: 896.5, coNW: 900, nF: 1, region: "US", sector: "Auto / Space", note: "Combines Tesla (~$1.5T) and SpaceX (~$2.1T, public since June 2026). He founded SpaceX; he joined Tesla's founding team as chairman and lead investor rather than starting it, which some dispute." },
  { name: "Morris Chang", co: "TSMC", yr: 1987, mc: 2300, nw: 3, coNW: 3, nF: 1, region: "Taiwan", sector: "Semiconductors", note: "Holds only a tiny stake, so nearly TSMC's entire value flowed to public shareholders. On this metric he's one of the most 'generous' founders alive." },
  { name: "Jeff Bezos", co: "Amazon", yr: 1994, mc: 2570, nw: 255, coNW: 255, nF: 1, region: "US", sector: "E-commerce / Cloud" },
  { name: "Mark Zuckerberg", co: "Meta", yr: 2004, mc: 1500, nw: 227, coNW: 282, nF: 4, region: "US", sector: "Social" },
  { name: "Warren Buffett", co: "Berkshire Hathaway", yr: 1965, mc: 1100, nw: 141, coNW: 141, nF: 1, region: "US", sector: "Holding co.", note: "Didn't found Berkshire — he took over a failing textile mill and built the conglomerate around it. Credited here as its effective creator." },
  { name: "Ma Huateng (Pony Ma)", co: "Tencent", yr: 1998, mc: 580, nw: 54, coNW: 62, nF: 5, region: "China", sector: "Internet" },
  { name: "Reed Hastings", co: "Netflix", yr: 1997, mc: 450, nw: 9, coNW: 9, nF: 2, region: "US", sector: "Streaming" },
  { name: "Alex Karp", co: "Palantir", yr: 2003, mc: 450, nw: 12, coNW: 52, nF: 4, region: "US", sector: "Data / AI" },
  { name: "Peter Thiel", co: "Palantir", yr: 2003, mc: 450, nw: 25, coNW: 52, nF: 4, region: "US", sector: "Data / AI", note: "Also co-founded PayPal and was Facebook's first outside investor." },
  { name: "Zhang Yiming", co: "ByteDance", yr: 2012, mc: 400, nw: 69, coNW: 72, nF: 2, region: "China", sector: "Internet / AI", priv: true },
  { name: "Hasso Plattner", co: "SAP", yr: 1972, mc: 320, nw: 12, coNW: 14, nF: 5, region: "Germany", sector: "Software" },
  { name: "Jack Ma", co: "Alibaba", yr: 1999, mc: 320, nw: 28, coNW: 45, nF: 2, region: "China", sector: "E-commerce" },
  { name: "Bernard Arnault", co: "LVMH", yr: 1987, mc: 400, nw: 148, coNW: 148, nF: 1, region: "France", sector: "Luxury", note: "Assembled the LVMH empire through acquisitions rather than founding Louis Vuitton or Dior. Credited as the group's architect." },
  { name: "Larry Ellison", co: "Oracle", yr: 1977, mc: 420, nw: 172, coNW: 172, nF: 3, region: "US", sector: "Software" },
  { name: "Marc Benioff", co: "Salesforce", yr: 1999, mc: 260, nw: 10, coNW: 13, nF: 4, region: "US", sector: "Software" },
  { name: "Fred Luddy", co: "ServiceNow", yr: 2004, mc: 200, nw: 3, coNW: 3, nF: 1, region: "US", sector: "Software" },
  { name: "Tobi Lütke", co: "Shopify", yr: 2006, mc: 180, nw: 12, coNW: 15, nF: 3, region: "Canada", sector: "E-commerce" },
  { name: "Travis Kalanick", co: "Uber", yr: 2009, mc: 180, nw: 3.5, coNW: 6, nF: 2, region: "US", sector: "Mobility", note: "Ousted as CEO in 2017; kept only a sliver of the company he co-founded." },
  { name: "Lei Jun", co: "Xiaomi", yr: 2010, mc: 200, nw: 40, coNW: 45, nF: 8, region: "China", sector: "Electronics" },
  { name: "Robin Zeng", co: "CATL", yr: 2011, mc: 200, nw: 53, coNW: 53, nF: 1, region: "China", sector: "EV batteries" },
  { name: "Colin Huang", co: "PDD (Pinduoduo)", yr: 2015, mc: 190, nw: 37, coNW: 37, nF: 1, region: "China", sector: "E-commerce" },
  { name: "Mukesh Ambani", co: "Reliance Industries", yr: 2005, mc: 240, nw: 97, coNW: 97, nF: 1, region: "India", sector: "Conglomerate", note: "Inherited his father Dhirubhai's company and expanded it many times over into telecom, retail and energy." },
  { name: "Daniel Ek", co: "Spotify", yr: 2006, mc: 150, nw: 8, coNW: 10, nF: 2, region: "Sweden", sector: "Streaming" },
  { name: "Gautam Adani", co: "Adani Group", yr: 1988, mc: 200, nw: 87, coNW: 87, nF: 1, region: "India", sector: "Infrastructure" },
  { name: "Ali Ghodsi", co: "Databricks", yr: 2013, mc: 120, nw: 5, coNW: 12, nF: 7, region: "US", sector: "Data / AI", priv: true },
  { name: "Amancio Ortega", co: "Inditex (Zara)", yr: 1975, mc: 220, nw: 136, coNW: 136, nF: 1, region: "Spain", sector: "Retail" },
  { name: "Masayoshi Son", co: "SoftBank", yr: 1981, mc: 150, nw: 40, coNW: 40, nF: 1, region: "Japan", sector: "Investing / Telecom" },
  { name: "Phil Knight", co: "Nike", yr: 1964, mc: 110, nw: 32, coNW: 32, nF: 2, region: "US", sector: "Apparel" },
  { name: "Patrick Collison", co: "Stripe", yr: 2010, mc: 100, nw: 10, coNW: 20, nF: 2, region: "US/Ireland", sector: "Payments", priv: true },
  { name: "John Collison", co: "Stripe", yr: 2010, mc: 100, nw: 10, coNW: 20, nF: 2, region: "US/Ireland", sector: "Payments", priv: true },
  { name: "Tony Xu", co: "DoorDash", yr: 2013, mc: 90, nw: 5, coNW: 8, nF: 4, region: "US", sector: "Delivery" },
  { name: "Brian Chesky", co: "Airbnb", yr: 2008, mc: 80, nw: 12, coNW: 29, nF: 3, region: "US", sector: "Travel" },
  { name: "Brian Armstrong", co: "Coinbase", yr: 2012, mc: 80, nw: 12, coNW: 14, nF: 2, region: "US", sector: "Crypto" },
  { name: "William Ding (Ding Lei)", co: "NetEase", yr: 1997, mc: 90, nw: 30, coNW: 30, nF: 1, region: "China", sector: "Gaming" },
  { name: "Jack Dorsey", co: "Block", yr: 2009, mc: 50, nw: 5, coNW: 8, nF: 4, region: "US", sector: "Payments", note: "Also co-founded Twitter." },
  { name: "David Baszucki", co: "Roblox", yr: 2004, mc: 50, nw: 4, coNW: 4, nF: 2, region: "US", sector: "Gaming" },
  { name: "Eric Yuan", co: "Zoom", yr: 2011, mc: 30, nw: 4, coNW: 4, nF: 1, region: "US", sector: "Software" },
  { name: "Vlad Tenev", co: "Robinhood", yr: 2013, mc: 60, nw: 5, coNW: 10, nF: 2, region: "US", sector: "Fintech" },
  { name: "Tadashi Yanai", co: "Fast Retailing (Uniqlo)", yr: 1984, mc: 100, nw: 62, coNW: 62, nF: 1, region: "Japan", sector: "Retail" },
  { name: "Pierre Omidyar", co: "eBay", yr: 1995, mc: 30, nw: 12, coNW: 12, nF: 1, region: "US", sector: "E-commerce" },
  { name: "Melanie Perkins", co: "Canva", yr: 2013, mc: 40, nw: 8, coNW: 16, nF: 3, region: "Australia", sector: "Design", priv: true },
  { name: "Drew Houston", co: "Dropbox", yr: 2007, mc: 12, nw: 3, coNW: 4, nF: 2, region: "US", sector: "Software" },
  { name: "Evan Spiegel", co: "Snap", yr: 2011, mc: 20, nw: 3, coNW: 6, nF: 2, region: "US", sector: "Social" },
  { name: "Michael Bloomberg", co: "Bloomberg LP", yr: 1981, mc: 120, nw: 105, coNW: 105, nF: 1, region: "US", sector: "Financial data", priv: true, note: "Owns roughly 88% of his company — so comparatively little of its value ever went to outside owners. Low 'created for others' despite an enormous business." },
  { name: "Zhong Shanshan", co: "Nongfu Spring", yr: 1996, mc: 70, nw: 64, coNW: 64, nF: 1, region: "China", sector: "Beverages", note: "Owns ~80% of the company, so most of its value is his own." },
  { name: "Michael Dell", co: "Dell Technologies", yr: 1984, mc: 90, nw: 247, coNW: 247, nF: 1, region: "US", sector: "Hardware", note: "The metric's breaking point: his personal fortune (~$247B, much of it now in outside investments via MSD Capital) exceeds Dell Technologies' whole market value, so 'company value minus what he keeps' goes negative." },

  // Deceased founders — for someone who has passed, essentially the whole company
  // they built now belongs to other people. "nw" here is the estate / founding-family
  // stake still held, not a living net worth.
  { name: "Steve Jobs", co: "Apple", yr: 1976, died: 2011, deceased: true, mc: 4300, nw: 0, coNW: 0, nF: 1, region: "US", sector: "Consumer tech", note: "Co-founded Apple with Steve Wozniak and Ronald Wayne, both of whom sold out early. No founder holds a meaningful stake today, so essentially all of Apple's value now belongs to other people." },
  { name: "Sam Walton", co: "Walmart", yr: 1962, died: 1992, deceased: true, mc: 906, nw: 399, coNW: 399, nF: 1, region: "US", sector: "Retail", note: "His heirs and their foundations still hold ~44% of Walmart (~$400B), so that portion stayed in the founding family. The remaining ~56% is owned by everyone else." },
  { name: "Kiichiro Toyoda", co: "Toyota", yr: 1937, died: 1952, deceased: true, mc: 300, nw: 6, coNW: 6, nF: 1, region: "Japan", sector: "Auto", note: "The Toyoda family retains only a small stake in the automaker he founded, leaving nearly all of Toyota's value with public shareholders." },
  { name: "Ray Kroc", co: "McDonald's", yr: 1955, died: 1984, deceased: true, mc: 195, nw: 0, coNW: 0, nF: 1, region: "US", sector: "Restaurants", note: "Scaled McDonald's into a global franchise after buying out the McDonald brothers. His estate holds none of it today." },
  { name: "Walt Disney", co: "The Walt Disney Company", yr: 1923, died: 1966, deceased: true, mc: 174, nw: 0, coNW: 0, nF: 2, region: "US", sector: "Media", note: "Co-founded with his brother Roy. The founding family retains almost no stake; the company is now owned entirely by public shareholders." },
  { name: "Gordon Moore", co: "Intel", yr: 1968, died: 2023, deceased: true, mc: 110, nw: 0, coNW: 0, nF: 2, region: "US", sector: "Semiconductors", note: "Co-founded Intel with Robert Noyce (d. 1990) and gave most of his fortune to his foundation, so nearly all of Intel's value sits with others. Market cap is approximate." },
  { name: "Ingvar Kamprad", co: "IKEA", yr: 1943, died: 2018, deceased: true, mc: 60, nw: 0, coNW: 0, nF: 1, region: "Sweden", sector: "Retail", priv: true, note: "Structured IKEA so it's owned by foundations rather than his heirs. Privately held — value is an estimate." },
];

const AQUA = "#35D0B8";
const AQUA_DIM = "#17564E";
const GOLD = "#D9A94C";
const RED = "#E5674E";
const MEMORIAL = "#B39DF5";
const MEMORIAL_DIM = "#4A3D7A";
const BG = "#0E1116";
const PANEL = "#161B22";
const PANEL2 = "#1C232D";
const LINE = "#28303B";
const TEXT = "#E8EBEF";
const MUTED = "#8B95A2";

function fmt(v) {
  const sign = v < 0 ? "\u2212" : "";
  const a = Math.abs(v);
  if (a >= 1000) return `${sign}$${(a / 1000).toFixed(2)}T`;
  if (a >= 100) return `${sign}$${Math.round(a)}B`;
  return `${sign}$${a.toFixed(a < 10 ? 1 : 0)}B`;
}

export default function App() {
  const [split, setSplit] = useState(true);
  const [sortKey, setSortKey] = useState("created");
  const [open, setOpen] = useState(null);
  const [data, setData] = useState(PEOPLE);
  const [busy, setBusy] = useState({}); // idx -> "loading" | "error"
  const [asOf] = useState("July 14, 2026");

  // How many co-founders of each company actually appear in this ranking.
  // Double-counting only happens when that number is > 1.
  const listCount = useMemo(() => {
    const m = {};
    data.forEach((p) => { m[p.co] = (m[p.co] || 0) + 1; });
    return m;
  }, [data]);

  const computed = useMemo(() => {
    return data.map((p, i) => {
      const n = listCount[p.co] || 1;         // co-founders present in the list
      const divisor = split ? n : 1;          // divide the company's credit equally among them
      const attribMc = p.mc / divisor;        // this founder's equal share of company value
      const kept = p.nw;                       // what they personally still hold
      const created = attribMc - kept;         // ...the rest went to everyone else
      const shared = n > 1;
      return { ...p, _i: i, created, attribMc, kept, shared, listN: n };
    });
  }, [data, split, listCount]);

  const sorted = useMemo(() => {
    const arr = [...computed];
    if (sortKey === "created") arr.sort((a, b) => b.created - a.created);
    else if (sortKey === "total") arr.sort((a, b) => b.mc - a.mc);
    else if (sortKey === "given") arr.sort((a, b) => (b.created / b.mc) - (a.created / a.mc));
    else if (sortKey === "networth") arr.sort((a, b) => b.nw - a.nw);
    return arr;
  }, [computed, sortKey]);

  const barMax = useMemo(() => Math.max(...computed.map((p) => Math.max(p.attribMc, 1))), [computed]);

  const sortBtns = [
    ["created", "Created for others"],
    ["total", "Total company value"],
    ["given", "Share given away"],
    ["networth", "Personal net worth"],
  ];

  return (
    <div style={{ background: BG, color: TEXT, minHeight: "100vh", fontFamily: "Inter, system-ui, sans-serif", WebkitFontSmoothing: "antialiased" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700;800&family=Space+Mono:wght@400;700&family=Inter:wght@400;500;600&display=swap');
        * { box-sizing: border-box; }
        .mono { font-family: 'Space Mono', ui-monospace, monospace; font-variant-numeric: tabular-nums; }
        .disp { font-family: 'Archivo', system-ui, sans-serif; letter-spacing: -0.02em; }
        .row { transition: background .15s ease; }
        .row:hover { background: ${PANEL2}; }
        .barfill { transition: width .5s cubic-bezier(.22,1,.36,1); }
        .btn { cursor: pointer; border: 1px solid ${LINE}; background: ${PANEL}; color: ${MUTED};
               font-family: 'Inter'; font-size: 12.5px; font-weight: 500; padding: 7px 12px;
               border-radius: 999px; transition: all .15s ease; }
        .btn:hover { color: ${TEXT}; border-color: #3a4552; }
        .btn.on { background: ${AQUA}; color: #06231e; border-color: ${AQUA}; font-weight: 600; }
        @keyframes spin { to { transform: rotate(360deg); } }
        .spin { animation: spin .8s linear infinite; display:inline-block; }
        @media (prefers-reduced-motion: reduce) { .barfill, .spin, .row { transition: none; animation: none; } }
        a { color: ${AQUA}; }
      `}</style>

      <div style={{ maxWidth: 920, margin: "0 auto", padding: "0 18px 90px" }}>
        {/* Hero */}
        <header style={{ padding: "46px 0 26px", borderBottom: `1px solid ${LINE}` }}>
          <div className="mono" style={{ color: AQUA, fontSize: 12, letterSpacing: "0.18em", marginBottom: 16 }}>
            VALUE THAT LEFT THEIR HANDS
          </div>
          <h1 className="disp" style={{ fontSize: "clamp(30px, 6vw, 52px)", fontWeight: 800, lineHeight: 1.02, margin: 0 }}>
            Wealth created for<br />
            <span style={{ color: AQUA }}>everyone else</span>
          </h1>
          <p style={{ color: MUTED, fontSize: 15.5, lineHeight: 1.55, maxWidth: 620, marginTop: 20 }}>
            Founders build companies worth trillions, but keep only a slice for themselves.
            This ranks them by the rest — the value now held by public shareholders,
            employees, pension funds and index investors. The gold sliver is what they kept;
            the <span style={{ color: AQUA }}>teal</span> is what went to the rest of us.
            Founders shown in <span style={{ color: MEMORIAL }}>violet</span> have passed away —
            their companies now belong almost entirely to others.
          </p>
          <p className="mono" style={{ color: MUTED, fontSize: 11.5, marginTop: 14 }}>
            created = company value − personal stake &nbsp;·&nbsp; snapshot {asOf}
          </p>
        </header>

        {/* Controls */}
        <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "center", justifyContent: "space-between", padding: "20px 0 6px" }}>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 7 }}>
            {sortBtns.map(([k, label]) => (
              <button key={k} className={"btn" + (sortKey === k ? " on" : "")} onClick={() => setSortKey(k)}>{label}</button>
            ))}
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 7 }}>
            <button className={"btn" + (split ? " on" : "")} onClick={() => setSplit((s) => !s)}>
              {split ? "Divide equally among co-founders" : "Credit each with the whole company"}
            </button>
            <button className="btn" disabled style={{ opacity: 0.5, cursor: "not-allowed" }} title="Live updates needed an AI web-search service that isn't part of this standalone page. The figures are the July 14, 2026 snapshot.">
              Live update unavailable
            </button>
          </div>
        </div>
        <p style={{ color: MUTED, fontSize: 12, margin: "6px 2px 18px" }}>
          {split
            ? "Co-founders who both appear here — Google's Page & Brin, Palantir's Karp & Thiel, Stripe's Collison brothers (all marked ⇄) — split their company's value equally before subtracting their own stake, so no company is counted twice. Everyone else keeps full credit."
            : "Each founder gets their whole company minus their own stake. Where two co-founders both appear (marked ⇄), the company is counted more than once — inflating Google, Palantir and Stripe."}
        </p>

        {/* List */}
        <div style={{ border: `1px solid ${LINE}`, borderRadius: 14, overflow: "hidden", background: PANEL }}>
          {sorted.map((p, rank) => {
            const neg = p.created < 0;
            const gone = p.deceased;
            const cGrad = gone ? `linear-gradient(90deg, ${MEMORIAL_DIM}, ${MEMORIAL})` : `linear-gradient(90deg, ${AQUA_DIM}, ${AQUA})`;
            const pct = Math.max((p.attribMc / barMax) * 100, 1.5);
            const keptFrac = Math.min(Math.max(p.kept / p.attribMc, 0), 1);
            const aquaPct = neg ? 0 : pct * (1 - keptFrac);
            const goldPct = pct * Math.min(keptFrac, 1);
            const givenShare = Math.round((1 - Math.min(p.nw / p.mc, 1)) * 100);
            const isOpen = open === p._i;
            const state = busy[p._i];
            return (
              <div key={p.name} style={{ borderBottom: rank === sorted.length - 1 ? "none" : `1px solid ${LINE}` }}>
                <div
                  className="row"
                  onClick={() => setOpen(isOpen ? null : p._i)}
                  style={{ display: "grid", gridTemplateColumns: "34px 1fr auto", gap: 12, alignItems: "center", padding: "14px 16px", cursor: "pointer" }}
                >
                  <div className="mono" style={{ color: gone ? MEMORIAL : rank < 3 ? AQUA : MUTED, fontSize: 15, fontWeight: 700 }}>
                    {rank + 1}
                  </div>
                  <div style={{ minWidth: 0 }}>
                    <div style={{ display: "flex", alignItems: "baseline", gap: 8, flexWrap: "wrap" }}>
                      <span className="disp" style={{ fontSize: 16.5, fontWeight: 700, color: gone ? MEMORIAL : TEXT }}>{p.name}</span>
                      <span style={{ color: MUTED, fontSize: 13 }}>{p.co}</span>
                      {gone && <span className="mono" style={{ color: MEMORIAL, fontSize: 11 }}>† {p.died}</span>}
                      {p.shared && <span title="Shared founding" style={{ color: GOLD, fontSize: 12 }}>⇄</span>}
                      {p.live && <span className="mono" style={{ color: AQUA, fontSize: 9.5, border: `1px solid ${AQUA_DIM}`, borderRadius: 4, padding: "1px 4px" }}>LIVE</span>}
                    </div>
                    {/* split bar */}
                    <div style={{ marginTop: 9, height: 12, borderRadius: 4, background: "#0c0f13", position: "relative", overflow: "hidden" }}>
                      <div className="barfill" style={{ position: "absolute", left: 0, top: 0, bottom: 0, width: `${aquaPct}%`, background: cGrad }} />
                      <div className="barfill" style={{ position: "absolute", left: `${aquaPct}%`, top: 0, bottom: 0, width: `${goldPct}%`, background: neg ? RED : GOLD }} />
                    </div>
                  </div>
                  <div style={{ textAlign: "right" }}>
                    <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: neg ? RED : gone ? MEMORIAL : TEXT }}>{fmt(p.created)}</div>
                    <div style={{ color: MUTED, fontSize: 11 }}>{neg ? "net negative" : `${givenShare}% given`}</div>
                  </div>
                </div>

                {isOpen && (
                  <div style={{ padding: "4px 16px 20px 62px", background: PANEL2 }}>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: "10px 26px", marginBottom: p.note ? 12 : 4 }}>
                      <Stat label="Company value" val={fmt(p.mc)} />
                      {split && p.shared && <Stat label={`Equal share (÷${p.listN})`} val={fmt(p.attribMc)} color={GOLD} />}
                      <Stat label={gone ? "Estate / family stake" : "Personal net worth"} val={fmt(p.nw)} />
                      <Stat label={split ? "Their credited share" : "Created for others"} val={fmt(p.created)} color={neg ? RED : gone ? MEMORIAL : AQUA} />
                      <Stat label="Founded" val={String(p.yr)} />
                      {gone && <Stat label="Died" val={String(p.died)} color={MEMORIAL} />}
                      <Stat label="Region" val={p.region} />
                      {p.priv && <Stat label="Valuation" val="private est." />}
                    </div>
                    {p.note && (
                      <p style={{ color: "#B9C2CD", fontSize: 13.5, lineHeight: 1.55, margin: "0 0 12px", maxWidth: 640 }}>{p.note}</p>
                    )}
                    <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                      <button
                        className="btn"
                        disabled
                        style={{ opacity: 0.5, cursor: "not-allowed" }}
                        title="Live updates needed an AI web-search service that isn't part of this standalone page."
                      >
                        Live update unavailable
                      </button>
                      {state === "error" && (
                        <span style={{ color: RED, fontSize: 12.5 }}>Couldn't fetch fresh figures — showing the snapshot.</span>
                      )}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Legend */}
        <div style={{ display: "flex", gap: 20, flexWrap: "wrap", marginTop: 18, fontSize: 12.5, color: MUTED }}>
          <Legend c={AQUA} t="Went to other people" />
          <Legend c={MEMORIAL} t="Created by a founder who has passed" />
          <Legend c={GOLD} t="Kept by the founder" />
          <Legend c={RED} t="Fortune exceeds the company" />
          <span><span style={{ color: GOLD }}>⇄</span> credit split with a co-founder</span>
        </div>

        {/* Methodology */}
        <section style={{ marginTop: 40, borderTop: `1px solid ${LINE}`, paddingTop: 26 }}>
          <h2 className="disp" style={{ fontSize: 20, fontWeight: 700, margin: "0 0 14px" }}>How to read this — and where it strains</h2>
          <div style={{ color: "#AEB7C2", fontSize: 14, lineHeight: 1.62, maxWidth: 680, display: "grid", gap: 12 }}>
            <p style={{ margin: 0 }}>
              The measure is deliberately simple: the market value of the company someone founded, minus what they still personally hold.
              Whatever's left is wealth now owned by other people. It's a rough proxy — it counts paper stock-market value, not jobs,
              consumer benefit, taxes, or wealth that later evaporated.
            </p>
            <p style={{ margin: 0 }}>
              <b style={{ color: TEXT }}>Shared foundings are split, not double-counted.</b> When two genuine co-founders both make this list —
              Google's Page &amp; Brin, Palantir's Karp &amp; Thiel, Stripe's Collison brothers — the company's market cap is divided equally
              between them <i>first</i>, then each one's own stake is subtracted. So a single company is never credited twice. Founders whose
              partners aren't on the list (Nvidia, Microsoft, Meta…) keep full credit — there's nothing to double-count. Flip to
              "credit each with the whole company" to see the inflated version.
            </p>
            <p style={{ margin: 0 }}>
              <b style={{ color: TEXT }}>Giving it away lifts your score.</b> Because the metric rewards <i>not</i> holding the shares, founders who
              donated or diluted — Bill Gates, Morris Chang, Reed Hastings — rank above some who stayed richer. That's the metric working as
              designed, not a glitch.
            </p>
            <p style={{ margin: 0 }}>
              <b style={{ color: TEXT }}>It can go negative.</b> Michael Dell's fortune, much of it now outside investments, is larger than Dell
              Technologies itself — so "company minus stake" turns negative even though he plainly created value. A sign the proxy leans on
              net worth as a stand-in for "stake," which diverges once someone diversifies.
            </p>
            <p style={{ margin: 0 }}>
              <b style={{ color: TEXT }}>Founders who've passed are shown in <span style={{ color: MEMORIAL }}>violet</span>.</b> For someone deceased,
              the "kept" figure is what their estate or founding family still holds — usually near zero, since the shares have long since
              dispersed. Steve Jobs' Apple is the extreme: no founder holds a meaningful stake, so almost the entire ~$4.3T now belongs to
              other people. Sam Walton is the exception — his heirs still hold ~44% of Walmart, so that part stayed in the family and only
              the rest counts as created for others.
            </p>
            <p style={{ margin: 0 }}>
              <b style={{ color: TEXT }}>Still left out on purpose:</b> state-owned giants like Saudi Aramco, and pure operators like Steve
              Ballmer who ran companies they didn't found.
            </p>
            <p style={{ margin: 0, color: MUTED, fontSize: 12.5 }}>
              Market caps ≈ Jul 13–14 2026. Net worths from the Forbes Real-Time Billionaires list and Bloomberg Billionaires Index, Jul 14 2026.
              Private-company values (ByteDance, Databricks, Stripe, Canva, Bloomberg LP) are estimates. The original version could refetch figures with an AI web
              search. That button isn't available on this standalone page, so everything shown is the snapshot.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}

function Stat({ label, val, color }) {
  return (
    <div>
      <div style={{ color: MUTED, fontSize: 10.5, textTransform: "uppercase", letterSpacing: "0.06em" }}>{label}</div>
      <div className="mono" style={{ fontSize: 15, fontWeight: 700, color: color || TEXT, marginTop: 2 }}>{val}</div>
    </div>
  );
}

function Legend({ c, t }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
      <span style={{ width: 11, height: 11, borderRadius: 3, background: c, display: "inline-block" }} />{t}
    </span>
  );
}
