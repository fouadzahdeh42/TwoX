"""2X Option Ranker - Streamlit + yfinance."""
import math
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="2X Option Ranker", page_icon="📈", layout="centered")

RATE = 0.04  # risk-free rate for Black-Scholes delta
INDEX = {"SPX", "NDX", "RUT", "VIX", "XSP", "DJX", "OEX", "XEO", "XND", "MRUT"}
# label -> (column, ascending by default)
RANK = {
    "% to Double (Expiry)": ("need2", True),
    "% to Breakeven (Expiry)": ("needbe", True),
    "IV / HV Ratio": ("ivhv", True),
    "Implied Volatility": ("iv", True),
    "Delta |Δ|": ("absdelta", False),
    "Premium": ("p", True),
    "Strike": ("strike", True),
    "Open Interest": ("openInterest", False),
    "Volume": ("volume", False),
    "Bid-Ask Spread %": ("spread", True),
}

CSS = """<style>
.oc{border:1px solid rgba(128,128,128,.3);border-radius:14px;padding:10px 12px;margin-bottom:10px}
.oh{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-weight:700}
.rk{font-family:monospace;font-size:.8em;padding:1px 6px;border-radius:7px;background:rgba(20,195,142,.15);color:#14c38e}
.c{color:#14c38e}.p{color:#f26b7f}.cy{color:#22b8d4}
.mn{font-size:.7em;padding:1px 5px;border-radius:6px;border:1px solid rgba(128,128,128,.4);opacity:.8}
.tg{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin:8px 0 6px}
.tl{border:1px solid rgba(128,128,128,.25);border-radius:10px;padding:5px 7px;font-family:monospace;min-width:0}
.tl.hl{border-color:#14c38e;background:rgba(20,195,142,.08)}
.tl small{display:block;opacity:.65;font-size:.72em;white-space:nowrap;overflow:hidden}
.tl b{font-size:.95em}
.inf{font-family:monospace;font-size:.75em;opacity:.75}
</style>"""


def ysym(s):
    """App ticker -> Yahoo ticker (SPX -> ^SPX, BRK.B -> BRK-B)."""
    return s if s.startswith("^") else ("^" + s if s in INDEX else s.replace(".", "-"))


def safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


@st.cache_data(ttl=60, show_spinner=False)
def load_quote(sym):
    t = yf.Ticker(ysym(sym))
    exps = list(t.options)
    closes = safe(lambda: t.history(period="3mo")["Close"].dropna(), pd.Series(dtype=float))
    price = safe(lambda: float(t.fast_info.last_price)) or (float(closes.iloc[-1]) if len(closes) else None)
    prev = safe(lambda: float(t.fast_info.previous_close))
    r = np.log(closes / closes.shift()).dropna().tail(30)
    return {
        "name": safe(lambda: t.info.get("shortName")),
        "price": price,
        "chg": (price / prev - 1) * 100 if price and prev else None,
        "hv": float(r.std() * math.sqrt(252)) if len(r) >= 5 else None,
        "asof": closes.index[-1].strftime("%b %d, %Y") if len(closes) else "",
        "exps": [e for e in exps if (date.fromisoformat(e) - date.today()).days >= 0],
    }


@st.cache_data(ttl=60, show_spinner=False)
def load_chain(sym, exp):
    oc = yf.Ticker(ysym(sym)).option_chain(exp)
    return oc.calls, oc.puts


def bs_delta(S, K, T, iv, call):
    if not (S and K and T > 0 and iv and iv > 0.005) or math.isnan(iv):
        return np.nan
    d1 = (math.log(S / K) + (RATE + iv * iv / 2) * T) / (iv * math.sqrt(T))
    n = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    return n if call else n - 1


def rank_rows(df, S0, hv, call, basis, mny, hide_nq, T):
    df = df.copy()
    bid, ask = df["bid"].where(df["bid"] > 0), df["ask"].where(df["ask"] > 0)
    df["p"] = {"Ask": ask, "Bid": bid, "Mid": (bid + ask) / 2,
               "Last": df["lastPrice"].where(df["lastPrice"] > 0)}[basis]
    if hide_nq:
        df = df[df["p"].notna()]
    K, p, sg = df["strike"], df["p"], 1 if call else -1
    df["be"], df["t2"] = K + sg * p, K + sg * 2 * p        # breakeven & 2x price at expiry
    df.loc[df["t2"] <= 0, "t2"] = np.nan
    df["tobe"], df["to2"] = df["be"] / S0 - 1, df["t2"] / S0 - 1
    df["needbe"], df["need2"] = sg * df["tobe"], sg * df["to2"]  # move needed in favorable direction
    df["itm"] = K < S0 if call else K > S0
    df["atm"] = (K / S0 - 1).abs() <= 0.01
    if mny != "All":
        df = df[df["itm"] == (mny == "ITM")]
    df["iv"] = df["impliedVolatility"].where(df["impliedVolatility"] > 0.005)  # Yahoo sends ~0 off-hours
    df["ivhv"] = df["iv"] / hv if hv else np.nan
    df["delta"] = [bs_delta(S0, k, T, v, call) for k, v in zip(df["strike"], df["iv"])]
    df["absdelta"] = df["delta"].abs()
    df["spread"] = (ask - bid) / ((ask + bid) / 2)
    return df


def fp(x):
    return "—" if pd.isna(x) else f"{x * 100:+.1f}%"


def fm(x):
    return "—" if pd.isna(x) else f"${x:,.2f}"


def fn(x):
    if pd.isna(x):
        return "—"
    return f"{x / 1e3:.1f}k" if x >= 1e3 else f"{x:.0f}"


def card(i, r, call, basis, hl):
    mn = "ATM" if r.atm else "ITM" if r.itm else "OTM"
    tile = lambda key, lbl, v, s: f'<div class="tl{" hl" if hl == key else ""}"><small>{lbl}</small><b>{v}</b><small>{s}</small></div>'
    info = " · ".join(x for x in [
        f"Δ {r.delta:.2f}" if pd.notna(r.delta) else "",
        f"OI {fn(r.openInterest)}", f"Vol {fn(r.volume)}",
        f"B/A {fm(r.bid)}/{fm(r.ask)}",
        f"Sprd {r.spread * 100:.1f}%" if pd.notna(r.spread) else ""] if x)
    return f"""<div class="oc"><div class="oh"><span><span class="rk">#{i}</span> ${r.strike:,.2f}
<span class="{'c' if call else 'p'}">{'CALL' if call else 'PUT'}</span> <span class="mn">{mn}</span></span>
<span class="cy">{fm(r.p)} <small style="opacity:.6">{basis.lower()}</small></span></div>
<div class="tg">{tile('need2', '% TO 2X', fp(r.to2), '@ ' + fm(r.t2))}{tile('needbe', '% TO B/E', fp(r.tobe), '@ ' + fm(r.be))}
{tile('ivhv', 'IV / HV', f'{r.ivhv:.2f}x' if pd.notna(r.ivhv) else '—', f'IV {r.iv * 100:.1f}%' if pd.notna(r.iv) else 'IV —')}</div>
<div class="inf">{info}</div></div>"""


# ---------- UI ----------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown("### 📈 2X Option Ranker")
sym = st.text_input("Ticker", st.query_params.get("t", "NVDA")).upper().strip().lstrip("$")
st.query_params["t"] = sym  # bookmarkable

with st.expander("Settings"):
    min_dte = st.number_input("Default min days to expiry", 0, 2000, 180)
    hide_nq = st.checkbox("Hide contracts with no quote", True)

try:
    with st.spinner(f"Loading {sym}…"):
        q = load_quote(sym)
except Exception as e:
    st.error(f"Couldn't load {sym}: {e}")
    st.stop()
if not q["exps"] or not q["price"]:
    st.error(f"{sym}: no listed options or no price on Yahoo.")
    st.stop()

c1, c2 = st.columns([3, 1])
c1.metric(q["name"] or sym, fm(q["price"]), None if q["chg"] is None else f"{q['chg']:+.2f}%")
if c2.button("↻ Refresh"):
    st.cache_data.clear()
    st.rerun()
st.caption(f"30d HV: {q['hv'] * 100:.1f}% · last bar {q['asof']} · Yahoo (options ~15 min delayed)"
           if q["hv"] else f"Yahoo · last bar {q['asof']}")

typ = st.radio("Option type", ["Calls", "Puts"], horizontal=True)
basis = st.radio("Price basis", ["Ask", "Mid", "Bid", "Last"], horizontal=True)
dte = {e: (date.fromisoformat(e) - date.today()).days for e in q["exps"]}
ok = [e for e in q["exps"] if dte[e] >= min_dte]
default = ok[0] if ok else q["exps"][-1]
exp = st.selectbox("Expiration", q["exps"], index=q["exps"].index(default),
                   format_func=lambda e: f"{date.fromisoformat(e):%b %d, %Y} · {dte[e]} DTE" + (" (default)" if e == default else ""))
rank = st.selectbox("Rank by", list(RANK))
col, asc_default = RANK[rank]
order = st.radio("Order", ["Asc", "Desc"], index=0 if asc_default else 1, horizontal=True, key=f"ord_{rank}")
mny = st.radio("Moneyness", ["All", "OTM", "ITM"], horizontal=True)

try:
    with st.spinner("Loading chain…"):
        calls, puts = load_chain(sym, exp)
except Exception as e:
    st.error(f"Couldn't load chain: {e}")
    st.stop()

call = typ == "Calls"
rows = rank_rows(calls if call else puts, q["price"], q["hv"], call, basis, mny, hide_nq, max(dte[exp], 0.5) / 365)
rows = rows.sort_values([col, "strike"], ascending=[order == "Asc", True], na_position="last")

n = st.select_slider("Show", [20, 50, 100, "All"], value=20)
st.caption(f"{len(rows)} contracts · {basis} price")
if rows.empty:
    st.info("No contracts for this filter. Try another expiry, the Last price basis (Yahoo often shows 0 bid/ask when closed), or All.")
shown = rows if n == "All" else rows.head(n)
html = "".join(card(i + 1, r, call, basis, col) for i, r in enumerate(shown.itertuples()))
st.markdown(html.replace("$", "&#36;"), unsafe_allow_html=True)  # escape $ so it isn't parsed as LaTeX
st.caption("Calls: B/E = K + P, 2x = K + 2P. Puts: B/E = K − P, 2x = K − 2P. Intrinsic value at expiry. "
           "Delta from Black-Scholes using Yahoo IV. Not investment advice.")
