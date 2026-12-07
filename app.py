"""2X Option Ranker - Streamlit + yfinance.

Data is fetched only on user action. Yahoo results are reused app-wide for 12 h
unless you tap Force fetch; calls are rate-limited. Saved contracts persist in localStorage.
"""
import json
import math
import re
import threading
import time
from collections import deque
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from curl_cffi import requests as creq  # installed with yfinance
from scipy.stats import norm
from streamlit_js_eval import streamlit_js_eval

st.set_page_config(page_title="2X Option Ranker", page_icon="📈", layout="centered")

NY = ZoneInfo("America/New_York")
TTL_FETCH = 12 * 3600                 # reuse a searched ticker/chain this long unless forced (s)
TTL_RATE = 6 * 3600                   # risk-free rate refresh (s)
MAX_PER_MIN, MAX_PER_HOUR = 20, 300   # app-wide Yahoo request caps
BACKOFF = 180                         # pause (s) after Yahoo rate-limits the app
RATE_FALLBACK = 0.04
CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{}.json"  # free, no login
YOPT_SKIP = 30 * 60                   # after Yahoo options fail, go straight to Cboe this long (s)
INDEX = {"SPX", "NDX", "RUT", "VIX", "XSP", "DJX", "OEX", "XEO", "XND", "MRUT"}
SYM_RE = re.compile(r"^[A-Z0-9.\-^]{1,12}$")
LS_KEY = "oxr_saved"
# label -> (column, ascending by default, unit). Used for ranking and filters; "%" values are entered as percent.
RANK = {
    "2X Ann. (move to 2X ÷ √T)": ("ann2", True, "%"),
    "2X / HV (σ needed)": ("z2", True, "σ"),
    "% to Double (Expiry)": ("need2", True, "%"),
    "% to Breakeven (Expiry)": ("needbe", True, "%"),
    "Sell Ann. Return (Bid)": ("sell", False, "%"),
    "Moneyness (% OTM)": ("mny", True, "%"),
    "Lambda |Λ|": ("abslam", False, "x"),
    "Prob. of Breakeven (Expiry)": ("prbe", False, "%"),
    "IV / HV Ratio": ("ivhv", True, "x"),
    "Implied Volatility": ("iv", True, "%"),
    "Delta |Δ|": ("absdelta", False, ""),
    "Premium": ("p", True, "$"),
    "Ask": ("ask", True, "$"),
    "Bid": ("bid", False, "$"),
    "Strike": ("strike", True, "$"),
    "Open Interest": ("openInterest", False, ""),
    "Volume": ("volume", False, ""),
    "Volume / OI": ("voi", False, "x"),
    "Bid-Ask Spread %": ("spread", True, "%"),
}
TILE_OF = {"need2": "2x", "ann2": "ann", "z2": "z", "needbe": "be", "sell": "sell", "bid": "sell", "ivhv": "iv",
           "iv": "iv", "mny": "mny", "abslam": "lam", "absdelta": "lam", "volume": "vo", "openInterest": "vo",
           "voi": "vo"}

CSS = """<style>
.st-key-ls{position:absolute!important;width:0;height:0;overflow:hidden}
.oh{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-weight:700}
.rk{font-family:monospace;font-size:.8em;padding:1px 6px;border-radius:7px;background:rgba(20,195,142,.15);color:#14c38e}
.tk{font-family:monospace;font-size:.85em;padding:1px 6px;border-radius:7px;border:1px solid rgba(128,128,128,.4)}
.c{color:#14c38e}.p{color:#f26b7f}.cy{color:#22b8d4}
.mn{font-size:.7em;padding:1px 5px;border-radius:6px;border:1px solid rgba(128,128,128,.4);opacity:.8}
.ct{font-size:.72em;opacity:.6;font-family:monospace;text-align:right}
.tg{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px;margin:4px 0 0}
@media (max-width:330px){.tg{grid-template-columns:repeat(2,minmax(0,1fr))}}
.tl{border:1px solid rgba(128,128,128,.25);border-radius:10px;padding:2px 6px;font-family:monospace;min-width:0;line-height:1.3}
/* compact contract card: tight padding, Save button overlaid on the cost row */
[class*="st-key-cd_"]{padding:.5rem .6rem!important;gap:0!important;position:relative}
[class*="st-key-cd_"] .oh{white-space:nowrap}
[class*="st-key-cd_"] [data-testid="stMarkdownContainer"]{margin-bottom:0!important}
[class*="st-key-sv_"]{position:absolute!important;left:.6rem;top:calc(.5rem + 1.6em - 5px);width:auto!important;z-index:1}
[class*="st-key-sv_"] button{min-height:0!important;padding:0 .2rem!important;line-height:1.3}
.tl.hl{border-color:#14c38e;background:rgba(20,195,142,.08)}
.tl small{display:block;opacity:.65;font-size:.72em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tl b{display:block;font-size:.95em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.inf{font-family:monospace;font-size:.75em;opacity:.75}
/* saved-contract comparison table */
.cmp{width:100%;table-layout:fixed;border-collapse:collapse;font-family:monospace;font-size:.85em;margin:0}
.cmp th,.cmp td{padding:3px 5px;border:0;border-bottom:1px solid rgba(128,128,128,.2);text-align:right;vertical-align:top}
.cmp th:first-child,.cmp td:first-child{width:30%;text-align:left;opacity:.7}
.cmp td small,.cmp th small{display:block;opacity:.6;font-size:.8em;font-weight:400}
.cmp td.w{color:#14c38e;font-weight:700;background:rgba(20,195,142,.08)}
</style>"""


# ---------- helpers ----------
def ysym(s):
    """App ticker -> Yahoo ticker (SPX -> ^SPX, BRK.B -> BRK-B)."""
    return s if s.startswith("^") else ("^" + s if s in INDEX else s.replace(".", "-"))


def safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def today():
    """Market date (server clock is usually UTC, which rolls over at 7-8pm ET)."""
    return datetime.now(NY).date()


def user_tz():
    return safe(lambda: ZoneInfo(st.context.timezone)) or ZoneInfo("UTC")


def quote_time(ts):
    """Market time that quotes fetched at ts reflect: ts during the session, else the last 4pm ET close
    (holidays ignored)."""
    t = datetime.fromtimestamp(ts, NY)
    if t.weekday() < 5 and (9, 30) <= (t.hour, t.minute) < (16, 0):
        return t
    d = t.date() if t.weekday() < 5 and t.hour >= 16 else t.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return datetime(d.year, d.month, d.day, 16, tzinfo=NY)


def years_to(exp, at=None):
    """Time to expiry (years) from `at` (default now) to 4pm ET on expiry day."""
    end = datetime.fromisoformat(exp).replace(hour=16, tzinfo=NY)
    return max((end - (at or datetime.now(NY))).total_seconds(), 3600) / (365 * 86400)


def live_exps(exps):
    """Drop expiries already past (cached lists can be up to 12 h old)."""
    return [e for e in exps if e >= today().isoformat()]


def dte(exp):
    return (date.fromisoformat(exp) - today()).days


def default_exp(exps, min_dte):
    ok = [e for e in exps if dte(e) >= min_dte]
    return ok[0] if ok else exps[-1]


def fmt_mkt_time(ts):
    try:
        t = pd.Timestamp(ts, unit="s", tz="UTC") if isinstance(ts, (int, float)) else pd.Timestamp(ts)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return t.tz_convert(NY).strftime("%b %d %H:%M ET")
    except Exception:
        return None


def local_time(ts):
    return datetime.fromtimestamp(ts, user_tz()).strftime("%H:%M:%S")


# ---------- Yahoo gateway: shared cache + app-wide rate limit ----------
class Busy(Exception):
    pass


@st.cache_resource
def _yahoo_state():
    """One per server process, shared by all sessions."""
    return {"lock": threading.Lock(), "cache": {}, "log": deque(), "block": 0.0}


def yahoo(key, fn, ttl, cost=1, ok=lambda v: True, what="no data"):
    """Return (value, fetched_at, note). Serves fresh cache; else calls Yahoo within limits.
    Results failing ok() are never cached (Yahoo sometimes returns empty data briefly).
    When limited or the call fails, falls back to an older good cache entry if any."""
    s, now = _yahoo_state(), time.time()
    with s["lock"]:
        hit = s["cache"].get(key)
        hit = hit if hit and safe(lambda: ok(hit[1])) else None  # ignore bad entries
        if hit and now - hit[0] < ttl:
            return hit[1], hit[0], None
        log = s["log"]
        while log and now - log[0] > 3600:
            log.popleft()
        per_min = sum(1 for t in log if now - t < 60)
        if now < s["block"]:
            why = f"Yahoo asked the app to slow down; retry in {s['block'] - now:.0f}s."
        elif per_min + cost > MAX_PER_MIN or len(log) + cost > MAX_PER_HOUR:
            why = "Request limit reached; wait a minute and tap Fetch again."
        else:
            why = None
            log.extend([now] * cost)
        if why:
            if hit:
                return hit[1], hit[0], "Showing cached data. " + why
            raise Busy(why)
    try:
        val = fn()
        if not ok(val):
            raise LookupError(f"Yahoo returned {what}. If it should have options, try Force fetch in a minute.")
    except Exception as e:
        if "RateLimit" in type(e).__name__ or "Too Many" in str(e):
            with s["lock"]:
                s["block"] = time.time() + BACKOFF
            e = Busy(f"Yahoo rate-limited the app; paused for {BACKOFF // 60} min.")
        if hit:  # keep showing the last good data
            return hit[1], hit[0], f"Refresh failed ({e}) Showing data from {local_time(hit[0])}."
        raise e
    with s["lock"]:
        keep = max(TTL_FETCH, TTL_RATE)
        s["cache"] = {k: v for k, v in s["cache"].items() if now - v[0] < keep}  # prune
        s["cache"][key] = (now, val)
    return val, now, None


def _cboe(sym):
    """Cboe public delayed chain, all expiries in 1 request (fallback when Yahoo blocks options).
    Returns ({exp: (calls, puts)}, spot)."""
    s = "_" + sym.lstrip("^") if sym.lstrip("^") in INDEX else sym     # indices: _SPX
    r = creq.get(CBOE_URL.format(s), impersonate="chrome", timeout=25)
    r.raise_for_status()
    d = r.json()["data"]
    o = pd.DataFrame(d["options"])
    col = lambda *ks: pd.to_numeric(next((o[k] for k in ks if k in o), pd.Series(np.nan, index=o.index)),
                                    errors="coerce")
    cs = (o["option"] if "option" in o else o["option_symbol"]).astype(str).str.replace(" ", "")
    root = cs.str[:-15]                                    # OCC: ROOT + YYMMDD + C/P + strike*1000 (8)
    ltd = pd.to_datetime(o.get("last_trade_time"), errors="coerce")
    df = pd.DataFrame({
        "contractSymbol": cs, "strike": pd.to_numeric(cs.str[-8:], errors="coerce") / 1000,
        "bid": col("bid"), "ask": col("ask"), "lastPrice": col("last_trade_price", "last"),
        "lastTradeDate": safe(lambda: ltd.dt.tz_localize(NY, ambiguous="NaT", nonexistent="NaT"), ltd),
        "impliedVolatility": col("iv"), "openInterest": col("open_interest"), "volume": col("volume"),
        "exp": pd.to_datetime(cs.str[-15:-9], format="%y%m%d", errors="coerce").dt.strftime("%Y-%m-%d"),
        "cp": cs.str[-9]})
    df = df[df["strike"].notna() & df["exp"].notna() & ~root.str[-1:].str.isdigit()]  # drop adjusted (NVO1)
    part = lambda g, cp: g[g["cp"] == cp].drop(columns=["exp", "cp"]).sort_values("strike").reset_index(drop=True)
    chains = {e: (part(g, "C"), part(g, "P")) for e, g in df.groupby("exp")}
    return chains, num(d.get("current_price")) or num(d.get("close"))


def _yopt_ok():
    """False while Yahoo options are known to be blocked for this server."""
    return time.time() >= _yahoo_state().get("yopt_off", 0)


def _quote(sym):
    """Expirations + 1y daily history (price, 1y HV, TTM dividends): 2 Yahoo requests.
    If Yahoo returns no options list, every chain comes from Cboe in 1 extra request."""
    t = yf.Ticker(ysym(sym))
    exps = [e for e in (safe(lambda: t.options, ()) if _yopt_ok() else ()) if e >= today().isoformat()]
    h = t.history(period="1y", interval="1d", auto_adjust=True)
    md = safe(lambda: t.history_metadata) or {}
    close = h["Close"].dropna() if "Close" in h else pd.Series(dtype=float)
    price = num(safe(lambda: md["regularMarketPrice"])) or (float(close.iloc[-1]) if len(close) else None)
    chains = None
    if not exps:
        chains, cp = safe(lambda: _cboe(sym), (None, None))
        if chains:
            exps = sorted(e for e in chains if e >= today().isoformat())
            price = price or cp
            _yahoo_state()["yopt_off"] = time.time() + YOPT_SKIP  # Yahoo failed but options exist
    ret = np.log(close / close.shift()).dropna()
    div = h["Dividends"] if "Dividends" in h else pd.Series(dtype=float)
    ttm = float(div[div.index > h.index[-1] - pd.Timedelta(days=365)].sum()) if len(div) else 0.0
    # previous close: the bar before today's, or the last bar if Yahoo hasn't added today's yet
    mday = safe(lambda: pd.Timestamp(md["regularMarketTime"], unit="s", tz="UTC").tz_convert(NY).date())
    prev = None
    if len(close) > 1:
        prev = close.iloc[-1] if mday and close.index[-1].date() < mday else close.iloc[-2]
    return {
        "chains": chains, "src": "Cboe" if chains else "Yahoo",
        "name": safe(lambda: md.get("shortName") or md.get("longName")),
        "price": price,
        "chg": (price / prev - 1) * 100 if price and prev else None,
        "hv": float(ret.std() * math.sqrt(252)) if len(ret) >= 20 else None,  # 1y lookback
        "div_ttm": ttm,
        "q": math.log1p(ttm / price) if price else 0.0,  # continuous dividend yield
        "asof": fmt_mkt_time(safe(lambda: md["regularMarketTime"])),
        "exps": exps,
    }


def _chain(sym, exp):
    """(calls, puts, spot at chain time, source): Yahoo, else Cboe."""
    if _yopt_ok():
        try:
            oc = yf.Ticker(ysym(sym)).option_chain(exp)
            if len(oc.calls) + len(oc.puts):
                return oc.calls, oc.puts, num((oc.underlying or {}).get("regularMarketPrice")), "Yahoo"
        except Exception as e:
            if "RateLimit" in type(e).__name__ or "Too Many" in str(e):
                raise
    chains, cp = _cboe(sym)
    if exp not in chains:
        raise LookupError(f"no {exp} chain on Yahoo or Cboe.")
    _yahoo_state()["yopt_off"] = time.time() + YOPT_SKIP
    return *chains[exp], cp, "Cboe"


def _rate():
    """13-week T-bill yield (^IRX) as continuous rate."""
    c = yf.Ticker("^IRX").history(period="5d")["Close"].dropna()
    return math.log1p(float(c.iloc[-1]) / 100)


def fetch(sym, exp=None, keep_exp=False, force=False):
    """User-triggered fetch (callbacks only). keep_exp: use exp even for a new ticker.
    Reuses anything fetched in the last 12 h unless force."""
    ss = st.session_state
    sym = str(sym or "").upper().strip().lstrip("$")
    if not SYM_RE.match(sym):
        ss.err = "Enter a valid ticker."
        return
    ttl, t0 = (0 if force else TTL_FETCH), time.time()
    try:
        q, tq, n1 = yahoo(("q", sym), lambda: _quote(sym), ttl, cost=2,
                          ok=lambda v: bool(v["exps"]) and bool(v["price"]), what="no options list or price")
        exps = live_exps(q["exps"])
        if not exps:
            raise LookupError("no upcoming expirations.")
        D = ss.get("data")
        same = D is not None and D["sym"] == sym
        if not ((same or keep_exp) and exp in exps):
            exp = default_exp(exps, ss.f_mindte)
        if q.get("chains"):  # Cboe: every expiry came with the quote
            (calls, puts), uspot, src, tc, n2 = q["chains"][exp], None, "Cboe", tq, None
        else:
            (calls, puts, uspot, src), tc, n2 = yahoo(
                ("c", sym, exp), lambda: _chain(sym, exp), ttl, cost=1,
                ok=lambda v: len(v[0]) + len(v[1]) > 0, what="an empty option chain")
        try:
            rate = yahoo(("rate",), _rate, TTL_RATE, cost=1)[0]
        except Exception:
            rate = RATE_FALLBACK
        ss.data = dict(sym=sym, q=q, exp=exp, calls=calls, puts=puts, spot=uspot or q["price"], src=src,
                       rate=rate, fetched=min(tq, tc), tc=tc, cached=min(tq, tc) < t0, note=n1 or n2)
        ss.err, ss.f_sym, ss.f_exp = None, sym, exp
        if not same:
            ss.focus = None
        st.query_params["t"] = sym
    except Busy as e:
        ss.err = str(e)
    except Exception as e:
        ss.err = f"Couldn't load {sym}. {e}"
    if ss.err and ss.get("data"):
        ss.f_exp = ss.data["exp"]  # failed load: expiry picker back to what's shown


# ---------- pricing (Black-Scholes-Merton with dividend yield q) ----------
def bs_price(S, K, T, r, q, sig, call):
    sq = sig * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + sig ** 2 / 2) * T) / sq
    d2 = d1 - sq
    if call:
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def implied_vol(price, S, K, T, r, q, call):
    """Vectorized bisection; NaN where price is outside model bounds."""
    lo, hi = np.full(K.shape, 1e-3), np.full(K.shape, 5.0)
    with np.errstate(all="ignore"):
        ok = (price > bs_price(S, K, T, r, q, lo, call)) & (price < bs_price(S, K, T, r, q, hi, call))
        for _ in range(50):
            mid = (lo + hi) / 2
            up = bs_price(S, K, T, r, q, mid, call) < price
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.where(ok, (lo + hi) / 2, np.nan)


def quotes(df):
    """bid, ask, last (NaN if <= 0), mid, and last-only-if-traded-in-the-chain's-latest-session."""
    bid, ask = df["bid"].where(df["bid"] > 0), df["ask"].where(df["ask"] > 0)
    last = df["lastPrice"].where(df["lastPrice"] > 0)
    ltd = safe(lambda: pd.to_datetime(df["lastTradeDate"], utc=True).dt.tz_convert(NY).dt.normalize())
    fresh = last.where(ltd >= ltd.max()) if ltd is not None else last
    return bid, ask, last, (bid + ask) / 2, fresh


def own_iv(df, S0, T, r, q, call):
    """IV from mid, else a fresh last trade (stale lasts vs. today's spot give bogus IVs)."""
    _, _, _, mid, fresh = quotes(df)
    iv = implied_vol(mid.fillna(fresh).to_numpy(float), S0, df["strike"].to_numpy(float), T, r, q, call)
    return pd.Series(iv, index=df["strike"].to_numpy(float)).groupby(level=0).mean()


def smile(calls, puts, S0, T, r, q):
    """Strike -> IV taken from the OTM side (calls K >= F, puts K < F), else the other side.
    ITM quotes are wide and carry early-exercise premium, which a European model reads as extra IV."""
    ic, ip = own_iv(calls, S0, T, r, q, True), own_iv(puts, S0, T, r, q, False)
    k = ic.index.union(ip.index)
    ic, ip = ic.reindex(k), ip.reindex(k)
    F = S0 * math.exp((r - q) * T)
    return pd.Series(np.where(k >= F, ic.fillna(ip), ip.fillna(ic)), index=k)


def parity_fwd(calls, puts, S0, T, r, n=6):
    """Forward from put-call parity F = K + e^(rT)(C - P); median of the n two-sided strikes nearest spot.
    Exact for European index options; for VIX it recovers the futures price the options settle against."""
    mid = lambda d: quotes(d)[3].groupby(d["strike"]).mean()
    x = (mid(calls) - mid(puts)).dropna()
    if x.empty:
        return None
    x = x.iloc[np.argsort(np.abs(x.index.to_numpy(float) - S0))[:n]]
    F = float(np.median(x.index.to_numpy(float) + math.exp(r * T) * x.to_numpy(float)))
    return F if 0.5 < F / S0 < 2 else None


def enrich(df, sm, S0, hv, call, basis, T, r, q, fee=0.0):
    """fee: $ per contract, charged on open and on close."""
    df = df.copy()
    f = fee / 100                                          # fee per share
    bid, ask, last, mid, _ = quotes(df)
    df["p"] = {"Ask": ask, "Bid": bid, "Mid": mid, "Last": last}[basis]
    K, sg = df["strike"].to_numpy(float), 1 if call else -1
    intr = np.maximum(sg * (S0 - K), 0)
    df.loc[df["p"] < 0.95 * intr, "p"] = np.nan          # below intrinsic = stale quote
    p = df["p"].to_numpy(float)
    # breakeven & 2x level at expiry, net of open+close fees (2x: proceeds − f = 2(p + f))
    be, t2 = K + sg * (p + 2 * f), K + sg * (2 * p + 3 * f)
    t2 = np.where(t2 > 0, t2, np.nan)
    df["be"], df["t2"] = be, t2
    df["tobe"], df["to2"] = be / S0 - 1, t2 / S0 - 1
    df["needbe"], df["need2"] = sg * df["tobe"], sg * df["to2"]  # move needed in favorable direction
    with np.errstate(all="ignore"):
        df["ann2"] = sg * np.log(t2 / S0) / np.sqrt(T)     # log move to 2X, annualized like vol (÷√T)
    df["hv"] = hv
    df["z2"] = df["ann2"] / hv if hv else np.nan           # 2X move in 1y-HV sigmas
    df["itm"] = K < S0 if call else K > S0
    df["atm"] = np.abs(K / S0 - 1) <= 0.01
    df["mny"] = sg * (K / S0 - 1)                          # % OTM (negative = ITM)
    # IV from the OTM side of the smile (BSM w/ rate & q); fallback to Yahoo IV
    yiv = df["impliedVolatility"].where(df["impliedVolatility"].between(0.005, 5))
    df["iv"] = df["strike"].astype(float).map(sm).fillna(yiv)
    sig = df["iv"].to_numpy(float)
    with np.errstate(all="ignore"):
        sq = sig * np.sqrt(T)
        d1 = (np.log(S0 / K) + (r - q + sig ** 2 / 2) * T) / sq
        df["delta"] = np.exp(-q * T) * (norm.cdf(d1) - (0 if call else 1))
        df["lam"] = df["delta"] * S0 / df["p"]             # lambda (elasticity): option % move per 1% spot
        F = S0 * np.exp((r - q) * T)                       # dividend-adjusted forward
        above = lambda X: norm.cdf((np.log(F / X) - sig ** 2 * T / 2) / sq)  # P(S_T > X)
        df["prbe"] = above(be) if call else np.where(be > 0, 1 - above(be), 0.0)
        df.loc[df["p"].isna() | df["iv"].isna(), "prbe"] = np.nan
    # Sell yield if the stock is unchanged at expiry: premium (bid − f) minus intrinsic given back,
    # on capital (covered call: spot; cash-secured put: strike); simple annualized
    b = bid.to_numpy(float) - f
    cap = S0 if call else K
    with np.errstate(all="ignore"):
        df["sell"] = (b - intr) / cap / T
    df["absdelta"], df["abslam"] = df["delta"].abs(), df["lam"].abs()
    df["ivhv"] = df["iv"] / hv if hv else np.nan
    df["spread"] = (ask - bid) / mid
    df["bid"], df["ask"] = bid, ask                        # 0 quotes -> NaN for ranking/filters
    df["voi"] = df["volume"] / df["openInterest"].where(df["openInterest"] > 0)
    return df


def keys(rows, sym, exp, call):
    """Stable contract key; :g rounded strikes >6 digits, and ^SPX can list SPX & SPXW at one strike."""
    k = pd.Series([f"{sym}|{exp}|{'C' if call else 'P'}|{x:.10g}" for x in rows["strike"]], index=rows.index)
    dup = k.duplicated(keep=False)
    return k.where(~dup, k + "|" + rows["contractSymbol"].astype(str))


# ---------- formatting ----------
def fp(x, signed=True):
    return "—" if x is None or pd.isna(x) else (f"{x * 100:+.1f}%" if signed else f"{x * 100:.0f}%")


def fm(x):
    return "—" if x is None or pd.isna(x) else f"${x:,.2f}"


def fn(x):
    """Compact count: 999, 1.2k, 12k, 1.2M."""
    if x is None or pd.isna(x):
        return "—"
    for d, s in ((1e6, "M"), (1e3, "k")):
        if x >= d:
            return f"{x / d:.{0 if x >= 10 * d else 1}f}{s}"
    return f"{x:.0f}"


def nn(x, nd=4):
    """JSON-safe rounded float."""
    return None if x is None or pd.isna(x) else round(float(x), nd)


def tiles(d, hl):
    """3x3 grid: row 1 = 2X metrics, row 2 = B/E, sell yield, IV/HV, row 3 = lambda, moneyness, vol/OI.
    Missing keys (old saves) show —."""
    g = lambda k: d.get(k)
    ok = lambda x: x is not None and not pd.isna(x)
    t = lambda i, lbl, v, s: (f'<div class="tl{" hl" if hl == i else ""}"><small>{lbl}</small>'
                              f'<b>{v}</b><small>{s}</small></div>')
    m, lam, v, oi = g("mny"), g("lam"), g("volume"), g("openInterest")
    mtag = "—" if not ok(m) else "ATM" if abs(m) <= 0.01 else "ITM" if m < 0 else "OTM"
    voi = f"V/OI {v / oi:.2f}" if ok(v) and ok(oi) and oi > 0 else "V/OI —"
    return ('<div class="tg">'
            + t("2x", "% TO 2X", fp(g("to2")), "@ " + fm(g("t2")))
            + t("ann", "2X ANN", fp(g("ann2")), "÷√T, log")
            + t("z", "2X / HV", f"{g('z2'):.2f}σ" if ok(g("z2")) else "—", "HV " + fp(g("hv"), False))
            + t("be", "% TO B/E", fp(g("tobe")), "@ " + fm(g("be")))
            + t("sell", "SELL ANN", fp(g("sell"), False), "bid " + fm(g("bid")))
            + t("iv", "IV / HV", f"{g('ivhv'):.2f}x" if ok(g("ivhv")) else "—",
                f"IV {g('iv') * 100:.1f}%" if ok(g("iv")) else "IV —")
            + t("lam", "LAMBDA Λ", f"{lam:.1f}x" if ok(lam) else "—",
                f"Δ {g('delta'):.2f}" if ok(g("delta")) else "Δ —")
            + t("mny", "MONEYNESS", fp(m), mtag)
            + t("vo", "VOL / OI", f"{fn(v)}/{fn(oi)}", voi)
            + '</div>')


def compare_html(a, b):
    """Two saved contracts side by side; the better value per row (by the app's ranking direction) in green."""
    ok = lambda x: x is not None and not pd.isna(x)
    g = lambda k: lambda x: x.get(k)
    need = lambda k: lambda x: None if not ok(x.get(k)) else (1 if x["type"] == "C" else -1) * x[k]
    fx = lambda v, s, nd=2: f"{v:.{nd}f}{s}" if ok(v) else "—"
    sub = lambda s: f"<small>{s}</small>"
    pc = lambda v: f"{v * 100:.1f}%" if ok(v) else "—"  # 1 decimal so close values don't look tied
    tag = lambda m: "—" if not ok(m) else "ATM" if abs(m) <= 0.01 else "ITM" if m < 0 else "OTM"
    days = lambda x: "expired" if dte(x["exp"]) < 0 else f"{dte(x['exp'])}d"
    rows = [  # label, value compared, cell html, better: -1 lower, +1 higher, 0 no winner
        ("DTE", lambda x: dte(x["exp"]), lambda x: days(x) + sub(f"{date.fromisoformat(x['exp']):%b %d '%y}"), 0),
        ("Premium", g("p"), lambda x: fm(x.get("p")) + sub(x.get("basis", "").lower()), 0),
        ("% to 2X", need("to2"), lambda x: fp(x.get("to2")) + sub("@ " + fm(x.get("t2"))), -1),
        ("2X Ann", g("ann2"), lambda x: fp(x.get("ann2")), -1),
        ("2X / HV", g("z2"), lambda x: fx(x.get("z2"), "σ"), -1),
        ("% to B/E", need("tobe"), lambda x: fp(x.get("tobe")) + sub("@ " + fm(x.get("be"))), -1),
        ("P(B/E)", g("prbe"), lambda x: pc(x.get("prbe")), 1),
        ("Sell Ann", g("sell"), lambda x: pc(x.get("sell")) + sub("bid " + fm(x.get("bid"))), 1),
        ("IV / HV", g("ivhv"), lambda x: fx(x.get("ivhv"), "x") + sub("IV " + pc(x.get("iv"))), -1),
        ("Lambda Λ", lambda x: abs(x["lam"]) if ok(x.get("lam")) else None,
         lambda x: fx(x.get("lam"), "x", 1) + sub("Δ " + fx(x.get("delta"), "")), 1),
        ("Moneyness", g("mny"), lambda x: fp(x.get("mny")) + sub(tag(x.get("mny"))), 0),
        ("Vol / OI", g("openInterest"), lambda x: f'{fn(x.get("volume"))}/{fn(x.get("openInterest"))}', 1),
        ("Spot at save", g("spot"), lambda x: fm(x.get("spot")) + sub(f"{datetime.fromtimestamp(x['at'], user_tz()):%b %d}"), 0),
    ]
    if a["type"] == b["type"] == "P":  # two puts: seller view only; richer IV/HV is better for the seller
        by = {r[0]: r for r in rows}
        rows = [by["DTE"], by["Sell Ann"], by["Moneyness"], by["IV / HV"][:3] + (1,), by["Vol / OI"]]

    def head(x):
        C, d = x["type"] == "C", dte(x["exp"])
        when = f"{date.fromisoformat(x['exp']):%b %d '%y} · " + ("expired" if d < 0 else f"{d}d")
        return (f'<th>{x["sym"]} {fm(x["K"])} <span class="{"c" if C else "p"}">{"C" if C else "P"}</span>'
                f'{sub(when)}</th>')

    out = f'<table class="cmp"><tr><th></th>{head(a)}{head(b)}</tr>'
    for lbl, val, cell, better in rows:
        va, vb = safe(lambda: val(a)), safe(lambda: val(b))
        win = None
        if better and ok(va) and ok(vb) and va != vb:
            win = "a" if (va < vb) == (better < 0) else "b"
        out += (f'<tr><td>{lbl}</td><td class="{"w" if win == "a" else ""}">{cell(a)}</td>'
                f'<td class="{"w" if win == "b" else ""}">{cell(b)}</td></tr>')
    return out + "</table>"


def toggle_cmp(k):
    """Add/remove a saved contract from the 2-slot comparison (adding a third drops the oldest)."""
    ss = st.session_state
    cur = list(ss.get("w_cmp", []))
    if k in cur:
        cur.remove(k)
    else:
        cur = (cur + [k])[-2:]
        st.toast("Comparing 2 · see top of Saved" if len(cur) == 2 else "Pick one more to compare")
    ss.w_cmp = cur


def html(s):
    st.markdown(s.replace("$", "&#36;"), unsafe_allow_html=True)  # $ escaped so it's not LaTeX


# ---------- saved contracts (localStorage) ----------
def storage_sync():
    """Load saved list from localStorage once; afterwards mirror every change back."""
    ss = st.session_state
    with st.container(key="ls"):
        if not ss.get("saved_loaded"):
            raw = streamlit_js_eval(js_expressions=f"localStorage.getItem('{LS_KEY}') || '[]'", key="ls_get")
            if raw is not None:
                ss.saved = safe(lambda: json.loads(raw), []) or []
                ss.saved_loaded = True
        if ss.get("saved_loaded"):
            js = json.dumps(ss.saved, separators=(",", ":"))
            streamlit_js_eval(js_expressions=f"localStorage.setItem('{LS_KEY}', {json.dumps(js)})",
                              want_output=False, key="ls_set")


def toggle_save(item):
    ss = st.session_state
    if not ss.get("saved_loaded"):
        st.toast("Saved list still loading, try again")
        return
    i = next((j for j, x in enumerate(ss.saved) if x["k"] == item["k"]), None)
    if i is None:
        ss.saved.append(item)
        st.toast("Saved")
    else:
        ss.saved.pop(i)
        st.toast("Removed")


def open_saved(s):
    ss = st.session_state
    if dte(s["exp"]) < 0:
        st.toast("This contract has expired")
        return
    ss.w_type, ss.w_basis, ss.w_mny = ("Calls" if s["type"] == "C" else "Puts"), s["basis"], "All"
    D = ss.get("data")
    if not (D and D["sym"] == s["sym"] and D["exp"] == s["exp"]):
        fetch(s["sym"], s["exp"], keep_exp=True)
    ss.focus = s["k"]
    st.toast("Loaded in Screener tab")


# ---------- UI ----------
ss = st.session_state
ss.setdefault("f_sym", st.query_params.get("t", "NVDA"))
ss.setdefault("f_mindte", 180)
ss.setdefault("saved", [])
html(CSS)
storage_sync()
st.markdown("### 📈 2X Option Ranker")
tab_scr, tab_sav = st.tabs(["Screener", "Saved"])

with tab_scr:
    D = ss.get("data")
    with st.form("fetch_form", border=False):
        st.text_input("Ticker", key="f_sym")
        with st.container(horizontal=True):
            st.form_submit_button("Fetch", type="primary", width="stretch",
                                  on_click=lambda: fetch(ss.f_sym, ss.get("f_exp")))
            st.form_submit_button("Force fetch", width="stretch", help="Skip the 12 h cache and reload from Yahoo",
                                  on_click=lambda: fetch(ss.f_sym, ss.get("f_exp"), force=True))
    # view inputs live here (outside the form so changes apply instantly); Rank by + Order sit above the expiry picker
    with st.expander("Settings"):
        typ = st.radio("Option type", ["Calls", "Puts"], horizontal=True, key="w_type")
        basis = st.radio("Price basis", ["Ask", "Mid", "Bid", "Last"], horizontal=True, key="w_basis")
        mny = st.radio("Moneyness", ["All", "OTM", "ITM"], horizontal=True, key="w_mny")
        hide_nq = st.checkbox("Hide contracts with no quote", True, key="w_hide")
        ss.setdefault("w_fee", 2.0)
        fee = st.number_input("Fee per contract ($, each side)", 0.0, 100.0, step=0.5, key="w_fee")
        n = st.select_slider("Show", [20, 50, 100, "All"], value=20, key="w_n")
        st.number_input("Default min days to expiry", 0, 2000, key="f_mindte")
    # filters on any ranked value/ratio: (column, min, max) in raw units
    flt = []
    with st.expander("Filters"):
        fsel = st.multiselect("Filter on", list(RANK), key="w_fsel", placeholder="Choose values…")
        for lbl in fsel:
            c, _, u = RANK[lbl]
            k = 100 if u == "%" else 1                         # % entered as percent
            step = 0.05 if c == "absdelta" else {"$": 0.5, "x": 0.1, "σ": 0.1}.get(u, 1.0)
            unit = f" ({u})" if u else ""
            st.markdown(f"**{lbl}**")
            with st.container(horizontal=True):
                lo = st.number_input(f"Min{unit}", value=None, step=step, key=f"flt_lo_{c}")
                hi = st.number_input(f"Max{unit}", value=None, step=step, key=f"flt_hi_{c}")
            if lo is not None or hi is not None:
                flt.append((c, None if lo is None else lo / k, None if hi is None else hi / k))
        if fsel:
            st.caption("Blank = no limit. Contracts missing that value are excluded.")
    if ss.get("err"):
        st.error(ss.err)
    if not D:
        st.info("Enter a ticker and tap **Fetch**. Nothing is downloaded until you do.")
    else:
        q, S0, r = D["q"], D["spot"], D["rate"]
        T = years_to(D["exp"], quote_time(D.get("tc", D["fetched"])))  # from when quotes were taken
        # European index options (and VIX, priced off futures): take the forward from put-call parity
        Fp = parity_fwd(D["calls"], D["puts"], S0, T, r) if D["sym"].lstrip("^") in INDEX else None
        qe = r - math.log(Fp / S0) / T if Fp else q["q"]
        F = S0 * math.exp((r - qe) * T)
        st.metric(q["name"] or D["sym"], fm(S0), None if q["chg"] is None else f"{q['chg']:+.2f}%")
        qtxt = f"Carry q {qe * 100:.2f}% (put-call parity)" if Fp else \
            f"Div yield {qe * 100:.2f}% (TTM {fm(q['div_ttm'])})"
        st.caption(f"1y HV {fp(q['hv'], False) if q['hv'] else '—'} · {qtxt} · Rate {r * 100:.2f}% · "
                   f"Fwd at expiry {fm(F)}")
        age = time.time() - D["fetched"]
        cached = " · reused from cache, tap Force fetch to refresh" if D.get("cached") else ""
        st.caption(f"{D['sym']} {D['exp']} ({dte(D['exp'])} DTE) · quote {q['asof'] or '—'} · "
                   f"fetched {local_time(D['fetched'])} ({age / 60:.0f} min ago) · options via {D.get('src', 'Yahoo')}, ~15 min delayed{cached}")
        if D.get("note"):
            st.warning(D["note"])
        with st.container(horizontal=True, vertical_alignment="bottom"):
            rank = st.selectbox("Rank by", list(RANK), key="w_rank")
            col, asc_default, _ = RANK[rank]
            order = st.segmented_control("Order", ["Asc", "Desc"], default="Asc" if asc_default else "Desc",
                                         required=True, key=f"w_ord_{rank}")  # default flips with the ranked value
        # expiry picker above the contracts; changing it loads that chain (12 h cache applies)
        exps = live_exps(q["exps"])
        st.selectbox("Expiration", exps if D["exp"] in exps else [D["exp"]] + exps, key="f_exp",
                     format_func=lambda e: f"{date.fromisoformat(e):%b %d, %Y} · {dte(e)} DTE",
                     on_change=lambda: fetch(ss.data["sym"], ss.f_exp))

        call = typ == "Calls"
        sm = smile(D["calls"], D["puts"], S0, T, r, qe)
        rows = enrich(D["calls"] if call else D["puts"], sm, S0, q["hv"], call, basis, T, r, qe, fee)
        rows["key"] = keys(rows, D["sym"], D["exp"], call)
        focus = rows[rows["key"] == ss.get("focus")]
        if hide_nq:
            rows = rows[rows["p"].notna()]
        if mny != "All":
            rows = rows[rows["itm"] == (mny == "ITM")]
        for c, lo, hi in flt:  # NaN fails any set bound
            if lo is not None:
                rows = rows[rows[c] >= lo]
            if hi is not None:
                rows = rows[rows[c] <= hi]
        rows = rows.sort_values([col, "strike"], ascending=[order == "Asc", True], na_position="last")
        nf = f" · {len(flt)} filter{'s' if len(flt) > 1 else ''}" if flt else ""
        st.caption(f"{len(rows)} contracts · {basis} price{nf}")
        if rows.empty:
            st.info("No contracts. Try another expiry, loosen filters, the Last price basis "
                    "(Yahoo often shows 0 bid/ask when closed), or All.")
        saved_keys = {x["k"] for x in ss.saved}
        hl = TILE_OF.get(col)

        def show(label, r_, uid):
            d = r_._asdict()
            with st.container(border=True, key=f"cd_{uid}_{r_.key}"):
                mn = "ATM" if r_.atm else "ITM" if r_.itm else "OTM"
                cost = f"${r_.p * 100 + fee:,.0f}/ct incl. fee" if not pd.isna(r_.p) else "no quote"
                html(f'<div class="oh"><span><span class="rk">{label}</span> {fm(r_.strike)} '
                     f'<span class="{"c" if call else "p"}">{"CALL" if call else "PUT"}</span> <span class="mn">{mn}</span></span>'
                     f'<span class="cy">{fm(r_.p)} <small style="opacity:.6">{basis.lower()}</small></span></div>'
                     f'<div class="ct">{cost}</div>{tiles(d, hl)}')
                item = {"k": r_.key, "sym": D["sym"], "exp": D["exp"], "type": "C" if call else "P",
                        "K": nn(r_.strike), "basis": basis, "p": nn(r_.p), "spot": nn(S0), "to2": nn(r_.to2),
                        "t2": nn(r_.t2), "tobe": nn(r_.tobe), "be": nn(r_.be), "sell": nn(r_.sell), "bid": nn(r_.bid),
                        "prbe": nn(r_.prbe), "iv": nn(r_.iv), "ivhv": nn(r_.ivhv), "delta": nn(r_.delta),
                        "ann2": nn(r_.ann2), "z2": nn(r_.z2), "hv": nn(r_.hv), "mny": nn(r_.mny),
                        "lam": nn(r_.lam), "volume": nn(r_.volume), "openInterest": nn(r_.openInterest),
                        "fee": fee, "at": int(time.time())}
                on = r_.key in saved_keys
                st.button("★ Saved" if on else "☆ Save", key=f"sv_{uid}_{r_.key}", type="tertiary",
                          on_click=toggle_save, args=(item,))

        for r_ in focus.itertuples():
            st.caption("From Saved:")
            show("★", r_, "f")
        shown = rows if n == "All" else rows.head(n)
        for i, r_ in enumerate(shown.itertuples()):
            show(f"#{i + 1}", r_, "l")
        st.caption("With fee f per share (fee ÷ 100) paid on open and close: Calls B/E = K + P + 2f, "
                   "2x = K + 2P + 3f (net proceeds double total cost). Puts: B/E = K − P − 2f, 2x = K − 2P − 3f "
                   "(intrinsic at expiry). "
                   "2X Ann = ln(2x level / spot) ÷ √T (years), annualized like volatility so expiries compare; "
                   "2X/HV = that ÷ 1y HV = σ-moves needed. "
                   "Moneyness = % OTM (calls K/S − 1, puts 1 − K/S; negative = ITM). "
                   "Lambda Λ = Δ × spot ÷ premium (option % move per 1% move in the stock). "
                   "IV solved from mid (OTM side per strike) with Black-Scholes-Merton using the T-bill rate and "
                   "trailing dividend yield, or the parity forward for indices (European approx.). "
                   "Sell Ann = return if the stock is unchanged at expiry: (bid − f − intrinsic) ÷ spot for "
                   "calls (covered) or ÷ strike for puts (cash-secured), × 1/T years (≈ 365/DTE, simple). "
                   "T is measured from when the quotes were taken. P(B/E) = market-implied "
                   "(risk-neutral) chance of finishing past breakeven at expiry. "
                   "Prices >5% below intrinsic are treated as stale (no quote). Not investment advice.")

with tab_sav:
    sv = ss.saved
    if not ss.get("saved_loaded"):
        st.caption("Loading saved contracts…")
    elif not sv:
        st.info("Nothing saved yet. Tap ☆ Save on any contract.")
    else:
        # compare two saved contracts side by side
        by_k = {s["k"]: s for s in sv}
        lab = lambda k: (f'{by_k[k]["sym"]} {fm(by_k[k]["K"])} {by_k[k]["type"]} · '
                         f"{date.fromisoformat(by_k[k]['exp']):%b %d '%y}")
        ss.w_cmp = [k for k in ss.get("w_cmp", []) if k in by_k][-2:]  # drop removed contracts
        pick = st.multiselect("Compare two", list(by_k), format_func=lab, max_selections=2, key="w_cmp",
                              placeholder="Pick 2 saved contracts…")
        if len(pick) == 2:
            html(compare_html(by_k[pick[0]], by_k[pick[1]]))
            puts = all(by_k[k]["type"] == "P" for k in pick)
            st.caption("Values as of when each was saved. Green = better " +
                       ("for a put seller." if puts else "by the app's ranking direction."))
        elif pick:
            st.caption("Pick one more, or tap ⇄ Compare on a card.")
        sort = st.selectbox("Sort", ["2X / HV", "2X Ann.", "Recently saved", "% to Double", "Sell Ann.",
                                     "Ticker"], key="w_svsort")
        nz = lambda v: 9e9 if v is None else v  # missing values last
        key = {"2X / HV": lambda x: nz(x.get("z2")), "2X Ann.": lambda x: nz(x.get("ann2")),
               "Recently saved": lambda x: -x["at"],
               "% to Double": lambda x: nz(None if x["to2"] is None else (1 if x["type"] == "C" else -1) * x["to2"]),
               "Sell Ann.": lambda x: -(x.get("sell") or 0), "Ticker": lambda x: (x["sym"], x["exp"], x["K"])}[sort]
        st.caption(f"{len(sv)} saved · stored in this browser")
        for s in sorted(sv, key=key):
            with st.container(border=True):
                C = s["type"] == "C"
                d = dte(s["exp"])
                html(f'<div class="oh"><span><span class="tk">{s["sym"]}</span> {fm(s["K"])} '
                     f'<span class="{"c" if C else "p"}">{"CALL" if C else "PUT"}</span></span>'
                     f'<span class="cy">{fm(s["p"])} <small style="opacity:.6">{s["basis"].lower()}</small></span></div>'
                     f'<div class="inf">{date.fromisoformat(s["exp"]):%b %d, %Y} ({"expired" if d < 0 else f"{d}d"}) · '
                     f'spot at save {fm(s["spot"])} · saved {datetime.fromtimestamp(s["at"], user_tz()):%b %d}</div>'
                     f'{tiles(s, None)}')
                with st.container(horizontal=True):
                    st.button("Open", key=f"op_{s['k']}", on_click=open_saved, args=(s,), width="stretch",
                              help="Open in Screener")
                    on = s["k"] in pick
                    st.button("✓ Compare" if on else "⇄ Compare", key=f"cp_{s['k']}", width="stretch",
                              type="primary" if on else "secondary", on_click=toggle_cmp, args=(s["k"],))
                    st.button("Remove", key=f"rm_{s['k']}", on_click=toggle_save, args=(s,), width="stretch")
        if st.button("Clear all saved"):
            ss.saved = []
            st.rerun()
