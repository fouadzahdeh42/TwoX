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

VERSION = "1.6.1"                     # bump on each change
NY = ZoneInfo("America/New_York")
TTL_FETCH = 12 * 3600                 # reuse a searched ticker/chain this long unless forced (s)
TTL_RATE = 6 * 3600                   # risk-free rate refresh (s)
MAX_PER_MIN, MAX_PER_HOUR = 20, 300   # app-wide Yahoo request caps
BACKOFF = 180                         # pause (s) after Yahoo rate-limits the app
RATE_FALLBACK = 0.04
CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{}.json"  # free, no login
YOPT_SKIP = 30 * 60                   # after Yahoo options fail, go straight to Cboe this long (s)
CBOE_MIN_AGE = 5 * 60                 # never re-download a ticker from Cboe sooner, even on Force fetch (s)
CBOE_PER_MIN, CBOE_PER_HOUR = 6, 60   # app-wide Cboe request caps
CBOE_BACKOFF = 30 * 60                # pause (s) after Cboe refuses (403/429)
INDEX = {"SPX", "NDX", "RUT", "VIX", "XSP", "DJX", "OEX", "XEO", "XND", "MRUT"}
SYM_RE = re.compile(r"^[A-Z0-9.\-^]{1,12}$")
LS_KEY = "oxr_saved"
# label -> (column, ascending by default, unit). Used for ranking and filters; "%" values are entered as percent.
RANK = {
    "2X Ann. (move to 2X ÷ √T)": ("ann2", True, "%"),
    "2X / HV (σ needed)": ("z2", True, "σ"),
    "% to Double (Expiry)": ("need2", True, "%"),
    "% to Breakeven (Expiry)": ("needbe", True, "%"),
    "% to Rel. B/E (beat shares)": ("needrbe", True, "%"),
    "Sell Ann. Return (Bid)": ("sell", False, "%"),     # on budget when that switch is on
    "If Called Ann. Return (Bid)": ("called", False, "%"),  # covered calls: shares sold at the strike
    "Moneyness (% OTM)": ("mny", False, "%"),          # Desc: most OTM first
    "σ OTM (std devs)": ("sigotm", False, "σ"),
    "P(Expire Worthless)": ("pw", False, "%"),
    "Price / HV Fair": ("fair", True, "x"),
    "IV / HV20": ("ivhv20", True, "x"),
    "Skew (IV / ATM IV)": ("skew", True, "x"),
    "Theta / Day (% of price)": ("thp", True, "%"),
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
# Mode presets (flt: {RANK label: (min, max)}, % as percent). Bid price basis = sell side: credit + return on budget
MODES = {
    "Sell puts": dict(type="Puts", basis="Bid", mny="OTM", mindte=7, rank="Moneyness (% OTM)",
                      order="Desc", flt={"Bid": (0.05, None), "Sell Ann. Return (Bid)": (20.0, None)}),
    "Buy calls": dict(type="Calls", basis="Ask", mny="All", mindte=180,
                      rank="2X Ann. (move to 2X ÷ √T)", order="Asc", flt={}),
    "Covered calls": dict(type="Calls", basis="Bid", mny="OTM", mindte=7, rank="Moneyness (% OTM)",
                          order="Desc", flt={"Bid": (0.05, None), "Sell Ann. Return (Bid)": (20.0, None)}),
    "Buy puts": dict(type="Puts", basis="Ask", mny="All", mindte=180,
                     rank="2X Ann. (move to 2X ÷ √T)", order="Asc", flt={}),
}
PAYS = ["Dividends only", "Option-implied", "None (like Yahoo)"]  # payout assumption; first = default
BUDGET0 = 5000  # default budget ($) for return-on-budget
CMP_MAX = 6     # most saved contracts compared at once
TILE_OF = {"need2": "2x", "ann2": "ann", "z2": "z", "needbe": "be", "sell": "sell", "called": "called", "bid": "sell", "ivhv": "iv",
           "sigotm": "sig", "pw": "pw", "fair": "fair", "ivhv20": "iv20", "skew": "skew", "thp": "th", "prbe": "prbe",
           "spread": "spread", "needrbe": "rbe",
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
/* two tile pages side by side; swipe sideways, next page peeks in */
.tp{display:flex;gap:6px;overflow-x:auto;scroll-snap-type:x mandatory;-webkit-overflow-scrolling:touch;
    scrollbar-width:thin;margin:4px 0 0}
.tp>.tg{flex:0 0 calc(100% - 16px);scroll-snap-align:start;margin:0}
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
.cap{font-size:.875rem;opacity:.6;margin:-.25rem 0 .25rem}
[title]{cursor:help}
/* compact table: columns shrink with the page and wrap to a 2nd line when narrow, so it never scrolls sideways */
.ot{container-type:inline-size}
.tb{--c:72px;font-size:13px;line-height:1.15;font-variant-numeric:tabular-nums}.tb.sv{--c:90px}
.rw{display:grid;grid-template-columns:22px var(--c) repeat(var(--w),minmax(0,64px));align-items:center;
    padding:1px 0;border-bottom:1px solid rgba(128,128,128,.2);cursor:pointer}
.rw>:nth-child(-n+2){grid-row:span var(--wr)}
.rw>div{min-width:0;text-align:right;padding:0 1px}
.rw>div:nth-child(2){text-align:left}
.rw b,.rw small,.hd div{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rw b{font-weight:600}.rw small{font-size:.8em;opacity:.65}
.rw .hl{background:rgba(20,195,142,.14)}
.hd{font-size:.68em;opacity:.65;cursor:default}
.rw button{border:0;background:none;color:inherit;font-size:15px;line-height:1;padding:0;cursor:pointer;align-self:stretch}
.rw button small{font-size:9px}.tb button.on{color:#14c38e}
.dt{padding:3px 0 6px}.dt .tl{font-size:15px}
.dt>button{border:1px solid rgba(128,128,128,.4);border-radius:8px;background:none;color:inherit;font-size:14px;
    padding:4px 14px;margin:6px 6px 0 0;cursor:pointer}
@container (max-width:560px){.tb{--c:64px;font-size:12px}.tb.sv{--c:80px}
  .rw{grid-template-columns:22px var(--c) repeat(var(--s),minmax(0,1fr))}.rw>:nth-child(-n+2){grid-row:span var(--sr)}}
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


def settled(ts):
    """True if data fetched at ts can't have changed: market closed now and ts came >= 30 min after the
    last close (delayed quotes final). Holidays ignored (just refetches)."""
    now = datetime.now(NY)
    if now.weekday() < 5 and (9, 30) <= (now.hour, now.minute) < (16, 0):
        return False
    return ts >= (quote_time(now.timestamp()) + timedelta(minutes=30)).timestamp()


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


def mkt_ts(x):
    """Yahoo time (epoch s, or tz-aware Timestamp in yfinance >= 1.x) -> NY Timestamp."""
    t = pd.Timestamp(x, unit="s") if isinstance(x, (int, float, np.integer, np.floating)) else pd.Timestamp(x)
    return (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert(NY)


def fmt_mkt_time(ts):
    return safe(lambda: mkt_ts(ts).strftime("%b %d %H:%M ET"))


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
    r = creq.get(CBOE_URL.format(s), impersonate="chrome", timeout=25,
                 headers={"Referer": "https://www.cboe.com/", "Origin": "https://www.cboe.com"})  # as cboe.com sends
    if r.status_code != 200:  # show the start of the body (e.g. Akamai "Access Denied" = IP blocked)
        raise RuntimeError(f"HTTP {r.status_code} {' '.join(re.sub(r'<[^>]+>', ' ', r.text).split())[:90]}")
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


def _cboe_get(sym, max_age):
    """(fetched_at, chains, spot) for sym. One Cboe download serves every expiry and is reused while younger
    than max_age (never under CBOE_MIN_AGE) or while the market stays closed. App-wide caps; backoff on refusal."""
    s, now = _yahoo_state(), time.time()
    with s["lock"]:
        c = s.setdefault("cboe", {})
        hit = c.get(sym)
        if hit and (now - hit[0] < max(max_age, CBOE_MIN_AGE) or settled(hit[0])):
            return hit
        log = s.setdefault("cboe_log", deque())
        while log and now - log[0] > 3600:
            log.popleft()
        if now < s.get("cboe_block", 0):
            why = f"Cboe refused recently; paused {(s['cboe_block'] - now) / 60:.0f} more min."
        elif sum(1 for t in log if now - t < 60) >= CBOE_PER_MIN or len(log) >= CBOE_PER_HOUR:
            why = "Cboe request limit reached; wait a minute."
        else:
            why = None
            log.append(now)
    if why:
        if hit and now - hit[0] < TTL_FETCH:  # older data beats none
            return hit
        raise Busy(why)
    try:
        chains, cp = _cboe(sym)
    except Exception as e:
        if re.match(r"HTTP (403|429)", str(e)):  # refused: stop asking for a while
            with s["lock"]:
                s["cboe_block"] = time.time() + CBOE_BACKOFF
        raise
    with s["lock"]:
        s["cboe"] = {k: v for k, v in s["cboe"].items() if now - v[0] < TTL_FETCH}  # prune
        s["cboe"][sym] = (now, chains, cp)
    return now, chains, cp


def _yopt_ok():
    """False while Yahoo options are known to be blocked for this server."""
    return time.time() >= _yahoo_state().get("yopt_off", 0)


def _quote(sym, ttl=TTL_FETCH):
    """Expirations + 1y daily history (price, 1y HV, TTM dividends): 2 Yahoo requests.
    If Yahoo returns no options list, every chain comes from Cboe in 1 extra request (cached, see _cboe_get)."""
    t = yf.Ticker(ysym(sym))
    exps = [e for e in (safe(lambda: t.options, ()) if _yopt_ok() else ()) if e >= today().isoformat()]
    h = t.history(period="1y", interval="1d", auto_adjust=True)
    md = safe(lambda: t.history_metadata) or {}
    close = h["Close"].dropna() if "Close" in h else pd.Series(dtype=float)
    price = num(safe(lambda: md["regularMarketPrice"])) or (float(close.iloc[-1]) if len(close) else None)
    chains, cerr, tcb, cp = None, None, None, None
    if not exps:
        try:
            tcb, chains, cp = _cboe_get(sym, ttl)
        except Busy:
            raise
        except Exception as e:  # keep the reason for the error message
            cerr = f"{type(e).__name__}: {str(e)[:150]}"
        if chains:
            exps = sorted(e for e in chains if e >= today().isoformat())
            price = price or cp
            _yahoo_state()["yopt_off"] = time.time() + YOPT_SKIP  # Yahoo failed but options exist
    if not exps:
        raise LookupError(f"no options list (Yahoo: none returned; Cboe: {cerr or 'no chains'}).")
    if not price:
        raise LookupError("no price from Yahoo or Cboe.")
    ret = np.log(close / close.shift()).dropna()
    div = h["Dividends"] if "Dividends" in h else pd.Series(dtype=float)
    ttm = float(div[div.index > h.index[-1] - pd.Timedelta(days=365)].sum()) if len(div) else 0.0
    # previous close: the bar before today's, or the last bar if Yahoo hasn't added today's yet
    mday = safe(lambda: mkt_ts(md["regularMarketTime"]).date())
    prev = None
    if len(close) > 1:
        prev = close.iloc[-1] if mday and close.index[-1].date() < mday else close.iloc[-2]
    return {
        "chains": chains, "src": "Cboe" if chains else "Yahoo", "tc": tcb if chains else None,
        "cspot": cp,  # spot in the Cboe download (same delay as its quotes)
        "name": safe(lambda: md.get("shortName") or md.get("longName")),
        "price": price,
        "chg": (price / prev - 1) * 100 if price and prev else None,
        "hv": float(ret.std() * math.sqrt(252)) if len(ret) >= 20 else None,  # 1y lookback
        "hv20": float(ret.iloc[-20:].std() * math.sqrt(252)) if len(ret) >= 20 else None,  # last 20 sessions
        "div_ttm": ttm,
        "q": math.log1p(ttm / price) if price else 0.0,  # continuous dividend yield
        "asof": fmt_mkt_time(safe(lambda: md["regularMarketTime"])),
        "exps": exps,
    }


def _chain(sym, exp, ttl=TTL_FETCH):
    """(calls, puts, spot at chain time, source, fetched_at): Yahoo, else Cboe (cached, all expiries)."""
    if _yopt_ok():
        try:
            oc = yf.Ticker(ysym(sym)).option_chain(exp)
            if len(oc.calls) + len(oc.puts):
                return oc.calls, oc.puts, num((oc.underlying or {}).get("regularMarketPrice")), "Yahoo", time.time()
        except Exception as e:
            if "RateLimit" in type(e).__name__ or "Too Many" in str(e):
                raise
    tcb, chains, cp = _cboe_get(sym, ttl)
    if exp not in chains:
        raise LookupError(f"no {exp} chain on Yahoo or Cboe.")
    _yahoo_state()["yopt_off"] = time.time() + YOPT_SKIP
    return *chains[exp], cp, "Cboe", tcb


def _rate():
    """13-week T-bill (^IRX = bank-discount rate, 91/360) as continuous rate."""
    c = yf.Ticker("^IRX").history(period="5d")["Close"].dropna()
    return -math.log(1 - float(c.iloc[-1]) / 100 * 91 / 360) * 365 / 91


def load_data(sym, exp=None, force=False, mindte=180, force_chain=None):
    """Quote + chain for sym via the cached, rate-limited gateway (12 h reuse unless force).
    force_chain (default = force) refetches just the chain. Uses exp if it is still listed,
    else the first expiry with >= mindte days. Returns the data dict."""
    ttl, t0 = (0 if force else TTL_FETCH), time.time()
    ttl_c = 0 if (force if force_chain is None else force_chain) else TTL_FETCH
    q, tq, n1 = yahoo(("q", sym), lambda: _quote(sym, ttl), ttl, cost=2,
                      ok=lambda v: bool(v["exps"]) and bool(v["price"]), what="no options list or price")
    exps = live_exps(q["exps"])
    if not exps:
        raise LookupError("no upcoming expirations.")
    if exp not in exps:
        exp = default_exp(exps, mindte)
    if q.get("chains"):  # Cboe: every expiry came with the quote
        (calls, puts), uspot, src, tc, n2 = q["chains"][exp], q.get("cspot"), "Cboe", q.get("tc") or tq, None
    else:  # tc = when the chain itself was downloaded (a Cboe download can be reused)
        (calls, puts, uspot, src, tc), _, n2 = yahoo(
            ("c", sym, exp), lambda: _chain(sym, exp, ttl_c), ttl_c, cost=1,
            ok=lambda v: len(v[0]) + len(v[1]) > 0, what="an empty option chain")
    try:
        rate = yahoo(("rate",), _rate, TTL_RATE, cost=1)[0]
    except Exception:
        rate = RATE_FALLBACK
    # spot taken with the chain, so it matches the quotes; both after the same close -> official close
    spot = q["price"] if quote_time(tq) == quote_time(tc) else uspot or q["price"]
    return dict(sym=sym, q=q, exp=exp, calls=calls, puts=puts, spot=spot, src=src,
                rate=rate, fetched=min(tq, tc), tc=tc, cached=min(tq, tc) < t0, note=n1 or n2)


def fetch(sym, exp=None, keep_exp=False, force=False):
    """User-triggered fetch (callbacks only). keep_exp: use exp even for a new ticker."""
    ss = st.session_state
    sym = str(sym or "").upper().strip().lstrip("$")
    if not SYM_RE.match(sym):
        ss.err = "Enter a valid ticker."
        return
    try:
        D = ss.get("data")
        same = D is not None and D["sym"] == sym
        ss.data = load_data(sym, exp if (same or keep_exp) else None, force, ss.f_mindte)
        ss.err, ss.f_sym, ss.f_exp = None, sym, ss.data["exp"]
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


def early_ex(S, K, T, r, q, sig, call, n=60):
    """Early-exercise premium ($): American - European price on one binomial tree (vectorized over K, sig)."""
    dt, sg, m = T / n, 1 if call else -1, lambda i: np.arange(-i, i + 1, 2)[:, None]  # m: net up-moves
    with np.errstate(all="ignore"):
        u = np.exp(sig * np.sqrt(dt))
        p, disc = np.clip((np.exp((r - q) * dt) - 1 / u) / (u - 1 / u), 0, 1), np.exp(-r * dt)
        eu = am = np.maximum(sg * (S * u ** m(n) - K), 0)
        for i in range(n - 1, -1, -1):
            eu = disc * (p * eu[1:] + (1 - p) * eu[:-1])
            am = np.maximum(disc * (p * am[1:] + (1 - p) * am[:-1]), sg * (S * u ** m(i) - K))
    return (am - eu)[0]


def own_iv(df, S0, T, r, q, call, american=False):
    """Strike -> iv (from mid, else a fresh last trade: stale lasts give bogus IVs) and err (± from the bid-ask).
    american: take the early-exercise premium out of the quotes first (matters for ITM)."""
    bid, ask, _, mid, fresh = quotes(df)
    K, ee = df["strike"].to_numpy(float), 0.0
    vol = lambda x: implied_vol(x.to_numpy(float) - ee, S0, K, T, r, q, call)
    iv = vol(mid.fillna(fresh))
    for _ in range(4 if american else 0):                         # premium depends on IV: iterate
        ee = early_ex(S0, K, T, r, q, iv, call)
        iv = vol(mid.fillna(fresh))
    hi, lo = vol(ask), vol(bid)
    lo = np.where(np.isnan(lo) & bid.notna().to_numpy(), 0, lo)   # bid below model value: IV could be ~0
    return pd.DataFrame({"iv": iv, "err": (hi - lo) / 2}, index=K).groupby(level=0).mean()


def smile(calls, puts, S0, T, r, q, side=None, wide=False, own=None):
    """Strike -> iv, err from the OTM side (calls K >= F, puts K < F), else the other side.
    ITM quotes are wide and carry early-exercise premium, which a European model reads as extra IV.
    side "C"/"P": each contract's own quotes only. wide: err = the wider of the call's and put's margins.
    own "C"/"P" (American options): ITM strikes of this type switch to their own quotes, net of early-exercise
    premium, where the OTM side's IV misprices them by more than 1/4 of their bid-ask."""
    c, p = own_iv(calls, S0, T, r, q, True), own_iv(puts, S0, T, r, q, False)
    if side:
        return c if side == "C" else p
    k = c.index.union(p.index)
    c, p = c.reindex(k), p.reindex(k)
    F = S0 * math.exp((r - q) * T)
    use_c = np.where(k >= F, c["iv"].notna(), p["iv"].isna())
    d = pd.DataFrame({x: np.where(use_c, c[x], p[x]) for x in ("iv", "err")}, index=k)
    if wide:
        d["err"] = pd.concat([c["err"], p["err"]], axis=1).max(axis=1, skipna=False)
    if own:
        call = own == "C"
        x = (calls if call else puts)
        x = x[x["strike"].astype(float).isin(k[use_c != call])]   # strikes using the other type's IV
        bid, ask, _, mid, _ = quotes(x)
        K = x["strike"].to_numpy(float)
        iv = d["iv"].reindex(K).to_numpy(float)
        val = bs_price(S0, K, T, r, q, iv, call) + early_ex(S0, K, T, r, q, iv, call)
        x = x[(mid - val).abs() > (ask - bid) / 4]
        if len(x):
            d.update(own_iv(x, S0, T, r, q, call, american=True).dropna(subset=["iv"]))
    return d


def parity_fwd(calls, puts, S0, T, r, n=6):
    """(F, ±error) from put-call parity F = K + e^(rT)(C - P); median of the n two-sided strikes nearest spot.
    Exact for European index options; for VIX it recovers the futures price the options settle against."""
    def side(d):
        bid, ask, _, mid, _ = quotes(d)
        return pd.DataFrame({"m": mid, "h": (ask - bid) / 2}).groupby(d["strike"]).mean()
    c, p = side(calls), side(puts)
    x = pd.DataFrame({"m": c["m"] - p["m"], "h": c["h"] + p["h"]}).dropna()
    if x.empty:
        return None, None
    x = x.iloc[np.argsort(np.abs(x.index.to_numpy(float) - S0))[:n]]
    F = float(np.median(x.index.to_numpy(float) + math.exp(r * T) * x["m"].to_numpy(float)))
    return (F, float(x["h"].median()) / math.sqrt(len(x))) if 0.5 < F / S0 < 2 else (None, None)


def enrich(df, sm, S0, hv, call, basis, T, r, q, fee=0.0, budget=0, onb=True, hv20=None, qd=None):
    """fee: $ per contract, charged on open and on close. budget: $ for whole-contract return on budget.
    onb: Sell Ann on the budget (True) or per contract (False). qd: dividend yield shares earn (Rel B/E), default q."""
    df = df.copy()
    f = fee / 100                                          # fee per share
    bid, ask, last, mid, _ = quotes(df)
    df["p"] = {"Ask": ask, "Bid": bid, "Mid": mid, "Last": last}[basis]
    K, sg = df["strike"].to_numpy(float), 1 if call else -1
    intr = np.maximum(sg * (S0 - K), 0)
    df.loc[df["p"] < 0.95 * intr, "p"] = np.nan          # below intrinsic = stale quote
    p = df["p"].to_numpy(float)
    # breakeven & 2x level at expiry, net of open+close fees (2x: proceeds − f = 2(p + f))
    # Bid basis = seller: fees shrink the credit, so B/E is where credit − 2f is used up
    be, t2 = K + sg * (p + (-2 if basis == "Bid" else 2) * f), K + sg * (2 * p + 3 * f)
    t2 = np.where(t2 > 0, t2, np.nan)
    df["be"], df["t2"] = be, t2
    df["tobe"], df["to2"] = be / S0 - 1, t2 / S0 - 1
    df["needbe"], df["need2"] = sg * df["tobe"], sg * df["to2"]  # move needed in favorable direction
    # relative B/E: option P&L = same $ in shares (puts: short); c = cost/share, g = dividend growth
    # sg(S−K) − f − c = sg·(c/S0)(g·S − S0)  →  S = (K + sg(f + c) − c) / (1 − c·g/S0)
    c, g = p + f, math.exp((q if qd is None else qd) * T)
    with np.errstate(all="ignore"):
        rbe = (K + sg * (f + c) - c) / (1 - c * g / S0)
    rbe = np.where((c * g < S0) & (rbe > 0), rbe, np.nan)  # cost ≥ spot: never beats shares
    df["rbe"], df["torbe"] = rbe, rbe / S0 - 1
    df["needrbe"] = sg * df["torbe"]
    with np.errstate(all="ignore"):
        df["ann2"] = sg * np.log(t2 / S0) / np.sqrt(T)     # log move to 2X, annualized like vol (÷√T)
    df["hv"] = hv
    df["z2"] = df["ann2"] / hv if hv else np.nan           # 2X move in 1y-HV sigmas
    df["itm"] = K < S0 if call else K > S0
    df["atm"] = np.abs(K / S0 - 1) <= 0.01
    df["mny"] = sg * (K / S0 - 1)                          # % OTM (negative = ITM)
    # IV from smile(): OTM side, or own quotes where that misprices the contract; fallback to Yahoo IV
    yiv = df["impliedVolatility"].where(df["impliedVolatility"].between(0.005, 5))
    df["iv"] = df["strike"].astype(float).map(sm["iv"]).fillna(yiv)
    df["iverr"] = df["strike"].astype(float).map(sm["err"])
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
        df["sell_ct"] = (b - intr) / cap / T                # per contract
    # On budget: n = budget // (100 × capital) whole contracts;
    # (n × (100 × bid − fee) − n × 100 × intrinsic) ÷ budget ÷ T  — idle cash earns 0
    unit = 100 * cap
    n = np.floor(budget / unit) if budget else np.zeros(len(df))
    df["nct"], df["unit"] = n, unit
    df["idle"] = budget - n * unit if budget else np.nan
    # If called: shares sold at the strike = premium + (strike − spot), on spot; calls only
    df["called_ct"] = (b + K - S0) / S0 / T if call else np.nan
    # share of the budget at work; a covered call the budget can't cover stays per contract (shares already owned)
    w = np.where(n > 0, n * unit / (budget or 1), 1.0 if call else np.nan) if onb else 1.0
    df["sell"], df["called"] = df["sell_ct"] * w, df["called_ct"] * w
    # --- how expensive / seller gauges ---
    with np.errstate(all="ignore"):
        fair = bs_price(S0, K, T, r, q, hv, call) if hv else np.full(len(K), np.nan)  # BSM price at 1y HV
        df["fairhv"] = fair
        df["fair"] = np.where(fair >= 0.01, df["p"] / fair, np.nan)                 # premium ÷ HV-fair value
        df["sigotm"] = sg * np.log(K / S0) / sq            # std devs out of the money (IV-based)
        pK = above(K)                                      # P(S_T > K), risk-neutral
        df["pw"] = 1 - pK if call else pK                  # P(expires worthless)
        nd1, d2 = norm.pdf(d1), d1 - sq
        th = -S0 * np.exp(-q * T) * nd1 * sig / (2 * np.sqrt(T))
        th = (th - r * K * np.exp(-r * T) * norm.cdf(d2) + q * S0 * np.exp(-q * T) * norm.cdf(d1) if call else
              th + r * K * np.exp(-r * T) * norm.cdf(-d2) - q * S0 * np.exp(-q * T) * norm.cdf(-d1))
        df["theta"] = th / 365                             # $/share per calendar day
        df["thp"] = df["theta"] / df["p"]                  # as % of premium
        df["hv20"] = hv20
        df["ivhv20"] = df["iv"] / hv20 if hv20 else np.nan
        sv = sm["iv"].dropna().sort_index()
        atm = float(np.interp(F, sv.index.to_numpy(float), sv.to_numpy(float))) if len(sv) else np.nan
        df["skew"] = df["iv"] / atm                        # this strike's IV ÷ ATM IV
        df["emove"] = S0 * atm * np.sqrt(T)                # ±1σ expected move to expiry ($)
        df["emovep"] = atm * np.sqrt(T)
    df["absdelta"], df["abslam"] = df["delta"].abs(), df["lam"].abs()
    df["ivhv"] = df["iv"] / hv if hv else np.nan
    df["spread"] = (ask - bid) / mid
    df["bid"], df["ask"] = bid, ask                        # 0 quotes -> NaN for ranking/filters
    df["voi"] = df["volume"] / df["openInterest"].where(df["openInterest"] > 0)
    return df


def keys(rows, sym, exp, call):
    """Stable contract key; :g rounded strikes >6 digits, and ^SPX can list SPX & SPXW at one strike."""
    k = pd.Series([f"{sym}|{exp}|{'C' if call else 'P'}|{x:.10g}" for x in rows["strike"]], index=rows.index,
                  dtype=str)  # str even when empty (pandas 3: object + str raises)
    dup = k.duplicated(keep=False)
    return k.where(~dup, k + "|" + rows["contractSymbol"].astype(str))


def analyze(D, call, basis, fee, budget, onb, pay=PAYS[0]):
    """Enriched calls or puts for a loaded chain (same math everywhere).
    Returns rows, T, parity fwd (if used), carry q, option-implied carry (if it contradicts dividends)."""
    q, S0, r, idx = D["q"], D["spot"], D["rate"], D["sym"].lstrip("^") in INDEX
    T = years_to(D["exp"], quote_time(D.get("tc", D["fetched"])))  # from when quotes were taken
    df = D["calls"] if call else D["puts"]
    side, qe, qi = None, q["q"], None
    # Forward priced in by the options (put-call parity). Indices always use it (European; VIX is priced off futures)
    Fp, e = parity_fwd(D["calls"], D["puts"], S0, T, r)
    if Fp:
        gap = Fp - S0 * math.exp((r - q["q"]) * T)            # < 0: options price in more than trailing dividends
        if idx or abs(gap) > e + 0.25 * S0 * (math.exp(r * T) - 1):  # beyond quote noise + early exercise
            qi = r - math.log(Fp / S0) / T
    # carry can't be below real dividends, so an implied payout under the trailing one = one-off dividend: use implied
    qd = qi if qi is not None and (idx or gap > 0) else q["q"]
    if idx or pay != PAYS[2]:
        qe = qi if qi is not None and pay == PAYS[1] else qd
        if qi is not None and qe != qi:                       # calls and puts disagree: use each one's own quotes
            side, df = "C" if call else "P", df.assign(impliedVolatility=np.nan)  # no Yahoo IV (ignores dividends)
    else:
        qe, side = 0.0, "C" if call else "P"
    sm = smile(D["calls"], D["puts"], S0, T, r, qe, side, qi is not None and not idx,
               None if idx else "C" if call else "P")
    rows = enrich(df, sm, S0, q["hv"], call, basis, T, r, qe, fee, budget, onb, q.get("hv20"), qd)
    rows["key"] = keys(rows, D["sym"], D["exp"], call)
    return rows, T, Fp if qe == qi else None, qe, qi


SAVE_COLS = ["p", "to2", "t2", "tobe", "be", "torbe", "rbe", "sell", "bid", "ask", "prbe", "iv", "ivhv", "delta", "ann2", "z2", "hv",
             "mny", "lam", "volume", "openInterest", "sell_ct", "called_ct", "sigotm", "pw", "fair", "fairhv", "theta", "thp",
             "hv20", "ivhv20", "skew", "spread", "emove", "emovep", "iverr"]


def contract_item(r_, D, call, basis, fee):
    """The record stored for a saved contract (numbers as of now)."""
    return {"k": r_.key, "sym": D["sym"], "exp": D["exp"], "type": "C" if call else "P", "K": nn(r_.strike),
            "basis": basis, "spot": nn(D["spot"]), "fee": fee, "at": int(time.time()),
            **{c: nn(getattr(r_, c)) for c in SAVE_COLS}}


# ---------- formatting ----------
def fp(x, signed=True):
    return "—" if x is None or pd.isna(x) else (f"{x * 100:+.1f}%" if signed else f"{x * 100:.0f}%")


def fm(x):
    return "—" if x is None or pd.isna(x) else f"${x:,.2f}"


def fk(x):
    """Strike without trailing zeros: $180, $182.5."""
    return fm(x).rstrip("0").rstrip(".") if nn(x) is not None else "—"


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


from html import escape as hesc

# hover explanations (tile id -> text); compare-table labels map onto the same ids
TIPS = {
    "2x": "Move the stock needs by expiry for the option to be worth 2x what you paid, after fees. @ = stock price needed.",
    "ann": "Move to 2X as a log return, annualized like volatility (divided by the square root of years) so different expiries compare. Lower = easier.",
    "z": "Move to 2X measured in the stock's 1-year volatility (sigma). Lower = more reachable.",
    "be": "Move the stock needs by expiry to break even, after fees. "
          "On the Bid (sell) basis: where the seller starts losing. @ = break-even price.",
    "rbe": "Relative breakeven (stock-replacement hurdle): move the stock needs by expiry for the option to "
           "beat putting the same money in shares (puts: shorting them), after fees and dividends. "
           "B/E is where profit is $0; this is where the leverage starts to pay. @ = stock price needed.",
    "sell": "Annualized return from selling at the bid if the stock is unchanged at expiry, after the fee and any intrinsic value given back. On budget: whole contracts your budget covers, idle cash earns nothing.",
    "called": "Covered call: annualized return if your shares are called away (sold at the strike): premium after the fee "
              "+ strike - stock price, on the stock price. Dividends not included.",
    "iv": "Implied volatility / 1-year historical volatility. Above 1 = priced for bigger swings than the stock has shown. "
          "~ and ± = the bid-ask is too wide to pin the IV down.",
    "lam": "Leverage: % change in the option for a 1% move in the stock (delta x spot / price).",
    "mny": "% out of the money (calls: strike above the stock; puts: below). Negative = in the money.",
    "vo": "Today's volume / open interest. Higher = more liquid; V/OI = today's activity vs open positions.",
    "sig": "Standard deviations between the stock and the strike, using this strike's IV and the time left. Higher = safer for a seller.",
    "pw": "Market-implied (risk-neutral) chance the option expires out of the money, i.e. worthless.",
    "fair": "Price / Black-Scholes value at the stock's 1-year historical volatility. Above 1 = rich (good to sell), below 1 = cheap (good to buy). fair = that value.",
    "th": "Daily time decay as % of the price (Black-Scholes theta / 365). Negative = value lost per day, which a seller earns.",
    "iv20": "Implied volatility / volatility of the last 20 trading days. More relevant for short-dated options.",
    "skew": "This strike's IV / at-the-money IV. Above 1 = this strike is priced richer than at-the-money ones.",
    "prbe": "Market-implied chance the stock finishes past the break-even at expiry.",
    "spread": "(ask - bid) / mid. Lower = cheaper to get in and out.",
    "emove": "Plus/minus one standard-deviation move by expiry implied by at-the-money IV (spot x IV x square root of years).",
    "dte": "Days to expiry.",
    "prem": "Price the numbers were calculated from (the saved price basis).",
    "ask": "Ask: what you pay to buy.", "bid": "Bid: what you receive when selling.",
    "nct": "Whole contracts the budget can secure (100 x strike each).",
    "idle": "Budget left unused after selling the most whole contracts. Red = most wasted.",
    "net": "Total collected: contracts x (100 x bid - fee).",
    "onb": "Annualized return on the whole budget (whole contracts, fees, idle cash earns nothing).",
    "spot": "Stock price when saved or last updated.",
}
CMP_TIP = {"DTE": "dte", "Premium": "prem", "Ask": "ask", "Bid": "bid", "% to 2X": "2x", "2X Ann": "ann",
           "2X / HV": "z", "% to B/E": "be", "Rel B/E": "rbe", "P(B/E)": "prbe", "Sell Ann": "sell", "If called": "called", "IV / HV": "iv",
           "vs HV fair": "fair", "IV / HV20": "iv20", "Skew": "skew", "σ OTM": "sig", "P(worthless)": "pw",
           "Theta/day": "th", "Spread": "spread", "Lambda Λ": "lam", "Moneyness": "mny", "Vol / OI": "vo",
           "Contracts": "nct", "Idle cash": "idle", "Net premium": "net", "Spot at save": "spot"}
tip = lambda k: f' title="{hesc(TIPS.get(k, ""), quote=True)}"' if k in TIPS else ""


# tile pages (3x3 each): buy side vs sell side (price basis Bid)
PAGES = {"buy": (["2x", "ann", "z", "be", "rbe", "iv", "lam", "mny", "vo"],
                 ["sig", "pw", "fair", "th", "iv20", "skew", "prbe", "spread", "emove"]),
         "sell": (["sig", "pw", "fair", "be", "sell", "iv", "th", "mny", "vo"],
                  ["2x", "ann", "z", "lam", "iv20", "skew", "prbe", "spread", "emove"]),
         "cc": (["sig", "pw", "fair", "be", "sell", "called", "th", "mny", "vo"],   # covered calls
                ["2x", "ann", "iv", "lam", "iv20", "skew", "prbe", "spread", "emove"])}
page_of = lambda call, basis: "buy" if basis != "Bid" else "cc" if call else "sell"


def tile_vals(d):
    """{tile id: (label, value, sub)}. Missing keys (old saves) show —."""
    g = d.get
    ok = lambda x: x is not None and not pd.isna(x)
    fx = lambda v, suf, nd=2: f"{v:.{nd}f}{suf}" if ok(v) else "—"
    p1 = lambda v: f"{v * 100:.1f}%" if ok(v) else "—"
    m, v, oi, th = g("mny"), g("volume"), g("openInterest"), g("theta")
    iv, err = g("iv"), g("iverr")
    # bid-ask too wide to pin the IV down, or no two-sided quote (IV from a last trade); old saves have no iverr
    rough = ok(iv) and (err > 0.15 * iv if ok(err) else "iverr" in d)
    fr = lambda x: ("~" if rough and ok(x) else "") + fx(x, "x")
    ivs = f"IV {iv * 100:.0f}±{err * 100:.0f}%" if rough and ok(err) else "IV " + p1(iv)
    return {
        "2x": ("% TO 2X", fp(g("to2")), "@ " + fm(g("t2"))),
        "ann": ("2X ANN", fp(g("ann2")), "÷√T, log"),
        "z": ("2X / HV", fx(g("z2"), "σ"), "HV " + fp(g("hv"), False)),
        "be": ("% TO B/E", fp(g("tobe")), "@ " + fm(g("be"))),
        "rbe": ("REL B/E", fp(g("torbe")), "@ " + fm(g("rbe"))),
        "sell": ("SELL ANN", fp(g("sell"), False), g("sell_tag") or "bid " + fm(g("bid"))),
        "called": ("IF CALLED", fp(g("called"), False), g("sell_tag") or "annualized"),
        "iv": ("IV / HV", fr(g("ivhv")), ivs),
        "lam": ("LAMBDA Λ", fx(g("lam"), "x", 1), "Δ " + fx(g("delta"), "")),
        "mny": ("MONEYNESS", fp(m), "—" if not ok(m) else "ATM" if abs(m) <= 0.01 else "ITM" if m < 0 else "OTM"),
        "vo": ("VOL / OI", f"{fn(v)}/{fn(oi)}", f"V/OI {v / oi:.2f}" if ok(v) and ok(oi) and oi > 0 else "V/OI —"),
        "sig": ("σ OTM", fx(g("sigotm"), "σ", 1), "std devs"),
        "pw": ("P(WORTHLESS)", fp(g("pw"), False), "at expiry"),
        "fair": ("VS HV FAIR", fx(g("fair"), "x"), "fair " + fm(g("fairhv"))),
        "th": ("THETA/DAY", fp(g("thp")), (("−" if th < 0 else "+") + f"${abs(th):.2f}/d") if ok(th) else "—"),
        "iv20": ("IV / HV20", fr(g("ivhv20")), "HV20 " + fp(g("hv20"), False)),
        "skew": ("SKEW", fr(g("skew")), "IV ÷ ATM IV"),
        "prbe": ("P(B/E)", fp(g("prbe"), False), "risk-neutral"),
        "spread": ("SPREAD", p1(g("spread")), "bid-ask"),
        "emove": ("EXP MOVE", "±" + fm(g("emove")), "±" + p1(g("emovep"))),
    }


def tiles(d, hl, side="buy"):
    """Two swipeable 3x3 pages in the space of one (next page peeks at the right edge).
    The page holding the ranked value comes first."""
    T_ = tile_vals(d)
    t = lambda i: (f'<div class="tl{" hl" if hl == i else ""}"{tip(i)}><small>{T_[i][0]}</small>'
                   f'<b>{T_[i][1]}</b><small>{T_[i][2]}</small></div>')
    pages = PAGES.get(side, PAGES["buy"])
    if hl in pages[1]:
        pages = pages[::-1]
    return '<div class="tp">' + "".join('<div class="tg">' + "".join(t(i) for i in pg) + "</div>" for pg in pages) + "</div>"


# ---------- compact table ----------
# table columns for the picker (id -> name); contract + moneyness always show
COLS = {"ask": "Ask", "bid": "Bid", "ann": "2X Ann", "rbe": "Rel B/E", "iv": "IV / HV", "iv20": "IV / HV20",
        "skew": "Skew", "fair": "vs HV fair", "z": "2X / HV", "vo": "Vol / OI", "price": "Price (basis)",
        "2x": "% to 2X", "be": "% to B/E", "prbe": "P(B/E)", "sell": "Sell Ann", "called": "If called", "sig": "σ OTM", "pw": "P(worthless)",
        "th": "Theta / day", "lam": "Lambda Λ", "spread": "Spread", "emove": "Exp move"}
COLS0 = list(COLS)[:10]      # default columns
COLS_CC = ["sell", "called"] + [c for c in COLS0 if c not in ("ann", "rbe")]  # default for covered calls
PER_LINE = (11, 5)           # value columns per line: wide page, phone
TABLE = st.components.v2.component("opt_table", html='<div class="ot"></div>', isolate_styles=False, js="""
export default function({data, parentElement, setTriggerValue}) {
  const el = parentElement.querySelector('.ot');
  const open = el._open ??= new Set();                      // expanded rows survive reruns
  el.innerHTML = data;
  const sync = () => el.querySelectorAll('.dt').forEach(d => d.hidden = !open.has(d.dataset.k));
  sync();
  el.onclick = e => {
    const b = e.target.closest('[data-act]');
    if (b) return setTriggerValue('tap', {act: b.dataset.act, k: b.dataset.k});  // buttons -> Python
    const k = e.target.closest('.rw[data-k]')?.dataset.k;
    if (!k) return;
    open.has(k) ? open.delete(k) : open.add(k);             // row -> show/hide its tiles
    sync();
  };
}""")


def act_btn(act, k, txt, on=False):
    return f'<button data-act="{act}" data-k="{hesc(k, quote=True)}"{" class=on" if on else ""}>{txt}</button>'


def table_cells(d):
    """tile_vals plus ask/bid/price, with sub-lines short enough for the table."""
    g, V = d.get, tile_vals(d)
    ok = lambda x: x is not None and not pd.isna(x)
    usd = lambda x, f: f"${x * 100 + f:,.0f}".replace("$-", "−$") if ok(x) else "—"    # $ per contract after the opening fee
    fee, sub = g("fee") or 0, lambda i, t: V.update({i: (*V[i][:2], t)})
    ask = g("ask", g("p") if g("basis") == "Ask" else None)       # old saves have no ask
    V["ask"], V["bid"] = ("ASK", fm(ask), usd(ask, fee)), ("BID", fm(g("bid")), usd(g("bid"), -fee))
    V["price"] = ("PRICE", fm(g("p")), (g("basis") or "").lower())
    V["vo"] = ("VOL / OI", V["vo"][2].replace("V/OI ", ""), V["vo"][1])   # ratio over volume/OI
    V["pw"] = ("P(OTM)", *V["pw"][1:])
    sub("ann", V["2x"][2])                                        # 2X stock price
    sub("sig", "P " + V["pw"][1])
    sub("fair", fm(g("fairhv")))
    sub("prbe", "past B/E")
    sub("skew", f"ATM {g('iv') / g('skew') * 100:.1f}%" if ok(g("iv")) and ok(g("skew")) else "—")
    return V


def table_html(rows, hl, cols, cls=""):
    """Two-line rows sized to the page, never wider. rows: (key, values, button, contract (big, small), detail html).
    cols: picked column ids; the ranked value is added in front if it isn't one of them."""
    cols = list(cols) or COLS0
    if hl and hl != "mny" and hl not in cols:              # moneyness is already under the strike
        cols = [hl] + cols
    cut = lambda t: re.sub(r"(\$[\d,]*,\d{3})\.\d+", r"\1", t)  # $1,234.56 -> $1,234
    cell = lambda big, small, on: f'<div{" class=hl" if on else ""}><b>{cut(big)}</b><small>{cut(small)}</small></div>'
    out = ""
    for k, d, btn, con, det in rows:
        V, k = table_cells(d), hesc(k, quote=True)
        out += (f'<div class="rw" data-k="{k}">{btn}{cell(*con, hl == "mny")}'
                + "".join(cell(*V[c][1:], c == hl) for c in cols)
                + f'</div><div class="dt" data-k="{k}" hidden>{det}</div>')
    lbl = table_cells({})
    head = "".join(f'<div{tip({"price": "prem"}.get(c, c))}>{lbl[c][0]}</div>' for c in cols)
    (w, wr), (n, nr) = ((min(len(cols), m), -(-len(cols) // m)) for m in PER_LINE)  # columns, lines
    return (f'<div class="tb {cls}" style="--w:{w};--wr:{wr};--s:{n};--sr:{nr}">'
            f'<div class="rw hd"><div></div><div>CONTRACT</div>{head}</div>{out}</div>')


def n_ct(x, budget):
    """Whole contracts of a saved item the budget covers (puts: strike, calls: spot)."""
    cap = 100 * ((x.get("K") if x["type"] == "P" else x.get("spot")) or 0)
    return int(budget // cap) if budget and cap > 0 else 0


def sell_view(x, budget, onb, col="sell"):
    """A saved contract's Sell Ann (or col="called"): per contract, or on the given budget (whole contracts, idle
    cash earns 0). A covered call the budget can't cover stays per contract."""
    pc = x.get(col + "_ct", x.get("sell") if col == "sell" else None)  # old saves stored per-contract as 'sell'
    n = n_ct(x, budget)
    if not onb or pc is None or pd.isna(pc) or (x["type"] == "C" and not n):
        return pc
    return pc * n * 100 * (x["K"] if x["type"] == "P" else x["spot"]) / budget if n else None


def compare_html(xs, budget=None, onb=True, budget_rows=False):
    """Saved contracts side by side (2+ columns, scrolls sideways past 3); best value per row (by the app's
    ranking direction) in green. budget ($, all puts): whole contracts, idle cash (most idle in red), fees,
    return on the full budget."""
    ok = lambda x: x is not None and not pd.isna(x)
    if any(x["type"] == "C" and not n_ct(x, budget) for x in xs):
        onb = False  # a call doesn't fit the budget: compare all per contract
    g = lambda k: lambda x: x.get(k)
    need = lambda k: lambda x: None if not ok(x.get(k)) else (1 if x["type"] == "C" else -1) * x[k]
    fx = lambda v, s, nd=2: f"{v:.{nd}f}{s}" if ok(v) else "—"
    sub = lambda s: f"<small>{s}</small>"
    pc = lambda v: f"{v * 100:.1f}%" if ok(v) else "—"  # 1 decimal so close values don't look tied
    tag = lambda m: "—" if not ok(m) else "ATM" if abs(m) <= 0.01 else "ITM" if m < 0 else "OTM"
    days = lambda x: "expired" if dte(x["exp"]) < 0 else f"{dte(x['exp'])}d"
    ask = lambda x: x.get("ask") if "ask" in x else (x.get("p") if x.get("basis") == "Ask" else None)  # old saves
    rows = [  # label, value compared, cell html, better: -1 lower, +1 higher, 0 no winner
        ("DTE", lambda x: dte(x["exp"]), lambda x: days(x) + sub(f"{date.fromisoformat(x['exp']):%b %d '%y}"), 0),
        ("Premium", g("p"), lambda x: fm(x.get("p")) + sub(x.get("basis", "").lower()), 0),
        ("Ask", ask, lambda x: fm(ask(x)), 0),
        ("Bid", g("bid"), lambda x: fm(x.get("bid")), 0),
        ("% to 2X", need("to2"), lambda x: fp(x.get("to2")) + sub("@ " + fm(x.get("t2"))), -1),
        ("2X Ann", g("ann2"), lambda x: fp(x.get("ann2")), -1),
        ("2X / HV", g("z2"), lambda x: fx(x.get("z2"), "σ"), -1),
        ("% to B/E", need("tobe"), lambda x: fp(x.get("tobe")) + sub("@ " + fm(x.get("be"))), -1),
        ("Rel B/E", need("torbe"), lambda x: fp(x.get("torbe")) + sub("@ " + fm(x.get("rbe"))), -1),
        ("P(B/E)", g("prbe"), lambda x: pc(x.get("prbe")), 1),
        ("Sell Ann", lambda x: sell_view(x, budget, onb), lambda x: pc(sell_view(x, budget, onb)) + sub(
            f"on ${budget:,.0f}" if onb and budget else "per contract"), 1),
        ("If called", lambda x: sell_view(x, budget, onb, "called"),
         lambda x: pc(sell_view(x, budget, onb, "called")) + sub("annualized"), 1),
        ("IV / HV", g("ivhv"), lambda x: fx(x.get("ivhv"), "x") + sub("IV " + pc(x.get("iv"))), -1),
        ("vs HV fair", g("fair"), lambda x: fx(x.get("fair"), "x") + sub("fair " + fm(x.get("fairhv"))), -1),
        ("IV / HV20", g("ivhv20"), lambda x: fx(x.get("ivhv20"), "x") + sub("HV20 " + fp(x.get("hv20"), False)), -1),
        ("Skew", g("skew"), lambda x: fx(x.get("skew"), "x"), 0),
        ("σ OTM", g("sigotm"), lambda x: fx(x.get("sigotm"), "σ", 1), 0),
        ("P(worthless)", g("pw"), lambda x: pc(x.get("pw")), 0),
        ("Theta/day", g("thp"), lambda x: pc(x.get("thp")), 1),
        ("Spread", g("spread"), lambda x: pc(x.get("spread")), -1),
        ("Lambda Λ", lambda x: abs(x["lam"]) if ok(x.get("lam")) else None,
         lambda x: fx(x.get("lam"), "x", 1) + sub("Δ " + fx(x.get("delta"), "")), 1),
        ("Moneyness", g("mny"), lambda x: fp(x.get("mny")) + sub(tag(x.get("mny"))), 0),
        ("Vol / OI", g("openInterest"), lambda x: f'{fn(x.get("volume"))}/{fn(x.get("openInterest"))}', 1),
        ("Spot at save", g("spot"), lambda x: fm(x.get("spot")) + sub(f"{datetime.fromtimestamp(x['at'], user_tz()):%b %d}"), 0),
    ]
    if all(x["type"] == "P" for x in xs):  # puts: seller view only; richer IV/HV is better for the seller
        by = {r[0]: r for r in rows}
        rows = [by["DTE"], by["Bid"], by["Sell Ann"]]
        if budget and budget_rows:  # whole contracts: n = budget // (100 K); fee is per contract
            n = lambda x: int(budget // (100 * x["K"])) if ok(x.get("K")) and x["K"] > 0 else 0
            used = lambda x: n(x) * 100 * x["K"]
            fee = lambda x: n(x) * (x.get("fee") or 0)
            net = lambda x: n(x) * 100 * x["bid"] - fee(x) if ok(x.get("bid")) and n(x) else None
            rows += [
                ("Contracts", n, lambda x: f"{n(x)}" + sub(f"× ${100 * x['K']:,.0f}") if n(x)
                 else "0" + sub(f"needs ${100 * x['K']:,.0f}"), 0),
                ("Idle cash", lambda x: budget - used(x), lambda x: f"${budget - used(x):,.0f}" + sub(
                    f"{(budget - used(x)) / budget:.0%}"), "red_high"),
                ("Net premium", net, lambda x: fm(net(x)) + sub(f"fees {fm(fee(x))}"), 0),
            ]
            if not onb:  # Sell Ann above is per contract: add the budget view too
                rows += [(f"On ${budget:,.0f}", lambda x: sell_view(x, budget, True),
                          lambda x: pc(sell_view(x, budget, True)) + sub("ann. on budget"), 1)]
        seller = lambda l, d: by[l][:3] + (d,)  # direction as a seller sees it
        rows += [by["Moneyness"], seller("IV / HV", 1), seller("vs HV fair", 1), seller("IV / HV20", 1),
                 seller("Skew", 1), seller("σ OTM", 1), seller("P(worthless)", 1), seller("Theta/day", -1),
                 by["Spread"], by["Vol / OI"]]

    def head(x):  # date and days left are in the DTE row
        C = x["type"] == "C"
        return f'<th>{x["sym"]} {fm(x["K"])} <span class="{"c" if C else "p"}">{"C" if C else "P"}</span></th>'

    out = (f'<div class="cmpw"><table class="cmp" style="min-width:{84 + 88 * len(xs)}px">'
           f'<tr><th></th>{"".join(head(x) for x in xs)}</tr>')
    for lbl, val, cell, better in rows:
        vs = [safe(lambda: val(x)) for x in xs]
        good = [v for v in vs if ok(v)]
        cls = [""] * len(xs)
        if better and len(good) > 1 and len(set(good)) > 1:  # mark only when values differ
            if better == "red_high":                          # worst (highest) in red
                cls = ["l" if ok(v) and v == max(good) else "" for v in vs]
            else:                                             # best in green
                t = max(good) if better > 0 else min(good)
                cls = ["w" if ok(v) and v == t else "" for v in vs]
        tt = tip(CMP_TIP.get(lbl, "onb" if lbl.startswith("On ") else ""))
        out += (f'<tr{tt}><td>{lbl}</td>' + "".join(f'<td class="{c}">{cell(x)}</td>' for c, x in zip(cls, xs))
                + "</tr>")
    return out + "</table></div>"


def toggle_cmp(k):
    """Add/remove a saved contract from the comparison (up to CMP_MAX; adding more drops the oldest)."""
    ss = st.session_state
    cur = list(ss.get("w_cmp", []))
    if k in cur:
        cur.remove(k)
    else:
        cur = (cur + [k])[-CMP_MAX:]
        st.toast(f"Comparing {len(cur)} · see top of Saved" if len(cur) > 1 else "Pick one more to compare")
    ss.w_cmp = cur


def run_update(keys_):
    """Force-fetch each ticker (quote once per ticker, chain per expiry), then recompute its saved contracts
    with the current fee and each contract's own price basis. Returns (updated, skipped notes)."""
    ss = st.session_state
    groups = {}
    for x in ss.saved:
        if x["k"] in keys_:
            groups.setdefault((x["sym"], x["exp"]), []).append(x)
    bar = st.progress(0.0, text="Updating saved contracts…")
    done, skipped, fresh = 0, [], set()
    for i, ((sym, exp), items) in enumerate(groups.items()):
        bar.progress(i / len(groups), text=f"Updating {sym} {exp} ({i + 1}/{len(groups)})…")
        if dte(exp) < 0:
            skipped.append(f"{sym} {exp}: expired")
            continue
        try:
            D = load_data(sym, exp, force=sym not in fresh, force_chain=True)  # live prices
            fresh.add(sym)
        except Busy as e:  # rate-limited: stop instead of hammering Yahoo
            skipped.append(f"{sym} and later: {e}")
            break
        except Exception as e:
            skipped.append(f"{sym} {exp}: {e}")
            continue
        if D["exp"] != exp:
            skipped.append(f"{sym} {exp}: no longer listed")
            continue
        if D.get("note"):  # Yahoo refused the refresh and cached data was used
            skipped.append(f"{sym} {exp}: {D['note']}")
        cur = ss.get("data")
        if cur and cur["sym"] == sym and cur["exp"] == exp:
            ss.data = D  # Screener shows this ticker: refresh it too
        enriched = {}
        for x in items:
            call, b = x["type"] == "C", x.get("basis", "Ask")
            if (call, b) not in enriched:
                enriched[call, b] = analyze(D, call, b, ss.w_fee, ss.budget, ss.w_onb, ss.w_pay)[0]
            rows = enriched[call, b]
            m = rows[rows["key"] == x["k"]]
            if m.empty:
                skipped.append(f"{sym} {x['K']:g}{x['type']}: not in the chain")
                continue
            j = next(j for j, y in enumerate(ss.saved) if y["k"] == x["k"])
            ss.saved[j] = contract_item(next(m.itertuples()), D, call, b, ss.w_fee)
            done += 1
    bar.progress(1.0, text="Done")
    return done, skipped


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


def save_contract(item):
    """Save a contract, or refresh the stored numbers if it's already saved (keeps its place in the list)."""
    ss = st.session_state
    if not ss.get("saved_loaded"):
        st.toast("Saved list still loading, try again")
        return
    i = next((j for j, x in enumerate(ss.saved) if x["k"] == item["k"]), None)
    if i is None:
        ss.saved.append(item)
        st.toast("Saved")
    else:
        ss.saved[i] = item
        st.toast("Saved numbers updated")


def remove_saved(k):
    ss = st.session_state
    ss.saved = [x for x in ss.saved if x["k"] != k]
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


def mode_matches(name):
    """True while the current settings still equal the mode's preset."""
    ss, m = st.session_state, MODES[name]
    if (ss.get("w_type"), ss.get("w_basis"), ss.get("w_mny"), ss.get("f_mindte"), ss.get("w_rank")) != \
            (m["type"], m["basis"], m["mny"], m["mindte"], m["rank"]):
        return False
    if ss.get(f"w_ord_{m['rank']}") != m["order"] or list(ss.get("w_fsel") or []) != list(m["flt"]):
        return False
    return all(ss.get(f"flt_lo_{RANK[l][0]}") == lo and ss.get(f"flt_hi_{RANK[l][0]}") == hi
               for l, (lo, hi) in m["flt"].items())


def apply_mode():
    """Load the selected mode's preset into the widgets; reload at its default expiry if a ticker is shown."""
    ss = st.session_state
    if ss.w_mode not in MODES:  # Custom: keep current settings
        return
    m = MODES[ss.w_mode]
    ss.w_type, ss.w_basis, ss.w_mny, ss.f_mindte, ss.w_rank = m["type"], m["basis"], m["mny"], m["mindte"], m["rank"]
    ss[f"w_ord_{m['rank']}"] = m["order"]
    ss.w_fsel = list(m["flt"])
    for lbl, (lo, hi) in m["flt"].items():
        c = RANK[lbl][0]
        ss[f"flt_lo_{c}"], ss[f"flt_hi_{c}"] = lo, hi
    D = ss.get("data")
    if D and live_exps(D["q"]["exps"]):  # 12 h cache applies
        fetch(D["sym"], default_exp(live_exps(D["q"]["exps"]), m["mindte"]))


def sync_budget(src):
    """Budget is editable in Settings and in the Saved comparison; keep both in step."""
    ss = st.session_state
    ss.budget = ss[src]
    ss.w_budget_s = ss.w_budget_c = ss.budget


def clear_all_cache():
    """Drop the app's 12 h data cache and Yahoo-options skip, and yfinance's saved Yahoo login (memory + disk).
    Shared by everyone using this server. Keeps the request-rate log so limits still hold."""
    s = _yahoo_state()
    with s["lock"]:
        s["cache"].clear()
        s.get("cboe", {}).clear()  # Cboe caps and backoff still hold
        s["yopt_off"] = 0
    st.cache_data.clear()

    def reset_yf_login():
        from yfinance.data import YfData
        yf.cache.get_cookie_cache().store("curlCffi", None)   # saved cookie on disk
        y = YfData()
        y._crumb = y._cookie = None                             # in-memory login
        safe(lambda: y._session.cookies.clear())
        return True
    ok = safe(reset_yf_login, False)
    st.toast("Cache cleared" + ("" if ok else " (yfinance login not reset)"))


# ---------- UI ----------
ss = st.session_state
if "w_mode" not in ss:  # first visit: Sell puts preset
    ss.w_mode = next(iter(MODES))
    apply_mode()
ss.setdefault("budget", BUDGET0)
ss.setdefault("w_onb", True)
if ss.get("w_rank") not in RANK:  # a ranking option removed in an update
    ss.w_rank = next(iter(RANK))
if "w_fsel" in ss:
    ss.w_fsel = [l for l in ss.w_fsel if l in RANK]
ss.setdefault("w_budget_s", ss.budget)
ss.setdefault("w_budget_c", ss.budget)
ss.setdefault("f_sym", st.query_params.get("t", "NVDA"))
ss.setdefault("f_mindte", 180)
ss.setdefault("saved", [])
ss.setdefault("w_cols", COLS0)
ss.setdefault("w_pay", PAYS[0])
ss.runs = ss.get("runs", 0) + 1
if ss.runs <= 3:  # page load reruns itself once (localStorage); re-send values or widgets can reset to 0 / first option
    for k in [k for k in ss if str(k).startswith(("w_", "f_", "flt_")) and k not in ("w_hide", "w_n")]:
        ss[k] = ss[k]
html(CSS)
storage_sync()
html(f'### 📈 2X Option Ranker <small style="opacity:.5;font-weight:400">v{VERSION}</small>')
tbl = st.toggle("Compact table", key="w_tbl", help="Cards ↔ table. In the table, tap a row for all its values.")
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
    if ss.w_mode in MODES and not mode_matches(ss.w_mode):
        ss.w_mode = "Custom"  # a preset setting was changed by hand
    st.selectbox("Mode", list(MODES) + ["Custom"], key="w_mode", on_change=apply_mode,
                 help="Loads a preset (type, price, moneyness, min DTE, ranking, filters). Changing any of those "
                      "switches to Custom; pick the mode again to restore it.")
    # view inputs live here (outside the form so changes apply instantly); Rank by + Order sit above the expiry picker
    with st.expander("Settings"):
        typ = st.radio("Option type", ["Calls", "Puts"], horizontal=True, key="w_type")
        basis = st.radio("Price basis", ["Ask", "Mid", "Bid", "Last"], horizontal=True, key="w_basis")
        side = page_of(typ == "Calls", basis)  # sell side: credit + return on budget on each card
        mny = st.radio("Moneyness", ["All", "OTM", "ITM"], horizontal=True, key="w_mny")
        hide_nq = st.checkbox("Hide contracts with no quote", True, key="w_hide")
        ss.setdefault("w_fee", 2.0)
        fee = st.number_input("Fee per contract ($, each side)", 0.0, 100.0, step=0.5, key="w_fee")
        n = st.select_slider("Show", [20, 50, 100, "All"], value=20, key="w_n")
        st.number_input("Default min days to expiry", 0, 2000, key="f_mindte")
        budget = st.number_input("Budget ($)", 0, 100_000_000, step=500, key="w_budget_s", on_change=sync_budget,
                                 args=("w_budget_s",), help="Whole contracts it secures → return on the full budget")
        onb = st.toggle("Sell Ann on budget", key="w_onb",
                        help="On: annual return on the whole budget (whole contracts, fees, idle cash). "
                             "Off, or a covered call the budget can't cover: per contract.")
        pay = st.radio("Payout assumption", PAYS, horizontal=True, key="w_pay",
                       help="Yearly payout used for IV, Skew, vs HV fair, Δ and probabilities. Dividends only: past 12 "
                            "months (if options imply less, e.g. after a one-off dividend, theirs is used). "
                            "Option-implied: dividends + borrow cost from call vs put prices. None: 0%, close to "
                            "Yahoo's IV. Indices always use option-implied. Tap Update in Saved after changing it.")
        st.multiselect("Compact table columns", list(COLS), key="w_cols", format_func=COLS.get,
                       help="Shown in the order you pick them. Contract always shows; empty = default columns. "
                            "With the defaults, covered calls show Sell Ann and If called instead of 2X Ann and Rel B/E.")
        st.button("🧹 Clear all cache", on_click=clear_all_cache, width="stretch",
                  help="Forget all cached Yahoo/Cboe data and Yahoo's saved login, for everyone on this server")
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
        call = typ == "Calls"
        rows, T, Fp, qe, qi = analyze(D, call, basis, fee, budget, onb, pay)
        F = S0 * math.exp((r - qe) * T)
        st.metric(q["name"] or D["sym"], fm(S0),
                  None if q["chg"] is None else f"{((1 + q['chg'] / 100) * S0 / q['price'] - 1) * 100:+.2f}%")
        idx = D["sym"].lstrip("^") in INDEX
        if Fp:
            qtxt = f"Carry q {qe * 100:.2f}% (option-implied" + ("" if idx else f"; trailing div {q['q'] * 100:.1f}%") + ")"
        elif pay == PAYS[2]:
            qtxt = "Payout ignored (like Yahoo)"
        else:
            qtxt = f"Div yield {qe * 100:.2f}% (TTM {fm(q['div_ttm'])})" + (
                f" · options imply {qi * 100:.1f}%" if qi is not None else "")
        sp = lambda txt, t: f'<span title="{hesc(t, quote=True)}">{txt}</span>'
        html('<div class="cap">' + " · ".join([
            sp(f"1y HV {fp(q['hv'], False) if q['hv'] else '—'}", "Historical volatility: annualized swings of daily "
               "closes over the last year (20 days: " + (fp(q.get("hv20"), False) if q.get("hv20") else "—") + ")"),
            sp(qtxt, "Option-implied = dividends + borrow cost priced in by the options (put-call parity). Div yield = "
               "trailing 12-month dividends / price. Choose in Settings → Payout assumption"),
            sp(f"Rate {r * 100:.2f}%", "Risk-free rate: 13-week T-bill yield"),
            sp(f"Fwd at expiry {fm(F)}", "Forward price at expiry: spot grown at rate minus dividend yield")]) + "</div>")
        age = time.time() - D["fetched"]
        cached = "" if not D.get("cached") else (
            " · reused from cache (Cboe refreshes ≥5 min apart, not while market closed)" if D.get("src") == "Cboe"
            else " · reused from cache, tap Force fetch to refresh")
        st.caption(f"{D['sym']} {D['exp']} ({dte(D['exp'])} DTE) · quote {q['asof'] or '—'} · "
                   f"fetched {local_time(D['fetched'])} ({age / 60:.0f} min ago) · options via {D.get('src', 'Yahoo')}, ~15 min delayed{cached}")
        if D.get("note"):
            st.warning(D["note"])
        with st.container(horizontal=True, vertical_alignment="bottom"):
            rank = st.selectbox("Rank by", list(RANK), key="w_rank")
            col, asc_default, _ = RANK[rank]
            ss.setdefault(f"w_ord_{rank}", "Asc" if asc_default else "Desc")  # default flips with the ranked value
            order = st.segmented_control("Order", ["Asc", "Desc"], required=True, key=f"w_ord_{rank}")
        # expiry picker above the contracts; changing it loads that chain (12 h cache applies)
        exps = live_exps(q["exps"])
        st.selectbox("Expiration", exps if D["exp"] in exps else [D["exp"]] + exps, key="f_exp",
                     format_func=lambda e: f"{date.fromisoformat(e):%b %d, %Y} · {dte(e)} DTE",
                     on_change=lambda: fetch(ss.data["sym"], ss.f_exp))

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
        fits = lambda r_: onb and (r_.nct > 0 or not call)  # shown on budget (else per contract)
        bk = f"${budget / 1000:g}k" if budget >= 1000 else f"${budget:,.0f}"

        def show(label, r_, uid):
            d = r_._asdict()
            d["sell_tag"] = f"on {bk}" if fits(r_) else "per contract"
            with st.container(border=True, key=f"cd_{uid}_{r_.key}"):
                mn = "ATM" if r_.atm else "ITM" if r_.itm else "OTM"
                ct_tip = ("Credit per contract after the fee · whole contracts your budget covers · cash left idle"
                          if side != "buy" else "Cost per contract including the opening fee")
                if side != "buy":  # credit at bid after fee · whole contracts on the budget · idle cash
                    fit = (f"{r_.nct:.0f}ct · idle ${r_.idle:,.0f}" if r_.nct > 0 else f"needs ${r_.unit:,.0f}")
                    cost = f"+${r_.bid * 100 - fee:,.0f}/ct · {fit}" if not pd.isna(r_.bid) else "no bid"
                else:
                    cost = f"${r_.p * 100 + fee:,.0f}/ct incl. fee" if not pd.isna(r_.p) else "no quote"
                html(f'<div class="oh"><span><span class="rk" title="Place in the current ranking">{label}</span> {fm(r_.strike)} '
                     f'<span class="{"c" if call else "p"}">{"CALL" if call else "PUT"}</span> <span class="mn" title="{TIPS["mny"]}">{mn}</span></span>'
                     f'<span class="cy" title="Option price per share on the {basis.lower()} basis (x 100 per contract)">'
                     f'{fm(r_.p)} <small style="opacity:.6">{basis.lower()}</small></span></div>'
                     f'<div class="ct" title="{ct_tip}">{cost}</div>{tiles(d, hl, side)}')
                item = contract_item(r_, D, call, basis, fee)
                on = r_.key in saved_keys
                st.button("★ Update" if on else "☆ Save", key=f"sv_{uid}_{r_.key}", type="tertiary",
                          on_click=save_contract, args=(item,))  # no help=: its tooltip wrapper collapses the overlay

        for r_ in focus.itertuples():
            st.caption("From Saved:")
            show("★", r_, "f")
        shown = rows if n == "All" else rows.head(n)
        if tbl and len(shown):
            def trow(i, r_):
                d = dict(r_._asdict(), fee=fee, basis=basis, sell_tag=f"on {bk}" if fits(r_) else "per contract")
                det = tiles(d, hl, side)
                d["sell_tag"] = f"{r_.nct:.0f}ct" if fits(r_) else "per ct"
                on = r_.key in saved_keys
                return (r_.key, d, act_btn("save", r_.key, f'{"★" if on else "☆"}<small>{i}</small>', on),
                        (f'{fk(r_.strike)} <span class="{"c" if call else "p"}">{"C" if call else "P"}</span>',
                         f'{abs(r_.mny) * 100:.1f}% {"ITM" if r_.itm else "OTM"}'), det)

            def tap_scr():  # ☆ tapped
                r_ = next(rows[rows["key"] == ss.tbl_scr.tap["k"]].itertuples(), None)
                if r_:
                    save_contract(contract_item(r_, D, call, basis, fee))

            TABLE(data=table_html([trow(i, r_) for i, r_ in enumerate(shown.itertuples(), 1)],
                                  {"ask": "ask", "bid": "bid", "strike": "mny",
                                   "p": {"Ask": "ask", "Bid": "bid"}.get(basis, "price")}.get(col, hl),
                                  COLS_CC if side == "cc" and (ss.w_cols or COLS0) == COLS0 else ss.w_cols),
                  key="tbl_scr", on_tap_change=tap_scr)
            st.caption("Tap a row for all values, ☆ to save. Under Ask/Bid: $ per contract after the fee. "
                       "Pick columns in Settings.")
        else:
            for i, r_ in enumerate(shown.itertuples()):
                show(f"#{i + 1}", r_, "l")
        st.caption("With fee f per share (fee ÷ 100) paid on open and close: Calls B/E = K + P + 2f, "
                   "2x = K + 2P + 3f (net proceeds double total cost). Puts: B/E = K − P − 2f, 2x = K − 2P − 3f "
                   "(intrinsic at expiry). Bid basis = seller: B/E = K + P − 2f calls, K − P + 2f puts. "
                   "Rel B/E (stock-replacement hurdle) = price where the option's P&L equals the same money in "
                   "shares (puts: short), c = P + f, g = e^(qT) for dividends: calls (K + f) ÷ (1 − c·g/S), "
                   "puts (K − f − 2c) ÷ (1 − c·g/S). "
                   "2X Ann = ln(2x level / spot) ÷ √T (years), annualized like volatility so expiries compare; "
                   "2X/HV = that ÷ 1y HV = σ-moves needed. "
                   "Moneyness = % OTM (calls K/S − 1, puts 1 − K/S; negative = ITM). "
                   "Lambda Λ = Δ × spot ÷ premium (option % move per 1% move in the stock). "
                   "IV solved from mid (OTM side per strike) with Black-Scholes-Merton using the T-bill rate and "
                   "payout set in Settings (European approx.; option-implied forward for indices). If calls and puts disagree with "
                   "that payout or with each other at a strike, the contract's IV comes from its own quotes. ~ / ± = bid-ask too wide for a firm IV. "
                   "Sell Ann = return if the stock is unchanged at expiry: (bid − f − intrinsic) ÷ spot for "
                   "calls (covered) or ÷ strike for puts (cash-secured), × 1/T years (≈ 365/DTE, simple). "
                   "Sell Ann on budget (switch in Settings): n = budget ÷ (100 × strike for puts, 100 × spot for covered "
                   "calls), rounded down; (n × (100 × bid − fee) − n × 100 × intrinsic) ÷ budget × 1/T; idle cash earns 0. "
                   "Off, or if the budget can't cover 100 shares for a covered call = per contract. "
                   "If called = covered call with the shares sold at the strike: (bid − f + strike − spot) ÷ spot × 1/T; "
                   "dividends not included. Card line (bid price): credit/ct · contracts · idle cash. "
                   "Swipe tiles sideways for a second page. σ OTM = ln(K/S) ÷ (IV√T) toward OTM. "
                   "P(worthless) = risk-neutral chance it expires OTM. vs HV fair = price ÷ BSM price at 1y HV. "
                   "IV/HV20 uses the last 20 sessions. Skew = strike IV ÷ ATM IV. Theta/day = BSM theta ÷ 365 as % of "
                   "price. Exp move = ±spot × ATM IV × √T. "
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
        if ss.get("upd_req"):  # ↻ Update tapped: refresh now, then redraw
            ss.upd_note = run_update(ss.pop("upd_req"))
            st.rerun()
        if ss.get("upd_note"):
            n_ok, notes = ss.pop("upd_note")
            (st.warning if notes else st.success)(f"Updated {n_ok} contract{'s' if n_ok != 1 else ''}"
                                                   + (". Skipped: " + "; ".join(notes) if notes else "."))
        # compare saved contracts side by side
        by_k = {s["k"]: s for s in sv}
        lab = lambda k: (f'{by_k[k]["sym"]} {fm(by_k[k]["K"])} {by_k[k]["type"]} · '
                         f"{date.fromisoformat(by_k[k]['exp']):%b %d '%y}")
        ss.w_cmp = [k for k in ss.get("w_cmp", []) if k in by_k][-CMP_MAX:]  # drop removed contracts
        pick = st.multiselect(f"Compare (2–{CMP_MAX})", list(by_k), format_func=lab, max_selections=CMP_MAX,
                              key="w_cmp", placeholder="Pick saved contracts…")
        targets = pick or list(by_k)
        st.button(f"↻ Update {'selected' if pick else 'all'} ({len(targets)})", width="stretch",
                  on_click=lambda t=tuple(targets): ss.__setitem__("upd_req", list(t)),
                  help="Force-fetches each ticker for live prices (one at a time), then refreshes price, DTE "
                       "and every number on these cards.")
        if len(pick) >= 2:
            puts = all(by_k[k]["type"] == "P" for k in pick)
            budget = None
            if puts:
                budget = st.number_input("Budget to secure puts ($)", 0, 100_000_000, step=500, key="w_budget_c",
                                         on_change=sync_budget, args=("w_budget_c",),
                                         help="Same as Settings budget. Whole contracts: count, fees, idle cash")
            html(compare_html([by_k[k] for k in pick], ss.budget, ss.w_onb, budget_rows=puts))
            st.caption("Values as of when each was saved (tap ★ Update on a card to refresh). Green = best " +
                       ("for a put seller, red = most idle cash." if puts else "by the app's ranking direction.") +
                       (" Swipe the table sideways." if len(pick) > 3 else ""))
        elif pick:
            st.caption("Pick one more, or tap ⇄ Compare on a card.")
        sort = st.selectbox("Sort", ["2X / HV", "2X Ann.", "Recently saved", "% to Double", "Sell Ann.",
                                     "Ticker"], key="w_svsort")
        nz = lambda v: 9e9 if v is None else v  # missing values last
        key = {"2X / HV": lambda x: nz(x.get("z2")), "2X Ann.": lambda x: nz(x.get("ann2")),
               "Recently saved": lambda x: -x["at"],
               "% to Double": lambda x: nz(None if x["to2"] is None else (1 if x["type"] == "C" else -1) * x["to2"]),
               "Sell Ann.": lambda x: -(sell_view(x, ss.budget, ss.w_onb) or 0), "Ticker": lambda x: (x["sym"], x["exp"], x["K"])}[sort]
        st.caption(f"{len(sv)} saved · stored in this browser")
        onbud = lambda s: ss.w_onb and (s["type"] == "P" or n_ct(s, ss.budget) > 0)  # else per contract
        sview = lambda s: dict(s, sell=sell_view(s, ss.budget, ss.w_onb),
                               called=sell_view(s, ss.budget, ss.w_onb, "called"),
                               sell_tag=f"on ${ss.budget:,.0f}" if onbud(s) else "per contract")
        if tbl:
            def srow(s):
                d, k, e = sview(s), s["k"], date.fromisoformat(s["exp"])
                det = tiles(d, None, page_of(s["type"] == "C", s.get("basis"))) + act_btn("open", k, "Open") + \
                    act_btn("rm", k, "Remove")
                d["sell_tag"] = "on $" + fn(ss.budget) if onbud(s) else "per ct"
                return (k, d, act_btn("cmp", k, "✓" if k in pick else "⇄", k in pick),
                        (f'{hesc(s["sym"])} {fk(s["K"])} <span class="{s["type"].lower()}">{s["type"]}</span>',
                         f"{e:%b %d '%y} · " + ("exp" if dte(s["exp"]) < 0 else f'{dte(s["exp"])}d')), det)

            def tap_sav():
                t = ss.tbl_sav.tap
                s = next((x for x in ss.saved if x["k"] == t["k"]), None)
                if s:
                    {"open": lambda: open_saved(s), "rm": lambda: remove_saved(s["k"]),
                     "cmp": lambda: toggle_cmp(s["k"])}[t["act"]]()

            shl = {"2X / HV": "z", "2X Ann.": "ann", "% to Double": "2x", "Sell Ann.": "sell"}.get(sort)
            TABLE(data=table_html([srow(s) for s in sorted(sv, key=key)], shl, ss.w_cols, "sv"),
                  key="tbl_sav", on_tap_change=tap_sav)
            st.caption("Tap a row for all values, Open and Remove. ⇄ adds it to the comparison. "
                       "Pick columns in Screener → Settings.")
        for s in [] if tbl else sorted(sv, key=key):
            with st.container(border=True):
                C = s["type"] == "C"
                d = dte(s["exp"])
                html(f'<div class="oh"><span><span class="tk">{s["sym"]}</span> {fm(s["K"])} '
                     f'<span class="{"c" if C else "p"}">{"CALL" if C else "PUT"}</span></span>'
                     f'<span class="cy">{fm(s["p"])} <small style="opacity:.6">{s["basis"].lower()}</small></span></div>'
                     f'<div class="inf">{date.fromisoformat(s["exp"]):%b %d, %Y} ({"expired" if d < 0 else f"{d}d"}) · '
                     f'spot at save {fm(s["spot"])} · saved {datetime.fromtimestamp(s["at"], user_tz()):%b %d}</div>'
                     + tiles(sview(s), None, page_of(C, s.get("basis"))))
                with st.container(horizontal=True):
                    st.button("Open", key=f"op_{s['k']}", on_click=open_saved, args=(s,), width="stretch",
                              help="Open in Screener")
                    on = s["k"] in pick
                    st.button("✓ Compare" if on else "⇄ Compare", key=f"cp_{s['k']}", width="stretch",
                              type="primary" if on else "secondary", on_click=toggle_cmp, args=(s["k"],))
                    st.button("Remove", key=f"rm_{s['k']}", on_click=remove_saved, args=(s["k"],), width="stretch")
        if st.button("Clear all saved"):
            ss.saved = []
            st.rerun()
