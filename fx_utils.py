import time
import urllib.request
import json
import os

FX_LIVE_FETCH = False
FX_CACHE_PATH = os.path.join(os.path.dirname(__file__), "fx_cache.json")
DEFAULT_CNY_TO_USD = 0.14  # ~7.2 CNY per 1 USD

def _load_fx_cache():
    try:
        with open(FX_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if time.time() - data.get("ts", 0) < 3600:
                return data.get("rate")
    except Exception:
        return None
    return None

def _save_fx_cache(rate: float):
    try:
        with open(FX_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "rate": rate}, f)
    except Exception:
        pass

def _fetch_live_fx(base: str = "CNY", quote: str = "USD"):
    try:
        url = f"https://api.exchangerate.host/latest?base={base}&symbols={quote}"
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return float(data["rates"][quote])
    except Exception:
        return None

def get_fx_rate(base: str = "CNY", quote: str = "USD", live: bool = False) -> float:
    if not live and not FX_LIVE_FETCH:
        return DEFAULT_CNY_TO_USD
    rate = _load_fx_cache()
    if rate is not None:
        return rate
    rate = _fetch_live_fx(base, quote)
    if rate is not None:
        _save_fx_cache(rate)
        return rate
    return DEFAULT_CNY_TO_USD

def convert_to_usd(amount: float, from_currency: str, live: bool = False) -> float:
    if amount == 0:
        return 0.0
    if from_currency.upper() == "USD":
        return amount
    rate = get_fx_rate(from_currency, "USD", live=live)
    return amount * rate

USE_USD_NATIVE_REVENUE = False
