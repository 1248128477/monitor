"""Technical indicator helpers."""

from __future__ import annotations

import pandas as pd


def _series(df: pd.DataFrame, *names: str) -> pd.Series | None:
    for name in names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
    return None


def macd(closes) -> dict | None:
    s = pd.Series(list(closes), dtype="float64").dropna()
    if len(s) < 30:
        return None
    ema12 = s.ewm(span=12, adjust=False).mean()
    ema26 = s.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = 2.0 * (dif - dea)
    return {
        "dif": float(dif.iloc[-1]),
        "dea": float(dea.iloc[-1]),
        "hist": float(hist.iloc[-1]),
        "prev_hist": float(hist.iloc[-2]) if len(hist) > 1 else None,
    }


def moving_average(closes, window: int = 5) -> float | None:
    s = pd.Series(list(closes), dtype="float64").dropna()
    if len(s) < window:
        return None
    return float(s.tail(window).mean())


def atr14_pct(daily: pd.DataFrame | None) -> float | None:
    """ATR14 百分比：Wilder 真实波幅 14 日均值的百分比（相对最新收盘价）。

    用户口径：ATR14 <= 5.6%。TR = max(高-低, |高-昨收|, |低-昨收|)，
    ATR = TR 的 14 日 Wilder 平滑，ATR% = ATR / 最新收盘 × 100。
    日线至少需 15 根（1 根算 TR 需昨收 + 14 根平滑）。
    """
    if daily is None or len(daily) < 15:
        return None
    high = _series(daily, "最高", "high")
    low = _series(daily, "最低", "low")
    close = _series(daily, "收盘", "close")
    if high is None or low is None or close is None:
        return None
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    last_close = close.iloc[-1]
    if pd.isna(atr) or pd.isna(last_close) or last_close == 0:
        return None
    return float(atr / last_close * 100)


def volume_ratio_20(daily: pd.DataFrame | None) -> float | None:
    """20 日均量比：当日成交量 ÷ 过去 20 日平均成交量（不含当日）。

    用户口径：0.9–1.3。日线至少需 21 根（当日 1 根 + 过去 20 根）。
    """
    if daily is None or len(daily) < 21:
        return None
    vol = _series(daily, "成交量", "volume")
    if vol is None:
        return None
    today = vol.iloc[-1]
    avg20 = vol.iloc[-21:-1].mean()
    if pd.isna(today) or pd.isna(avg20) or avg20 == 0:
        return None
    return float(today / avg20)


def limit_up_count(daily: pd.DataFrame | None, days: int = 3) -> int:
    """Count limit-up days in the previous `days` trading days, excluding today."""
    if daily is None or daily.empty or len(daily) < 2:
        return 0
    # 兼容腾讯英文列名(date)/中文列名(日期)/无日期列三种情况，杜绝 KeyError:'日期'。
    if "日期" in daily.columns:
        df = daily.sort_values("日期").copy()
    elif "date" in daily.columns:
        df = daily.sort_values("date").copy()
    else:
        df = daily.copy()  # 无日期列时按现有顺序，不排序也能算涨停次数
    body = df.iloc[:-1].tail(days)
    pct = _series(body, "涨跌幅")
    if pct is None:
        close = _series(df, "收盘", "close")
        if close is None:
            return 0
        pct = close.pct_change() * 100
        pct = pct.iloc[:-1].tail(days)
    return int((pct >= 9.8).sum())
