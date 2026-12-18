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


def synth_minute_closes(df: pd.DataFrame | None, factor: int) -> list[float]:
    """把更细粒度（默认 5 分钟）K 线按 factor 根合成一根，返回合成后的收盘价序列。

    用于免费数据源无法直接提供的周期：30/40/50/60 分钟均由 5 分钟线合成——
    30分=factor 6、40分=factor 8、50分=factor 10、60分=factor 12。
    A 股每日常规交易 240 分钟=48 根 5 分钟线，均能被 6/8/10/12 整除，
    所以合成不会跨交易日错位；末段不足 factor 的残根丢弃。
    """
    if df is None or df.empty or factor < 1:
        return []
    close_col = next((c for c in ("收盘", "close") if c in df.columns), None)
    if close_col is None:
        return []
    closes = pd.to_numeric(df[close_col], errors="coerce").dropna().tolist()
    if not closes:
        return []
    # 每 factor 根取最后一根收盘价作为合成 K 线的收盘价（MACD 只需收盘价）。
    return [closes[i] for i in range(factor - 1, len(closes), factor)]


def macd_multi(df: pd.DataFrame | None, factor: int) -> dict | None:
    """合成周期后直接算 MACD，返回 dif/dea/hist/prev_hist。"""
    return macd(synth_minute_closes(df, factor))


def moving_average(closes, window: int = 5) -> float | None:
    s = pd.Series(list(closes), dtype="float64").dropna()
    if len(s) < window:
        return None
    return float(s.tail(window).mean())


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
