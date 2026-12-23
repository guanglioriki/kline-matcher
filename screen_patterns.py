#!/usr/bin/env python3
"""Batch exact calibrated v7 matching of MA-aligned stocks against local history."""
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np

from matcher import (_MATCH_WEIGHTS, _RETURN_ERROR_SCALE, _SHAPE_NAMES, _SHAPE_WEIGHTS,
                     _normalised_query, _return_errors, _return_penalty, _score, _shape_distances, _local_turn_context, _validate_tolerance)

OHLC = ("open", "high", "low", "close")


def shape_features(values, query_tolerance=0.):
    """Prepare precisely the features used by matcher._shape_distances."""
    query_tolerance = _validate_tolerance(query_tolerance)
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[2]
    close = values[:, 3]
    body = close - values[:, 0]
    signs = np.where(abs(body) <= .05 * (values[:, 1] - values[:, 2]), 0, np.sign(body))
    turns = []
    for width in (3, 5):
        radius = width // 2
        padded = np.pad(close, ((0, 0), (radius, radius)), mode="edge")
        smooth = sum(padded[:, i:i + n] for i in range(width)) / width
        span = np.ptp(smooth, axis=1)
        mass = np.exp(np.stack((smooth.min(axis=1)[:, None] - smooth,
                                smooth - smooth.max(axis=1)[:, None]), axis=1)
                      / np.maximum(.01 * span[:, None, None], 1e-12))
        mass /= mass.sum(axis=-1, keepdims=True)
        cdf = np.cumsum(mass, axis=-1)
        order = np.sum(mass[:, 1] * (cdf[:, 0] - mass[:, 0]), axis=1)
        smooth /= np.maximum(span[:, None], 1e-12)
        context = _local_turn_context(smooth, np.arange(n), width)
        local = np.maximum(0., np.stack((np.minimum(-context[:, 0], context[:, 1]),
                                         np.minimum(context[:, 0], -context[:, 1])), axis=1)).reshape(len(values), -1)
        local_energy = np.sum(np.square(np.square(context)), axis=(1, 2))
        turns.append((cdf[..., :-1], order, span <= 1e-10, radius, local, local_energy))
    count = max(3, int(round(n * .20)))
    tail = close[:, -count:] - close[:, -count, None]
    return {"n": n, "query_tolerance": query_tolerance, "path": values.reshape(len(values), -1),
            "rhythm": [close[:, lag:] - close[:, :-lag]
                       for lag in (1, max(2, n // 8), max(2, n // 4))],
            "candles": np.stack((body, values[:, 1] - np.maximum(values[:, 0], close),
                                  np.minimum(values[:, 0], close) - values[:, 2]), axis=1).reshape(len(values), -1),
            "sign": signs, "sign2": signs ** 2, "turns": turns, "tail": tail}


def squared_errors(reference, values):
    """All-pairs mean squared error; dot avoids a Q x W x bars allocation."""
    size = reference.shape[1]
    energy = np.mean(reference ** 2, axis=1)[:, None] + np.mean(values ** 2, axis=1)[None, :]
    difference = np.maximum(energy - (2 / size) * (reference @ values.T), 0)
    # Identical vectors otherwise acquire sqrt(epsilon) error through the
    # energy-minus-dot identity; discard only floating-point cancellation.
    difference[difference <= 32 * np.finfo(float).eps * energy] = 0
    return difference, energy


def relative_errors(reference, values):
    difference, energy = squared_errors(reference, values)
    return np.minimum(1., np.sqrt(difference / np.maximum(energy, 1e-24)))


def fourth_power_differences(reference, values):
    """All-pairs fourth-power sum without a query x window x bars array.

    Near-equal vectors lose precision in the three-dot expansion. Recompute
    only pairs inside its floating-point cancellation bound, in small blocks;
    this numerical branch changes neither the metric nor its amplitude scale.
    """
    q2, v2 = reference ** 2, values ** 2
    difference = np.sum(q2 ** 2, axis=1)[:, None] + np.sum(v2 ** 2, axis=1)[None, :]
    roundoff = difference.copy()
    for factor, left, right in ((6., q2, v2), (-4., q2 * reference, values),
                                 (-4., reference, v2 * values)):
        term = factor * (left @ right.T)
        difference += term
        roundoff += abs(term)
    rows, columns = np.nonzero((roundoff > 0.) & (difference <= 32 * np.finfo(float).eps * roundoff))
    for start in range(0, len(rows), 64):
        qi, wi = rows[start:start + 64], columns[start:start + 64]
        delta = reference[qi] - values[wi]
        difference[qi, wi] = np.sum(np.square(np.square(delta)), axis=1)
    return np.maximum(difference, 0.)


def batch_shape_distances(queries, windows, return_components=False):
    """Exactly v7, scored for every query/window pair without approximation.

    The identity |a-b|=a²+b²-ab-a²b² for signs -1/0/1 makes the direction
    term another matrix product. Final winners are checked in the original
    matcher so a later metric change cannot silently invalidate this batch.
    """
    n = queries["n"]
    if n != windows["n"]:
        raise ValueError("all patterns must have the same length")
    tolerance = queries.get("query_tolerance", 0.)
    if tolerance:
        # A dead zone is nonlinear, so use the exact scalar definition for
        # screenshot queries. Pure numeric queries retain the matrix path.
        qvalues = queries["path"].reshape(-1, 4, n)
        wvalues = windows["path"].reshape(-1, 4, n)
        parts = np.empty((6, len(qvalues), len(wvalues))) if return_components else None
        total = np.empty((len(qvalues), len(wvalues)))
        for index, query in enumerate(qvalues):
            error = _shape_distances(query, wvalues, query_tolerance=tolerance)
            total[index] = _SHAPE_WEIGHTS @ error
            if parts is not None:
                parts[:, index] = error
        return parts if return_components else total
    parts = [] if return_components else None
    total = np.zeros((len(queries["path"]), len(windows["path"])))

    def add(error, index):
        total[:] += _SHAPE_WEIGHTS[index] * error
        if parts is not None:
            parts.append(error)

    add(relative_errors(queries["path"], windows["path"]), 0)
    rhythm = np.zeros_like(total)
    for weight, q, v in zip((.3, .4, .3), queries["rhythm"], windows["rhythm"]):
        rhythm += weight * relative_errors(q, v)
    add(rhythm, 1)
    add(relative_errors(queries["candles"], windows["candles"]), 2)
    direction = (queries["sign2"].sum(axis=1)[:, None] + windows["sign2"].sum(axis=1)[None, :]
                 - queries["sign"] @ windows["sign"].T - queries["sign2"] @ windows["sign2"].T) / (2 * n)
    add(direction, 3)
    turns = np.zeros_like(total)
    for q, v in zip(queries["turns"], windows["turns"]):
        qcdf, qorder, qflat, radius, qlocal, qenergy = q
        cdf, order, flat, _, local, energy = v
        displacement = np.stack([squared_errors(qcdf[:, kind], cdf[:, kind])[0] * (n - 1)
                                 for kind in (0, 1)], axis=-1)
        timing = np.maximum(displacement - radius, 0).sum(axis=-1) / (2 * max(3, n * .20))
        error = np.minimum(1., timing + .5 * abs(order[None, :] - qorder[:, None]))
        error = np.where(error < 1e-12, 0., error)
        error = np.where(flat[None, :] | qflat[:, None], (flat[None, :] != qflat[:, None]).astype(float), error)
        difference = fourth_power_differences(qlocal, local)
        local_error = np.minimum(1., (difference / np.maximum(qenergy[:, None] + energy[None, :], 1e-48)) ** .25)
        error = np.maximum(error, local_error)
        error = np.where(error < 1e-12, 0., error)
        turns += .5 * error
    add(turns, 4)
    tail = relative_errors(queries["tail"], windows["tail"])
    qnet, vnet = queries["tail"][:, -1], windows["tail"][:, -1]
    qrms = np.sqrt(np.mean(queries["tail"] ** 2, axis=1))
    vrms = np.sqrt(np.mean(windows["tail"] ** 2, axis=1))
    opposite = ((qnet[:, None] * vnet[None, :] < 0)
                & (abs(qnet)[:, None] > .5 * qrms[:, None])
                & (abs(vnet)[None, :] > .5 * vrms[None, :]))
    add(np.maximum(tail, opposite.astype(float)), 5)
    return np.stack(parts) if return_components else total


def return_features(values):
    """Raw prices in batch/channel/bar order, exactly matcher._return_errors."""
    return (values[:, 3, 1:] / values[:, 3, :-1] - 1,
            values[:, 3] / values[:, 0] - 1)


def batch_return_errors(queries, windows):
    return np.stack([np.sqrt(squared_errors(q, v)[0]) for q, v in zip(queries, windows)])


def batch_calibrated_distances(queries, windows, query_returns, window_returns):
    weights = _MATCH_WEIGHTS["visual"]
    returns = _return_penalty(batch_return_errors(query_returns, window_returns))
    return (weights["shape"] * batch_shape_distances(queries, windows)
            + weights["daily_return"] * returns[0] + weights["body_return"] * returns[1])


def screening_match_features(prices, *, geometry_only=False):
    """Numeric screening windows only; callers supply the matched bars, never follow-up.

    Compare the complete window and its final20 candles at their own scales.
    Raw percentage movement and range keep a small rise from impersonating a
    much larger one after independent chart normalization.
    """
    prices = np.asarray(prices, dtype=np.float64)
    if (prices.ndim != 3 or prices.shape[2] != 4 or prices.shape[1] < 20
            or not np.all(np.isfinite(prices)) or np.any(prices <= 0)
            or np.any(prices[:, :, 1] < np.maximum(prices[:, :, 0], prices[:, :, 3]))
            or np.any(prices[:, :, 2] > np.minimum(prices[:, :, 0], prices[:, :, 3]))):
        raise ValueError("screening prices must be positive valid Q x N x4 OHLC with N>=20")
    parts = []; magnitude = []; profiles = []
    for values in (prices.transpose(0, 2, 1), prices[:, -20:].transpose(0, 2, 1)):
        first = values[:, 3, 0]
        span = values[:, 1].max(axis=1) - values[:, 2].min(axis=1)
        normalized = (values[:, 3:4] if geometry_only else values) - first[:, None, None]
        normalized /= np.maximum(span, 1e-12)[:, None, None]
        if not geometry_only:
            parts.append((shape_features(normalized), return_features(values)))
        magnitude.extend((values[:, 3, -1] / first - 1, span / first))
        centered = normalized[:, -1] - normalized[:, -1].mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(centered ** 2, axis=1))
        flat = rms <= 1e-12
        profiles.append((centered / np.maximum(rms, 1e-12)[:, None], flat))
    magnitude = np.stack(magnitude, axis=1)
    if geometry_only:
        # Two unit vectors. Matching flat profiles have zero error. A flat/nonflat
        # mismatch already costs 1 in the exact metric and can never pass 0.45.
        for profile, flat in profiles:
            profile[flat] = 1.
            profile /= math.sqrt(profile.shape[1])
        return np.hstack([p for p, _ in profiles]), magnitude
    return {"parts": parts, "magnitude": magnitude, "profiles": profiles}


def screening_possible_pairs(queries, windows, limit):
    """Necessary condition for the joint metric. Only survivors need shape scoring."""
    q, qm = queries
    w, wm = windows
    # Squared contour error = 4 - 2 * dot. Round outward well beyond the
    # float64 error of the 80-term dot and the exact metric's zero dead zone.
    cutoff = np.broadcast_to(np.asarray(limit) ** 2 + 1e-10, (len(q),))
    dot = q @ w.T
    qi, wi = np.divmod(np.flatnonzero(dot >= 2. - cutoff.max() / 2.), len(w))
    # Bound temporary storage on days with a large number of near-identical paths.
    keep = np.empty(len(qi), dtype=bool)
    for start in range(0, len(qi), 65536):
        sl = slice(start, start + 65536)
        rows, cols = qi[sl], wi[sl]
        a, b = qm[rows], wm[cols]
        amplitude = (abs(a - b) / np.maximum(np.maximum(abs(a), abs(b)), _RETURN_ERROR_SCALE)).max(axis=1)
        keep[sl] = 4. - 2. * dot[rows, cols] + amplitude ** 2 <= cutoff[rows]
    return qi[keep], wi[keep]


def batch_screening_distances(queries, windows):
    """Same numeric rule for every candidate; a good full path cannot hide a bad tail.

    The three-percentage-point denominator floor reuses the existing return
    scale. It suppresses tiny-movement noise, not losses or actual reversals.
    Both contours and amplitude form one unweighted Euclidean error vector.
    """
    distances = [batch_calibrated_distances(q[0], w[0], q[1], w[1])
                 for q, w in zip(queries["parts"], windows["parts"])]
    q, w = queries["magnitude"][:, None, :], windows["magnitude"][None, :, :]
    error = np.minimum(1., abs(q - w) / np.maximum(np.maximum(abs(q), abs(w)), _RETURN_ERROR_SCALE))
    error = np.where(error < 1e-12, 0., error)
    result = np.maximum(*distances)
    profile_squared = error.max(axis=2) ** 2
    for (qprofile, qflat), (wprofile, wflat) in zip(queries["profiles"], windows["profiles"]):
        # RMS between zero-mean/unit-RMS close paths is sqrt(2-2r).
        # Price level and amplitude cannot compensate for a different path.
        difference, _ = squared_errors(qprofile, wprofile)
        profile_error = np.sqrt(difference)
        profile_error = np.where(qflat[:, None] | wflat[None, :],
                                 (qflat[:, None] != wflat[None, :]).astype(float), profile_error)
        profile_squared += profile_error ** 2
    # Keep weak-window distances distinct for exact winner pruning. Display
    # scores remain bounded through _score; ranking distances are never clipped.
    return np.maximum(result, np.sqrt(profile_squared))


def scalar_screening_distance(query, matched):
    """Use precisely the batch rule for final stock-winner checks."""
    return float(batch_screening_distances(screening_match_features(np.asarray(query)[None]),
                                          screening_match_features(np.asarray(matched)[None]))[0, 0])


def valid_history_windows(prices, dates, length, horizon=20, jump_limit=.35, calendar=None, volumes=None):
    """Require measurable OHLC plus an uninterrupted pattern and observation."""
    span = length + horizon
    if len(prices) < span:
        return np.zeros(0, dtype=bool), {"all": 0, "invalid": 0, "invalid_volume": 0, "date_gap": 0, "missing_session": 0, "large_jump": 0}
    bad_volume = np.zeros(len(prices), dtype=bool)
    if volumes is not None:
        volumes = np.asarray(volumes, dtype=np.float64)
        if volumes.shape != (len(prices),):
            raise ValueError("volumes must have one value per price bar")
        bad_volume = ~np.isfinite(volumes) | (volumes <= 0)
    bad_price = (~np.isfinite(prices).all(axis=1) | (prices <= 0).any(axis=1)
                 | (prices[:, 1] < np.maximum(prices[:, 0], prices[:, 3]))
                 | (prices[:, 2] > np.minimum(prices[:, 0], prices[:, 3])) | np.isnat(dates) | bad_volume)
    gaps = (np.diff(dates) > np.timedelta64(31, "D")) | (np.diff(dates) <= np.timedelta64(0, "D"))
    with np.errstate(divide="ignore", invalid="ignore"):
        jumps = abs(prices[1:, 3] / prices[:-1, 3] - 1) > jump_limit
    def count_bad(mask, width):
        prefix = np.concatenate(([0], np.cumsum(mask)))
        return prefix[width:] - prefix[:-width]
    invalid = count_bad(bad_price, span) > 0
    gap = count_bad(gaps, span - 1) > 0
    missing = np.zeros(len(invalid), dtype=bool)
    if calendar is not None:
        # With raw daily prices a halt and an absent download are ambiguous;
        # exclude both rather than call 20 stock bars 20 market sessions.
        if not len(calendar):
            raise ValueError("market calendar cannot be empty")
        session = np.searchsorted(calendar, dates)
        on_calendar = (session < len(calendar)) & (calendar[np.minimum(session, len(calendar) - 1)] == dates)
        missing = count_bad(np.diff(session) != 1, span - 1) > 0
        missing |= count_bad(~on_calendar, span) > 0
    jump = count_bad(jumps, span - 1) > 0
    valid = ~(invalid | gap | missing)
    return valid, {"all": len(valid), "invalid": int(invalid.sum()), "invalid_volume": int((count_bad(bad_volume, span) > 0).sum()),
                   "date_gap": int(gap.sum()), "missing_session": int(missing.sum()), "large_jump": int(jump.sum())}


def read_candidates(path):
    data = json.loads(Path(path).read_text())
    rows = data if isinstance(data, list) else data["candidates"]
    if len({str(row["symbol"]) for row in rows}) != len(rows):
        raise ValueError("duplicate candidate symbols")
    return rows


def prepare_queries(conn, candidates, as_of, length, market_calendar=None, confirmed_suspensions=None):
    # The latest market calendar is independently inferred from dates with
    # >=100 real observations; absent sessions are not quietly skipped.
    calendar = np.asarray(market_calendar, dtype="datetime64[D]") if market_calendar is not None else np.asarray([r[0] for r in conn.execute(
        "SELECT date FROM bars WHERE date<=? GROUP BY date HAVING COUNT(*)>=100 ORDER BY date", (as_of,))], dtype="datetime64[D]")
    calendar = calendar[calendar <= np.datetime64(as_of)]
    suspensions = {str(symbol).zfill(6): set(days) for symbol, days in (confirmed_suspensions or {}).items()}
    queries, rejected = [], []
    for row in candidates:
        symbol = str(row["symbol"]).zfill(6)
        bars = conn.execute("SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? AND date<=? ORDER BY date DESC LIMIT ?",
                            (symbol, as_of, max(60, length))).fetchall()[::-1]
        reason = ""
        metadata = {}
        if len(bars) < max(60, length):
            reason = "fewer_than_required_bars"
        else:
            try:
                prices = np.asarray([r[1:5] for r in bars], dtype=np.float64)
                volumes = np.asarray([r[5] for r in bars], dtype=np.float64)
                dates = np.asarray([r[0] for r in bars], dtype="datetime64[D]")
            except (TypeError, ValueError):
                rejected.append({**row, "symbol": symbol, "reason": "invalid_price_or_date"})
                continue
            valid, _ = valid_history_windows(prices, dates, len(prices), horizon=0, volumes=volumes)
            averages = {f"ma{n}": float(prices[-n:, 3].mean()) for n in (5, 10, 20, 60)}
            target_dates = dates[-length:]
            sessions = calendar[calendar >= target_dates[0]]
            missing = list(map(str, np.setdiff1d(sessions, target_dates)))
            suspended = [day for day in missing if day in suspensions.get(symbol, set())]
            unconfirmed = [day for day in missing if day not in suspensions.get(symbol, set())]
            off_calendar = list(map(str, np.setdiff1d(target_dates, calendar)))
            local_order = averages["ma5"] > averages["ma10"] > averages["ma20"] > averages["ma60"]
            provider_passed = row.get("ma_screen_passed") is True
            metadata = {**{f"local_raw_{key}": value for key, value in averages.items()},
                        "local_raw_ma_basis": "raw_database_daily_close", "local_raw_ma_order_passed": local_order,
                        "ma_screen_basis": "eastmoney_server_strict_ma_order" if provider_passed else "local_raw_ma_order",
                        "latest_bar_date": str(dates[-1]), "real_bar_count": len(target_dates),
                        "target_market_session_count": len(sessions), "missing_market_sessions": missing,
                        "confirmed_suspended_sessions": suspended, "unconfirmed_missing_sessions": unconfirmed,
                        "off_calendar_bar_dates": off_calendar}
            if not len(valid) or not valid[0]:
                reason = "invalid_price_or_date_gap"
            elif str(dates[-1]) != as_of:
                reason = "latest_bar_not_as_of"
            elif len(calendar) < length or str(calendar[-1]) != as_of:
                reason = "market_calendar_not_complete_as_of"
            elif off_calendar:
                reason = "non_market_session_bar"
            elif unconfirmed:
                reason = "missing_market_session"
            elif not provider_passed and not local_order:
                reason = "local_ma_order_not_confirmed"
            else:
                source_averages = {f"eastmoney_ma{n}": row.get(f"ma{n}") for n in (5, 10, 20, 60)}
                # Provider display values may be rounded or use a different
                # adjustment basis; its strict server filter remains authority.
                ma_values = {key: row.get(key, value) for key, value in averages.items()}
                queries.append({**row, **source_averages, **ma_values, **metadata,
                                "symbol": symbol, "as_of": as_of,
                                "start_date": str(dates[-length]), "close": float(prices[-1, 3]),
                                "prices": prices[-length:]})
        if reason:
            rejected.append({**row, **metadata, "symbol": symbol, "reason": reason})
    return queries, rejected


def run_screen(db, candidates, as_of, length=60, top_k=5, chunk_size=2048, progress=None, confirmed_suspensions=None):
    """All eligible stocks/years/windows, exact score; never prefilter by rise."""
    if not 8 <= length <= 240 or not 1 <= top_k <= 100 or chunk_size < 1:
        raise ValueError("length must be 8..240, top_k 1..100, chunk_size positive")
    started = time.perf_counter()
    conn = sqlite3.connect(f"file:{Path(db).resolve()}?mode=ro", uri=True)
    conn.execute("BEGIN")  # one read-only SQLite snapshot across the complete run
    try:
        market_calendar = np.asarray([r[0] for r in conn.execute("SELECT DISTINCT date FROM bars WHERE date<=? ORDER BY date", (as_of,))],
                                     dtype="datetime64[D]")
        queries, rejected = prepare_queries(conn, candidates, as_of, length, market_calendar, confirmed_suspensions)
        if not queries:
            raise ValueError(f"no measurable current candidates; rejected={len(rejected)}")
        norms = np.stack([_normalised_query(q["prices"]) for q in queries])
        qfeatures = shape_features(norms)
        qreturns = return_features(np.stack([q["prices"].T for q in queries]))
        starts = np.asarray([q["start_date"] for q in queries], dtype="datetime64[D]")
        qsymbols = np.asarray([q["symbol"] for q in queries])
        best = [[] for _ in queries]
        stocks = conn.execute("SELECT symbol,name FROM stocks ORDER BY symbol").fetchall()
        audit = {"source_stocks": len(stocks), "source_bars": 0, "all_observable_windows": 0,
                 "invalid_windows": 0, "invalid_volume_windows": 0, "date_gap_windows": 0, "large_jump_windows": 0,
                 "missing_market_session_windows": 0, "source_bars_by_year": {}, "eligible_history_windows_by_end_year": {},
                 "eligible_history_windows": 0, "pairwise_scored_windows": 0,
                 "processed_stocks": 0, "non_monotonic_date_stocks": []}
        for stock_index, (symbol, name) in enumerate(stocks):
            rows = conn.execute("SELECT date,open,high,low,close,volume FROM bars WHERE symbol=? AND date<=? ORDER BY date",
                                (symbol, as_of)).fetchall()
            audit["source_bars"] += len(rows)
            try:
                dates = np.asarray([r[0] for r in rows], dtype="datetime64[D]")
            except (TypeError, ValueError):
                audit["non_monotonic_date_stocks"].append(symbol)
                audit["processed_stocks"] += 1
                continue
            for year, count in zip(*np.unique(dates.astype("datetime64[Y]").astype(int) + 1970, return_counts=True)):
                key = str(year)
                audit["source_bars_by_year"][key] = audit["source_bars_by_year"].get(key, 0) + int(count)
            if len(rows) < length + 20:
                audit["processed_stocks"] += 1
                continue
            prices = np.asarray([r[1:5] for r in rows], dtype=np.float64)
            volumes = np.asarray([r[5] for r in rows], dtype=np.float64)
            if np.isnat(dates).any() or np.any(np.diff(dates) <= np.timedelta64(0, "D")):
                audit["non_monotonic_date_stocks"].append(symbol)
                audit["processed_stocks"] += 1
                continue
            valid, counts = valid_history_windows(prices, dates, length, calendar=market_calendar, volumes=volumes)
            audit["all_observable_windows"] += counts["all"]
            for key, source in (("invalid_windows", "invalid"), ("invalid_volume_windows", "invalid_volume"),
                                ("date_gap_windows", "date_gap"), ("large_jump_windows", "large_jump")):
                audit[key] += counts[source]
            audit["missing_market_session_windows"] += counts["missing_session"]
            # The entire 20-day follow-up precedes each target's current
            # window, so outcome observations cannot overlap query evidence.
            valid &= dates[length + 19:] < starts.max()
            indices = np.flatnonzero(valid)
            audit["eligible_history_windows"] += len(indices)
            for year, count in zip(*np.unique(dates[indices + length - 1].astype("datetime64[Y]").astype(int) + 1970, return_counts=True)):
                key = str(year)
                audit["eligible_history_windows_by_end_year"][key] = audit["eligible_history_windows_by_end_year"].get(key, 0) + int(count)
            distances, positions = np.full(len(queries), math.inf), np.full(len(queries), -1, dtype=np.int64)
            views = np.lib.stride_tricks.sliding_window_view(prices, length, axis=0)
            for block_start in range(0, len(indices), chunk_size):
                block_indices = indices[block_start:block_start + chunk_size]
                windows = np.asarray(views[block_indices], dtype=np.float64)
                low, high = windows[:, 2].min(axis=1), windows[:, 1].max(axis=1)
                normalized = (windows - windows[:, 3, 0, None, None]) / np.maximum(high - low, 1e-12)[:, None, None]
                scores = batch_calibrated_distances(qfeatures, shape_features(normalized), qreturns, return_features(windows))
                allowed = (dates[block_indices + length + 19][None, :] < starts[:, None]) & (qsymbols[:, None] != symbol)
                audit["pairwise_scored_windows"] += int(allowed.sum())
                scores[~allowed] = math.inf
                local = np.argmin(scores, axis=1)
                values = scores[np.arange(len(queries)), local]
                better = values < distances
                distances[better] = values[better]
                positions[better] = block_indices[local[better]]
            for query_index, (distance, position) in enumerate(zip(distances, positions)):
                if position < 0:
                    continue
                end = int(position + length - 1)
                hit = {"symbol": symbol, "name": name, "start_date": str(dates[position]), "end_date": str(dates[end]),
                       "distance": float(distance), "score": _score(float(distance)),
                       "future_10_date": str(dates[end + 10]), "future_20_date": str(dates[end + 20]),
                       "end_close": float(prices[end, 3]), "future_10_close": float(prices[end + 10, 3]),
                       "future_20_close": float(prices[end + 20, 3]),
                       "future_10_pct": float((prices[end + 10, 3] / prices[end, 3] - 1) * 100),
                       "future_20_pct": float((prices[end + 20, 3] / prices[end, 3] - 1) * 100)}
                ranked = best[query_index]
                ranked.append(hit)
                ranked.sort(key=lambda h: (h["distance"], h["symbol"]))
                del ranked[top_k:]
            audit["processed_stocks"] += 1
            if progress and (stock_index + 1) % 100 == 0:
                progress({**audit, "elapsed_seconds": round(time.perf_counter() - started, 2)})
        # Current software is the authority: independently re-score every
        # returned pattern with the original function, not this optimization.
        for query, norm, ranked in zip(queries, norms, best):
            for hit in ranked:
                raw = conn.execute("SELECT open,high,low,close FROM bars WHERE symbol=? AND date BETWEEN ? AND ? ORDER BY date",
                                   (hit["symbol"], hit["start_date"], hit["end_date"])).fetchall()
                matched = np.asarray(raw, dtype=np.float64)
                components = _shape_distances(norm, _normalised_query(matched)[None])[:, 0]
                shape_distance = float(_SHAPE_WEIGHTS @ components)
                errors = _return_errors(query["prices"], matched.T[None])[:, 0]
                weights = _MATCH_WEIGHTS["visual"]
                exact = float(weights["shape"] * shape_distance + weights["daily_return"] * _return_penalty(errors[0])
                              + weights["body_return"] * _return_penalty(errors[1]))
                if abs(exact - hit["distance"]) > 2e-8:
                    raise AssertionError(f"batch v7 mismatch: {query['symbol']} vs {hit['symbol']}")
                hit["distance"] = exact
                hit["score"] = _score(exact)
                hit["score_components"] = {"shape": _score(shape_distance),
                                           **{key: _score(float(_return_penalty(error)))
                                              for key, error in zip(("daily_return", "body_return"), errors)}}
                hit["return_error_pct_points"] = {key: float(error * 100)
                                                  for key, error in zip(("daily_return", "body_return"), errors)}
                hit["shape_components"] = {key: _score(float(value)) for key, value in zip(_SHAPE_NAMES, components)}
            ranked.sort(key=lambda h: (h["distance"], h["symbol"]))
        rows = [{**{k: v for k, v in query.items() if k != "prices"}, "matches": matches,
                 "retained": bool(matches and matches[0]["future_20_pct"] > 0)} for query, matches in zip(queries, best)]
        return {"complete": True, "as_of": as_of, "query_length": length, "score_method": "ohlc-shape-returns-v7",
                "price_basis": "calibrated", "match_mode": "visual", "score_weights": dict(_MATCH_WEIGHTS["visual"]),
                "return_error_scale_pct_points": _RETURN_ERROR_SCALE * 100,
                "search_method": "exact_all_pairs_matrix_equivalent_to_matcher_v7",
                "shape_weights": dict(zip(_SHAPE_NAMES, map(float, _SHAPE_WEIGHTS))),
                "retention_rule": "most_similar_history_future_20_close_gt_end_close",
                "minimum_future_return_pct": 0, "historical_top_k": top_k,
                "history_cutoff": "follow_up_20_date_before_current_query_start", "source_stock_exclusion": True,
                "date_gap_limit_natural_days": 31, "absolute_single_step_jump_limit_pct": None,
                "large_jump_audit_threshold_pct": 35, "large_jump_filter_enabled": False,
                "missing_market_session_rule": "history_pattern_and_followup_complete; target_missing_requires_confirmed_suspension",
                "history_volume_rule": "positive_finite_volume",
                "returns_adjustment": "raw_unadjusted_price_only_not_total_return",
                "candidate_count": len(candidates), "measurable_candidates": len(rows), "rejected": rejected,
                "retained_count": sum(r["retained"] for r in rows), "rows": rows, "audit": audit,
                "elapsed_seconds": round(time.perf_counter() - started, 2)}
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default="data/market.sqlite")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--as-of", required=True)
    ap.add_argument("--length", type=int, default=60)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--confirmed-suspensions", help="JSON map of symbol to officially confirmed suspended market dates")
    ap.add_argument("--output-dir", default="reports/screen-v7")
    args = ap.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    def progress(record):
        (output / "matching-progress.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
        print(json.dumps(record, ensure_ascii=False), flush=True)
    suspensions = json.loads(Path(args.confirmed_suspensions).read_text()) if args.confirmed_suspensions else None
    result = run_screen(args.db, read_candidates(args.candidates), args.as_of, args.length, args.top_k, args.chunk_size, progress,
                        confirmed_suspensions=suspensions)
    result["candidate_file_sha256"] = hashlib.sha256(Path(args.candidates).read_bytes()).hexdigest()
    result["matcher_file_sha256"] = hashlib.sha256(Path(__file__).with_name("matcher.py").read_bytes()).hexdigest()
    result["db_path"] = str(Path(args.db).resolve())
    (output / "pattern_matches.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    columns = ["symbol", "name", "as_of", "close", "ma5", "ma10", "ma20", "ma60", "historical_symbol", "historical_name",
               "score", "start_date", "end_date", "future_10_pct", "future_20_pct", "retained"]
    with (output / "pattern_matches.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in result["rows"]:
            best = row["matches"][0] if row["matches"] else {}
            flat = {key: row.get(key) for key in columns}
            flat.update({key: best.get(key) for key in ("score", "start_date", "end_date", "future_10_pct", "future_20_pct")})
            flat.update(historical_symbol=best.get("symbol"), historical_name=best.get("name"))
            writer.writerow(flat)
    print(json.dumps({key: value for key, value in result.items() if key not in {"rows", "rejected"}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
