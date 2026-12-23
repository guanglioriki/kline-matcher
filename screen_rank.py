"""K-line ranking v12: 60 candles, strong closes on days 2 and 3, and time to net 6%.

Numpy/scipy only (the production server has no torch). Research and production share
these functions, so the validated definition is exactly what the server runs.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import erf
from scipy.stats import rankdata

MODEL_PATH = Path(__file__).with_name('screen_rank_model.json')
METHOD = 'ohlc60_early_close6_v12'
DEFAULT_SIMILARITY = 98.
SIMILARITY_LEVELS = (95, 96, 97, 97.5, 98, 98.5, 99)
INDEX_POINTS = dict(similarity=60, hit=5, speed=5, rise=5, gain=10, early=15)
GAIN_FLOOR = dict(minimum_pct=3., fraction_of_rises=2/3)
GOAL_DAYS = 20
GOAL_RETURN = .06
SIDE_COST = .001
GOAL_POLICY = dict(sessions=GOAL_DAYS, net_return=GOAL_RETURN, side_cost=SIDE_COST,
                   first_sell_day=2, price_tick=.01, path_weight=.6, candle_weight=.4,
                   early_close_return=.06)
FEATURES = ('r1 r5 r20 r60 vol20 vol60 range20 max20 min20 loc body upper lower dd20 rb20 dd60 rb60 '
            'v1 v5 v20_60 amount c_ma5 ma5_20 ma20_60 big_up20 big_dn20 skew20 up20 gap vrcorr').split()
EMBED_DIM = 83


def features(b):
    """b: N x 60 x OHLCV of real bars. Returns N x len(FEATURES); only the query's own 60 bars."""
    b = np.asarray(b, dtype=np.float64)
    o, hi, lo, c, v = (b[..., k] for k in range(5))
    r = np.diff(np.log(c), axis=1)
    lv = np.log(np.maximum(v, 1.))
    r20 = r[:, -20:]
    sd20 = r20.std(axis=1)
    ma = {n: c[:, -n:].mean(axis=1) for n in (5, 20, 60)}
    dlv = np.diff(lv, axis=1)[:, -20:]
    a = r20 - r20.mean(1, keepdims=True); d = dlv - dlv.mean(1, keepdims=True)
    vrcorr = (a * d).sum(1) / np.maximum(np.sqrt((a * a).sum(1) * (d * d).sum(1)), 1e-12)
    span = np.maximum(hi[:, -1] - lo[:, -1], 1e-8)
    f = np.column_stack([
        r[:, -1], r[:, -5:].sum(1), r20.sum(1), np.log(c[:, -1] / c[:, 0]), sd20, r.std(axis=1),
        np.log(hi[:, -20:] / lo[:, -20:]).mean(1), r20.max(1), r20.min(1),
        (c[:, -1] - lo[:, -1]) / span, np.log(c[:, -1] / o[:, -1]),
        np.log(hi[:, -1] / np.maximum(o[:, -1], c[:, -1])), np.log(np.minimum(o[:, -1], c[:, -1]) / lo[:, -1]),
        np.log(c[:, -1] / hi[:, -20:].max(1)), np.log(c[:, -1] / lo[:, -20:].min(1)),
        np.log(c[:, -1] / hi.max(1)), np.log(c[:, -1] / lo.min(1)),
        lv[:, -1] - lv[:, -20:].mean(1), lv[:, -5:].mean(1) - lv[:, -20:].mean(1),
        lv[:, -20:].mean(1) - lv.mean(1), np.log((c[:, -20:] * np.maximum(v[:, -20:], 1.)).mean(1)),
        np.log(c[:, -1] / ma[5]), np.log(ma[5] / ma[20]), np.log(ma[20] / ma[60]),
        (r20 > .095).sum(1), (r20 < -.095).sum(1),
        ((r20 - r20.mean(1, keepdims=True)) ** 3).mean(1) / np.maximum(sd20, 1e-6) ** 3,
        (r20 > 0).mean(1), np.log(o[:, -1] / c[:, -2]), vrcorr])
    return np.nan_to_num(f, nan=0., posinf=0., neginf=0.)


def cross_section_ranks(values):
    """Within-date average ranks scaled to [-0.5, 0.5]; the model never sees raw levels."""
    values = np.asarray(values, dtype=np.float64)
    return (rankdata(values, axis=0) - .5) / len(values) - .5


def load_model(path=MODEL_PATH):
    model = json.loads(Path(path).read_text())
    if (model.get('method') != METHOD or model.get('weights') != INDEX_POINTS or model.get('goal') != GOAL_POLICY
            or model.get('gain_floor') != GAIN_FLOOR or model.get('minimum_similarity') != DEFAULT_SIMILARITY
            or model.get('match') != dict(embedding='ohlc60_centered_unit', k=20, similarity_reference=2.)):
        raise ValueError('ranking model file does not match the K-line rule')
    return model


def ohlc_windows(panel, rows, ends):
    """One 60 x OHLC trace per window. Its dot product is Pearson correlation across 240 aligned prices."""
    points = panel[rows[:, None], ends[:, None] + np.arange(-59, 1), :4].reshape(len(rows), 240)
    points = np.asarray(points, dtype=np.float64)
    points -= points.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.einsum('ij,ij->i', points, points))
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError('flat or invalid 60-bar OHLC window')
    return points / norm[:, None]


def candle_fit(query, history, path, minimum):
    """Compare aligned candles only. Both raw and centred OHLC vectors preserve the ratios and signs."""
    def parts(bars):
        o, h, l, c = np.asarray(bars, dtype=np.float64).reshape(-1, 60, 4).transpose(2, 0, 1)
        span = h-l
        lengths = np.stack((np.abs(c-o), h-np.maximum(o, c), np.minimum(o, c)-l), axis=2)
        proportions = lengths / np.where(span > 0, span, 1.)[:, :, None]
        return np.sign(c-o), np.sign(np.diff(c, axis=1)), proportions, span == 0
    d1, r1, p1, flat1 = parts(query)
    d2, r2, p2, flat2 = parts(history)
    same = (d1 == d2).sum(1)
    moves = (r1 == r2).sum(1)
    overlap = (np.minimum(p1, p2).sum(2) + (flat1 & flat2)).mean(1).clip(0, 1)
    candles = (same/60 + moves/59 + overlap) / 3
    contour = np.clip((np.asarray(path)-minimum)/(100-minimum), 0, 1)
    fit = GOAL_POLICY['path_weight']*contour + GOAL_POLICY['candle_weight']*candles
    return fit*100, candles*100, same, moves, overlap*100


def net_goal_paths(bars, scale, offset, blocked):
    """20 sessions starting at entry. Return day 0 for no touch, NaN drawdown for an unfilled buy."""
    bars, scale, offset = (np.asarray(v, dtype=np.float64) for v in (bars, scale, offset))
    blocked = np.asarray(blocked, dtype=bool)
    shape = (len(blocked), GOAL_DAYS)
    if (bars.shape != shape+(4,) or scale.shape != shape or offset.shape != shape or blocked.ndim != 1
            or not np.isfinite(bars).all() or not np.isfinite(offset).all()
            or not np.all(np.isfinite(scale) & (scale > 0)) or not (bars > offset[..., None]).all()):
        raise ValueError('invalid 20-session price or adjustment data')
    # Express prices in entry-day shares. Cash paid since entry incurs no sell fee.
    paid = (bars[:, :1, 0]-offset[:, :1]) * (1+SIDE_COST)
    cash = offset-offset[:, :1]
    threshold = (paid*(1+GOAL_RETURN)-cash) / ((1-SIDE_COST)*scale)
    price = np.maximum(.01, np.ceil(threshold*100-1e-8)/100)
    hit = (bars[:, :, 1]-offset)/scale >= price-1e-9
    hit[:, 0] = False
    hit[blocked] = False
    first = np.where(hit.any(1), hit.argmax(1)+1, 0)
    day = np.arange(1, GOAL_DAYS+1)
    # The low on the exit day might follow the sale. Only its open is known to precede a touch.
    stop = np.where(first, first, GOAL_DAYS+1)[:, None]
    low = np.where(day == stop, bars[:, :, 0], bars[:, :, 2])
    mark = (low-offset[:, :1])/paid-1
    worst = 100*np.minimum(0., np.where(day <= stop, mark, np.inf).min(1))
    worst[blocked] = np.nan
    return first, worst, price[np.arange(len(first)), np.maximum(first-1, 0)]


def goal_summary(first, worst, blocked):
    """Summarize the same 20 cases, including blocked entries in the denominator."""
    if (first.shape != (20,) or worst.shape != (20,) or blocked.shape != (20,) or
            not np.all((first == 0) | ((first >= 2) & (first <= GOAL_DAYS))) or
            first[blocked].any() or not np.isfinite(worst[~blocked]).all()):
        raise ValueError('invalid target path summary')
    hits = first[first > 0]
    lows = worst[~blocked]
    counts = np.bincount(first, minlength=GOAL_DAYS+1)[1:].cumsum()
    return dict(hit_count=len(hits), unfilled=int(blocked.sum()), waiting=len(lows)-len(hits),
                cumulative=counts.tolist(), mean_days=float(hits.mean()) if len(hits) else None,
                median_days=float(np.median(hits)) if len(hits) else None,
                majority_day=int(np.argmax(counts>10)+1) if len(hits)>10 else None,
                mean_worst_pct=float(lows.mean()) if len(lows) else None,
                worst_pct=float(lows.min()) if len(lows) else None)


def _rise_stats(returns, excluded, minimum):
    """A flat or blocked trade stays in the denominator at zero."""
    n = np.isfinite(returns).sum(1)
    up = (returns > 0).sum(1)
    rate = up / np.maximum(n, 1)
    gain = 100 * np.where(returns > 0, returns, 0.).sum(1) / np.maximum(up, 1)
    eligible = np.flatnonzero((n >= minimum) & (2*up > n) & ~np.asarray(excluded, dtype=bool))
    return up, rate, gain, eligible


def rise_index(returns, excluded, minimum=20):
    """Historical v7 reference retained for reproducible comparisons."""
    up, rate, gain, eligible = _rise_stats(returns, excluded, minimum)
    index = rate * gain
    order = np.lexsort((eligible, -rate[eligible], -index[eligible]))
    return up, rate, gain, index, eligible[order]


def _similarity_pool(returns, scores, excluded, minimum_similarity):
    if minimum_similarity not in SIMILARITY_LEVELS or scores.shape != returns.shape or returns.ndim != 2 or returns.shape[1] > 20:
        raise ValueError('invalid similarity cutoff or analog shape')
    valid = np.isfinite(returns) & (scores >= minimum_similarity) & (scores <= 100)
    return _rise_stats(np.where(valid, returns, np.nan), excluded, 20)


def similarity_index(returns, scores, excluded, minimum_similarity=DEFAULT_SIMILARITY):
    """Historical v8 formula for frozen replay comparisons."""
    up, rate, gain, eligible = _similarity_pool(returns, scores, excluded, minimum_similarity)
    parts = np.full((len(scores), 3), np.nan)
    if len(eligible):
        # Pearson scores may sit in a very narrow band. Use the same rank scale
        # for all three signals so a large gain cannot overwhelm similarity.
        columns = np.column_stack((scores[eligible].mean(1), rate[eligible], gain[eligible]))
        parts[eligible] = (cross_section_ranks(columns) + .5) * [70, 20, 10]
        order = np.lexsort((eligible, -rate[eligible], -columns[:, 0], -parts[eligible].sum(1)))
        eligible = eligible[order]
    return up, rate, gain, parts.sum(1), eligible, parts


def gain_floor_counts(returns):
    """Count unrounded moves reaching the gain floor. Tolerance only covers floating-point errors at the boundary."""
    return np.count_nonzero(returns >= GAIN_FLOOR['minimum_pct']/100 - 1.e-12, axis=-1)


def sufficient_gains(up, strong):
    """The denominator for the magnitude gate is the rising subset, including every small rise."""
    return (up > 10) & (strong >= up * GAIN_FLOOR['fraction_of_rises'])


def early_close_counts(day2, day3):
    """Count each historical stock at its first qualifying close. Both returns use the day-1 open."""
    threshold = GOAL_POLICY['early_close_return'] - 1.e-12
    if day2.shape != day3.shape or not np.array_equal(np.isfinite(day2), np.isfinite(day3)):
        raise ValueError('day-2 and day-3 cases do not align')
    first = day2 >= threshold
    return first.sum(axis=-1), (~first & (day3 >= threshold)).sum(axis=-1)


def goal_index(returns, scores, excluded, fits, first_days, minimum_similarity=DEFAULT_SIMILARITY, *, early):
    """Rank one fixed horizon. Early closes are scored over all 20 cases."""
    up, rate, gain, eligible = _similarity_pool(returns, scores, excluded, minimum_similarity)
    if fits.shape != scores.shape or first_days.shape != scores.shape or early.shape != up.shape:
        raise ValueError('goal data and analogs do not align')
    # Apply to the already chosen cases, before computing any market percentiles.
    eligible = eligible[sufficient_gains(up[eligible], gain_floor_counts(returns[eligible]))]
    parts = np.full((len(scores), len(INDEX_POINTS)), np.nan)
    if len(eligible):
        days, match = first_days[eligible], fits[eligible]
        if (not np.all((match >= 0) & (match <= 100)) or not np.issubdtype(days.dtype, np.integer)
                or not np.all((days == 0) | ((days >= 2) & (days <= GOAL_DAYS)))):
            raise ValueError('invalid fit or goal day')
        shape = match.mean(1)
        pct = cross_section_ranks(np.column_stack((shape, rate[eligible], gain[eligible]))) + .5
        prob = (days > 0).mean(1)
        speed = np.where(days > 0, GOAL_DAYS+1-days, 0).mean(1)/(GOAL_DAYS-1)
        if not np.all((early[eligible] >= 0) & (early[eligible] <= 1)):
            raise ValueError('invalid early close frequency')
        parts[eligible] = np.column_stack((pct[:, 0], prob, speed, pct[:, 1], pct[:, 2], early[eligible])) * list(INDEX_POINTS.values())
        order = np.lexsort((eligible, -rate[eligible], -shape, -parts[eligible].sum(1)))
        eligible = eligible[order]
    return up, rate, gain, parts.sum(1), eligible, parts


def holding_period(entry, closes, blocked):
    """Compare four exits for exactly the same 20 cases. Entry is trading day one."""
    if entry.shape != (20,) or closes.shape != (20, 4) or blocked.shape != (20,):
        return None
    if not np.all(np.isfinite(entry) & (entry > 0)) or not np.all(np.isfinite(closes) & (closes > 0)):
        return None
    pay = closes / entry[:, None] - 1
    pay[np.asarray(blocked, dtype=bool)] = 0.
    pay[np.abs(pay) < 1e-12] = 0.
    rows = []
    for days, values in enumerate(pay.T, 2):
        rises = values[values > 0]
        rows.append(dict(days=days, positive_count=len(rises), gain_floor_count=int(gain_floor_counts(values)),
                         mean_return_pct=float(values.mean()*100),
                         median_return_pct=float(np.median(values)*100),
                         mean_gain_pct=float(rises.mean()*100) if len(rises) else None))
    suitable = [r for r in rows if sufficient_gains(r['positive_count'], r['gain_floor_count']) and r['mean_return_pct'] > 1e-10]
    best = max(suitable, key=lambda r:(r['positive_count'], r['mean_return_pct'], -r['days']), default=None)
    return dict(days=best['days'] if best else None, periods=rows)


def _gelu(z):
    return .5 * z * (1. + erf(z / math.sqrt(2.)))


def mlp_scores(inputs, nets):
    """Mean of frozen two-hidden-layer GELU networks (PyTorch Linear layout)."""
    total = np.zeros(len(inputs))
    for w1, b1, w2, b2, w3, b3 in nets:
        h = _gelu(inputs @ np.asarray(w1).T + b1)
        h = _gelu(h @ np.asarray(w2).T + b2)
        total += (h @ np.asarray(w3).T + b3)[:, 0]
    return total / len(nets)


def embed(close, high, low):
    """N x 60 bars -> unit full/tail log-close contours plus scaled change and range."""
    lc = np.log(np.asarray(close, dtype=np.float64))
    p = lc - lc.mean(1, keepdims=True); p /= np.maximum(np.sqrt((p * p).sum(1, keepdims=True)), 1e-9)
    t = lc[:, -20:] - lc[:, -20:].mean(1, keepdims=True); t /= np.maximum(np.sqrt((t * t).sum(1, keepdims=True)), 1e-9)
    m = np.column_stack([lc[:, -1] - lc[:, 0], np.log(np.max(high, 1) / np.min(low, 1)), lc[:, -1] - lc[:, -20]]) / .2
    return np.hstack([p, t, m]).astype(np.float32)


def similarity_score(distance_squared, reference=4.):
    """100 for identical windows, 0 at the typical distance of two unrelated windows (reference)."""
    return np.clip(100. * (1. - np.asarray(distance_squared) / reference), 0., 100.)


def window_feature_ranks(bars, valid):
    """S x T x 5 OHLCV panel and S x T mask of valid 60-bar windows ending at each column ->
    S x T x len(FEATURES) float16 within-column ranks (NaN where no valid window)."""
    out = np.full(valid.shape + (len(FEATURES),), np.nan, np.float16)
    for column in np.flatnonzero(valid.any(0)):
        rows = np.flatnonzero(valid[:, column])
        if column >= 59:
            out[rows, column] = cross_section_ranks(features(bars[rows, column - 59:column + 1])).astype(np.float16)
    return out


def outcome_ranks(close, labelled, horizon=5):
    """Within-column rank of each labelled window's next-horizon close return (market effect removed)."""
    out = np.full(labelled.shape, np.nan, np.float32)
    for column in np.flatnonzero(labelled.any(0)):
        rows = np.flatnonzero(labelled[:, column])
        out[rows, column] = cross_section_ranks(close[rows, column + horizon] / close[rows, column] - 1)
    return out


def up_limits(symbols, calendar):
    """Daily up-limit fraction per stock and session: main board 10%, STAR 20%, ChiNext 20% from 2020-08-24, Beijing 30%."""
    calendar = np.asarray(calendar, dtype='datetime64[D]')
    base = np.array([.2 if s.startswith(('688', '689', '300', '301', '302')) else .3 if s.startswith(('4', '8', '92')) else .1 for s in symbols])
    chinext = np.array([s.startswith(('300', '301', '302')) for s in symbols], bool)
    return np.where(chinext[:, None] & (calendar < np.datetime64('2020-08-24'))[None, :], .1, base[:, None])


def t1_blocked(entry, base, limits):
    """Include the boundary even if price division rounds down by a few ulps."""
    return entry / base - 1 >= limits - .005 - 1e-12


def t1_payoff(open_, close, labelled, limits, offsets=None):
    """Short-trade outcome of each labelled window under A-share T+1: buy at the next open, sell at the close two
    sessions later. A next open at the up-limit cannot be filled (payoff 0). Returns (payoff, payoff minus that
    day's mean over labelled windows). Remove later cash adjustments from both prices on the buy basis."""
    S, T = close.shape
    rows, ends = np.nonzero(labelled[:, :max(T - 2, 0)])
    shift = 0. if offsets is None else offsets[rows, ends + 1]
    entry = open_[rows, ends + 1] - shift
    base = close[rows, ends] - shift
    if np.any(entry <= 0) or np.any(base <= 0):
        raise ValueError('nonpositive trade basis')
    pay = (close[rows, ends + 2] - shift) / entry - 1
    pay[(np.abs(pay) < 1e-12) | t1_blocked(entry, base, limits[rows, ends + 1])] = 0.
    mean = np.bincount(ends, pay, T) / np.maximum(np.bincount(ends, minlength=T), 1)
    payoff = np.full((S, T), np.nan); excess = np.full((S, T), np.nan)
    payoff[rows, ends] = pay; excess[rows, ends] = pay - mean[ends]
    return payoff, excess


def window_embeddings(close, high, low, stock_rows, ends):
    """Embeddings of 60-bar windows ending at panel columns ends for panel rows stock_rows."""
    out = np.empty((len(ends), EMBED_DIM), dtype=np.float32)
    offsets = np.arange(-59, 1)
    for k in range(0, len(ends), 131072):
        r, e = stock_rows[k:k + 131072, None], ends[k:k + 131072, None] + offsets
        out[k:k + 131072] = embed(close[r, e], high[r, e], low[r, e])
    return out


def nearest_by_stock(queries, query_rows, embedder, hist_rows, hist_ends, k=1000, counter=None, on_block=None, workers=8,
                     candle_floor=None):
    """Exact best window per history stock for every query, then the k closest stocks.

    History windows must be sorted by (row, end). Stocks are grouped by window count and padded,
    so one matrix product plus min/argmin gives each stock's best window (earliest end on exact
    ties). Cost does not depend on k, unlike bound pruning. Distances use the query precision throughout.
    With candle_floor, refine ALL passing windows before picking one per history stock.
    Returned distances always describe the original 240-point shape, even after refinement.
    """
    from concurrent.futures import ThreadPoolExecutor
    queries = np.ascontiguousarray(queries); query_rows = np.asarray(query_rows)
    if candle_floor is not None:
        if queries.dtype != np.float64 or queries.shape[1] != 240 or candle_floor not in SIMILARITY_LEVELS:
            raise ValueError('candle refinement requires 60 double-precision OHLC bars and a valid floor')
        bound = 2*(1-candle_floor/100) + 1e-10
    nq = len(queries); qn = (queries ** 2).sum(1)
    stocks, first, count = np.unique(hist_rows, return_index=True, return_counts=True)
    ns = len(stocks)
    best_d = np.full((nq, ns), np.inf, queries.dtype); best_w = np.full((nq, ns), -1, np.int64)
    if counter is not None:
        counter['analog_windows_total'] = int(len(hist_ends)); counter['analog_windows_done'] = 0
    order = np.argsort(count, kind='stable'); start = 0
    while start < ns:
        length = int(count[order[start]]); stop = start + 1
        while stop < ns and (stop - start + 1) * int(count[order[stop]]) <= 65536:
            stop += 1
        group = order[start:stop]; length = int(count[group].max())
        index = first[group][:, None] + np.arange(length)[None, :]
        pad = np.arange(length)[None, :] >= count[group][:, None]
        index = np.where(pad, first[group][:, None], index)  # padded slots repeat a real window, masked below
        h = embedder(hist_rows[index.ravel()], hist_ends[index.ravel()]).astype(queries.dtype, copy=False)
        hn = (h ** 2).sum(1)

        def part(a):
            d = queries[a:a + 128] @ h.T
            d *= -2.; d += qn[a:a + 128, None]; d += hn[None, :]
            d = d.reshape(len(d), len(group), length); d[:, pad] = np.inf
            j = np.argmin(d, axis=2)
            cost = np.take_along_axis(d, j[..., None], 2)[..., 0]
            if candle_floor is not None:
                # Screen stock pairs cheaply, then compare all passing windows in each pair.
                # Negative fit keys precede all non-qualifying raw distances.
                qi, si = np.nonzero(cost <= bound)
                step = max(1, 65536//length)
                for z in range(0, len(qi), step):
                    q, s = qi[z:z+step], si[z:z+step]
                    sub = d[q, s]
                    ii, ww = np.nonzero(sub <= bound)
                    for k0 in range(0, len(ii), 4096):
                        u, w = ii[k0:k0+4096], ww[k0:k0+4096]
                        left, right = queries[a+q[u]], h[s[u]*length+w]
                        dist = ((left-right)**2).sum(1)
                        path = similarity_score(dist, 2.)
                        fit = candle_fit(left, right, path, candle_floor)[0]
                        sub[u, w] = np.where(path >= candle_floor, -fit, dist)
                    j[q, s] = np.argmin(sub, axis=1)
                    cost[q, s] = sub[np.arange(len(q)), j[q, s]]
            best_d[a:a + 128, group] = cost
            best_w[a:a + 128, group] = index[np.arange(len(group))[None, :], j]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(part, range(0, nq, 128)))
        if counter is not None:
            counter['scored_windows'] = counter.get('scored_windows', 0) + nq * int(count[group].sum())
            counter['analog_windows_done'] += int(count[group].sum())
            if on_block is not None:
                on_block()
        start = stop
    best_d[stocks[None, :] == query_rows[:, None]] = np.inf  # never a target's own history
    kk = min(k, ns)
    pick = np.argsort(best_d, axis=1, kind="stable")[:, :kk]
    windows = np.take_along_axis(best_w, pick, 1)
    finite = np.isfinite(np.take_along_axis(best_d, pick, 1))
    rows = np.where(finite, hist_rows[np.maximum(windows, 0)], -1); ends = np.where(finite, hist_ends[np.maximum(windows, 0)], -1)
    exact = np.full(rows.shape, np.inf)
    for a in range(0, nq, 128):
        sl = slice(a, a + 128); ok = finite[sl]
        if ok.any():
            emb = embedder(rows[sl][ok], ends[sl][ok]).astype(np.float64)
            qi = np.nonzero(ok)[0]
            exact[sl][ok] = ((emb - queries[sl][qi].astype(np.float64)) ** 2).sum(1)
    if candle_floor is None:
        order2 = np.lexsort((rows, exact), axis=1)
        rows, ends, exact = (np.take_along_axis(v, order2, 1) for v in (rows, ends, exact))
    if kk < k:
        pad = ((0, 0), (0, k - kk))
        rows, ends, exact = np.pad(rows, pad, constant_values=-1), np.pad(ends, pad, constant_values=-1), np.pad(exact, pad, constant_values=np.inf)
    return rows, ends, exact


def nearest_analogs(queries, query_rows, embedder, hist_rows, hist_ends, k=20, counter=None, on_block=None):
    """Exact k nearest distinct history stocks (best window each) for every query embedding.

    A strided sample gives each query a valid upper bound on its k-th distance (a subset can
    only be farther), then one exact pass keeps every window under that bound. Float32
    products only shortlist; the final order uses float64 distances.
    embedder(rows, ends) returns float32 embeddings of those history windows (same space as queries).
    Returns (rows, ends, distance_squared), each queries x k; missing slots have row -1.
    """
    queries = np.asarray(queries, dtype=np.float32)
    query_rows = np.asarray(query_rows)
    nq = len(queries)
    qn = (queries ** 2).sum(1)

    def scan(rows, ends, bound=None, keep_top=None):
        found = []
        if counter is not None and keep_top is None:
            counter['analog_windows_total'] = int(len(ends)); counter['analog_windows_done'] = 0
        for start in range(0, len(ends), 65536):
            hr, he = rows[start:start + 65536], ends[start:start + 65536]
            h = embedder(hr, he)
            hn = (h ** 2).sum(1)
            for a in range(0, nq, 512):
                d = queries[a:a + 512] @ h.T
                d *= -2.; d += qn[a:a + 512, None]; d += hn[None, :]
                if keep_top is not None:
                    top = min(keep_top, d.shape[1])
                    j = np.argpartition(d, top - 1, axis=1)[:, :top] if top < d.shape[1] else np.broadcast_to(np.arange(d.shape[1]), d.shape)
                    qi = np.repeat(np.arange(a, a + len(d)), top); wi = j.ravel()
                else:
                    qi, wi = np.nonzero(d <= bound[a:a + 512, None])
                    qi = qi + a
                own = hr[wi] == query_rows[qi]  # never compare a target with its own history
                qi, wi = qi[~own], wi[~own]
                if len(qi):
                    diff = queries[qi].astype(np.float64) - h[wi].astype(np.float64)
                    found.append((qi, hr[wi], he[wi], (diff * diff).sum(1)))
            if counter is not None and keep_top is None:
                counter['scored_windows'] = counter.get('scored_windows', 0) + nq * len(he)
                counter['analog_windows_done'] += len(he)
                if on_block is not None:
                    on_block()
        if not found:
            return np.empty(0, int), np.empty(0, int), np.empty(0, int), np.empty(0)
        return tuple(np.concatenate(v) for v in zip(*found))

    def best(qi, hr, he, d):
        # one window per (query, history stock): smallest distance, earliest end on ties
        order = np.lexsort((he, d, hr, qi)); qi, hr, he, d = qi[order], hr[order], he[order], d[order]
        first = np.ones(len(qi), bool); first[1:] = (qi[1:] != qi[:-1]) | (hr[1:] != hr[:-1])
        qi, hr, he, d = qi[first], hr[first], he[first], d[first]
        order = np.lexsort((hr, d, qi)); qi, hr, he, d = qi[order], hr[order], he[order], d[order]
        rank = np.arange(len(qi)) - np.searchsorted(qi, qi)
        keep = rank < k
        rows = np.full((nq, k), -1); ends = np.full((nq, k), -1); dist = np.full((nq, k), np.inf)
        rows[qi[keep], rank[keep]] = hr[keep]; ends[qi[keep], rank[keep]] = he[keep]; dist[qi[keep], rank[keep]] = d[keep]
        return rows, ends, dist

    sample = np.flatnonzero(hist_ends % 20 == 0)
    _, _, dist = best(*scan(hist_rows[sample], hist_ends[sample], keep_top=4 * k))
    # float32 shortlist tolerance: |d| <= ~10, rounding < 1e-4; 1e-3 is generous.
    bound = (dist[:, -1] + 1e-3).astype(np.float32)
    bound[~np.isfinite(bound)] = np.inf  # fewer than k sampled stocks: that query is not pruned
    return best(*scan(hist_rows, hist_ends, bound))
