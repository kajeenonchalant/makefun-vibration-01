"""Vibration trend classification and onset estimation.

Reads a JSON line (timestamps, values) from each .in file in
MAKEFUN_INPUT_DIR and writes a JSON line (label, onset_time) to the
matching .out file. Work is in log space: floor readings and glitches
are cleaned, rules A/B apply, then binned prefix-sum scans test step,
rise and spike shapes under the confirmation gates; a clear tail-only
departure is rule C, and unconfirmable strong patterns are ambiguous.
"""
import json, math, os
from statistics import median as med


def psums(ts, ys, ws):
    """Prefix sums of w, wt, wy, wtt, wty, wyy for segment fits."""
    P = [[0.0] for _ in range(6)]
    for t, y, w in zip(ts, ys, ws):
        v = (w, w * t, w * y, w * t * t, w * t * y, w * y * y)
        for k in range(6):
            P[k].append(P[k][-1] + v[k])
    return P


def seg(P, a, b):
    return [P[k][b] - P[k][a] for k in range(6)]


def mean(P, a, b):
    w, _, sy, _, _, _ = seg(P, a, b)
    return sy / w if w else 0.0


def sse_c(P, a, b):
    w, _, sy, _, _, syy = seg(P, a, b)
    return max(0.0, syy - sy * sy / w) if w else 0.0


def sse_l(P, a, b):
    w, st, sy, stt, sty, syy = seg(P, a, b)
    if not w:
        return 0.0
    c = syy - sy * sy / w
    x = stt - st * st / w
    return max(0.0, c - (sty - st * sy / w) ** 2 / x) if x > 1e-12 else max(0.0, c)


def slope(P, a, b):
    w, st, sy, stt, sty, _ = seg(P, a, b)
    x = stt - st * st / w if w else 0.0
    return (sty - st * sy / w) / x if x > 1e-12 else 0.0


def active_mask(ts, ys):
    """False for low inactive floor readings: a group split off by a
    large gap in sorted log values that is interleaved with the higher
    readings in time, or a tight cluster far below them at an end."""
    n = len(ts)
    act = [True] * n
    for _ in range(2):
        idx = [i for i in range(n) if act[i]]
        if len(idx) < 8:
            break
        order = sorted(idx, key=lambda i: ys[i])
        gaps = sorted(((ys[order[k + 1]] - ys[order[k]], k)
                       for k in range(len(order) - 1)), reverse=True)
        done = False
        for gap, k in gaps:
            if gap < 0.65:
                break
            low, high = order[:k + 1], order[k + 1:]
            if len(high) < 4:
                continue
            low_set = set(low)
            flags = [i in low_set for i in idx]
            run = 0
            while run < len(flags) and flags[run]:
                run += 1
            tail = 0
            while tail < len(flags) - run and flags[-1 - tail]:
                tail += 1
            vals = sorted(ys[i] for i in low)
            core = vals[len(vals) // 2] - vals[0]
            interior = (run + tail <= max(2, len(low) // 4)
                        and len(low) <= 0.62 * len(idx))
            lead = med([ys[i] for i in high]) - med(vals) > 1.8 and core < 0.7
            if interior or lead:
                for i in low:
                    act[i] = False
                done = True
                break
        if not done:
            break
    # Local low modes: readings far below their time neighbours, with
    # higher readings on both sides, are floor or cycle troughs even
    # when they overlap the operating level in sorted order.
    idx = [i for i in range(n) if act[i]]
    if len(idx) >= 12:
        marked = []
        for p, i in enumerate(idx):
            nb = [idx[q] for q in range(max(0, p - 10),
                    min(len(idx), p + 11)) if q != p]
            if len(nb) < 8:
                continue
            nv = sorted(ys[j] for j in nb)
            if nv[(3 * len(nv)) // 4] - ys[i] <= 0.75:
                continue
            before = sum(1 for j in nb if ts[j] < ts[i]
                         and ys[j] > ys[i] + 0.75)
            after = sum(1 for j in nb if ts[j] > ts[i]
                        and ys[j] > ys[i] + 0.75)
            if before >= 2 and after >= 2:
                marked.append(i)
        if 0 < len(marked) <= 0.5 * len(idx) and len(idx) - len(marked) >= 8:
            for i in marked:
                act[i] = False
    return act


def deglitch(ys):
    """Keep-mask dropping isolated glitches: one reading far from two
    neighbours that agree with each other (endpoints likewise)."""
    keep = [True] * len(ys)
    for _ in range(3):
        idx = [i for i in range(len(ys)) if keep[i]]
        if len(idx) < 4:
            break
        drop = []
        for p in range(len(idx)):
            i = idx[p]
            near = med([ys[idx[q]] for q in range(max(0, p - 4),
                        min(len(idx), p + 5)) if q != p])
            if abs(ys[i] - near) <= 0.45:
                continue
            if 0 < p < len(idx) - 1:
                a, b, lim = ys[idx[p - 1]], ys[idx[p + 1]], 0.50
            elif p == 0:
                a, b, lim = ys[idx[1]], ys[idx[2]], 0.60
            else:
                a, b, lim = ys[idx[-2]], ys[idx[-3]], 0.60
            if abs(a - b) < 0.30 and (ys[i] - max(a, b) > lim
                                     or min(a, b) - ys[i] > lim):
                drop.append(i)
        if not drop:
            break
        for i in drop:
            keep[i] = False
    return keep


def noise(ts, ys):
    """Robust log-noise scale from short-lag differences."""
    d = [abs(ys[i] - ys[i - 1]) for i in range(1, len(ys))
         if ts[i] - ts[i - 1] <= 3.0]
    if len(d) < 5:
        d = [abs(ys[i] - ys[i - 1]) for i in range(1, len(ys))]
    return max(0.015, min(0.60, 1.4826 * med(d) / math.sqrt(2))) if d else 0.05


def rolling_med(ct, cy, half=10.0):
    """Median of the log values within +/- half days of each time."""
    from bisect import bisect_left, insort
    n = len(ct)
    sm = [0.0] * n
    win = []
    lo = hi = 0
    for i in range(n):
        while hi < n and ct[hi] <= ct[i] + half:
            insort(win, cy[hi])
            hi += 1
        while ct[lo] < ct[i] - half:
            del win[bisect_left(win, cy[lo])]
            lo += 1
        sm[i] = med(win) if len(win) >= 3 else cy[i]
    return sm


def rise_onset(ct, cy, k0, s, width=1):
    """Locate where a confirmed rise first departs from its baseline.

    A clean baseline takes the sharper flat+linear split near the scan
    estimate; a dirty one (shifting operating levels) instead uses the
    first point whose +/-10 day rolling median leaves the baseline
    band and never falls back near the baseline afterwards.
    """
    n = len(ct)
    F = psums(ct, cy, [1.0] * n)
    pre = sorted(cy[:max(6, k0)])
    p95 = pre[min(len(pre) - 1, int(0.95 * len(pre)))]
    dirt = (p95 - med(pre)) / max(s, 0.02)
    if dirt <= 2.6:
        best = None
        span = max(12, 3 * width)
        for k in range(max(1, k0 - span), min(n - 3, k0 + span) + 1):
            if k < 6 or n - k < 7:
                continue
            if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
                continue
            if slope(F, k, n) <= 0:
                continue
            e = sse_c(F, 0, k) + sse_l(F, k, n)
            if best is None or e < best[0]:
                best = (e, k)
        return best[1] if best else k0
    chunk = max(1, (n + 1999) // 2000)
    if chunk > 1:
        dt = [med(ct[i:i + chunk]) for i in range(0, n, chunk)]
        dy = [med(cy[i:i + chunk]) for i in range(0, n, chunk)]
    else:
        dt, dy = ct, cy
    sm = rolling_med(dt, dy)
    m = len(dt)
    anchor = max(6, min(m - 1, (k0 + chunk - 1) // chunk))
    base = med(sm[:anchor])
    ordered = sorted(sm[:anchor])
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    thr = max(base + max(0.18, 3.0 * s), p95 + max(0.05, s))
    floor = base + 0.45 * (thr - base)
    suf = [float("inf")] * (m + 1)
    for i in range(m - 1, -1, -1):
        suf[i] = min(sm[i], suf[i + 1])
    for i in range(m):
        raw = min(n - 1, i * chunk)
        if raw < 6 or n - raw < 7:
            continue
        if ct[raw - 1] - ct[0] < 10.0 or ct[-1] - ct[raw] < 14.0:
            continue
        if sm[i] > thr and suf[i] > floor:
            return raw
    return k0


def classify(ts, vs):
    ys_all = [math.log(v) for v in vs]
    act = active_mask(ts, ys_all)
    at = [ts[i] for i in range(len(ts)) if act[i]]
    ay = [ys_all[i] for i in range(len(ts)) if act[i]]
    # Rules A and B on the active readings, glitches included.
    if len(at) < 15 or at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    keep = deglitch(ay)
    ct = [at[k] for k in range(len(at)) if keep[k]]
    cy = [ay[k] for k in range(len(at)) if keep[k]]
    n = len(ct)
    if n < 10:
        return "insufficient_data", None
    s = noise(ct, cy)
    thr = max(0.12, 4.0 * s)
    # Bin to at most 150 median bins, keeping cleaned-index ranges.
    if n <= 150:
        bt, by, bw = list(ct), list(cy), [1] * n
        bs, be = list(range(n)), [i + 1 for i in range(n)]
    else:
        ch = (n + 149) // 150
        bt, by, bw, bs, be = [], [], [], [], []
        for i in range(0, n, ch):
            j = min(n, i + ch)
            bt.append(med(ct[i:j])); by.append(med(cy[i:j]))
            bw.append(j - i); bs.append(i); be.append(j)
    m = len(bt)
    B = psums(bt, by, [float(w) for w in bw])
    F = psums(ct, cy, [1.0] * n)
    total = sse_c(B, 0, m)

    def pre_ok(k):
        c = be[k - 1]
        return c >= 6 and ct[c - 1] - ct[0] >= 10.0

    def post_ok(k):
        st = bs[k]
        return n - st >= 7 and ct[-1] - ct[st] >= 14.0

    def onset(k):
        return 0.5 * (ct[k - 1] + ct[k]) if 0 < k < n else ct[min(k, n - 1)]

    def walk(k, base, effect, frac):
        lim = base + frac * effect
        while k - 1 >= 6 and ct[k - 2] - ct[0] >= 10.0 and cy[k - 1] > lim:
            k -= 1
        return k

    # Step scan: flat then flat, higher, still high at the end.
    step = None
    for k in range(1, m):
        if not (pre_ok(k) and post_ok(k)):
            continue
        d = mean(B, k, m) - mean(B, 0, k)
        if d <= 0:
            continue
        tailn = max(1, (m - k) // 4)
        if mean(B, m - tailn, m) - mean(B, 0, k) < 0.55 * d:
            continue
        e = sse_c(B, 0, k) + sse_c(B, k, m)
        if step is None or e < step[0]:
            step = (e, k, d)
    # Rise scan: flat then linear, rising to the end.
    rise = None
    for k in range(1, m - 2):
        if not (pre_ok(k) and post_ok(k)):
            continue
        sl = slope(B, k, m)
        if sl <= 0:
            continue
        gain = sl * (bt[-1] - bt[k])
        end = mean(B, m - max(1, m // 6), m) - mean(B, 0, k)
        if gain <= 0 or end <= 0:
            continue
        e = sse_c(B, 0, k) + sse_l(B, k, m)
        if rise is None or e < rise[0]:
            rise = (e, k, gain, end)
    # Spike scan: flat, elevated, then recovered toward baseline.
    spike = spike_any = None
    for k in range(1, m - 1):
        if not pre_ok(k):
            continue
        base = mean(B, 0, k)
        for r in range(k + 1, m):
            if be[r - 1] - bs[k] < 3 or n - bs[r] < 3:
                continue
            elev = mean(B, k, r) - base
            if elev < max(0.18, 5.0 * s):
                continue
            if mean(B, r, m) - base > 0.45 * elev:
                continue
            if ct[be[r - 1] - 1] - ct[bs[k]] < 1.0:
                continue
            e = sse_c(B, 0, k) + sse_c(B, k, r) + sse_c(B, r, m)
            if spike_any is None or e < spike_any[0]:
                spike_any = (e, k, r, elev)
            if post_ok(k) and (spike is None or e < spike[0]):
                spike = (e, k, r, elev)

    def transient(cand):
        """A brief elevation right after a gap, decaying from its first
        reading, is a restart transient rather than a spike."""
        _, k, r, elev = cand
        k0, k1 = bs[k], bs[r]
        if k0 < 6 or k1 - k0 < 2:
            return False
        dts = [ct[i] - ct[i - 1] for i in range(1, k0)]
        mid = cy[k0:k1]
        decay = mid[-1] < mid[0] - 0.30 * elev and all(
            mid[j + 1] <= mid[j] + 0.35 * elev for j in range(len(mid) - 1))
        return (ct[k0] - ct[k0 - 1] > max(5.0, 6.0 * med(dts))
                and ct[k1 - 1] - ct[k0] < 7.0 and decay)

    if spike is not None and transient(spike):
        spike = None
    if spike_any is not None and transient(spike_any):
        spike_any = None

    step_ok = step is not None and step[2] >= thr and step[0] < total
    rise_ok = (rise is not None and rise[2] >= max(0.22, 6.0 * s)
               and rise[3] >= max(0.18, 5.0 * s))
    spike_ok = False
    if spike is not None:
        ref = min([x[0] for x in (step, rise) if x is not None] + [total])
        spike_ok = spike[0] < 0.80 * ref
    if spike_ok:
        _, k, _, elev = spike
        kk = walk(bs[k], mean(F, 0, bs[k]), elev, 0.30)
        return "spike_recovery", onset(kk)
    if rise_ok and (not step_ok or rise[0] < 0.85 * step[0]):
        # A rise whose last stretch is flat is a ramped step instead.
        st = bs[rise[1]]
        tail_from = st + int(0.6 * (n - st))
        if step is not None and tail_from < n - 2:
            late = mean(F, tail_from, n) - mean(
                F, st + int(0.3 * (n - st)), tail_from)
            if late < 0.25 * rise[2] and step[2] >= thr:
                kk = walk(bs[step[1]], mean(F, 0, bs[step[1]]), step[2], 0.15)
                return "step_stable", onset(kk)
        kk = rise_onset(ct, cy, bs[rise[1]], s,
                        be[rise[1]] - bs[rise[1]])
        return "sustained_rise", onset(kk)
    if step_ok:
        k = bs[step[1]]
        # A step whose post segment keeps rising is a sustained rise.
        if rise_ok and n - k >= 9:
            post = cy[k:]
            th = len(post) // 3
            mid_g = med(post[th:2 * th]) - med(post[:th])
            late_g = med(post[2 * th:]) - med(post[th:2 * th])
            if mid_g > max(0.10, 3.0 * s) and late_g > max(0.03, s):
                kk = rise_onset(ct, cy, bs[rise[1]], s,
                                be[rise[1]] - bs[rise[1]])
                return "sustained_rise", onset(kk)
        kk = walk(k, mean(F, 0, k), step[2], 0.15)
        return "step_stable", onset(kk)

    # No confirmed change: rule C / ambiguous tail, then ambiguity.
    if tail_departure(ct, cy, s, at):
        return "insufficient_data", None
    if spike_any is not None and spike_any[3] >= max(0.25, 6.0 * s):
        return "insufficient_data", None
    if step is not None and step[2] >= max(0.30, 8.0 * s):
        return "insufficient_data", None
    if rise is not None and rise[2] >= max(0.35, 8.0 * s):
        return "insufficient_data", None
    return "no_change", None


def tail_departure(ct, cy, s, at):
    """True when a clear upward departure is confined to the very end:
    rule C (2-5 elevated readings, under 7 days by the rule's midpoint
    test on the full active timestamps) or the ambiguous zone beside
    it. Restart decays and returns to an earlier high regime skip."""
    n = len(ct)
    hi_y = max(0.15, 4.0 * s)
    for length in range(2, 13):
        if length >= n - 5:
            break
        tail_y, pre_y = cy[n - length:], cy[:n - length]
        base = med(pre_y)
        elev = med(tail_y) - base
        if elev < max(0.20, 5.0 * s):
            continue
        above = sum(1 for y in tail_y if y > base + hi_y)
        if above < length and (above < length - 1 or length > 3):
            continue
        if pre_y[-1] > base + hi_y:
            continue
        if max(tail_y) - tail_y[-1] > max(0.15, 3.0 * s) and tail_y[-1] < tail_y[0]:
            continue  # restart transient: peaks and decays away
        earlier = any(med(cy[j:j + 5]) > base + 0.7 * elev
                      for j in range(0, n - length - 4))
        if earlier:
            continue
        first_t = ct[n - length]
        pos = 0
        for i, t in enumerate(at):
            if t < first_t:
                pos = i
            else:
                break
        mid = 0.5 * (at[pos] + first_t)
        if at[-1] - mid < 7.0:
            return True
        return length <= 6 or ct[-1] - first_t < 14.0
    return False


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        label, onset = classify(ts, vs)
        if onset is not None:
            onset = max(ts[0], min(ts[-1], onset))
        out = {"label": label, "onset_time": onset}
        path = os.path.join(out_dir, name[:-3] + ".out")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
