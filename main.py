"""Vibration trend classification and onset estimation.

Reads a JSON line with "timestamps" and "values" from a .in file and writes
a JSON line with "label" and "onset_time" to the matching .out file.

Method outline:
  * Work with log amplitudes, where multiplicative noise and level shifts
    become additive.
  * Separate inactive "floor" readings (a tight low cluster that is far
    below the operating level, interleaved with it in time, bracketing it,
    or preceding it by a very large ratio) from active readings.
  * Remove isolated sensor glitches (single readings far from two
    neighbours that agree with each other).
  * Apply the insufficient-data rules A and B on the active readings.
  * Bin the cleaned active series and scan three changepoint models with
    prefix-sum segment costs: a level step, a flat-then-linear rise, and a
    step-up-then-recover spike.  Confirm a change only when the reading
    counts and time spans required by the rules are present.
  * Refine the onset at full resolution and report the midpoint between
    the last pre-departure and first post-departure active readings.
  * If no change is confirmed, look for a clear upward departure confined
    to the very end of the series (rule C and the ambiguous zone next to
    it) before settling on no_change.
"""

import json
import math
import os


# ---------------------------------------------------------------- helpers

def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def mean(xs):
    return sum(xs) / len(xs)


class SegSums:
    """Prefix sums that give constant / linear fit SSE for any segment."""

    def __init__(self, ts, ys, ws=None):
        n = len(ts)
        if ws is None:
            ws = [1.0] * n
        self.pw = [0.0] * (n + 1)
        self.pt = [0.0] * (n + 1)
        self.py = [0.0] * (n + 1)
        self.ptt = [0.0] * (n + 1)
        self.pty = [0.0] * (n + 1)
        self.pyy = [0.0] * (n + 1)
        for i in range(n):
            w = ws[i]
            t = ts[i]
            y = ys[i]
            self.pw[i + 1] = self.pw[i] + w
            self.pt[i + 1] = self.pt[i] + w * t
            self.py[i + 1] = self.py[i] + w * y
            self.ptt[i + 1] = self.ptt[i] + w * t * t
            self.pty[i + 1] = self.pty[i] + w * t * y
            self.pyy[i + 1] = self.pyy[i] + w * y * y

    def _sums(self, a, b):
        return (
            self.pw[b] - self.pw[a],
            self.pt[b] - self.pt[a],
            self.py[b] - self.py[a],
            self.ptt[b] - self.ptt[a],
            self.pty[b] - self.pty[a],
            self.pyy[b] - self.pyy[a],
        )

    def mean(self, a, b):
        w, _, sy, _, _, _ = self._sums(a, b)
        if w <= 0:
            return 0.0
        return sy / w

    def sse_const(self, a, b):
        w, _, sy, _, _, syy = self._sums(a, b)
        if w <= 0:
            return 0.0
        return max(0.0, syy - sy * sy / w)

    def sse_linear(self, a, b):
        w, st, sy, stt, sty, syy = self._sums(a, b)
        if w <= 0:
            return 0.0
        syy_c = syy - sy * sy / w
        sxx = stt - st * st / w
        if sxx <= 1e-12:
            return max(0.0, syy_c)
        sxy = sty - st * sy / w
        return max(0.0, syy_c - sxy * sxy / sxx)

    def slope(self, a, b):
        w, st, sy, stt, sty, _ = self._sums(a, b)
        if w <= 0:
            return 0.0
        sxx = stt - st * st / w
        if sxx <= 1e-12:
            return 0.0
        return (sty - st * sy / w) / sxx


# ------------------------------------------------------- series cleaning

def find_active(ts, ys):
    """Boolean mask of active readings; low floor readings are excluded.

    A low group counts as floor when there is a large gap in the sorted
    log values at the bottom of the range and either the group overlaps
    the higher readings in time (inactive periods, cycle troughs) or it
    sits entirely before them with a very large level ratio and a tight
    spread (a long inactive lead-in).
    """
    n = len(ts)
    active = [True] * n
    for _ in range(3):
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 8:
            break
        order = sorted(idx, key=lambda i: ys[i])
        candidates = []
        for pos in range(len(order) - 1):
            gap = ys[order[pos + 1]] - ys[order[pos]]
            if gap >= 0.65:
                candidates.append((gap, pos))
        candidates.sort(reverse=True)
        chosen = None
        for gap, pos in candidates:
            low = order[: pos + 1]
            high = order[pos + 1:]
            if len(high) < 4:
                continue
            low_vals = [ys[i] for i in low]
            low_med = median(low_vals)
            high_med = median([ys[i] for i in high])
            low_spread = max(low_vals) - min(low_vals)
            low_t = [ts[i] for i in low]
            high_t = [ts[i] for i in high]
            # Floor / trough readings form runs in the interior of the
            # series, with higher readings on both sides.  A baseline
            # that a spike rises from (or a step rises from) instead
            # forms the runs touching the start and/or the end.
            low_set = set(low)
            flags = [i in low_set for i in idx]
            first_run = 0
            while first_run < len(flags) and flags[first_run]:
                first_run += 1
            last_run = 0
            while last_run < len(flags) - first_run and flags[-1 - last_run]:
                last_run += 1
            end_low = first_run + last_run
            interior = end_low <= max(2, 0.25 * len(low)) and len(
                low
            ) <= 0.62 * len(idx)
            # Tightness is judged on the cluster's core: a floor can
            # carry a sparse spin-up tail above its tight core.
            core = low_vals[: max(2, len(low_vals) // 2)]
            core_spread = max(core) - min(core)
            if interior and first_run < len(flags):
                chosen = low
            elif high_med - low_med > 1.8 and core_spread < 0.7:
                # A huge, tight low cluster that sits almost entirely
                # before the higher readings is an inactive lead-in
                # (a genuine step's lower plateau is kept unless the
                # jump is enormous); symmetrically at the end, it is
                # the machine switching off.  A few stray low readings
                # inside the active period do not change this.
                low_after = sum(1 for t in low_t if t > min(high_t))
                high_after = sum(1 for t in high_t if t > min(low_t))
                if low_after <= 0.2 * len(low) or high_after <= 0.2 * len(high):
                    chosen = low
            if chosen:
                break
        if not chosen:
            break
        for i in chosen:
            active[i] = False

    # Local low modes: cycle troughs and interleaved floor readings can
    # overlap the operating level in sorted order (so no global gap),
    # yet at any moment they sit far below the readings around them.
    idx = [i for i in range(n) if active[i]]
    if len(idx) >= 12:
        marked = []
        for pos, i in enumerate(idx):
            lo = max(0, pos - 10)
            hi = min(len(idx), pos + 11)
            neigh = [idx[p] for p in range(lo, hi) if p != pos]
            if len(neigh) < 8:
                continue
            nvals = sorted(ys[j] for j in neigh)
            q75 = nvals[(3 * len(nvals)) // 4]
            if q75 - ys[i] <= 0.75:
                continue
            before = [j for j in neigh if ts[j] < ts[i] and ys[j] > ys[i] + 0.75]
            after = [j for j in neigh if ts[j] > ts[i] and ys[j] > ys[i] + 0.75]
            if len(before) >= 2 and len(after) >= 2:
                marked.append(i)
        if 0 < len(marked) <= 0.5 * len(idx) and len(idx) - len(marked) >= 8:
            for i in marked:
                active[i] = False
    return active


def remove_glitches(ys):
    """Mask of non-glitch points in an active series (log values).

    A glitch is a single reading far from both neighbours while those
    neighbours agree with each other, or a lone deviant endpoint.
    """
    n = len(ys)
    keep = [True] * n
    changed = True
    while changed:
        changed = False
        idx = [i for i in range(n) if keep[i]]
        if len(idx) < 4:
            break
        def window_median(pos):
            lo = max(0, pos - 4)
            hi = min(len(idx), pos + 5)
            vals = [ys[idx[p]] for p in range(lo, hi) if p != pos]
            return median(vals)

        drop = []
        for pos in range(1, len(idx) - 1):
            i = idx[pos]
            p = ys[idx[pos - 1]]
            q = ys[idx[pos + 1]]
            if abs(p - q) < 0.30 and (
                ys[i] - max(p, q) > 0.50 or min(p, q) - ys[i] > 0.50
            ) and abs(ys[i] - window_median(pos)) > 0.45:
                drop.append(i)
        first = idx[0]
        a, b = ys[idx[1]], ys[idx[2]]
        if abs(a - b) < 0.30 and (
            ys[first] - max(a, b) > 0.60 or min(a, b) - ys[first] > 0.60
        ) and abs(ys[first] - window_median(0)) > 0.45:
            drop.append(first)
        last = idx[-1]
        a, b = ys[idx[-2]], ys[idx[-3]]
        if abs(a - b) < 0.30 and (
            ys[last] - max(a, b) > 0.60 or min(a, b) - ys[last] > 0.60
        ) and abs(ys[last] - window_median(len(idx) - 1)) > 0.45:
            drop.append(last)
        for i in drop:
            keep[i] = False
            changed = True
    return keep


def noise_scale(ts, ys):
    """Robust scale of the log series from short-lag differences."""
    diffs = []
    for i in range(1, len(ys)):
        if ts[i] - ts[i - 1] <= 3.0:
            diffs.append(abs(ys[i] - ys[i - 1]))
    if len(diffs) < 5:
        diffs = [abs(ys[i] - ys[i - 1]) for i in range(1, len(ys))]
    if not diffs:
        return 0.05
    s = 1.4826 * median(diffs) / math.sqrt(2.0)
    return max(0.015, min(0.60, s))


# ------------------------------------------------------------- binning

def make_bins(ts, ys, max_bins=220):
    """Aggregate consecutive points into bins of median time / log value.

    Returns (bin_t, bin_y, bin_w, bin_start, bin_end) where start/end are
    index ranges into the cleaned series.
    """
    n = len(ts)
    if n <= max_bins:
        return (
            list(ts),
            list(ys),
            [1] * n,
            list(range(n)),
            [i + 1 for i in range(n)],
        )
    chunk = (n + max_bins - 1) // max_bins
    bt, by, bw, bs, be = [], [], [], [], []
    i = 0
    while i < n:
        j = min(n, i + chunk)
        bt.append(median(ts[i:j]))
        by.append(median(ys[i:j]))
        bw.append(j - i)
        bs.append(i)
        be.append(j)
        i = j
    return bt, by, bw, bs, be


# --------------------------------------------------------- classification

def classify(ts, vs):
    """Return (label, onset_time) for one series."""
    n_all = len(ts)
    ys_all = [math.log(v) for v in vs]

    active = find_active(ts, ys_all)
    a_idx = [i for i in range(n_all) if active[i]]
    at = [ts[i] for i in a_idx]
    ay = [ys_all[i] for i in a_idx]

    # Rules A and B use the active readings, glitches included.
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    keep = remove_glitches(ay)
    c_idx = [k for k in range(len(at)) if keep[k]]
    ct = [at[k] for k in c_idx]
    cy = [ay[k] for k in c_idx]
    n = len(ct)
    if n < 10:
        return "insufficient_data", None

    s = noise_scale(ct, cy)
    level_thr = max(0.12, 4.0 * s)

    bt, by, bw, bstart, bend = make_bins(ct, cy)
    m = len(bt)
    seg = SegSums(bt, by, [float(w) for w in bw])
    full = SegSums(ct, cy)

    def pre_ok(sbin):
        cnt = bend[sbin - 1]
        return cnt >= 6 and ct[cnt - 1] - ct[0] >= 10.0

    def post_ok(sbin):
        start = bstart[sbin]
        return n - start >= 7 and ct[-1] - ct[start] >= 14.0

    total_const = seg.sse_const(0, m)

    # ---- step scan (flat -> flat, higher) on bins
    best_step = None  # (sse, split_bin, effect)
    for sbin in range(1, m):
        if not (pre_ok(sbin) and post_ok(sbin)):
            continue
        d = seg.mean(sbin, m) - seg.mean(0, sbin)
        if d <= 0:
            continue
        # Persistence: the end of the post segment must still be high,
        # so a split placed just before a temporary spike cannot pass.
        tail_bins = max(1, (m - sbin) // 4)
        if seg.mean(m - tail_bins, m) - seg.mean(0, sbin) < 0.55 * d:
            continue
        sse = seg.sse_const(0, sbin) + seg.sse_const(sbin, m)
        if best_step is None or sse < best_step[0]:
            best_step = (sse, sbin, d)

    # ---- rise scan (flat -> linear, rising) on bins
    best_rise = None  # (sse, split_bin, total_increase, end_gain)
    for sbin in range(1, m - 2):
        if not (pre_ok(sbin) and post_ok(sbin)):
            continue
        slope = seg.slope(sbin, m)
        if slope <= 0:
            continue
        increase = slope * (bt[-1] - bt[sbin])
        end_gain = seg.mean(m - max(1, m // 6), m) - seg.mean(0, sbin)
        if increase <= 0 or end_gain <= 0:
            continue
        sse = seg.sse_const(0, sbin) + seg.sse_linear(sbin, m)
        if best_rise is None or sse < best_rise[0]:
            best_rise = (sse, sbin, increase, end_gain)

    # ---- spike scan (flat -> elevated -> recovered) on bins
    best_spike = None  # (sse, start_bin, rec_bin, elevation)
    best_spike_any = None  # same, without the post-onset span rule
    for sbin in range(1, m - 1):
        if not pre_ok(sbin):
            continue
        pre_mean = seg.mean(0, sbin)
        for rbin in range(sbin + 1, m):
            mid_cnt = bend[rbin - 1] - bstart[sbin]
            rec_cnt = n - bstart[rbin]
            if mid_cnt < 3 or rec_cnt < 3:
                continue
            mid_mean = seg.mean(sbin, rbin)
            elev = mid_mean - pre_mean
            if elev < max(0.18, 5.0 * s):
                continue
            rec_mean = seg.mean(rbin, m)
            if rec_mean - pre_mean > 0.45 * elev:
                continue
            if ct[bend[rbin - 1] - 1] - ct[bstart[sbin]] < 1.0:
                continue  # elevation must span more than a moment
            sse = (
                seg.sse_const(0, sbin)
                + seg.sse_const(sbin, rbin)
                + seg.sse_const(rbin, m)
            )
            if best_spike_any is None or sse < best_spike_any[0]:
                best_spike_any = (sse, sbin, rbin, elev)
            if post_ok(sbin) and (
                best_spike is None or sse < best_spike[0]
            ):
                best_spike = (sse, sbin, rbin, elev)

    def refine_step(kbin):
        """Full-resolution best flat/flat split near a bin split."""
        lo = max(1, bstart[kbin] - (bend[kbin] - bstart[kbin]))
        hi = min(n - 1, bend[kbin] + (bend[kbin] - bstart[kbin]))
        best = None
        for k in range(lo, hi + 1):
            if k < 6 or n - k < 7:
                continue
            if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
                continue
            d = full.mean(k, n) - full.mean(0, k)
            if d <= 0:
                continue
            tail_n = max(3, (n - k) // 3)
            if median(cy[n - tail_n:]) - full.mean(0, k) < 0.55 * d:
                continue
            sse = full.sse_const(0, k) + full.sse_const(k, n)
            if best is None or sse < best[0]:
                best = (sse, k, d)
        return best

    def walk_back(k, base_level, effect, frac=0.15):
        """Move a split back over a ramp: points already clearly above
        the baseline but not yet at the new level belong to the change."""
        thr = base_level + frac * effect
        j = k
        while j - 1 >= 6 and ct[j - 2] - ct[0] >= 10.0:
            if cy[j - 1] > thr:
                j -= 1
            else:
                break
        return j

    def onset_of(k):
        if k <= 0:
            return ct[0]
        if k >= n:
            return ct[-1]
        return 0.5 * (ct[k - 1] + ct[k])

    # ---- decide among the confirmed models
    step_ok = (
        best_step is not None
        and best_step[2] >= level_thr
        and best_step[0] < total_const - 1e-9
    )
    rise_ok = (
        best_rise is not None
        and best_rise[2] >= max(0.22, 6.0 * s)
        and best_rise[3] >= max(0.18, 5.0 * s)
    )
    # A brief elevation that starts right after a gap (a restart) and
    # decays from its first reading is a restart transient, not a spike.
    def is_transient(candidate):
        _, sbin, rbin, elev = candidate
        k0 = bstart[sbin]
        k1 = bstart[rbin]
        if k0 < 6 or k1 - k0 < 2:
            return False
        pre_dts = [ct[i] - ct[i - 1] for i in range(1, k0)]
        gap = ct[k0] - ct[k0 - 1]
        mid = cy[k0:k1]
        decaying = mid[-1] < mid[0] - 0.30 * elev and all(
            mid[j + 1] <= mid[j] + 0.35 * elev for j in range(len(mid) - 1)
        )
        return (
            gap > max(5.0, 6.0 * median(pre_dts))
            and ct[k1 - 1] - ct[k0] < 7.0
            and decaying
        )

    if best_spike is not None and is_transient(best_spike):
        best_spike = None
    if best_spike_any is not None and is_transient(best_spike_any):
        best_spike_any = None

    spike_ok = False
    if best_spike is not None:
        ref = min(
            x[0] for x in (best_step, best_rise) if x is not None
        ) if (best_step or best_rise) else total_const
        spike_ok = best_spike[0] < 0.80 * ref

    if spike_ok:
        _, sbin, rbin, elev = best_spike
        k = bstart[sbin]
        # Refine onset: best 3-segment split near the bin boundary, with
        # the recovery boundary held at its bin estimate.
        r_full = bstart[rbin]
        lo = max(1, k - (bend[sbin] - bstart[sbin]))
        hi = min(r_full - 1, k + (bend[sbin] - bstart[sbin]))
        best = None
        for kk in range(lo, hi + 1):
            if kk < 6 or ct[kk - 1] - ct[0] < 10.0:
                continue
            sse = (
                full.sse_const(0, kk)
                + full.sse_const(kk, r_full)
                + full.sse_const(r_full, n)
            )
            if best is None or sse < best[0]:
                best = (sse, kk)
        if best is not None:
            k = best[1]
        pre_mean = full.mean(0, k)
        k = walk_back(k, pre_mean, elev, frac=0.30)
        return "spike_recovery", onset_of(k)

    if rise_ok and (not step_ok or best_rise[0] < 0.85 * best_step[0]):
        _, sbin, increase, _ = best_rise
        # A "rise" whose last stretch is flat is a ramped step.
        post_start = bstart[sbin]
        tail_from = post_start + int(0.6 * (n - post_start))
        if tail_from < n - 2:
            late_gain = full.mean(tail_from, n) - full.mean(
                post_start + int(0.3 * (n - post_start)), tail_from
            )
            if late_gain < 0.25 * increase and best_step is not None:
                refined = refine_step(best_step[1])
                if refined is not None and refined[2] >= level_thr:
                    k = walk_back(
                        refined[1], full.mean(0, refined[1]), refined[2]
                    )
                    return "step_stable", onset_of(k)
        # Refine the rise onset around the scan's rough split.
        k = rise_onset(ct, cy, bstart[sbin], s, bend[sbin] - bstart[sbin])
        return "sustained_rise", onset_of(k)

    if step_ok:
        refined = refine_step(best_step[1])
        if refined is not None:
            k = refined[1]
            # A "step" whose post segment keeps rising into its last
            # third is a (possibly decelerating) sustained rise.
            post = cy[k:]
            if rise_ok and len(post) >= 9:
                third = len(post) // 3
                mid_gain = median(post[third: 2 * third]) - median(post[:third])
                late_gain = median(post[2 * third:]) - median(post[third: 2 * third])
                if mid_gain > max(0.10, 3.0 * s) and late_gain > max(
                    0.03, 1.0 * s
                ):
                    rb = best_rise[1]
                    onset_k = rise_onset(
                        ct, cy, bstart[rb], s, bend[rb] - bstart[rb]
                    )
                    return "sustained_rise", onset_of(onset_k)
            k = walk_back(k, full.mean(0, k), refined[2])
            return "step_stable", onset_of(k)

    # ---- no confirmed change: rule C / ambiguous tail departures
    tail = tail_departure(ct, cy, s, at)
    if tail:
        return "insufficient_data", None

    # A clear spike whose post-onset group is too short to confirm
    # (span under 14 days) sits in the ambiguous zone: insufficient.
    if best_spike_any is not None and best_spike_any[3] >= max(0.25, 6.0 * s):
        return "insufficient_data", None

    # A very strong pattern that fails only the confirmation spans is
    # ambiguous rather than no_change.
    if best_step is not None and best_step[2] >= max(0.30, 8.0 * s):
        return "insufficient_data", None
    if best_rise is not None and best_rise[2] >= max(0.35, 8.0 * s):
        return "insufficient_data", None

    return "no_change", None


def rolling_median_time(ct, cy, half_width=10.0):
    """Median of the log values within +/- half_width days of each time."""
    from bisect import bisect_left, insort

    n = len(ct)
    sm = [0.0] * n
    window = []
    left = 0
    right = 0
    for i in range(n):
        while right < n and ct[right] <= ct[i] + half_width:
            insort(window, cy[right])
            right += 1
        while ct[left] < ct[i] - half_width:
            pos = bisect_left(window, cy[left])
            del window[pos]
            left += 1
        if len(window) >= 3:
            mid = len(window) // 2
            if len(window) % 2:
                sm[i] = window[mid]
            else:
                sm[i] = 0.5 * (window[mid - 1] + window[mid])
        else:
            sm[i] = cy[i]
    return sm


def rise_onset(ct, cy, k_scan, s, bin_width=1):
    """Locate where a confirmed rise first departs from its baseline.

    With a clean baseline (few regime excursions relative to the noise)
    the flat + linear scan split is the sharper estimator.  With a
    "dirty" baseline of shifting operating levels the scan is biased,
    so instead smooth the series with a +/-10 day rolling median and
    take the first point whose smoothed value leaves the baseline band
    and never falls back near the baseline afterwards.
    """
    n = len(ct)
    pre_raw = cy[: max(6, k_scan)]
    med_raw = median(pre_raw)
    ordered_raw = sorted(pre_raw)
    p95_raw = ordered_raw[min(len(ordered_raw) - 1, int(0.95 * len(ordered_raw)))]
    dirt = (p95_raw - med_raw) / max(s, 0.02)
    if dirt <= 2.6:
        full = SegSums(ct, cy)
        lo = max(1, k_scan - max(12, 3 * bin_width))
        hi = min(n - 3, k_scan + max(12, 3 * bin_width))
        best = None
        for k in range(lo, hi + 1):
            if k < 6 or n - k < 7:
                continue
            if ct[k - 1] - ct[0] < 10.0 or ct[-1] - ct[k] < 14.0:
                continue
            if full.slope(k, n) <= 0:
                continue
            sse = full.sse_const(0, k) + full.sse_linear(k, n)
            if best is None or sse < best[0]:
                best = (sse, k)
        if best is not None:
            return best[1]
    # Decimate very long series so the rolling median stays cheap; the
    # chunk width in time is then far below the onset tolerance.
    chunk = max(1, (n + 1999) // 2000)
    if chunk > 1:
        dt = []
        dy = []
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            dt.append(median(ct[i:j]))
            dy.append(median(cy[i:j]))
    else:
        dt, dy = ct, cy
    sm = rolling_median_time(dt, dy)
    m = len(dt)
    anchor = max(6, min(m - 1, (k_scan + chunk - 1) // chunk))
    anchor_sm = sm[:anchor]
    base = median(anchor_sm)
    ordered = sorted(anchor_sm)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    thr = max(base + max(0.18, 3.0 * s), p95 + max(0.05, 1.0 * s))
    floor = base + 0.45 * (thr - base)
    suffix_min = [float("inf")] * (m + 1)
    for i in range(m - 1, -1, -1):
        suffix_min[i] = min(sm[i], suffix_min[i + 1])
    for i in range(m):
        raw = min(n - 1, i * chunk)
        if raw < 6 or n - raw < 7:
            continue
        if ct[raw - 1] - ct[0] < 10.0 or ct[-1] - ct[raw] < 14.0:
            continue
        if sm[i] > thr and suffix_min[i] > floor:
            return raw
    return k_scan


def tail_departure(ct, cy, s, at):
    """True when a clear upward departure is confined to the very end.

    ct/cy are the cleaned active series; at is the full active time list
    (glitches included) used for rule C's time calculation.
    """
    n = len(ct)
    for length in range(2, 13):
        if length >= n - 5:
            break
        tail_y = cy[n - length:]
        pre_y = cy[: n - length]
        base = median(pre_y)
        elev = median(tail_y) - base
        if elev < max(0.20, 5.0 * s):
            continue
        above = sum(1 for y in tail_y if y > base + max(0.15, 4.0 * s))
        if above < length - 0:  # every tail reading must be elevated
            if above < length - 1 or length > 3:
                continue
        if pre_y[-1] > base + max(0.15, 4.0 * s):
            continue  # departure does not start at this tail
        # Restart transient: the tail peaks and decays away again.
        peak = max(tail_y)
        if peak - tail_y[-1] > max(0.15, 3.0 * s) and tail_y[-1] < tail_y[0]:
            continue
        # Return to an earlier high regime does not trigger rule C.
        earlier_high = False
        for j in range(0, n - length - 4):
            window = cy[j: j + 5]
            if median(window) > base + 0.7 * elev:
                earlier_high = True
                break
        if earlier_high:
            continue
        # Rule C time test on the full active timestamps: find the full
        # active readings bracketing the departure.
        first_tail_t = ct[n - length]
        pos = 0
        for i, t in enumerate(at):
            if t < first_tail_t:
                pos = i
            else:
                break
        pre_t = at[pos] if at else ct[n - length - 1]
        mid = 0.5 * (pre_t + first_tail_t)
        if at[-1] - mid < 7.0:
            return True
        # Ambiguous zone: an unconfirmable end departure (too few
        # readings or too short a post-onset span) is insufficient too.
        if length <= 6 or ct[-1] - first_tail_t < 14.0:
            return True
        return False
    return False


# ------------------------------------------------------------------ main

def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.readline())
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = max(ts[0], min(ts[-1], onset))
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            stem = name[:-3]
            process_file(
                os.path.join(in_dir, name),
                os.path.join(out_dir, stem + ".out"),
            )


if __name__ == "__main__":
    main()
