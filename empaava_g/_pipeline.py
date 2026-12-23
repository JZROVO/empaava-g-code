"""Frozen G controller. Each write preserves the original FLAME float32 boundary."""

import numpy as np

from . import (
    _accent,
    _baseline,
    _cap,
    _consonants,
    _contrast,
    _corners,
    _endpoint,
    _expression,
    _fricative,
    _geometry,
    _initial,
    _opening,
    _pace,
    _reference,
    _reopen,
    _rounding,
    _sibilant,
    _smoothing,
    _start,
)
from ._data import CAL, CFG, check
from ._face import features, predict


def articulate(d, r):
    """Constrain lips and jaw. Save the lost aperture for the final vowel stage."""
    n = r["n"]

    def update(y):
        d["expr"][: len(y), :50] = y[:, :50]
        d["jaw_pose"][: len(y)] = y[:, 50:]
        return features(d, n)

    a, w, _ = _baseline.trajectory(r, features(d, len(d["expr"])))
    a[:n] = _geometry.design(r, a, w)
    x = update(a)
    v = _rounding.modify(r, x, w, CAL["round_bank"])
    mix, jaw = _rounding.envelopes(r)
    freedom = np.clip(1 - 1.65 * w, 0, 1)
    y = v + (x - v) * (mix * freedom)[:, None]
    y[:, 50] += jaw * freedom
    before_release = update(y)
    x = update(_corners.change(r, "N", before_release, w))
    x = update(_corners.design(r, x, w, before_release))
    if r["points"]:
        x = update(_fricative.correct(x, r))
    win = _start.timing(r)
    y = _start.correct(x, _geometry.anchor("relax"), win)
    y = _start.soften(y, win, r["seq"][0][0])
    cfg = CFG["threshold"]
    before = _cap.lead(y, win, cfg["onset"])
    after = _cap.shape(before, cfg)
    pair = predict(before)[:, 0], predict(after)[:, 0]
    x = update(after)
    cues, windows, seq = r["sibilants"], r["windows"], r["seq"]
    s = _sibilant.adjust(x, cues, *CFG["sibilant"])
    x = update(_reopen.apply(x, s, cues, windows, *CFG["reopen"]))
    x = update(_contrast.apply(x, seq, cues, windows, *CFG["contrast"]))
    x = update(_consonants.apply(x, seq, cues, windows, *CFG["consonants"]))
    gain = {(p, u, v): z for p, u, v, z in r["speech"]}
    ph = [[p, u, v, gain.get((p, u, v), 0.0)] for p, u, v in seq]
    update(_endpoint.model(x, ph, cues, r["end"], CFG["endpoint"]))
    return pair


def run(d, r):
    """Apply expression, reference, release, timing, and G-specific accent corrections."""
    n = r["n"]
    pair = articulate(d, r)
    _reference.reconstruct(d, r, CFG)
    m = features(d, n)
    a = features(_reference.transfer(d, r), n)
    y = _smoothing.smooth(m, a, r, CFG["regularizer"])
    d["expr"][:n, :50] = y[:, :50]
    d["jaw_pose"][:n, 0] = y[:, 50]
    y = _opening.adjust(features(d, n), r)
    d["expr"][:n, :50] = y[:, :50]
    d["jaw_pose"][:n, 0] = y[:, 50]
    d["expr"][:n, :50] = _expression.filter_expression(
        features(d, n), r, CFG["limits"]
    )[:, :50]
    y, _ = _pace.apply(features(d, n), r, CFG["ref"])
    d["expr"][:n, :50] = y[:, :50]
    d["expr"][:n, :50] = _initial.apply(features(d, n), r)[:, :50]
    y, _, _ = _accent.propose(features(d, n), r, pair, r["speech"])
    d["expr"][:n, :50] = y[:, :50]
    check(
        np.isfinite(d["expr"]).all() and np.isfinite(d["jaw_pose"]).all(),
        "Invalid corrected motion",
    )
    return d
