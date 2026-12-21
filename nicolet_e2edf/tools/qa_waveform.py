#!/usr/bin/env python3
"""Bounded, read-only, independent raw-waveform diagnostics (converter QA register).

Covers AMP-1, AMP-2, CAL-01, RAW-02/IO, ECG, UNIT, clipping, quantization and padding.

For each recording in a manifest (JSON lines ``{"id", "group", "path"[, "edf"][, "units"]}``;
the converted-EDF path is the optional ``edf`` key or a separate ``--edf-map`` JSONL
``{"id", "edf"}``) it compares, in a few bounded windows per channel:

  (a) ORIGINAL digital samples decoded here, with numpy, straight from the raw ``.e`` bytes.
      Only the stream GEOMETRY (which index sections belong to which channel) comes from
      the converter's header parser; it is cross-checked against the file size, section
      parity, duplicate stream tags, section overlap and declared sample counts.
      The converter's reader (``read_nervus_data``) is used ONLY as a flagged second opinion.
  (b) source calibration (scale, offset): the parser's raw per-segment time-series entries
      (``TSInfoBySegment``/``TSInfo``) where present, else the parsed segment values; the
      source is labelled in the output.  The converter's ``scale<=1e-8 -> 1`` and
      ``|offset|>1e9 -> 0`` substitutions are NOT applied: truth is ``digital*scale+offset``.
  (c) EDF digital samples, decoded by ``tests/qa/edf_oracle.py`` (an independent raw-binary
      EDF decoder) over a bounded slice of records (header + the needed records only).
  (d) EDF physical amplitudes from the SERIALISED EDF header bounds.

Every metric carries ``verdict`` = CONSISTENT | MISMATCH | UNASSESSABLE (+ ``reason``) and
``kind`` = ``internal_consistency`` | ``absolute_calibration_needs_vendor_reference``.
Missing inputs (no EDF, no stream, unknown scale, ...) are UNASSESSABLE, never zero.
Absolute calibration, ECG polarity truth and unit truth can only be settled against vendor
reference values; this tool reports them as UNASSESSABLE(needs_vendor_reference) together
with the sample statistics needed to compare them to the vendor viewer.

Nothing is written next to the inputs, nothing is searched recursively.  stdout holds only
masked aggregate counts (cells of 1-4 shown as ``<5``; no identifier, path, label or waveform
value).  Per-recording detail (sample STATISTICS only, never waveform arrays) goes to a new
0600 ``waveform.jsonl`` in a new 0700 directory.

    PYTHONPATH=<converter checkout> python qa_waveform.py --manifest M --out DIR \\
        [--edf-map MAP.jsonl] [--windows 3] [--window-seconds 10] [--max-channels 64] \\
        [--max-bytes 67108864] [--deadline 120] [--total-deadline 0]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import signal
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np

INT = "internal_consistency"
ABS = "absolute_calibration_needs_vendor_reference"
OK, BAD, NA = "CONSISTENT", "MISMATCH", "UNASSESSABLE"

SCALE_FLOOR = 1e-8          # data.py: np.isclose(scale, 0.0) (atol 1e-8) -> scale := 1.0
OFFSET_CEIL = 1e9           # data.py: non-finite or |offset| > 1e9 -> offset := 0.0
I16_MIN, I16_MAX = -32768, 32767
ECG_EXACT = ("EKG", "ECG")
ECG_LIKE = re.compile(r"^(EKG|ECG)", re.I)
NON_VOLTAGE = re.compile(r"(SPO2|SAO2|SA02|SAT\b|TEMP|RESP|PULSE|\bPR\b|\bHR\b|FLOW|THOR|ABDO|PRESS|PLETH|CO2|SNORE|POSIT|\bBP\b)", re.I)
VOLTAGE_LIKE = re.compile(r"^(FP|AF|F|FC|C|CP|T|P|PO|O|FT|TP|A|M)[Z0-9]{1,2}\b|^(FPZ|FZ|CZ|PZ|OZ|EOG|EMG|LOC|ROC)", re.I)

# metric -> register IDs it provides evidence for (used for the roll-up only)
DEFECT_METRICS = {
    "AMP-1": ["edf_header_span", "amplitude_ratio"],
    "AMP-2": ["edf_bounds_integrity", "edf_bound_exceedance", "physical_error"],
    "CAL-01": ["cal01_calibration", "float32_precision"],
    "RAW-02/IO": ["raw_stream_extent", "zero_fill", "reader_second_opinion", "edf_length", "index_overlap"],
    "ECG": ["ecg_polarity"],
    "UNIT": ["unit_check"],
    "clipping": ["clipping"],
    "quantization": ["quantization"],
    "PAD": ["repeat_padding", "edf_length"],
    "remap": ["digital_match"],
}


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def masked(n: int):
    return "<5" if 0 < n < 5 else n


class Deadline(Exception):
    pass


class BudgetExceeded(Exception):
    pass


def _alarm(_s, _f):
    raise Deadline()


def _f(x):
    """JSON-safe float (non-finite -> None)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def res(verdict, kind=INT, reason=None, cls=None, **vals):
    d = {"verdict": verdict, "kind": kind}
    if reason is not None:
        d["reason"] = reason
    if cls is not None:
        d["cls"] = cls
    for k, v in vals.items():
        d[k] = _f(v) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v)
    return d


def na(reason, kind=INT, **vals):
    return res(NA, kind, reason=reason, **vals)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return _f(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _load_oracle():
    # Load the QA checkout's oracle even when the pinned converter owns the package namespace.
    name = "_qa_edf_oracle"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent.parent / "tests" / "qa" / "edf_oracle.py"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            del sys.modules[name]
            raise
    return sys.modules[name]


class _Mem:
    def __init__(self, b: bytes):
        self._b = b

    def read_bytes(self) -> bytes:
        return self._b


def oracle_decode(oracle, data: bytes):
    """Run the oracle's decode() on an in-memory byte string (no temp file)."""
    with mock.patch.object(oracle, "Path", lambda p: p):
        return oracle.decode(_Mem(data))


class Budget:
    def __init__(self, max_bytes: int):
        self.left = int(max_bytes)
        self.used = 0

    def take(self, n: int):
        if n > self.left:
            raise BudgetExceeded()
        self.left -= n
        self.used += n


def load_header(path: Path):
    """Parse the original's header with the converter's parser (geometry + calibration)."""
    from nicolet_e2edf.nicolet import header as hdr

    return hdr.read_nervus_header(path, include_qi_index2=False)[1]


def norm_label(s: str) -> str:
    return "".join(c for c in (s or "") if 32 <= ord(c) <= 126).strip()[:16].casefold()


def is_exact_ecg(label: str) -> bool:
    return (label or "").upper().strip() in ECG_EXACT


# ---------------------------------------------------------------------------------------------
# (a)/(b) source side
# ---------------------------------------------------------------------------------------------
class SourceChannel:
    def __init__(self, z: int, label: str):
        self.z = z
        self.label = label
        self.static_hits: list[int] = []
        self.sections: list[tuple[int, int]] = []  # (offset, sectionL bytes) in index order
        self.seg_counts: list[int] = []
        self.seg_rates: list[float] = []
        self.scales: list[float | None] = []
        self.offsets: list[float | None] = []
        self.cal_source = "unavailable"
        self.parser_scale_disagree = False
        self.declared = 0
        self.stored_declared = 0
        self.stored_actual = 0
        self.odd_sections = 0
        self.sections_beyond_eof = 0
        self.cum_seg: np.ndarray = np.zeros(1, np.int64)


def build_source_channel(h, z: int, fsize: int) -> SourceChannel:
    segs = h.Segments or []
    label = ""
    if segs and z < len(segs[0].chName):
        label = segs[0].chName[z] or ""
    ch = SourceChannel(z, label)
    ch.static_hits = [p.index for p in h.StaticPackets if str(p.tag).strip() == str(z)]
    if ch.static_hits:
        idx = ch.static_hits[0]
        ch.sections = [(int(e.offset), int(e.sectionL)) for e in h.MainIndex if e.sectionIdx == idx]
    ch.seg_counts = [int(s.sampleCount[z]) if z < len(s.sampleCount) else 0 for s in segs]
    ch.seg_rates = [float(s.samplingRate[z]) if s.samplingRate is not None and z < len(s.samplingRate) else float("nan") for s in segs]
    ch.cum_seg = np.concatenate(([0], np.cumsum(ch.seg_counts, dtype=np.int64)))
    ch.declared = int(ch.cum_seg[-1])
    for off, ln in ch.sections:
        ch.stored_declared += ln // 2
        ch.odd_sections += int(ln % 2)
        avail = max(0, min(ln - ln % 2, fsize - off))
        ch.stored_actual += avail // 2
        ch.sections_beyond_eof += int(off + ln > fsize)
    # calibration: raw per-segment TS entries first, parsed segment values as fallback
    by_seg = getattr(h, "TSInfoBySegment", None) or []
    ts = getattr(h, "TSInfo", None) or []
    src = set()
    for k, s in enumerate(segs):
        sc = of = None
        if k < len(by_seg) and z < len(by_seg[k]):
            sc, of = by_seg[k][z].resolution, by_seg[k][z].eeg_offset
            src.add("ts_by_segment")
        elif z < len(ts):
            sc, of = ts[z].resolution, ts[z].eeg_offset
            src.add("ts_header")
        elif s.scale is not None and z < len(s.scale):
            sc = s.scale[z]
            of = s.eegOffset[z] if s.eegOffset is not None and z < len(s.eegOffset) else None
            src.add("parsed_segment")
        ch.scales.append(None if sc is None else float(sc))
        ch.offsets.append(None if of is None else float(of))
        if s.scale is not None and z < len(s.scale) and sc is not None:
            ps = float(s.scale[z])
            if not (math.isfinite(ps) and math.isfinite(float(sc)) and ps == float(sc)):
                if not (math.isnan(ps) and math.isnan(float(sc))):
                    ch.parser_scale_disagree = True
    ch.cal_source = "+".join(sorted(src)) if src else "unavailable"
    return ch


def read_stream(handle, fsize: int, ch: SourceChannel, g0: int, n: int, budget: Budget):
    """Decode ``n`` int16 samples of the channel stream starting at stream index ``g0``.

    Returns (raw int16 array, available mask).  Unavailable samples are NEVER zero-filled
    silently: they are masked out.
    """
    raw = np.zeros(n, np.int16)
    avail = np.zeros(n, bool)
    pos = 0  # stream index of the start of the current section
    for off, ln in ch.sections:
        cnt = ln // 2
        lo, hi = max(g0, pos), min(g0 + n, pos + cnt)
        if lo < hi:
            byte0 = off + (lo - pos) * 2
            want = (hi - lo) * 2
            can = max(0, min(want, fsize - byte0))
            can -= can % 2
            if can:
                budget.take(can)
                handle.seek(byte0)
                buf = handle.read(can)
                m = len(buf) // 2
                if m:
                    raw[lo - g0 : lo - g0 + m] = np.frombuffer(buf[: 2 * m], dtype="<i2")
                    avail[lo - g0 : lo - g0 + m] = True
        pos += cnt
        if pos >= g0 + n:
            break
    return raw, avail


def physical_truth(ch: SourceChannel, g0: int, raw: np.ndarray):
    """digital*scale+offset per sample (float64), NaN where scale/offset is unknown/invalid."""
    n = raw.size
    g = np.arange(g0, g0 + n)
    seg = np.clip(np.searchsorted(ch.cum_seg, g, side="right") - 1, 0, max(len(ch.seg_counts) - 1, 0))
    sc = np.array([np.nan if s is None else s for s in ch.scales], float)[seg] if ch.scales else np.full(n, np.nan)
    of = np.array([np.nan if o is None else o for o in ch.offsets], float)[seg] if ch.offsets else np.full(n, np.nan)
    sc = np.where(sc == 0.0, np.nan, sc)  # gain 0 has no defined physical value
    return raw.astype(np.float64) * sc + of


# ---------------------------------------------------------------------------------------------
# (c)/(d) EDF side
# ---------------------------------------------------------------------------------------------
class EdfFile:
    def __init__(self, path: Path, oracle, budget: Budget):
        self.path = path
        self.oracle = oracle
        self.budget = budget
        self.size = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(256)
            budget.take(len(head))
            self.n_records_header = int(head[236:244].decode("ascii").strip())
            ns = int(head[252:256].decode("ascii").strip())
            self.hb = int(head[184:192].decode("ascii").strip())
            if self.hb != 256 + 256 * ns or self.hb > self.size:
                raise ValueError("edf_header_geometry")
            fh.seek(0)
            self.header_bytes = fh.read(self.hb)
            budget.take(self.hb)
        doc = oracle_decode(oracle, self._with_records(self.header_bytes, 0, b""))
        self.sigs = doc.signals
        self.data_idx = [i for i, s in enumerate(self.sigs) if not s.is_annotation]
        self.record_duration = float(doc.header["record_duration"].strip())
        self.rec_samples = sum(s.spr for s in self.sigs)
        self.record_bytes = self.rec_samples * 2
        self.n_records = (self.size - self.hb) // self.record_bytes if self.record_bytes else 0
        self.plus = doc.edfplus_kind
        self._cache: dict = {}

    @staticmethod
    def _with_records(header: bytes, k: int, body: bytes) -> bytes:
        h = bytearray(header)
        h[236:244] = f"{k:<8d}".encode("ascii")
        return bytes(h) + body

    def data_sigs(self):
        return [self.sigs[i] for i in self.data_idx]

    def window(self, r0: int, r1: int, max_bytes: int):
        """Decode records [r0, r1) with the oracle; returns the EdfDoc (cached)."""
        key = (r0, r1)
        if key in self._cache:
            return self._cache[key]
        nbytes = (r1 - r0) * self.record_bytes
        if nbytes > max_bytes:
            raise BudgetExceeded()
        self.budget.take(nbytes)
        with self.path.open("rb") as fh:
            fh.seek(self.hb + r0 * self.record_bytes)
            body = fh.read(nbytes)
        k = len(body) // self.record_bytes
        doc = oracle_decode(self.oracle, self._with_records(self.header_bytes, k, body[: k * self.record_bytes]))
        if len(self._cache) > 4:
            self._cache.clear()
        self._cache[key] = doc
        return doc


# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------
def skew(x: np.ndarray) -> float:
    x = x.astype(np.float64)
    s = x.std()
    if x.size < 8 or s == 0:
        return float("nan")
    return float(np.mean(((x - x.mean()) / s) ** 3))


def const_runs(a: np.ndarray, min_len: int):
    """[(start, end_exclusive)] of runs of identical consecutive values with length >= min_len."""
    if a.size == 0:
        return []
    ch = np.flatnonzero(np.diff(a) != 0) + 1
    starts = np.concatenate(([0], ch))
    ends = np.concatenate((ch, [a.size]))
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


def ols(x: np.ndarray, y: np.ndarray):
    xm, ym = x.mean(), y.mean()
    vx = np.sum((x - xm) ** 2)
    if vx <= 0:
        return None
    b = np.sum((x - xm) * (y - ym)) / vx
    return float(b), float(ym - b * xm)


def mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def text_half_ulp(text: str) -> float:
    t = text.strip()
    dec = len(t.partition(".")[2]) if "." in t else 0
    return 0.5 * 10.0 ** (-dec)


# ---------------------------------------------------------------------------------------------
# window planning
# ---------------------------------------------------------------------------------------------
def plan_windows(ch: SourceChannel, n_windows: int, win_s: float, boundary: bool = True):
    if not ch.seg_counts or ch.seg_counts[0] <= 0:
        return []
    rate = ch.seg_rates[0]
    if not (rate and math.isfinite(rate) and rate > 0):
        return []
    first = ch.seg_counts[0]
    w = max(1, min(first, int(round(win_s * rate))))
    names = {1: ["start"], 2: ["start", "end"], 3: ["start", "middle", "end"]}.get(n_windows, [f"w{i}" for i in range(n_windows)])
    if n_windows <= 1:
        starts = [0]
    else:
        starts = [int(round(v)) for v in np.linspace(0, first - w, n_windows)]
    out, seen = [], set()
    for name, s in zip(names, starts):
        if s not in seen:
            seen.add(s)
            out.append((name, s, w))
    if boundary and len(ch.seg_counts) > 1 and ch.seg_counts[1] > 0:
        b = int(ch.cum_seg[1])
        s = max(0, b - w // 2)
        e = min(ch.declared, s + w)
        out.append(("boundary", s, e - s))
    return out


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------
def edf_static_metrics(sig, edf_label: str):
    m = {}
    den = sig.digmax - sig.digmin
    span = sig.physmax - sig.physmin
    if not (math.isfinite(sig.physmin) and math.isfinite(sig.physmax)) or den == 0:
        m["edf_header_span"] = res(BAD, cls="degenerate_header", span=span)
    elif span <= 0:
        m["edf_header_span"] = res(BAD, cls="non_positive_span", span=span)
    elif span < 1.0:
        m["edf_header_span"] = res(BAD, cls="span_lt_1", span=span)
    else:
        m["edf_header_span"] = res(OK, span=span)
    bad = []
    if sig.physmin >= sig.physmax:
        bad.append("pmin_ge_pmax")
    if sig.digmin >= sig.digmax:
        bad.append("dmin_ge_dmax")
    if (sig.digmin, sig.digmax) != (I16_MIN, I16_MAX):
        bad.append("digital_range_not_int16")
    m["edf_bounds_integrity"] = (
        res(BAD, cls="+".join(bad), physmin_text=sig.physmin_text.strip(), physmax_text=sig.physmax_text.strip())
        if bad
        else res(OK, physmin_text=sig.physmin_text.strip(), physmax_text=sig.physmax_text.strip())
    )
    return m


def unit_metric(edf_dim: str, src_label: str, edf_label: str, vendor_unit: str | None):
    norm = lambda u: (u or "").strip().replace("µ", "u").replace("micro", "u").casefold()  # noqa: E731
    if vendor_unit:
        same = norm(vendor_unit) == norm(edf_dim)
        return res(OK if same else BAD, ABS, cls=None if same else "dimension_differs_from_vendor_unit", edf_dimension=edf_dim, vendor_unit=vendor_unit)
    if NON_VOLTAGE.search(src_label or "") or NON_VOLTAGE.search(edf_label or ""):
        if norm(edf_dim) == "uv":
            return res(BAD, INT, cls="uV_on_non_voltage_family", edf_dimension=edf_dim)
        return res(OK, INT, edf_dimension=edf_dim)
    return na("source_unit_not_in_header_and_no_vendor_unit", ABS, edf_dimension=edf_dim)


def cal01_metric(ch: SourceChannel):
    if not ch.scales or all(s is None for s in ch.scales):
        return na("source_calibration_unavailable")
    cls = []
    sc = [s for s in ch.scales if s is not None]
    of = [o for o in ch.offsets if o is not None]
    if any(not math.isfinite(s) for s in sc):
        cls.append("scale_nonfinite")
    if any(math.isfinite(s) and s == 0.0 for s in sc):
        cls.append("scale_zero_replaced_by_1")
    if any(math.isfinite(s) and s != 0.0 and abs(s) <= SCALE_FLOOR for s in sc):
        cls.append("scale_le_1e-8_replaced_by_1")
    if any((not math.isfinite(o)) or abs(o) > OFFSET_CEIL for o in of):
        cls.append("offset_invalid_dropped")
    if ch.parser_scale_disagree:
        cls.append("parser_scale_differs_from_header_entry")
    smin = min((abs(s) for s in sc if math.isfinite(s) and s != 0), default=None)
    return res(BAD if cls else OK, cls="+".join(cls) or None, scale_abs_min=smin, calibration_source=ch.cal_source)


def stream_extent_metric(ch: SourceChannel, h_segments_n: int):
    if not ch.static_hits:
        return res(BAD, cls="no_static_stream")
    cls = []
    if len(ch.static_hits) > 1:
        cls.append("duplicate_static_tag")
    if ch.stored_actual < ch.declared:
        cls.append("stream_shorter_than_declared")
    if ch.odd_sections:
        cls.append("odd_section_bytes")
    if ch.sections_beyond_eof:
        cls.append("section_beyond_eof")
    if not ch.sections and ch.declared > 0:
        cls.append("no_index_sections")
    bad = {"no_static_stream", "stream_shorter_than_declared", "section_beyond_eof", "no_index_sections", "duplicate_static_tag"} & set(cls)
    return res(
        BAD if bad else OK,
        cls="+".join(cls) or None,
        declared=ch.declared,
        stored_declared=ch.stored_declared,
        stored_actual=ch.stored_actual,
        missing_samples=max(0, ch.declared - ch.stored_actual),
    )


def window_metrics(ctx, ch: SourceChannel, esig, name: str, g0: int, n: int, expected_sign: int, src_label: str):
    """All window-level metrics for one (channel, window). Returns dict metric -> result."""
    M: dict = {}
    fh, fsize, budget = ctx["fh"], ctx["fsize"], ctx["budget"]
    raw, avail = read_stream(fh, fsize, ch, g0, n, budget)
    n_unavail = int((~avail).sum())
    phys = physical_truth(ch, g0, raw)
    finite = avail & np.isfinite(phys)
    rate_src = ch.seg_rates[0]
    spr = esig.spr
    rate_edf = spr / ctx["edf"].record_duration
    st = {"window": name, "g0": g0, "n": n, "n_src_unavailable": n_unavail}

    # ---- second opinion: the converter's reader on the same window --------------------------
    try:
        from nicolet_e2edf.nicolet import data as nd

        conv = nd.read_nervus_data(ctx["src_path"], ctx["h"], channels=[ch.z + 1], begsample=g0 + 1, endsample=g0 + n, coalesce_reads=False)[0].astype(np.float64)
        cmp_n = min(conv.size, n)
        both = avail[:cmp_n] & np.isfinite(phys[:cmp_n])
        diff = np.abs(conv[:cmp_n] - phys[:cmp_n])
        tol = 1e-6 * (np.nanmax(np.abs(phys[:cmp_n][both])) if both.any() else 0) + 1e-9
        n_diff = int((diff[both] > tol).sum()) if both.any() else 0
        zero_where_missing = int(((~avail[:cmp_n]) & (conv[:cmp_n] == 0.0)).sum())
        cal_sub = bool(cal01_metric(ch)["verdict"] == BAD)
        if n_diff or zero_where_missing or conv.size < n:
            cls = "zero_filled_where_source_unavailable" if zero_where_missing else ("explained_by_cal01_substitution" if cal_sub else "unexplained_reader_disagreement")
            M["reader_second_opinion"] = res(BAD, cls=cls, n_differ=n_diff, zero_where_source_missing=zero_where_missing, reader_short=int(conv.size < n))
        else:
            M["reader_second_opinion"] = res(OK, n_compared=int(both.sum()))
    except Exception as exc:  # reader outcome is itself a measurement
        M["reader_second_opinion"] = na("reader_error:" + type(exc).__name__)

    # ---- EDF slice ---------------------------------------------------------------------------
    if not (math.isfinite(rate_src) and abs(rate_edf - rate_src) <= 1e-6 * max(rate_src, 1.0)):
        why = "rate_differs_resample_or_dsp_suspected"
        for k in ("physical_error", "amplitude_ratio", "digital_match", "zero_fill", "repeat_padding", "clipping", "quantization", "edf_bound_exceedance", "ecg_polarity"):
            M[k] = na(why, rate_src=rate_src, rate_edf=rate_edf)
        M["absolute_amplitude"] = na("needs_vendor_reference", ABS)
        return st, M
    es0 = g0  # same rate -> same sample index
    r0 = es0 // spr
    r1 = (es0 + n - 1) // spr + 1
    ed = ctx["edf"]
    r1c = min(r1, ed.n_records)
    if r1c <= r0:
        for k in ("physical_error", "amplitude_ratio", "digital_match", "zero_fill", "repeat_padding", "clipping", "quantization", "edf_bound_exceedance", "ecg_polarity"):
            M[k] = na("edf_window_beyond_file")
        M["absolute_amplitude"] = na("needs_vendor_reference", ABS)
        return st, M
    doc = ed.window(r0, r1c, ctx["max_window_bytes"])
    sig = doc.data_signals()[ctx["edf_data_pos"][id(esig)]]
    base = es0 - r0 * spr
    m = min(n, sig.digital.size - base)
    edig = sig.digital[base : base + m].astype(np.int64)
    ephys = sig.physical[base : base + m]
    st["n_edf_unavailable"] = n - m
    comp = finite[:m]
    nc = int(comp.sum())
    st["n_compared"] = nc
    span = esig.physmax - esig.physmin
    den = esig.digmax - esig.digmin
    lsb = span / den if den else float("nan")
    sp = phys[:m][comp]
    ep = ephys[comp]

    if nc < 8 or not math.isfinite(lsb) or lsb <= 0:
        why = "source_calibration_invalid_or_stream_unavailable" if nc < 8 else "edf_lsb_invalid"
        for k in ("physical_error", "amplitude_ratio", "digital_match", "edf_bound_exceedance", "ecg_polarity"):
            M[k] = na(why, n_compared=nc)
        M["quantization"] = na(why)
    else:
        exp = expected_sign * sp
        err = np.abs(ep - exp)
        emax = float(err.max())
        rr = float(np.ptp(sp))
        rel = emax / rr if rr > 0 else float("nan")
        tol = 0.5 * lsb * (1 + 1e-6) + 1e-9 * float(np.abs(sp).max())
        round_slack = text_half_ulp(esig.physmin_text) + text_half_ulp(esig.physmax_text)
        if emax <= tol:
            M["physical_error"] = res(OK, max_abs_err=emax, max_abs_err_lsb=emax / lsb, rel_err=rel, lsb=lsb)
        else:
            cls = "header_rounding_within_1lsb" if emax <= tol + round_slack + 1e-9 else "gross"
            M["physical_error"] = res(BAD, cls=cls, max_abs_err=emax, max_abs_err_lsb=emax / lsb, rel_err=rel, lsb=lsb, explained_by_header_rounding=bool(cls != "gross"))
        # amplitude ratio (signed OLS slope and robust MAD ratio)
        fit = ols(sp, ep)
        if fit is None or rr <= 0:
            M["amplitude_ratio"] = na("constant_source_window", ols_samples=nc)
        else:
            slope, icpt = fit
            rmad = (mad(ep) / mad(sp)) if mad(sp) > 0 else float("nan")
            tol_r = 0.002 + 3.0 * lsb / rr
            if abs(slope - expected_sign) <= tol_r:
                M["amplitude_ratio"] = res(OK, ratio_ols=slope, ratio_mad=rmad, expected=expected_sign, tol=tol_r)
            else:
                cls = "sign_opposite_to_expectation" if abs(slope + expected_sign) <= tol_r else ("scaled_down" if abs(slope) < 1 else "scaled_up")
                M["amplitude_ratio"] = res(BAD, cls=cls, ratio_ols=slope, ratio_mad=rmad, expected=expected_sign, tol=tol_r)
        # digital match after resolving linear remap
        pmin, pmax = esig.physmin, esig.physmax
        if pmax == pmin:
            M["digital_match"] = na("edf_header_pmin_eq_pmax")
        else:
            pred = np.clip(np.rint((exp - pmin) * den / (pmax - pmin) + esig.digmin), I16_MIN, I16_MAX)
            d = np.abs(edig[comp] - pred)
            exact, w1 = float((d == 0).mean()), float((d <= 1).mean())
            ofit = ols(sp, edig[comp].astype(float))
            if ofit is None:
                M["digital_match"] = na("constant_source_window")
            else:
                oslope, oicpt = ofit
                resid = float(np.abs(edig[comp] - (oslope * sp + oicpt)).max())
                exp_slope = expected_sign * den / (pmax - pmin)
                ok = w1 >= 0.999
                cls = None if ok else ("linear_but_inconsistent_with_header" if resid <= 1.5 else "not_linear")
                M["digital_match"] = res(OK if ok else BAD, cls=cls, match_exact=exact, match_within_1=w1, observed_slope=oslope, header_slope=exp_slope, fit_resid_codes=resid)
        # AMP-2 style bound exceedance
        lo, hi = esig.physmin, esig.physmax
        pad = 0.5 * lsb * (1 + 1e-6)
        out = int(((exp < lo - pad) | (exp > hi + pad)).sum())
        M["edf_bound_exceedance"] = res(BAD if out else OK, cls="source_beyond_edf_bounds" if out else None, n_outside=out, n=nc)
        # quantization
        sd = np.diff(np.sort(np.unique(raw[:m][comp])))
        ssc = abs(ch.scales[0]) if ch.scales and ch.scales[0] not in (None, 0.0) and math.isfinite(ch.scales[0]) else float("nan")
        eu = np.unique(edig[comp])
        ed_ = np.diff(eu)
        src_levels = int(np.unique(raw[:m][comp]).size)
        vals = dict(src_levels=src_levels, edf_levels=int(eu.size), src_min_step_counts=int(sd.min()) if sd.size else None, edf_min_step_codes=int(ed_.min()) if ed_.size else None, edf_lsb=lsb, src_scale_abs=ssc)
        if not math.isfinite(ssc):
            M["quantization"] = na("source_scale_invalid", **vals)
        elif int(eu.size) < src_levels:
            M["quantization"] = res(BAD, cls="distinct_levels_lost", **vals)
        elif lsb <= ssc * (1 + 1e-3):
            M["quantization"] = res(OK, **vals)
        else:
            M["quantization"] = res(BAD, cls="edf_step_coarser_than_source_step", **vals)
        if ctx.get("probe_window") is not None:
            code = np.rint((exp - pmin) * den / span + esig.digmin)
            actual = edig[comp]
            at_rail = (actual == esig.digmin) | (actual == esig.digmax)
            outside = (code < esig.digmin) | (code > esig.digmax)
            source_counts = raw[:m][comp]
            M["paired_extrema_probe"] = res(
                OK, source_counts_min=int(source_counts.min()), source_counts_max=int(source_counts.max()),
                source_physical_min=float(exp.min()), source_physical_max=float(exp.max()),
                edf_observed_min=float(ep.min()), edf_observed_max=float(ep.max()),
                edf_header_min=pmin, edf_header_max=pmax,
                source_int16_rail_samples=int(((source_counts == I16_MIN) | (source_counts == I16_MAX)).sum()),
                edf_rail_samples=int(at_rail.sum()), predicted_outside_codes=int(outside.sum()),
                edf_rail_with_source_inside=int((at_rail & ~outside).sum()),
                signed_scale=fit[0] if fit else None, offset=fit[1] if fit else None,
                max_abs_err=emax, relative_error=rel, max_abs_err_lsb=emax / lsb, compared=nc)
        # ECG polarity: sign relation only (internal consistency); truth needs the vendor viewer
        if ECG_LIKE.match((src_label or "").strip()) or ECG_LIKE.match(esig.label.strip()):
            ss, es = skew(sp), skew(ep)
            if fit is None:
                M["ecg_polarity"] = na("constant_source_window")
            else:
                rel_ = "inverted" if fit[0] < -0.5 else "same" if fit[0] > 0.5 else "indeterminate"
                want = "inverted" if expected_sign < 0 else "same"
                vals = dict(relation=rel_, expected_by_converter_policy=want, skew_src=ss, skew_edf=es,
                            skew_sign_src=int(np.sign(ss)) if math.isfinite(ss) else None, skew_sign_edf=int(np.sign(es)) if math.isfinite(es) else None,
                            label_exact_ecg=is_exact_ecg(src_label), note="internal consistency only")
                M["ecg_polarity"] = na("relation_indeterminate", **vals) if rel_ == "indeterminate" else res(OK if rel_ == want else BAD, cls=None if rel_ == want else "relation_differs_from_policy", **vals)
        else:
            M["ecg_polarity"] = na("not_ecg_labelled")

    # ---- zero-fill (RAW-02) and repeated-sample padding (PAD): constant EDF runs -------------
    minrun = max(8, int(round(ctx["min_run_s"] * rate_src)))
    runs = const_runs(edig, minrun) if m else []
    zf = Counter()
    rp = Counter()
    zf_samples = rp_samples = 0
    longest_zf = longest_rp = 0
    flat_both = 0
    for s, e in runs:
        code = int(edig[s])
        cphys = (code - esig.digmin) * (span / den) + esig.physmin if den else float("nan")
        seg_avail = avail[s:e]
        src_vals = phys[s:e][seg_avail & np.isfinite(phys[s:e])]
        src_flat = seg_avail.all() and src_vals.size > 0 and float(np.ptp(src_vals)) == 0.0
        unav = int((~seg_avail).sum())
        is_zero_code = math.isfinite(cphys) and math.isfinite(lsb) and abs(cphys) <= lsb
        if src_flat and not unav:
            flat_both += 1
            continue
        if is_zero_code:
            zf["src_unavailable" if unav else "src_varies"] += 1
            zf_samples += e - s
            longest_zf = max(longest_zf, e - s)
        else:
            rp["src_unavailable" if unav else "src_varies"] += 1
            rp_samples += e - s
            longest_rp = max(longest_rp, e - s)
    M["zero_fill"] = res(BAD if zf else OK, cls="+".join(sorted(zf)) or None, n_runs=sum(zf.values()), n_samples=zf_samples, longest_s=longest_zf / rate_src, min_run_samples=minrun, flat_in_both=flat_both)
    M["repeat_padding"] = res(BAD if rp else OK, cls="+".join(sorted(rp)) or None, n_runs=sum(rp.values()), n_samples=rp_samples, longest_s=longest_rp / rate_src, min_run_samples=minrun)

    # ---- clipping at the ADC (int16) and EDF digital limits ---------------------------------
    av = avail[:m]
    nsrc = int(av.sum())
    src_clip = float(((raw[:m] <= I16_MIN) | (raw[:m] >= I16_MAX))[av].mean()) if nsrc else float("nan")
    edf_clip = float(((edig <= esig.digmin) | (edig >= esig.digmax)).mean()) if m else float("nan")
    if not math.isfinite(src_clip) or not math.isfinite(edf_clip):
        M["clipping"] = na("no_samples")
    else:
        allow = src_clip + 2.0 / max(m, 1)  # writer maps the window min/max to the limits by design
        M["clipping"] = res(OK if edf_clip <= allow else BAD, cls=None if edf_clip <= allow else "edf_clipping_exceeds_source",
                            src_frac_at_int16_limits=src_clip, edf_frac_at_digital_limits=edf_clip, note="int16 limits assumed to be ADC limits")
    # absolute amplitude can only be settled against the vendor viewer: report stats for the roster
    M["absolute_amplitude"] = na(
        "needs_vendor_reference", ABS,
        src_p1=float(np.percentile(sp, 1)) if nc >= 8 else None, src_p99=float(np.percentile(sp, 99)) if nc >= 8 else None,
        edf_p1=float(np.percentile(ep, 1)) if nc >= 8 else None, edf_p99=float(np.percentile(ep, 99)) if nc >= 8 else None,
    )
    return st, M


# ---------------------------------------------------------------------------------------------
# per recording
# ---------------------------------------------------------------------------------------------
def index_overlap_metric(h):
    ents = sorted((int(e.offset), int(e.offset) + int(e.sectionL)) for e in h.MainIndex if int(e.sectionL) > 0)
    if len(ents) > 300_000:
        return na("index_too_large")
    n = 0
    end = -1
    for a, b in ents:
        if a < end:
            n += 1
        end = max(end, b)
    return res(BAD if n else OK, cls="overlapping_sections" if n else None, n_overlaps=n, n_sections=len(ents))


def assess_recording(row: dict, edf_path: Path | None, opts) -> dict:
    out: dict = {"id": row.get("id"), "group": row.get("group"), "metrics": {}, "channels": []}
    src = Path(row["path"])
    if not src.is_file():
        out["status"] = "source_unavailable"
        return out
    try:
        h = load_header(src)
    except Exception as exc:
        out["status"] = "header_parse_fail:" + type(exc).__name__
        return out
    if getattr(h, "format", None) != "nicolet-e" or not h.Segments:
        out["status"] = "unsupported_format"
        out["format"] = getattr(h, "format", None)
        return out
    fsize = src.stat().st_size
    out["n_segments"] = len(h.Segments)
    out["geometry_source"] = "converter_header_parser (cross-checked against file size, parity, overlap, declared counts)"
    out["metrics"]["index_overlap"] = index_overlap_metric(h)
    budget = Budget(opts.max_bytes)
    out["status"] = "assessed"
    # channel selection (converter's definition, used only to map source channel -> EDF signal)
    try:
        from nicolet_e2edf.nicolet import cli as ncli

        sel = [c - 1 for c in ncli._select_channels(h, include_all=True)]
        sel_src = "converter_selection"
    except Exception:
        sel = list(range(len(h.Segments[0].chName)))
        sel_src = "all_slots"
    chans = []
    for z in sel:
        try:
            chans.append(build_source_channel(h, z, fsize))
        except Exception as exc:
            out["channels"].append({"slot": z, "metrics": {"raw_stream_extent": na("geometry_error:" + type(exc).__name__)}})
    # EDF
    edf = None
    edf_err = None
    if edf_path is None:
        out["edf_status"] = "no_edf"
    elif not edf_path.is_file():
        out["edf_status"] = "edf_unavailable"
    else:
        try:
            oracle = _load_oracle()
            edf = EdfFile(edf_path, oracle, budget)
            out["edf_status"] = "ok"
            out["edf"] = {"n_signals": len(edf.sigs), "n_data_signals": len(edf.data_idx), "record_duration": edf.record_duration,
                          "n_records_header": edf.n_records_header, "n_records_by_size": edf.n_records, "kind": edf.plus}
        except Exception as exc:
            edf = None
            edf_err = type(exc).__name__
            out["edf_status"] = "edf_unparseable:" + edf_err
    if edf is not None:
        out["edf_status"] = "ok"
    # map source channel -> EDF data signal
    dsigs = edf.data_sigs() if edf else []
    mapping: dict[int, tuple[int, str]] = {}
    if edf:
        if len(dsigs) == len(chans):
            mapping = {c.z: (i, "converter_selection_order") for i, c in enumerate(chans)}
        else:
            by_label: dict[str, list[int]] = {}
            for i, s in enumerate(dsigs):
                by_label.setdefault(norm_label(s.label), []).append(i)
            src_cnt = Counter(norm_label(c.label) for c in chans)
            for c in chans:
                k = norm_label(c.label)
                if len(by_label.get(k, [])) == 1 and src_cnt[k] == 1:
                    mapping[c.z] = (by_label[k][0], "unique_label")
        out["channel_map"] = {"source_channels": len(chans), "edf_data_signals": len(dsigs), "mapped": len(mapping), "selection_source": sel_src}
    # channel cap: ECG-like first, then in index order
    order = sorted(chans, key=lambda c: (not ECG_LIKE.match((c.label or "").strip()), c.z))
    skipped = max(0, len(order) - opts.max_channels)
    out["channels_skipped_by_cap"] = skipped
    order = order[: opts.max_channels]
    units = row.get("units") or {}
    ctx = {"src_path": src, "h": h, "fsize": fsize, "budget": budget, "edf": edf, "min_run_s": opts.min_run_seconds, "max_window_bytes": opts.max_window_bytes}
    if edf:
        ctx["edf_data_pos"] = {id(s): i for i, s in enumerate(dsigs)}
    if getattr(opts, "target_windows", False):
        order = [ch for ch in order if ch.z == row["probe_slot"]]
        ctx["probe_window"] = row["probe_window"]
    with src.open("rb") as fh:
        ctx["fh"] = fh
        for ch in order:
            cm: dict = {"cal01_calibration": cal01_metric(ch), "raw_stream_extent": stream_extent_metric(ch, len(h.Segments))}
            crec = {"slot": ch.z, "label_ascii16": "".join(c for c in ch.label if 32 <= ord(c) < 127)[:16] if opts.include_labels else None,
                    "calibration_source": ch.cal_source, "rate_src_hz": (ch.seg_rates[0] if ch.seg_rates and math.isfinite(ch.seg_rates[0]) else None), "windows": []}
            ecg_expected = -1 if is_exact_ecg(ch.label) else 1
            # float32 precision of the converter's data type, computed independently
            sc0 = next((s for s in ch.scales if s not in (None, 0.0) and math.isfinite(s)), None)
            of0 = next((o for o in ch.offsets if o is not None and math.isfinite(o)), None)
            if sc0 is None or of0 is None:
                cm["float32_precision"] = na("source_calibration_invalid")
            else:
                ext = (abs(of0) + 32768.0 * abs(sc0))
                sp32 = float(np.spacing(np.float32(ext)))
                cm["float32_precision"] = res(BAD if sp32 > 0.5 * abs(sc0) else OK, cls="float32_spacing_exceeds_half_source_lsb" if sp32 > 0.5 * abs(sc0) else None, float32_spacing=sp32, src_scale_abs=abs(sc0), max_abs_physical=ext)
            if edf is None:
                why = out["edf_status"] if out["edf_status"] != "ok" else "no_edf"
                for k in ("edf_header_span", "edf_bounds_integrity", "edf_length", "unit_check", "label_map"):
                    cm[k] = na(why)
                crec["metrics"] = cm
                out["channels"].append(crec)
                continue
            mp = mapping.get(ch.z)
            if mp is None:
                for k in ("edf_header_span", "edf_bounds_integrity", "edf_length", "unit_check", "label_map"):
                    cm[k] = na("channel_map_ambiguous")
                crec["metrics"] = cm
                out["channels"].append(crec)
                continue
            esig = dsigs[mp[0]]
            crec["map_mode"] = mp[1]
            cm.update(edf_static_metrics(esig, esig.label))
            cm["unit_check"] = unit_metric(esig.dimension, ch.label, esig.label, units.get(ch.label) if isinstance(units, dict) else None)
            same_label = norm_label(ch.label) == norm_label(esig.label)
            cm["label_map"] = res(OK if same_label else BAD, cls=None if same_label else "edf_label_differs_from_source_label")
            # EDF length / tail padding
            rate_edf = esig.spr / edf.record_duration
            rate_src = ch.seg_rates[0] if ch.seg_rates else float("nan")
            if not (math.isfinite(rate_src) and abs(rate_edf - rate_src) <= 1e-6 * max(rate_src, 1.0)):
                cm["edf_length"] = na("rate_differs_resample_or_dsp_suspected", rate_src=rate_src, rate_edf=rate_edf)
            else:
                edf_n = edf.n_records * esig.spr
                pad = edf_n - ch.declared
                tail = {}
                if pad > 0 and ch.declared > 0:
                    try:
                        r_a = ch.declared // esig.spr
                        doc = edf.window(r_a, edf.n_records, opts.max_window_bytes)
                        sg = doc.data_signals()[mp[0]]
                        pads = sg.digital[ch.declared - r_a * esig.spr :]
                        tail = {"pad_constant": bool(pads.size and (pads == pads[0]).all()), "pad_code": int(pads[0]) if pads.size else None,
                                "pad_phys": float(sg.physical[ch.declared - r_a * esig.spr]) if pads.size else None}
                    except Exception as exc:
                        tail = {"pad_probe_error": type(exc).__name__}
                if pad < 0:
                    cm["edf_length"] = res(BAD, cls="edf_shorter_than_source_or_split_by_segment", edf_samples=edf_n, source_declared=ch.declared, pad_samples=pad)
                elif pad >= esig.spr:
                    cm["edf_length"] = res(BAD, cls="padding_ge_one_record", edf_samples=edf_n, source_declared=ch.declared, pad_samples=pad, **tail)
                elif pad > 0 and tail.get("pad_constant") is False:
                    cm["edf_length"] = res(BAD, cls="tail_not_constant_padding", edf_samples=edf_n, source_declared=ch.declared, pad_samples=pad, **tail)
                else:
                    cm["edf_length"] = res(OK, cls="record_rounding_tail_pad" if pad else None, edf_samples=edf_n, source_declared=ch.declared, pad_samples=pad, **tail)
            # windows
            for name, g0, n in plan_windows(ch, opts.windows, opts.window_seconds, opts.boundary):
                if "probe_window" in ctx and name != ctx["probe_window"]:
                    continue
                try:
                    st, wm = window_metrics(ctx, ch, esig, name, g0, n, ecg_expected, ch.label)
                except BudgetExceeded:
                    st, wm = {"window": name, "g0": g0, "n": n}, {"window_read": na("byte_budget_exhausted")}
                except Deadline:
                    raise
                except Exception as exc:
                    st, wm = {"window": name, "g0": g0, "n": n}, {"window_read": na("window_error:" + type(exc).__name__)}
                st["metrics"] = wm
                crec["windows"].append(st)
            crec["metrics"] = cm
            out["channels"].append(crec)
    out["bytes_read"] = budget.used
    return out


# ---------------------------------------------------------------------------------------------
# aggregation / CLI
# ---------------------------------------------------------------------------------------------
def iter_metric_results(rec: dict):
    for k, v in rec.get("metrics", {}).items():
        yield k, v
    for ch in rec.get("channels", []):
        for k, v in ch.get("metrics", {}).items():
            yield k, v
        for w in ch.get("windows", []):
            for k, v in w.get("metrics", {}).items():
                yield k, v


def label_of(v: dict) -> str:
    return f"{NA}({v.get('reason')})" if v["verdict"] == NA else v["verdict"]


def read_jsonl(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--edf-map", type=Path, help='JSONL {"id","edf"}; optional if the manifest rows carry "edf"')
    ap.add_argument("--target-windows", action="store_true", help="measure only the manifest probe_slot and probe_window")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--window-seconds", type=float, default=10.0)
    ap.add_argument("--no-boundary", dest="boundary", action="store_false")
    ap.add_argument("--max-channels", type=int, default=64)
    ap.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024, help="byte budget per recording (original + EDF)")
    ap.add_argument("--max-window-bytes", type=int, default=16 * 1024 * 1024)
    ap.add_argument("--min-run-seconds", type=float, default=0.5)
    ap.add_argument("--deadline", type=int, default=120, help="seconds per recording")
    ap.add_argument("--total-deadline", type=int, default=0, help="seconds for the whole run (0 = none)")
    ap.add_argument("--include-labels", action="store_true", help="write ascii channel labels to the restricted JSONL")
    ap.add_argument("--variant", default="unlabelled")
    a = ap.parse_args(argv)
    os.umask(0o077)
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = read_jsonl(a.manifest)
    emap = {}
    if a.edf_map:
        for r in read_jsonl(a.edf_map):
            emap[r["id"]] = r["edf"]
    agg: Counter = Counter()
    per_rec_mismatch: Counter = Counter()
    per_rec_assessed: Counter = Counter()
    reasons: Counter = Counter()
    classes: Counter = Counter()
    status: Counter = Counter()
    edf_readable = 0
    signal.signal(signal.SIGALRM, _alarm)
    t0 = time.time()
    with (a.out / "waveform.jsonl").open("x", encoding="utf-8") as fo:
        for row in rows:
            if a.total_deadline and time.time() - t0 > a.total_deadline:
                rec = {"id": row.get("id"), "group": row.get("group"), "status": "not_run_total_deadline", "metrics": {}, "channels": []}
            else:
                e1, e2 = row.get("edf"), emap.get(row.get("id"))
                if e1 and e2 and str(e1) != str(e2):
                    rec = {"id": row.get("id"), "group": row.get("group"), "status": "edf_path_conflict", "metrics": {}, "channels": []}
                else:
                    ep = Path(e1 or e2) if (e1 or e2) else None
                    try:
                        signal.alarm(a.deadline)
                        rec = assess_recording(row, ep, a)
                        signal.alarm(0)
                    except Deadline:
                        rec = {"id": row.get("id"), "group": row.get("group"), "status": "timeout", "metrics": {}, "channels": []}
                    except Exception as exc:
                        signal.alarm(0)
                        rec = {"id": row.get("id"), "group": row.get("group"), "status": "tool_error:" + type(exc).__name__, "metrics": {}, "channels": []}
                    finally:
                        signal.alarm(0)
            fo.write(json.dumps(_clean(rec)) + "\n")
            status[rec["status"]] += 1
            edf_readable += rec.get("edf_status") == "ok"
            if rec.get("edf_status") and rec["edf_status"] != "ok":
                status["edf:" + rec["edf_status"]] += 1
            seen_bad, seen_ok = set(), set()
            for k, v in iter_metric_results(rec):
                if "verdict" not in v:
                    continue
                lab = label_of(v)
                agg[(k, lab)] += 1
                if v["verdict"] == NA:
                    reasons[(k, v.get("reason"))] += 1
                if v.get("cls"):
                    classes[(k, v["verdict"], v["cls"])] += 1
                if v["verdict"] == BAD:
                    seen_bad.add(k)
                elif v["verdict"] == OK:
                    seen_ok.add(k)
            for d, ms in DEFECT_METRICS.items():
                if seen_bad & set(ms):
                    per_rec_mismatch[d] += 1
                if (seen_bad | seen_ok) & set(ms):
                    per_rec_assessed[d] += 1
    print(f"variant={a.variant} manifest_rows={len(rows)} seconds={int(time.time() - t0)} windows={a.windows}x{a.window_seconds:g}s")
    print("recording status (count):")
    for k in sorted(status):
        print(f"  {k}\t{masked(status[k])}")
    print("per metric: verdict -> units (channels or windows) [kind: see JSONL]")
    for (k, lab) in sorted(agg):
        print(f"  {k}\t{lab}\t{masked(agg[(k, lab)])}")
    print("classes (metric, verdict, cls -> units):")
    for (k, v, c) in sorted(classes):
        print(f"  {k}\t{v}\t{c}\t{masked(classes[(k, v, c)])}")
    print("per register ID: recordings with >=1 MISMATCH / recordings with >=1 assessed (CONSISTENT or MISMATCH) result")
    for d, ms in DEFECT_METRICS.items():
        print(f"  {d}\t{masked(per_rec_mismatch[d])}\t{masked(per_rec_assessed[d])}\t(metrics: {', '.join(ms)})")
    print("note: denominators are the enriched manifest, not corpus prevalence; absolute calibration, ECG polarity truth and unit truth need vendor reference values")
    print(f"restricted per-recording results: {a.out}/waveform.jsonl")
    required = ("edf_header_span", "edf_bounds_integrity", "physical_error", "ecg_polarity",
                "unit_check", "clipping", "quantization", "repeat_padding", "digital_match")
    for k in required:
        unassessed = sum(n for (metric, verdict), n in agg.items()
                         if metric == k and verdict.startswith(NA))
        print(f"required metric {k}: mismatch={masked(agg[k, BAD])} "
              f"assessed={masked(agg[k, OK] + agg[k, BAD])} unassessable={masked(unassessed)}")
    missing = [k for k in required if not (agg[k, OK] or agg[k, BAD])]
    print(f"EDF readable: {masked(edf_readable)} / {masked(len(rows))}")
    if not edf_readable or missing:
        print("INCOMPLETE: zero assessed metric denominators:", ", ".join(missing) or "none")
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
