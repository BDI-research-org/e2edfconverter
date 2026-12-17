#!/usr/bin/env python3
"""Read-only raw-stream checks for the LEGACY conversion routes (QA register RAW-02 legacy).

Reads ONLY the originals listed in a manifest (JSON lines ``{"id", "group", "path"}``, as
written by ``bdi_pipeline.exports.qa_legacy_sampler``) and writes nothing next to them. It
decodes the legacy layout *from raw bytes with its own code* (struct/numpy, no import from
the converter) and then asks the converter's reader for a second opinion; a disagreement is
itself a flagged outcome. Reads are bounded (``--max-bytes`` per recording, ``--window-frames``
frames per window, three windows), there is no recursive scan, and stdout carries counts only
(cells of 1-4 shown as ``<5``; no path, label, identifier or event text). Exact per-recording
results go to a new 0600 JSONL in a new 0700 directory.

Routes (pinned release 8f2869f, ``header.py::read_nervus_header``):

  eeg       a ``.eeg`` suffix (case-insensitive) -> ``legacy_eeg.py``, format ``nervus-eeg``
  legacy_e  a ``.e`` whose u32 at byte 24 is 0, modern fixed-offset tables unusable, then
            ``legacy.py``, format ``nervus-legacy-e``
  (a ``.e`` with a non-zero u32 at byte 24 is modern: ``UNASSESSABLE(not_legacy_route)``)

Verdicts per check: ``CONSISTENT`` (the independent decode and the converter agree and nothing
in the bytes contradicts the declared structure), ``MISMATCH`` (the bytes contradict the
declared structure, or the two readers disagree) or ``UNASSESSABLE(reason)``. The overall
verdict is MISMATCH if any check is, else UNASSESSABLE if any is, else CONSISTENT; an error
inside a check is UNASSESSABLE, never CONSISTENT.

Checks: ROUTE (header-version routing), SIZE (declared streams vs file size, truncation),
TAIL (bytes after the declared waveform stream), LOCTAB (location-table structure and which
location is the waveform), CHAN (trace count, channel section size, labels, calibration),
FRAME (whole frames, sample count vs bytes available), WIDTH (sample width/endianness,
int16 rails, zero windows), DATE (year/date field sanity and the converter's decoding),
ANNOT (annotation-section walk), READER (the converter as second opinion).

Added after the first real-data run (see the tests for each): a duplicated location id is decoded BOTH ways (the converter keeps
the LAST entry, this tool first kept the first) and a READER disagreement that vanishes under the converter's resolution is
UNASSESSABLE, not a defect; TAIL measures bytes after the furthest end of ANY location; FRAME also tries the header channel count as
frame width (remainder and lag-1 smoothness); a header channel count different from the trace count is a metric only (neither
reader uses it); a repeated label is flagged only when (label, reference) collide; the stored years-since-1900 encoding is
informational; stubs (declared < 60 s, or a manifest group ending in ``stub``) get UNASSESSABLE for all-zero windows and for
"waveform location not the largest"; the stdout has a check-by-stratum table.

What this can and cannot establish. The layout is the one both readers assume (offsets 336,
24914, location ids 0/1/3/4/max); no vendor specification was available, so this establishes
*internal consistency of the file and agreement between two decoders of the same assumed
layout*, not absolute correctness. A MISMATCH on a stream or location question is a
candidate: it needs a vendor export or viewer value to be proven a converter defect.

    PYTHONPATH=<converter checkout> python qa_legacy_raw.py --manifest M --out DIR \
        [--deadline 120] [--max-bytes 8388608] [--window-frames 2048] [--no-reader]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import struct
import sys
import time
from calendar import monthrange
from collections import Counter
from pathlib import Path

import numpy as np

LOC_TABLE, SEC_TABLE = 24914, 336
LOC_ENTRY, SEC_ENTRY, TRACE_ENTRY = 10, 24, 48
MAX_LOCS, MAX_TRACES, MAX_SECTIONS = 1024, 512, 1024
ANN_SIZES = {1: 292, 2: 34, 3: 292}
ANN_BLOCK_CAP = 4 << 20
YEAR_LO, YEAR_HI = 1985, 2012
STUB_SECONDS = 60          # tool convention (no stub concept exists in the converter): declared duration below this
DUP_USED_IDS = (0, 1, 4)   # location ids both converters look up by id (start time, channels, annotations)
CHECKS = ("ROUTE", "SIZE", "TAIL", "LOCTAB", "CHAN", "FRAME", "WIDTH", "DATE", "ANNOT", "READER")
C, M = "CONSISTENT", "MISMATCH"


def masked(n: int):
    return "<5" if 0 < n < 5 else n


class Deadline(Exception):
    pass


class Budget(Exception):
    pass


def _alarm(_s, _f):
    raise Deadline()


def verdict(kind: str, reason: str | None = None, **metrics) -> dict:
    out = {"verdict": kind}
    if reason:
        out["reason"] = reason
    if metrics:
        out["metrics"] = metrics
    return out


def U(reason: str, **metrics) -> dict:
    return verdict("UNASSESSABLE", reason, **metrics)


class Raw:
    """Budgeted positional reads: a request over the remaining budget raises Budget, it is never truncated."""

    def __init__(self, path: Path, max_bytes: int):
        self.handle = path.open("rb")
        self.size = os.fstat(self.handle.fileno()).st_size
        self.left = max_bytes

    def read(self, offset: int, n: int) -> bytes:
        if offset < 0 or n < 0:
            raise ValueError("negative_range")
        if n > self.left:
            raise Budget()
        self.handle.seek(offset)
        data = self.handle.read(n)
        self.left -= len(data)
        return data

    def close(self):
        self.handle.close()


# ------------------------------------------------------------------ layout --

def clean_text(raw: bytes) -> str:
    return raw.decode("ascii", errors="ignore").split("\x00", 1)[0].strip()


def parse_layout(raw: Raw, dup_policy: str = "first") -> tuple[dict | None, str | None]:
    """`(layout, None)` or `(None, fixed_reason)`: the legacy header decoded without the converter.

    ``dup_policy`` resolves a location id that occurs twice: ``first`` (this tool's default) or ``last``, which is what
    the converter does (``{loc["id"]: loc for loc in locs}``, legacy_eeg.py:196 / legacy.py:193; later entries win).
    Which one the vendor intends is not decidable from the repo (needs_vendor_reference)."""
    size = raw.size
    if size < LOC_TABLE + 6:
        return None, "file_shorter_than_location_table"
    nsec = struct.unpack("<h", raw.read(SEC_TABLE, 2))[0]
    sections = []
    if 0 < nsec <= MAX_SECTIONS:
        block = raw.read(SEC_TABLE + 2, nsec * SEC_ENTRY) if SEC_TABLE + 2 + nsec * SEC_ENTRY <= size else b""
        for i in range(len(block) // SEC_ENTRY):
            _n, _x, sid, length, rec, _a, _b = struct.unpack_from("<10sHHHIHH", block, i * SEC_ENTRY)
            sections.append({"id": sid, "length": length, "rec": rec})
    _, nloc = struct.unpack("<ih", raw.read(LOC_TABLE, 6))
    if not 0 < nloc <= MAX_LOCS:
        return None, "location_count_out_of_range"
    if LOC_TABLE + 6 + nloc * LOC_ENTRY > size:
        return None, "location_table_beyond_eof"
    locs = [dict(zip(("id", "start", "length"), struct.unpack_from("<hii", block2, i * LOC_ENTRY)))
            for block2 in [raw.read(LOC_TABLE + 6, nloc * LOC_ENTRY)] for i in range(nloc)]
    by_id: dict[int, dict] = {}
    for loc in locs:
        if dup_policy == "last":
            by_id[loc["id"]] = loc
        else:
            by_id.setdefault(loc["id"], loc)        # duplicates are reported by LOCTAB
    for needed, reason in ((0, "no_start_time_location"), (1, "no_channel_location")):
        if needed not in by_id:
            return None, reason
    loc0, loc1 = by_id[0], by_id[1]
    if loc0["start"] < 0 or loc0["start"] + 12 > size:
        return None, "start_time_location_beyond_eof"
    t0, t1, t2, d0, d1, d2 = struct.unpack("<6H", raw.read(loc0["start"], 12))
    if loc1["start"] < 0 or loc1["start"] + 6 > size:
        return None, "channel_location_beyond_eof"
    fs, ntr, nch = struct.unpack("<hhh", raw.read(loc1["start"], 6))
    if fs <= 0 or ntr <= 0:
        return None, "invalid_rate_or_trace_count"
    if ntr > MAX_TRACES:
        return None, "trace_count_implausible"
    need = 6 + ntr * TRACE_ENTRY
    if loc1["start"] + need > size:
        return None, "channel_table_beyond_eof"
    table = raw.read(loc1["start"] + 6, ntr * TRACE_ENTRY)
    names, convs, refs, mults = [], [], [], []
    for i in range(ntr):
        name, _w, ref, mult, *rest = struct.unpack_from("<6sH6sf7Hf3f", table, i * TRACE_ENTRY)
        names.append(clean_text(name))
        refs.append(clean_text(ref))
        mults.append(float(mult))
        convs.append(float(rest[7]))
    data = max(locs, key=lambda loc: loc["id"])
    return {"size": size, "nsec": nsec, "sections": sections, "locs": locs, "by_id": by_id, "fs": fs, "ntr": ntr,
            "nch": nch, "names": names, "refs": refs, "mult": mults, "conv": convs, "data": data, "loc0": loc0, "loc1": loc1,
            "time": (t0, t1, t2), "date": (d0, d1, d2)}, None


def frame_bytes(layout) -> int:
    return 2 * layout["ntr"]


def data_geometry(layout) -> dict:
    d, fb, size = layout["data"], frame_bytes(layout), layout["size"]
    declared = d["length"] // fb if d["length"] > 0 else 0
    on_disk = max(0, min(d["length"], size - d["start"])) if d["start"] >= 0 else 0
    return {"declared_frames": declared, "available_frames": on_disk // fb, "on_disk_bytes": on_disk,
            "remainder": d["length"] % fb if d["length"] > 0 else 0}


# ------------------------------------------------------------------ checks --

def check_route(path: Path, raw: Raw, layout, reader: dict) -> tuple[dict, str]:
    """`(verdict, route)`; route is `eeg`, `legacy_e`, `modern`, `unknown_suffix` (never from the converter alone)."""
    suffix = path.suffix.lower()
    if suffix == ".eeg":
        route, expected = "eeg", "nervus-eeg"
    elif suffix == ".e":
        index = struct.unpack("<I", raw.read(24, 4))[0] if raw.size >= 28 else None
        if index is None:
            return U("file_shorter_than_28_bytes"), "unknown"
        if index != 0:
            if layout is not None:
                return verdict(M, "legacy_layout_but_nonzero_index_routes_modern"), "modern"
            return U("not_legacy_route"), "modern"
        route, expected = "legacy_e", "nervus-legacy-e"
    else:
        return U("unknown_suffix"), "unknown_suffix"
    if not reader:                      # --no-reader: routing from the suffix and byte 24 alone
        return verdict(C, route=route, second_opinion="off"), route
    if "unavailable" in reader:
        return U(reader["unavailable"]), route
    fmt = reader.get("format")
    if reader.get("error"):
        return (verdict(M, "legacy_layout_parses_but_converter_rejects") if layout is not None
                else U("both_reject_" + (reader["error"] or "")[:40])), route
    if fmt != expected:
        if route == "legacy_e" and fmt == "nicolet-e":
            return U("zero_index_modern_tables_parse"), "modern"
        return verdict(M, f"route_format_{fmt}_expected_{expected}"), route
    return verdict(C, route=route), route


def check_size(layout) -> dict:
    size, bad, beyond = layout["size"], [], 0
    header_end = LOC_TABLE + 6 + len(layout["locs"]) * LOC_ENTRY
    for loc in layout["locs"]:
        if loc["start"] < 0 or loc["length"] < 0:
            bad.append("negative_start_or_length")
        elif loc["start"] + loc["length"] > size:
            beyond += 1
    d = layout["data"]
    reasons = []
    if d["start"] < header_end:
        reasons.append("waveform_stream_inside_header")
    if d["start"] >= size:
        reasons.append("waveform_start_beyond_eof")
    elif d["start"] + d["length"] > size:
        reasons.append("waveform_stream_truncated")
    reasons += sorted(set(bad))
    if beyond and "waveform_stream_truncated" not in reasons:
        reasons.append("other_location_beyond_eof")
    missing = max(0, d["start"] + d["length"] - size)
    if reasons:
        return verdict(M, ";".join(reasons), missing_bytes=missing, size=size, declared=d["length"])
    return verdict(C, size=size, declared=d["length"])


def check_tail(raw: Raw, layout, windows=()) -> dict:
    """Bytes after the *furthest end of any declared location*, not merely after the waveform stream.

    The converter ignores everything after ``start + length`` of the highest-id location (legacy_eeg.py:269-273); a
    tail that other locations declare (e.g. an annotation block stored after the data) is not undeclared. For a
    residual tail the zero fraction and roughness (against the declared waveform window) are recorded so a real run
    shows whether it looks like waveform, which would mean the declared length truncates the recording."""
    d, fb, size = layout["data"], frame_bytes(layout), layout["size"]
    data_end = d["start"] + d["length"]
    furthest = max([data_end] + [l["start"] + l["length"] for l in layout["locs"] if l["start"] >= 0 and l["length"] > 0])
    after_data = max(size - data_end, 0)
    tail = size - furthest
    metrics = {"after_data_bytes": after_data, "covered_by_other_locations_bytes": max(after_data - max(tail, 0), 0)}
    if tail > fb:
        metrics.update(tail_bytes=tail, tail_frames=tail // fb, declared_frames=d["length"] // fb)
        try:
            n = min(tail // fb, 512)
            buf = raw.read(max(furthest, 0), n * fb)
            win = np.frombuffer(buf[: (len(buf) // fb) * fb], dtype="<i2").reshape(-1, layout["ntr"])
            metrics["tail_zero_frame_fraction"] = round(float(np.mean(~win.any(axis=1))), 4) if len(win) else None
            ref = roughness(windows[0][1]) if windows and windows[0][1].size else 0.0
            metrics["tail_roughness_vs_waveform"] = round(roughness(win) / ref, 3) if ref > 0 and len(win) > 1 else None
        except Budget:
            metrics["tail_stats"] = "byte_budget_exceeded"
        return verdict(M, "undeclared_trailing_bytes", **metrics)
    return verdict(C, tail_bytes=max(tail, 0), **metrics)


def same_decode(a, b, field: str) -> bool:
    if field == "conv":
        return len(a) == len(b) and bool(np.array_equal(np.array(a, float), np.array(b, float), equal_nan=True))
    return a == b


def check_loctab(layout, alt=None, stub: bool = False) -> dict:
    ids = [loc["id"] for loc in layout["locs"]]
    reasons = []
    counts = Counter(ids)
    dup_ids = sorted(i for i, n in counts.items() if n > 1)
    if dup_ids:
        reasons.append("duplicate_location_ids")
    d = layout["data"]
    used = set(DUP_USED_IDS) | {d["id"]}
    conflicting = sorted(i for i in dup_ids if i in used
                         and len({(l["start"], l["length"]) for l in layout["locs"] if l["id"] == i}) > 1)
    if conflicting:
        reasons.append("duplicate_used_id_extents_conflict")
    largest = max(layout["locs"], key=lambda loc: loc["length"])
    ignored_not_largest = False
    if largest["length"] > d["length"]:
        if stub:        # a stub's waveform stream is tiny by construction, so any other block is larger: uninformative
            ignored_not_largest = True
        else:
            reasons.append("waveform_location_not_largest")
    spans = sorted((l["start"], l["start"] + l["length"], l["id"]) for l in layout["locs"] if l["length"] > 0)
    if any(spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1)):
        reasons.append("locations_overlap")
    # informational, never a verdict: what the section table says about the same ids
    sec = {s["id"]: s for s in layout["sections"]}
    info = {"sections": len(layout["sections"]), "locs": len(layout["locs"]),
            "data_is_max_id": True, "data_loc_length": d["length"], "largest_loc_length": largest["length"],
            "largest_loc_id": largest["id"], "dup_ids": dup_ids, "dup_conflicting_used_ids": conflicting,
            "section_ids_without_location": sorted(i for i in sec if i not in {l["id"] for l in layout["locs"]})[:8]}
    if dup_ids:
        # decode under the converter's resolution (last entry wins) and list what changes versus first-wins
        info["first_vs_last_wins_changes"] = ("last_wins_layout_unparseable" if alt is None else
                                              [f for f in ("fs", "ntr", "nch", "names", "conv", "time", "date")
                                               if not same_decode(layout[f], alt[f], f)])
    if ignored_not_largest:
        info["not_largest_ignored_for_stub"] = True
        if not reasons:
            return U("stub_waveform_location_not_largest_uninformative", **info)
    return verdict(M, ";".join(reasons), **info) if reasons else verdict(C, **info)


def check_chan(layout) -> dict:
    ntr, nch, reasons = layout["ntr"], layout["nch"], []
    # nrChannels is stored but never used by either converter reader (legacy_eeg.py:221,340): the header
    # inequality is a metric here, the frame-width question is settled by FRAME (remainder / smoothness).
    if layout["loc1"]["length"] < 6 + ntr * TRACE_ENTRY:
        reasons.append("channel_section_shorter_than_traces")
    names, refs = layout["names"], layout["refs"]
    if any(not n for n in names):
        reasons.append("empty_label")
    pairs = [(n, r) for n, r in zip(names, refs) if n]
    distinct_labels = len({n for n, _ in pairs})
    # a repeated label with different references is a documented convention (several reference sets in one
    # recording: CHANGELOG.md:50-53, cli.py:774 disambiguates); only a colliding (label, reference) pair is flagged
    if len(set(pairs)) != len(pairs):
        reasons.append("duplicate_label")
    conv = np.array(layout["conv"], float)
    if not np.isfinite(conv).all():
        reasons.append("conv_nonfinite_propagates_nan")
    finite = conv[np.isfinite(conv)]
    if (np.abs(finite) <= 1e-8).any():
        reasons.append("conv_zero_silently_replaced_by_one")
    if (finite < 0).any():
        reasons.append("conv_negative")
    if not 1 <= layout["fs"] <= 20000:
        reasons.append("sampling_rate_implausible")
    metrics = {"traces": ntr, "channels_field": nch, "fs": layout["fs"], "channels_field_differs": nch != ntr,
               "traces_multiple_of_channels": bool(nch > 0 and ntr % nch == 0), "distinct_labels": distinct_labels,
               "repeated_label_entries": len(pairs) - distinct_labels,
               "mult_not_one": int(np.sum(~np.isclose(np.array(layout["mult"], float), 1.0)))}
    return verdict(M, ";".join(reasons), **metrics) if reasons else verdict(C, **metrics)


def lag1_median(x: np.ndarray):
    """Median lag-1 autocorrelation over the columns of frames x width (None if not computable)."""
    if len(x) < 4:
        return None
    x = x.astype(np.float64)
    a, b = x[:-1] - x[:-1].mean(0), x[1:] - x[1:].mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    ok = den > 0
    return float(np.median((a * b).sum(0)[ok] / den[ok])) if ok.any() else None


def check_frame(layout, windows=()) -> dict:
    """Whole frames. Frame width is ``2 * traces`` in both converter readers (legacy_eeg.py:273,388); the independent
    decoder shared that assumption, so the alternative width (the header channel count) is measured too."""
    g = data_geometry(layout)
    if g["declared_frames"] <= 0:
        return U("no_waveform_frames_declared", **g)
    reasons = []
    if g["remainder"]:
        reasons.append("remainder_bytes_discarded")
    if g["available_frames"] < g["declared_frames"]:
        reasons.append("declared_frames_exceed_file")
    metrics = {**g, "duration_s": round(g["declared_frames"] / layout["fs"], 3),
               "stream_length_odd": bool(layout["data"]["length"] % 2)}
    ntr, nch = layout["ntr"], layout["nch"]
    win = windows[0][1] if windows and windows[0][1].size else None
    if win is not None:
        ac = lag1_median(win)
        metrics["lag1_autocorr_traces"] = None if ac is None else round(ac, 3)
    if 0 < nch <= MAX_TRACES and nch != ntr:
        rem_n = layout["data"]["length"] % (2 * nch)
        metrics["remainder_if_width_channels"] = rem_n
        if g["remainder"] and rem_n == 0:
            reasons.append("remainder_vanishes_with_channel_count_width")
        if win is not None:
            flat = win.reshape(-1)
            ac_n = lag1_median(flat[: len(flat) // nch * nch].reshape(-1, nch))
            metrics["lag1_autocorr_channels"] = None if ac_n is None else round(ac_n, 3)
            if ac_n is not None and metrics.get("lag1_autocorr_traces") is not None \
                    and ac_n - metrics["lag1_autocorr_traces"] > 0.3:
                reasons.append("channel_count_width_decodes_smoother")
    return verdict(M, ";".join(reasons), **metrics) if reasons else verdict(C, **metrics)


def window_starts(frames: int, w: int) -> list[int]:
    return sorted({0, max(0, (frames - w) // 2), max(0, frames - w)})


def read_windows(raw: Raw, layout, window_frames: int):
    """`[(start_frame, int16 array frames x traces)]` for up to three bounded windows of the bytes on disk."""
    g, fb = data_geometry(layout), frame_bytes(layout)
    n = g["available_frames"]
    if n <= 0:
        return []
    w = min(window_frames, n, max(16, raw.left // (3 * fb)))
    out = []
    for start in window_starts(n, w):
        buf = raw.read(layout["data"]["start"] + start * fb, w * fb)
        out.append((start, np.frombuffer(buf[: (len(buf) // fb) * fb], dtype="<i2").reshape(-1, layout["ntr"])))
    return out


def roughness(x: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(x.astype(np.float64), axis=0)))) if len(x) > 1 else 0.0


def check_width(windows, stub: bool = False) -> dict:
    if not windows:
        return U("no_samples_on_disk")
    reasons, assessed, rails, zeros = [], 0, 0.0, 0.0
    for _start, win in windows:
        if not win.size:
            continue
        le, be = roughness(win), roughness(win.byteswap())
        if le > 0 and be > 0:
            assessed += 1
            if be < 0.5 * le:
                reasons.append("byteswapped_decoding_much_smoother")
        rails = max(rails, float(np.mean((win == 32767) | (win == -32768))))
        zeros = max(zeros, float(np.mean(~win.any(axis=1))))
    if rails > 0.01:
        reasons.append("int16_rail_values_over_1pct")
    stub_zero = False
    if zeros > 0.5:
        # a stub (declared duration under STUB_SECONDS) that is mostly zero frames cannot say anything about the
        # sample width: that is the expected content of an unacquired recording, so it is not a width finding
        if stub:
            stub_zero = True
        else:
            reasons.append("mostly_all_zero_frames")
    reasons = sorted(set(reasons))
    metrics = {"windows": len(windows), "rail_fraction_max": round(rails, 4), "zero_frame_fraction_max": round(zeros, 4)}
    if reasons:
        return verdict(M, ";".join(reasons), **metrics)
    if stub_zero:
        return U("stub_mostly_all_zero_frames", **metrics)
    return verdict(C, **metrics) if assessed else U("flat_or_constant_windows", **metrics)


def normalise_year(year: int) -> int | None:
    """Independent reading of a stored year: 2-digit, years-since-1900 (100..1899) or full."""
    if year < 100:
        return 2000 + year if year < 70 else 1900 + year
    if year < 1900:
        return 1900 + year
    return year


def decode_date(layout) -> dict:
    t0, t1, t2 = layout["time"]
    a, b, c = layout["date"]
    hour, minute, second = t2, t1, t0
    if c > 31 and a <= 31:
        day, month, yraw = a, b, c
    elif a > 31 and c <= 31:
        yraw, month, day = a, b, c
    else:
        day, month, yraw = a, b, c
    ambiguous = a <= 31 and c <= 31
    year = normalise_year(yraw)
    reasons = []
    if not 1 <= month <= 12:
        reasons.append("month_out_of_range_clamped")
    elif not 1 <= day <= monthrange(year, month)[1]:
        reasons.append("day_out_of_range_for_month")
    if hour > 23 or minute > 59 or second > 59:
        reasons.append("time_out_of_range_falls_back_to_1970")
    if not YEAR_LO <= year <= YEAR_HI:
        reasons.append("year_outside_1985_2012")
    # years-since-1900 (100..1899) is a documented encoding of the converter (legacy_eeg.py:59-60 comment, 103 -> 2003)
    # and both decoders agree for 100..130: an informational metric, not a finding. For 131..1899 they diverge
    # (converter 1900+(y-100), this tool 1900+y); that shows up as converter_year_differs_from_independent_year.
    encoding = "years_since_1900" if 100 <= yraw < 1900 else None
    return {"year": year, "year_raw": yraw, "reasons": reasons, "ambiguous": ambiguous, "encoding": encoding}


def check_date(layout, reader: dict) -> dict:
    d = decode_date(layout)
    reasons = list(d["reasons"])
    metrics = {"year": d["year"], "year_raw": d["year_raw"], "order_ambiguous": d["ambiguous"]}
    if d["encoding"]:
        metrics["year_encoding"] = d["encoding"]
    year = reader.get("year")
    if year is None:
        metrics["converter_year"] = None
    else:
        metrics["converter_year"] = year
        if year != d["year"] and not (year == 1970 and ("time_out_of_range_falls_back_to_1970" in reasons
                                                         or "day_out_of_range_for_month" in reasons
                                                         or "month_out_of_range_clamped" in reasons)):
            reasons.append("converter_year_differs_from_independent_year")
        elif year == 1970 and d["year"] != 1970:
            reasons.append("converter_silently_used_1970")
    if reasons:
        return verdict(M, ";".join(sorted(set(reasons))), **metrics)
    return U("date_field_order_ambiguous", **metrics) if d["ambiguous"] else verdict(C, **metrics)


def check_annot(raw: Raw, layout) -> tuple[dict, int | None]:
    """Walk the annotation section with sizes derived from the field list; `(verdict, type-3 count | None)`."""
    sec = {s["id"]: s for s in layout["sections"]}.get(4)
    loc = layout["by_id"].get(4)
    if not sec or not loc:
        return verdict(C, records=0, present=False), 0
    n, start, length = sec["rec"], loc["start"], loc["length"]
    if n > 1_000_000:
        return U("record_count_implausible", records=n), None
    if length > ANN_BLOCK_CAP:
        return U("annotation_block_exceeds_bound", records=n, length=length), None
    if start < 0 or start > layout["size"]:
        return verdict(M, "annotation_location_beyond_eof", records=n), None
    block = raw.read(start, min(length, max(layout["size"] - start, 0)))
    pos, counts, reasons = 0, Counter(), []
    for i in range(n):
        if pos + 2 > len(block):
            reasons.append("walk_past_section_end")
            break
        kind = struct.unpack_from("<H", block, pos)[0]
        if kind not in ANN_SIZES:
            reasons.append("unknown_record_type_stops_reading_silently")
            break
        pos += ANN_SIZES[kind]
        counts[kind] += 1
        if pos > len(block):
            reasons.append("record_extends_past_section_end")
            break
    metrics = {"records_declared": n, "walked": sum(counts.values()), "type3": counts[3],
               "bytes_walked": min(pos, len(block)), "section_length": length}
    if reasons:
        return verdict(M, ";".join(reasons), **metrics), None
    return verdict(C, **metrics), counts[3]


# ----------------------------------------------------------- the second opinion --

def converter_view(path: Path, layout, window_frames: int, windows) -> dict:
    """What the converter's own reader returns for the same file; never raises."""
    out: dict = {}
    try:
        from nicolet_e2edf.nicolet import data as nd
        from nicolet_e2edf.nicolet import header as hdr
    except Exception as exc:  # noqa: BLE001
        return {"unavailable": "converter_import_failed:" + type(exc).__name__}
    try:
        _public, h = hdr.read_nervus_header(path)
    except Exception as exc:  # noqa: BLE001 - the rejection is the measurement
        return {"error": type(exc).__name__ + ":" + ("legacy" if "legacy" in str(exc).lower() else "other")}
    out["format"] = h.format
    seg = (h.Segments or [None])[0]
    if seg is not None:
        out["year"] = seg.date.year if seg.date else None
        out["labels"] = [str(x).strip() for x in seg.chName]
        out["frames"] = int(seg.sampleCount[0]) if len(seg.sampleCount) else 0
        out["rate"] = float(seg.samplingRate[0]) if len(seg.samplingRate) else 0.0
        out["scale"] = [float(x) for x in seg.scale]
    out["events"] = len(h.Events or [])
    li = h.LegacyInfo or {}
    out["data_start"], out["traces"] = li.get("dataStart"), li.get("nrTraces")
    if layout is None:
        return out
    n_decl = out.get("frames", 0)
    try:
        w = min(window_frames, n_decl)
        if w > 0:
            first = nd.read_nervus_data(path, h, begsample=1, endsample=w)
            last = nd.read_nervus_data(path, h, begsample=n_decl - w + 1, endsample=n_decl)
            out["first"], out["last"], out["window"] = first, last, w
    except Exception as exc:  # noqa: BLE001
        out["read_error"] = type(exc).__name__
    return out


def sample_difference(first: np.ndarray, ind0: np.ndarray, layout) -> dict:
    """Separate the ways the converter's first window can differ from the explicit calculation ``raw * conv``.

    ``first`` is the converter's (channels x frames) float32 window, ``ind0`` the independent (frames x traces)
    ``int16 * conv`` window (float32). Kinds: ``equal``; ``equals_raw_x_conv_x_mult`` (the converter would agree if the
    never-used ``mult`` field were part of the calibration); ``per_channel_scale_only`` (same samples, other factor per
    channel); ``shape_differs``; ``different`` (other samples: other region, width, or channels)."""
    k = min(first.shape[1], len(ind0))
    if first.shape[0] != layout["ntr"]:
        return {"kind": "shape_differs", "converter_channels": int(first.shape[0]), "traces": layout["ntr"]}
    a, b = first[:, :k].T.astype(np.float64), ind0[:k].astype(np.float64)
    if np.allclose(a, b, equal_nan=True, rtol=1e-5, atol=1e-6):
        return {"kind": "equal"}
    with np.errstate(all="ignore"):
        out = {"max_abs_err": float(np.nanmax(np.abs(a - b))) if a.size else 0.0}
        mult = np.array(layout["mult"], float)
        if np.allclose(a, b * mult, equal_nan=True, rtol=1e-5, atol=1e-6):
            return {"kind": "equals_raw_x_conv_x_mult", **out}
        nz = np.abs(b) > 0
        ratios = [a[nz[:, c], c] / b[nz[:, c], c] for c in range(b.shape[1])]
        if all(r.size and np.all(np.isfinite(r)) and np.ptp(r) <= 1e-4 * max(abs(r).max(), 1e-30) for r in ratios):
            return {"kind": "per_channel_scale_only", **out}
    return {"kind": "different", **out}


def reader_reasons(layout, reader: dict, windows, annot_type3, geometry) -> tuple[list, dict]:
    reasons, extra = [], {}
    if reader.get("traces") != layout["ntr"]:
        reasons.append("trace_count_differs")
    if len(reader.get("labels", [])) != layout["ntr"]:
        reasons.append("channel_count_differs_channel_drop")
    elif reader["labels"] != [n or f"Ch{i + 1}" for i, n in enumerate(layout["names"])]:
        reasons.append("labels_differ")
    if reader.get("rate") != float(layout["fs"]):
        reasons.append("rate_differs")
    if reader.get("data_start") != layout["data"]["start"]:
        reasons.append("data_start_differs")
    if reader.get("frames") != geometry["declared_frames"]:
        reasons.append("frame_count_differs")
    if annot_type3 is not None and reader.get("events") != annot_type3:
        reasons.append("event_count_differs_from_type3_records")
    conv = np.array([c if abs(c) > 1e-8 else 1.0 for c in layout["conv"]], float)
    if len(reader.get("scale", [])) == layout["ntr"] and not np.allclose(
            reader["scale"], conv, equal_nan=True, rtol=1e-6, atol=0):
        reasons.append("scale_differs")
    if "read_error" in reader:
        reasons.append("converter_read_failed:" + reader["read_error"])
    elif "first" in reader and windows:
        w = reader["window"]
        first = np.asarray(reader["first"], np.float32)
        ind0 = windows[0][1][: min(w, len(windows[0][1]))].astype(np.float32) * conv.astype(np.float32)
        diff = sample_difference(first, ind0, layout)
        if diff["kind"] != "equal":
            reasons.append("first_window_samples_differ")
            extra["sample_difference"] = diff
        # short read: frames the file lacks must not come back as converter zeros
        missing = geometry["declared_frames"] - geometry["available_frames"]
        if missing > 0:
            last = np.asarray(reader["last"], np.float32)
            gone = min(missing, last.shape[1])
            if gone and not np.any(last[:, -gone:]):
                reasons.append("converter_zero_fills_missing_frames")
    return reasons, extra


def check_reader(layout, reader: dict, windows, annot_type3, geometry, alt=None) -> dict:
    """``alt`` is ``(layout, windows, geometry, annot_type3)`` decoded with the converter's duplicate-id resolution
    (last entry wins). Disagreements that vanish under it are a decoder-assumption difference, not a converter
    defect: UNASSESSABLE until the vendor says which duplicate is authoritative."""
    if "unavailable" in reader:
        return U(reader["unavailable"])
    if layout is None:
        return U("independent_layout_failed")
    if "error" in reader:
        return verdict(M, "converter_rejects_parseable_layout", error=reader["error"])
    reasons, extra = reader_reasons(layout, reader, windows, annot_type3, geometry)
    if not reasons:
        return verdict(C)
    if alt is not None:
        alt_reasons, alt_extra = reader_reasons(alt[0], reader, alt[1], alt[3], alt[2])
        if not alt_reasons:
            return U("duplicate_location_ids_converter_matches_last_wins_only", first_wins_reasons=";".join(reasons))
        return verdict(M, ";".join(alt_reasons), resolution="last_wins_converter_aligned",
                       first_wins_reasons=";".join(reasons), **alt_extra)
    return verdict(M, ";".join(reasons), **extra)


# ----------------------------------------------------------------- the driver --

def guarded(name: str, fn, *args) -> dict:
    try:
        result = fn(*args)
    except Budget:
        return U("byte_budget_exceeded")
    except Deadline:
        raise
    except Exception as exc:  # noqa: BLE001
        return U("check_error:" + type(exc).__name__)
    return result


def overall(checks: dict, expected: tuple) -> dict:
    kinds = [checks[c]["verdict"] for c in expected if c in checks]
    if M in kinds:
        return {"verdict": M, "reasons": sorted(c for c in expected if checks.get(c, {}).get("verdict") == M)}
    if any(k == "UNASSESSABLE" for k in kinds):
        first = next(c for c in expected if checks[c]["verdict"] == "UNASSESSABLE")
        return {"verdict": "UNASSESSABLE", "reason": checks[first].get("reason"), "check": first}
    return {"verdict": C}


def check_one(path: Path, *, max_bytes: int, window_frames: int, use_reader: bool, group: str | None = None) -> dict:
    raw = Raw(path, max_bytes)
    try:
        layout, fail = None, None
        try:
            layout, fail = parse_layout(raw)
        except Budget:
            fail = "byte_budget_exceeded"
        except (struct.error, ValueError) as exc:
            fail = "layout_error:" + type(exc).__name__
        windows, geometry, reader, window_failure = [], None, {}, None
        if layout is not None:
            geometry = data_geometry(layout)
            try:
                windows = read_windows(raw, layout, window_frames)
            except Budget:
                windows, window_failure = [], "byte_budget_exceeded"
        if use_reader:
            reader = converter_view(path, layout, window_frames, windows)
        try:
            route_v, route = check_route(path, raw, layout, reader)
        except Budget:
            route_v, route = U("byte_budget_exceeded"), "unknown"
        except Exception as exc:  # noqa: BLE001
            route_v, route = U("check_error:" + type(exc).__name__), "unknown"
        rec: dict = {"route": route, "layout_ok": layout is not None, "checks": {}}
        rec["checks"]["ROUTE"] = route_v
        if route in ("modern", "unknown_suffix", "unknown"):
            rec["overall"] = {"verdict": "UNASSESSABLE", "reason": route_v.get("reason"), "check": "ROUTE"}
            return rec
        expected = CHECKS if use_reader else tuple(c for c in CHECKS if c != "READER")
        if layout is None:
            for name in expected[1:]:
                rec["checks"][name] = U("layout_unparseable:" + str(fail))
            if reader.get("error") is None and reader.get("format") and fail != "byte_budget_exceeded":
                rec["checks"]["READER"] = verdict(M, "converter_accepts_layout_independent_decode_rejects:" + str(fail))
            rec["overall"] = overall(rec["checks"], expected)
            return rec
        stub = geometry["declared_frames"] / layout["fs"] < STUB_SECONDS or str(group or "").endswith("stub")
        alt = alt_geometry = alt_windows = None
        if len({loc["id"] for loc in layout["locs"]}) != len(layout["locs"]):
            try:                                    # the converter's resolution of a duplicated location id
                alt, _why = parse_layout(raw, "last")
                if alt is not None:
                    alt_geometry = data_geometry(alt)
                    alt_windows = read_windows(raw, alt, window_frames)
            except Budget:
                alt = None
            except (struct.error, ValueError):
                alt = None
        rec["stub"] = bool(stub)
        rec["checks"]["SIZE"] = guarded("SIZE", check_size, layout)
        rec["checks"]["TAIL"] = guarded("TAIL", check_tail, raw, layout, windows)
        rec["checks"]["LOCTAB"] = guarded("LOCTAB", check_loctab, layout, alt, stub)
        rec["checks"]["CHAN"] = guarded("CHAN", check_chan, layout)
        rec["checks"]["FRAME"] = guarded("FRAME", check_frame, layout, windows)
        rec["checks"]["WIDTH"] = U(window_failure) if window_failure else guarded("WIDTH", check_width, windows, stub)
        rec["checks"]["DATE"] = guarded("DATE", check_date, layout, reader)
        annot = guarded("ANNOT", check_annot, raw, layout)
        annot_v, type3 = annot if isinstance(annot, tuple) else (annot, None)
        rec["checks"]["ANNOT"] = annot_v
        if use_reader:
            alt_pack = None
            if alt is not None:
                alt_annot = guarded("ANNOT", check_annot, raw, alt)
                alt_pack = (alt, alt_windows, alt_geometry, alt_annot[1] if isinstance(alt_annot, tuple) else None)
            if alt is not None and alt["by_id"] == layout["by_id"]:
                alt_pack = None                     # the resolutions agree: nothing to align
            rec["checks"]["READER"] = guarded("READER", check_reader, layout, reader, windows, type3, geometry,
                                              alt_pack)
        rec["overall"] = overall(rec["checks"], expected)
        rec["duration_stratum"] = "lt_60s" if geometry["declared_frames"] / layout["fs"] < STUB_SECONDS else "ge_60s"
        return rec
    finally:
        raw.close()


def key_of(name: str, res: dict) -> str:
    reason = res.get("reason")
    if res["verdict"] == "UNASSESSABLE":
        return f"{name}.UNASSESSABLE({reason})"
    return f"{name}.{res['verdict']}" + (f"[{reason}]" if reason and res["verdict"] == M else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--deadline", type=int, default=120, help="seconds per recording")
    ap.add_argument("--max-bytes", type=int, default=8 << 20, help="own bytes read per recording (windows, headers)")
    ap.add_argument("--window-frames", type=int, default=2048)
    ap.add_argument("--no-reader", action="store_true", help="skip the converter second opinion")
    ap.add_argument("--variant", default="unlabelled")
    a = ap.parse_args(argv)
    if a.max_bytes <= 0 or a.window_frames <= 0 or a.deadline <= 0:
        print("raw_check_refused reason=non_positive_bound")
        return 1
    if a.out.exists():
        print("raw_check_refused reason=output_dir_exists")
        return 1
    os.umask(0o077)
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = [json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    agg: Counter = Counter()
    by_group: Counter = Counter()
    by_stratum: Counter = Counter()
    signal.signal(signal.SIGALRM, _alarm)
    t0 = time.time()
    with (a.out / "legacy_raw.jsonl").open("x", encoding="utf-8") as out:
        for row in rows:
            p = Path(row["path"])
            try:
                if not p.is_file():
                    raise FileNotFoundError
                signal.alarm(a.deadline)
                rec = check_one(p, max_bytes=a.max_bytes, window_frames=a.window_frames,
                                use_reader=not a.no_reader, group=row.get("group"))
                signal.alarm(0)
            except Deadline:
                rec = {"route": "unknown", "checks": {}, "overall": {"verdict": "UNASSESSABLE", "reason": "timeout"}}
            except FileNotFoundError:
                rec = {"route": "unknown", "checks": {}, "overall": {"verdict": "UNASSESSABLE", "reason": "file_unavailable"}}
            except Exception as exc:  # noqa: BLE001
                signal.alarm(0)
                rec = {"route": "unknown", "checks": {},
                       "overall": {"verdict": "UNASSESSABLE", "reason": "check_error:" + type(exc).__name__}}
            rec["id"], rec["group"] = row["id"], row.get("group")
            out.write(json.dumps(rec, default=str) + "\n")
            agg["manifest_rows"] += 1
            agg[f"route.{rec['route']}"] += 1
            ov = rec["overall"]
            agg["overall." + (ov["verdict"] if ov["verdict"] != "UNASSESSABLE" else f"UNASSESSABLE({ov.get('reason')})")] += 1
            by_group[(rec["group"], rec["route"], ov["verdict"])] += 1
            stratum = "n/a" if "stub" not in rec else ("stub" if rec["stub"] else "long")
            for name, res in rec["checks"].items():
                agg[key_of(name, res)] += 1
                by_stratum[(key_of(name, res), stratum)] += 1
            agg["duration." + rec.get("duration_stratum", "n/a")] += 1
    print(f"variant={a.variant} manifest_rows={agg['manifest_rows']} seconds={int(time.time() - t0)} "
          f"reader={'off' if a.no_reader else 'on'} (candidate flags; counts are of this sample, not prevalence)")
    for k in sorted(agg):
        if k != "manifest_rows":
            print(f"{k}\t{masked(agg[k])}")
    print("by manifest group (group, route, overall, count):")
    for (g, route, v), n in sorted(by_group.items(), key=lambda kv: tuple(map(str, kv[0]))):
        print(f"{g}\t{route}\t{v}\t{masked(n)}")
    print(f"by stratum (check result, stub = declared < {STUB_SECONDS}s or group ending 'stub'; count):")
    for (key, stratum), n in sorted(by_stratum.items()):
        print(f"{key}\t{stratum}\t{masked(n)}")
    print(f"restricted per-recording results: {a.out}/legacy_raw.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
