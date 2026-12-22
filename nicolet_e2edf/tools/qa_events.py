#!/usr/bin/env python3
"""Read-only event / hypnogram / temporal diagnostics for the converter QA register.

For every recording in a manifest (JSON lines ``{"id", "group", "path"}``, optional
``"edf"`` and ``"json"`` sidecar paths; or ``--edf-map`` JSONL ``{"id","edf","json"}``) this
compares, with bounded reads and no writes next to any input:

  1. original event records (independent raw packet walk vs the converter parser),
  2. segment geometry (SegmentStream raw bytes vs parser, gaps, declared vs samples/rate),
  3. hypnogram score packets (raw triples, scorers, sections, epoch clock computed on the
     recorded-time axis and on the gap-adjusted wall-clock axis),
  4. the EDF+ annotation signal decoded straight from the file bytes (TALs, time-keepers,
     control bytes, record windows) and the JSON sidecar (schema discovered from
     ``cli._write_json_sidecar``).

A missing or unreadable artefact makes the dependent checks UNASSESSABLE(reason); it is never
read as zero.  Verdicts: CONSISTENT / MISMATCH / UNASSESSABLE(reason).  ``kind`` is
``internal_consistency`` (decidable from the files alone) or ``needs_vendor_reference``
(absolute truth needs the vendor viewer / export, e.g. which hypnogram clock is right when
gaps exist, or which scorer is clinical).

Privacy: event text is never written.  Text is reduced to a per-run salted 32-bit hash used
only to pair records inside a run, plus controlled-vocabulary classes.  Stdout prints counts
only (cells of 1-4 shown as ``<5``).  Detailed per-recording results go to a new 0600 JSONL
in a new 0700 directory.

    PYTHONPATH=<converter checkout> python qa_events.py --manifest M --out DIR \\
        [--edf-map MAP.jsonl] [--deadline 120] [--hypno-index-clock unknown|wall|data]

The tool does not import the converter's EDF writer for decoding; EDF annotations are read
with the field layout of ``tests/qa/edf_oracle.py`` (constants imported when available).
The converter parsers are used for header geometry and are cross-checked against raw bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import struct
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

EVT_GUID = bytes.fromhex("80F699B7A472D31193D300500400C148")
OLE_TO_UNIX = 2_209_161_600  # seconds between 1899-12-30 and 1970-01-01
CTRL_BYTES = re.compile(rb"[\x00-\x1f]")
TAL_RE = re.compile(rb"([+-]\d+(?:\.\d*)?)(?:\x15(\d+(?:\.\d*)?))?\x14(.*?)\x14\x00", re.S)
STAGE_PREFIX = "Sleep stage"
RAW_STAGE_CLASS = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "N3", 5: "R"}  # 4 = R&K stage 4 -> N3 (assumption)
TOL_MS = 0.0015

try:  # reuse the QA oracle's header layout when the tests package is importable
    from nicolet_e2edf.tests.qa.edf_oracle import _FIXED, _SIG  # type: ignore
except Exception:  # pragma: no cover - same constants, spelled out
    _FIXED = [("version", 8), ("patient", 80), ("recording", 80), ("startdate", 8), ("starttime", 8),
              ("header_bytes", 8), ("reserved", 44), ("n_records", 8), ("record_duration", 8), ("n_signals", 4)]
    _SIG = [("label", 16), ("transducer", 80), ("dimension", 8), ("physmin", 8), ("physmax", 8),
            ("digmin", 8), ("digmax", 8), ("prefilter", 80), ("spr", 8), ("sig_reserved", 32)]


def masked(n: int):
    return "<5" if 0 < n < 5 else n


class Deadline(Exception):
    pass


def _alarm(_s, _f):
    raise Deadline()


# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------

def ts(dt) -> float | None:
    """Unix seconds of a datetime; naive datetimes are read as UTC (no DST ambiguity)."""
    if dt is None:
        return None
    try:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (OverflowError, OSError, ValueError):
        return None


class Hasher:
    def __init__(self, salt: bytes):
        self.salt = salt

    def __call__(self, text) -> str:
        if isinstance(text, str):
            text = text.encode("utf-8", "replace")
        return hashlib.blake2s(self.salt + text, digest_size=4).hexdigest()


def new_rec_checks():
    return {}


def chk(rec: dict, name: str, verdict: str, kind: str = "internal_consistency", reason: str | None = None, **detail):
    entry = {"verdict": verdict, "kind": kind}
    if reason:
        entry["reason"] = reason
    entry.update(detail)
    rec["checks"][name] = entry


def un(rec, name, reason, kind="internal_consistency"):
    chk(rec, name, "UNASSESSABLE", kind, reason=reason)


def flag(rec, name, value=True):
    if value:
        rec["flags"][name] = True


def gap_map(segs):
    """Per segment (unix_start, duration, cumulative data-axis start)."""
    out, cum = [], 0.0
    for s in segs:
        out.append((ts(s.date), float(s.duration), cum))
        cum += float(s.duration)
    return out


def wall_to_data(t: float, gm, tol=1e-6):
    """Map an absolute time to the gap-removed data axis. (onset|None, category)."""
    if not gm:
        return None, "no_segments"
    if t < gm[0][0] - tol:
        return None, "before_start"
    for k, (s0, dur, cum) in enumerate(gm):
        if s0 - tol <= t <= s0 + dur + tol:
            return cum + (t - s0), "inside"
        if k + 1 < len(gm) and s0 + dur < t < gm[k + 1][0]:
            return None, "in_gap"
    return None, "after_end"


# --------------------------------------------------------------------------------------------
# source side: raw bytes read through the parsed index (bounded)
# --------------------------------------------------------------------------------------------

def read_sections(handle, main_index, section_idx: int, cap: int):
    """All index entries of one section, in index order. Returns (list[bytes], truncated_by_cap)."""
    out, total = [], 0
    for e in main_index:
        if e.sectionIdx != section_idx or e.sectionL <= 0:
            continue
        if total + e.sectionL > cap:
            return out, True
        handle.seek(e.offset, 0)
        out.append(handle.read(e.sectionL))
        total += e.sectionL
    return out, False


def raw_event_walk(stream: bytes):
    """Independent packet walk (layout per header._read_events). Returns (events, n_signatures)."""
    n = len(stream)
    off, evs = 0, []
    while off + 24 <= n:
        if stream[off:off + 16] != EVT_GUID:
            nxt = stream.find(EVT_GUID, off + 1)
            if nxt < 0:
                break
            off = nxt
            continue
        (length,) = struct.unpack_from("<Q", stream, off + 16)
        if length < 240 or length > 1_000_000 or off + length > n:
            nxt = stream.find(EVT_GUID, off + 1)
            if nxt < 0:
                break
            off = nxt
            continue
        ole, frac, dur = struct.unpack_from("<ddd", stream, off + 32)
        (text_len,) = struct.unpack_from("<Q", stream, off + 128)
        gid = stream[off + 136:off + 152]
        label_raw = stream[off + 168:off + 232]
        text_raw = b""
        if text_len > 0:
            left = max((off + length - (off + 232 + 32)) // 2, 0)
            text_raw = stream[off + 264:off + 264 + 2 * min(int(text_len), left)]
        evs.append({"ole": ole, "frac": frac, "dur": dur, "gid": gid, "label_raw": label_raw, "text_raw": text_raw})
        off += length
    return evs, stream.count(EVT_GUID)


def text_signature(text):
    return " ".join(text.replace("\x00", "").casefold().split())


def attribute_unmatched(tal, candidates, wall0):
    """Classify normalized-text candidates separately from timing-only hints."""
    text = tal["normalized"]
    timings = []
    for event in candidates:
        wall = event["t"] - wall0 if event["t"] is not None and wall0 is not None else None
        axes = [axis for axis, onset in (("data", event["adj_on"]), ("wall", wall), ("mapped", event["on"]))
                if onset is not None and abs(onset - tal["onset"]) <= TOL_MS]
        if axes and abs(event["dur"] - tal["dur"]) <= TOL_MS:
            timings.append((event, axes))
    matching = [(event, axes) for event, axes in timings if text and text in event["source_text"]]
    result = {"timing_candidates": len(timings), "normalized_text_and_timing_candidates": len(matching)}
    if len(matching) == 1:
        event, axes = matching[0]
        if sum(other["onset"] == tal["onset"] and other["dur"] == tal["dur"]
               and other["normalized"] == text for other in tal["unmatched_peers"]) > 1:
            return dict(result, status="ambiguous_repeated_tal")
        return dict(result, status="normalized_source_text_and_time", axes=axes, source_ordinal=event["i"],
                    source_type=event["type_cls"], source_category=event["cat"],
                    pinned_default=event["survives"], pinned_vendor=event["vendor_survives"])
    status = "ambiguous_normalized_match" if matching else "timing_only" if timings else "no_source_candidate"
    return dict(result, status=status)


def raw_event_unix(e) -> float | None:
    if not (math.isfinite(e["ole"]) and math.isfinite(e["frac"])) or e["ole"] <= 0:
        return None
    return (e["ole"] + e["frac"] / 86400.0) * 86400.0 - OLE_TO_UNIX


def decode_hypno(data: bytes):
    if len(data) < 12:
        return None
    h0, h1, h2 = struct.unpack_from("<III", data, 0)
    body = data[12:]
    n = len(body) // 12
    recs = [struct.unpack_from("<III", body, 12 * i) for i in range(n)]
    return {"scorer": h0, "h1": h1, "start": h2, "recs": recs, "trailing": len(body) % 12}


def modal(values, default=30):
    return Counter(values).most_common(1)[0][0] if values else default


# --------------------------------------------------------------------------------------------
# EDF / JSON side
# --------------------------------------------------------------------------------------------

def read_edf(path: Path, max_records: int, max_read: int) -> dict:
    """Bounded raw read of the EDF header and annotation signal(s) only."""
    size = path.stat().st_size
    out: dict = {"size": size, "problems": []}
    with path.open("rb") as f:
        fixed = f.read(256)
        if len(fixed) < 256:
            raise ValueError("short_header")
        pos, hdr = 0, {}
        for name, width in _FIXED:
            hdr[name] = fixed[pos:pos + width].decode("ascii", "replace")
            pos += width
        ns = int(hdr["n_signals"].strip())
        hb = int(hdr["header_bytes"].strip())
        raw_sig = f.read(256 * ns)
        cols, p = {}, 0
        for name, width in _SIG:
            cols[name] = [raw_sig[p + i * width:p + (i + 1) * width].decode("ascii", "replace") for i in range(ns)]
            p += ns * width
        spr = [int(x) for x in cols["spr"]]
        labels = [x.strip() for x in cols["label"]]
        rb = sum(spr) * 2
        n_hdr = int(hdr["n_records"].strip())
        rd = float(hdr["record_duration"].strip())
        n_actual = (size - hb) // rb if rb else 0
        out.update(n_signals=ns, header_bytes=hb, record_bytes=rb, n_records_header=n_hdr, n_records_actual=n_actual,
                   record_duration=rd, reserved=hdr["reserved"].strip(), spr=spr, labels=labels,
                   startdate=hdr["startdate"].strip(), starttime=hdr["starttime"].strip(),
                   recording=hdr["recording"], whole_records=((size - hb) % rb == 0) if rb else False)
        ann = [i for i, l in enumerate(labels) if l == "EDF Annotations"]
        out["has_annotation_signal"] = bool(ann)
        out["annotation_signals"] = len(ann)
        tk, tals, malformed, residual, truncated, read_total = [], [], 0, 0, False, 0
        if ann:
            ai = ann[0]
            before = 2 * sum(spr[:ai])
            for r in range(n_actual):
                if r >= max_records or read_total > max_read:
                    truncated = True
                    break
                f.seek(hb + r * rb + before)
                blob = f.read(2 * spr[ai])
                read_total += len(blob)
                spans, first = [], True
                for m in TAL_RE.finditer(blob):
                    spans.append(m.span())
                    onset = float(m.group(1))
                    dur = float(m.group(2)) if m.group(2) is not None else None
                    text = m.group(3)
                    if first and text == b"":
                        tk.append((r, onset))
                    else:
                        tals.append({"rec": r, "onset": onset, "dur": dur, "text": text})
                    first = False
                if first:
                    malformed += 1  # no TAL decodable in this record
                covered = bytearray(len(blob))
                for a, b in spans:
                    covered[a:b] = b"\x01" * (b - a)
                if any(c == 0 and blob[i] != 0 for i, c in enumerate(covered)):
                    residual += 1
        out.update(timekeepers=tk, tals=tals, records_without_tal=malformed, records_with_residual=residual,
                   truncated=truncated)
    return out


def edf_start_unix(e: dict):
    try:
        d, m, y = (int(x) for x in e["startdate"].split("."))
        hh, mm, ss = (int(x) for x in e["starttime"].split("."))
        y += 1900 if y >= 85 else 2000
        return datetime(y, m, d, hh, mm, ss, tzinfo=timezone.utc).timestamp(), y
    except Exception:
        return None, None


def json_load(path: Path, cap: int):
    if path.stat().st_size > cap:
        raise ValueError("json_exceeds_cap")
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------
# core analysis
# --------------------------------------------------------------------------------------------

def match_onsets(expected, got, tol=TOL_MS):
    """expected/got: list of (onset, cls, dur). Greedy by 1 ms bucket. Returns dict."""
    bucket = defaultdict(list)
    for j, (o, c, d) in enumerate(got):
        bucket[round(o * 1000)].append(j)
    used, pairs, unmatched = set(), [], []
    for i, (o, c, d) in enumerate(expected):
        k = round(o * 1000)
        hit = None
        for kk in (k, k - 1, k + 1):
            for j in bucket.get(kk, ()):
                if j not in used and abs(got[j][0] - o) <= tol:
                    hit = j
                    break
            if hit is not None:
                break
        if hit is None:
            unmatched.append(i)
        else:
            used.add(hit)
            pairs.append((i, hit))
    return {"pairs": pairs, "unmatched_expected": unmatched,
            "unmatched_got": [j for j in range(len(got)) if j not in used]}


def pair_events(expected, observed, bucket, window):
    """Reserve matching emitted TALs before considering temporal differences."""
    pair, used = {}, set()
    eligible = [e for e in expected if e["key"] is not None
                and e["adj_on"] is not None and e["survives"]]
    for tolerance, match_duration in ((TOL_MS, True), (TOL_MS, False), (window, False)):
        for event in eligible:
            if event["i"] in pair:
                continue
            candidates = [i for i in bucket.get(event["key"], ()) if i not in used
                          and abs(observed[i]["onset"] - event["adj_on"]) <= tolerance
                          and (not match_duration or abs(observed[i]["dur"] - event["dur"]) <= TOL_MS)]
            if not candidates or (tolerance > TOL_MS and len(candidates) != 1):
                continue
            i = min(candidates, key=lambda j: abs(observed[j]["onset"] - event["adj_on"]))
            if tolerance > TOL_MS and sum(
                e["i"] not in pair and e["key"] == event["key"]
                and abs(observed[i]["onset"] - e["adj_on"]) <= tolerance for e in eligible
            ) != 1:
                continue
            pair[event["i"]] = i
            used.add(i)
    return pair


def analyze_one(row: dict, args, hasher: Hasher) -> dict:
    from nicolet_e2edf.nicolet import cli as ncli
    from nicolet_e2edf.nicolet import edf_writer as ew
    from nicolet_e2edf.nicolet import header as hdr

    path = Path(row["path"])
    rec: dict = {"checks": {}, "flags": {}, "metrics": {}}
    m = rec["metrics"]
    edf_path = Path(row["edf"]) if row.get("edf") else None
    json_path = Path(row["json"]) if row.get("json") else None
    rec["has_edf_path"] = edf_path is not None
    rec["has_json_path"] = json_path is not None

    # ---------------- source header ----------------
    try:
        _pub, h = hdr.read_nervus_header(path)
    except Exception as exc:
        rec["parse"] = "fail:" + type(exc).__name__
        return rec
    rec["parse"] = "ok"
    rec["format"] = h.format
    legacy = h.format != "nicolet-e"
    rec["legacy"] = legacy
    segs = h.Segments or []
    m["n_segments"] = len(segs)
    start_dt = h.startDateTime or (segs[0].date if segs else None)
    start_t = ts(start_dt)
    gm = gap_map(segs)
    data_total = sum(float(s.duration) for s in segs)
    geom_ok = bool(segs) and all(math.isfinite(float(s.duration)) and s.duration >= 0 and g[0] is not None
                                 for s, g in zip(segs, gm))
    m["data_total_s"] = data_total
    gaps = []
    for k in range(len(gm) - 1):
        if geom_ok:
            gaps.append(gm[k + 1][0] - (gm[k][0] + gm[k][1]))
    overlaps = sum(1 for g in gaps if g < -TOL_MS)
    real_gaps = [g for g in gaps if g > 0.5]
    gap_total = float(sum(real_gaps))
    m.update(n_gaps=len(real_gaps), gap_total_s=gap_total, n_overlaps=overlaps,
             wall_span_s=(gm[-1][0] + gm[-1][1] - gm[0][0]) if geom_ok else None)

    # ---------------- (2) segment geometry ----------------
    if not segs:
        un(rec, "seg.geometry", "no_segments")
    elif not geom_ok:
        chk(rec, "seg.geometry", "MISMATCH", reason="non_finite_or_negative_duration_or_date")
        flag(rec, "seg_bad_geometry")
    else:
        worst = 0.0
        for s in segs:
            sc, sr = list(map(float, s.sampleCount)), list(map(float, s.samplingRate))
            for a, b in zip(sc, sr):
                if b > 0:
                    worst = max(worst, abs(float(s.duration) - a / b))
        m["max_declared_minus_samples_over_rate_s"] = worst
        bad = overlaps > 0 or worst > 1.0
        chk(rec, "seg.geometry", "MISMATCH" if bad else "CONSISTENT", n_overlaps=overlaps, n_gaps=len(real_gaps),
            max_declared_minus_samples_over_rate_s=worst)
        flag(rec, "seg_overlap", overlaps > 0)
        flag(rec, "seg_duration_vs_samples", worst > 1.0)
        flag(rec, "seg_has_gaps", len(real_gaps) > 0)

    # raw cross-check of SegmentStream (all index entries, not only the first)
    raw_events, signatures, stream_ok = [], None, False
    hyp_blobs = None
    try:
        with path.open("rb") as fh:
            seg_pkt = next((p for p in h.StaticPackets if p.IDStr == "SegmentStream"), None)
            if legacy or seg_pkt is None:
                un(rec, "seg.raw_crosscheck", "legacy_or_no_segmentstream")
            else:
                sections, capped = read_sections(fh, h.MainIndex, seg_pkt.index, args.max_source_bytes)
                if capped:
                    un(rec, "seg.raw_crosscheck", "segmentstream_exceeds_byte_cap")
                else:
                    raw_segs = []
                    for sec in sections:
                        for i in range(len(sec) // 152):
                            d, _f, du = struct.unpack_from("<ddd", sec, i * 152)
                            raw_segs.append((d * 86400.0 - OLE_TO_UNIX, du))
                    first_only = len(sections[0]) // 152 if sections else 0
                    diff = len(raw_segs) != len(segs)
                    if not diff:
                        diff = any(abs(a[0] - (g[0] or 0)) > 1e-3 or abs(a[1] - g[1]) > 1e-6
                                   for a, g in zip(raw_segs, gm))
                    chk(rec, "seg.raw_crosscheck", "MISMATCH" if diff else "CONSISTENT",
                        raw_segments=len(raw_segs), parser_segments=len(segs), sections=len(sections),
                        first_section_segments=first_only)
                    flag(rec, "seg_raw_vs_parser_disagree", diff)
                    flag(rec, "seg_multi_section_truncated", len(raw_segs) > len(segs))
            # events stream
            if legacy:
                pass
            else:
                ev_pkt = next((p for p in h.StaticPackets if p.tag == "Events"), None)
                if ev_pkt is not None:
                    secs, capped = read_sections(fh, h.MainIndex, ev_pkt.index, args.max_source_bytes)
                    if capped:
                        un(rec, "events.raw_vs_parser", "events_stream_exceeds_byte_cap")
                    else:
                        raw_events, signatures = raw_event_walk(b"".join(secs))
                        stream_ok = True
                else:
                    stream_ok = True  # no Events section: empty stream, not a failure
                    raw_events, signatures = [], 0
            # hypnogram packets
            pos = next((i for i, p in enumerate(h.StaticPackets) if p.IDStr == "SLEEPSCOREINFOGUID"), None)
            hyp_blobs = []
            if pos is not None and not legacy:
                for dist in range(1, args.hypno_window + 1):
                    if pos + dist >= len(h.StaticPackets):
                        break
                    pk = h.StaticPackets[pos + dist]
                    if pk.IDStr != "UNKNOWN":
                        break
                    secs, capped = read_sections(fh, h.MainIndex, pk.index, args.max_source_bytes)
                    hyp_blobs.append({"dist": dist, "sections": secs, "capped": capped})
    except Exception as exc:
        un(rec, "seg.raw_crosscheck", "raw_read_failed:" + type(exc).__name__)
        stream_ok = False
        hyp_blobs = None

    # converter-parsed events (fresh parse from raw, as convert_file sees them before normalisation)
    items = None
    if not legacy:
        try:
            with path.open("rb") as fh:
                items = hdr._read_events(fh, h.StaticPackets, h.MainIndex, h.Segments)
        except Exception as exc:
            items = None
            un(rec, "events.raw_vs_parser", "parser_failed:" + type(exc).__name__)
    elif h.Events is not None:
        items = list(h.Events)

    # ---------------- (4) EDF + JSON artefacts ----------------
    edf = None
    if edf_path is None:
        edf_reason = "no_edf"
    elif not edf_path.is_file():
        edf_reason = "edf_missing"
    else:
        try:
            edf = read_edf(edf_path, args.max_records, args.max_edf_read_bytes)
            edf_reason = None
        except Exception as exc:
            edf_reason = "edf_unreadable:" + type(exc).__name__
    jdoc, json_reason = None, None
    if json_path is None:
        json_reason = "no_json"
    elif not json_path.is_file():
        json_reason = "json_missing"
    else:
        try:
            jdoc = json_load(json_path, args.max_json_bytes)
        except Exception as exc:
            json_reason = "json_unreadable:" + type(exc).__name__
    rec["edf_ok"] = edf is not None
    rec["json_ok"] = jdoc is not None

    rd = edf["record_duration"] if edf else None
    edf_dur = (edf["n_records_actual"] * rd) if edf else None
    edf_start, edf_year = edf_start_unix(edf) if edf else (None, None)

    # ---- time axis / start / record-count vs duration ----
    if edf is None:
        for n in ("time.start", "time.edf_duration", "time.annotation_axis"):
            un(rec, n, edf_reason)
    else:
        m["edf_records"] = edf["n_records_actual"]
        m["edf_duration_s"] = edf_dur
        hdr_bad = edf["n_records_header"] != -1 and edf["n_records_header"] != edf["n_records_actual"]
        flag(rec, "edf_record_count_header_vs_size", hdr_bad or not edf["whole_records"])
        if not geom_ok:
            un(rec, "time.edf_duration", "no_valid_source_geometry")
        else:
            d_data = abs(edf_dur - data_total)
            d_wall = abs(edf_dur - m["wall_span_s"])
            decl = [s.sampleCount[i] / s.samplingRate[i] for s in segs for i in range(len(s.sampleCount))
                    if i < len(s.samplingRate) and s.samplingRate[i] > 0]
            ok = d_data <= (rd or 1.0) + 1e-6 and not hdr_bad and edf["whole_records"]
            axis = "gap_removed" if d_data <= (rd or 1.0) + 1e-6 else \
                "gap_kept" if (gap_total > 0 and d_wall <= (rd or 1.0) + 1e-6) else "neither"
            chk(rec, "time.edf_duration", "CONSISTENT" if ok else "MISMATCH", edf_s=edf_dur, source_data_s=data_total,
                source_wall_span_s=m["wall_span_s"], edf_axis=axis, delta_s=edf_dur - data_total)
            flag(rec, "edf_duration_mismatch", not ok)
        if start_t is None or edf_start is None:
            un(rec, "time.start", "edf_start_unparseable" if edf_start is None else "no_source_start")
        else:
            delta = edf_start - math.floor(start_t)
            yr_field = re.search(r"Startdate\s+\d{1,2}-[A-Za-z]{3}-(\d{4})", edf["recording"])
            yr_mis = bool(yr_field and int(yr_field.group(1)) != edf_year)
            m["start_fraction_s"] = start_t - math.floor(start_t)
            bad = abs(delta) >= 1.0 or yr_mis
            chk(rec, "time.start", "MISMATCH" if bad else "CONSISTENT", delta_s=delta,
                source_year=(start_dt.year if start_dt else None), edf_year=edf_year, year_field_mismatch=yr_mis,
                source_start_fraction_s=m["start_fraction_s"])
            flag(rec, "start_delta_nonzero", abs(delta) >= 1.0)
            flag(rec, "start_year_wrap_or_clip", yr_mis or (start_dt is not None and not (1985 <= start_dt.year <= 2084)))
        if not edf["has_annotation_signal"]:
            un(rec, "time.annotation_axis", "no_annotation_signal")
        else:
            tk = edf["timekeepers"]
            dev = max((abs(o - r * rd) for r, o in tk), default=0.0)
            missing_tk = edf["n_records_actual"] - len(tk) if not edf["truncated"] else 0
            outside, negative = 0, 0
            for t in edf["tals"]:
                if t["onset"] < 0:
                    negative += 1
                lo = t["rec"] * rd
                if not (lo - 1e-6 <= t["onset"] < lo + rd + 1e-6):
                    outside += 1
            m["edf_annotations_outside_own_record"] = outside
            bad = dev > 1e-6 or missing_tk > 0 or outside > 0 or negative > 0 or edf["records_without_tal"] > 0
            chk(rec, "time.annotation_axis", "MISMATCH" if bad else "CONSISTENT",
                max_timekeeper_deviation_s=dev, records_missing_timekeeper=missing_tk, annotations_outside_own_record=outside,
                negative_onsets=negative, records_without_tal=edf["records_without_tal"],
                records_with_residual_bytes=edf["records_with_residual"], truncated_read=edf["truncated"])
            flag(rec, "tal_timekeeper_axis_deviation", dev > 1e-6 or missing_tk > 0)
            flag(rec, "tal_outside_own_record_window", outside > 0)
            if outside and getattr(args, "attribute_extras", False):
                rec["tal_record_evidence"] = [
                    {"record": t["rec"], "onset": t["onset"], "duration": t["dur"],
                     "stage": t["text"].startswith(STAGE_PREFIX.encode()),
                     "inside_file": 0 <= t["onset"] < rd * edf["n_records_actual"],
                     "tal_sha256": hasher(t["text"])}
                    for t in edf["tals"]
                    if not (t["rec"] * rd - 1e-6 <= t["onset"] < (t["rec"] + 1) * rd + 1e-6)
                ]

            flag(rec, "tal_negative_onset", negative > 0)
            flag(rec, "tal_malformed_record", edf["records_without_tal"] > 0 or edf["records_with_residual"] > 0)

    edf_user = []  # non-time-keeping TALs
    edf_stage, edf_other = [], []
    if edf is not None and edf["has_annotation_signal"]:
        for t in edf["tals"]:
            txt = t["text"]
            try:
                s = txt.decode("utf-8")
            except UnicodeDecodeError:
                s = txt.decode("utf-8", "replace")
            ctl = bool(CTRL_BYTES.search(txt))
            item = {"onset": t["onset"], "dur": t["dur"] or 0.0, "key": hasher(txt), "ctl": ctl}
            if getattr(args, "attribute_extras", False):
                item.update(normalized=text_signature(s), record=t["rec"])
            if s.startswith(STAGE_PREFIX):
                item["cls"] = s[len(STAGE_PREFIX):].strip()[:3]
                edf_stage.append(item)
            else:
                edf_other.append(item)
        edf_user = edf_stage + edf_other
        m["edf_user_tals"] = len(edf_user)
        m["edf_stage_tals"] = len(edf_stage)
        ctl_n = sum(1 for x in edf_user if x["ctl"])
        chk(rec, "events.edf_text_control_chars", "MISMATCH" if ctl_n else "CONSISTENT", annotations_with_control_bytes=ctl_n)
        flag(rec, "tal_text_control_chars", ctl_n > 0)
    else:
        un(rec, "events.edf_text_control_chars", edf_reason if edf is None else "no_annotation_signal")

    # ---------------- (1) events ----------------
    pairs_by_pos = False
    if not stream_ok and not legacy and "events.raw_vs_parser" not in rec["checks"]:
        un(rec, "events.raw_vs_parser", "raw_event_stream_unread")
    if legacy:
        un(rec, "events.raw_vs_parser", "legacy_no_raw_event_stream")
    if stream_ok and items is not None and "events.raw_vs_parser" not in rec["checks"]:
        n_raw, n_par = len(raw_events), len(items)
        pairs_by_pos = n_raw == n_par
        dis = 0
        if pairs_by_pos:
            for r, it in zip(raw_events, items):
                tr = raw_event_unix(r)
                tp = ts(it.date)
                if (tr is None) != (tp is None) and not (tr is None and tp is not None and r["ole"] <= 0):
                    dis += 1
                elif tr is not None and tp is not None and abs(tr - tp) > 1e-3:
                    dis += 1
                elif abs(r["dur"] - it.duration) > 1e-9 and not (math.isnan(r["dur"]) and math.isnan(it.duration)):
                    dis += 1
        bad = (not pairs_by_pos) or dis > 0 or (signatures is not None and signatures != n_raw)
        chk(rec, "events.raw_vs_parser", "MISMATCH" if bad else "CONSISTENT", raw_packets=n_raw, parser_events=n_par,
            guid_signatures_in_stream=signatures, field_disagreements=dis)
        flag(rec, "events_raw_vs_parser_disagree", bad)
        flag(rec, "events_signature_count_exceeds_packets", signatures is not None and signatures > n_raw)
    m["raw_events"] = len(raw_events) if stream_ok else None

    expected = []  # per event dict
    if items is not None and (stream_ok or legacy):
        # tag copies with their position, run the converter's own filter/adjust chain on them
        tagged = [replace(it, user="#%d" % i) for i, it in enumerate(items)]
        try:
            adj = ncli._adjust_events_for_gaps(tagged, h.Segments, h.startDateTime)
        except Exception:
            adj = None
        surv, vend, adj_onset, adj_obj = set(), set(), {}, {}
        if adj is not None:
            for a in adj:
                i = int(a.user[1:])
                surv.add(i)
                adj_obj[i] = a
                if a.date is not None and start_dt is not None:
                    adj_onset[i] = ts(a.date) - start_t
            try:
                for a in ncli._filter_vendor_events(adj):
                    vend.add(int(a.user[1:]))
            except Exception:
                vend = set(surv)
        dedup_probe: dict[int, bool] = {}
        for i, it in enumerate(items):
            t = ts(it.date) if it.date is not None else None
            if pairs_by_pos and stream_ok:
                tr = raw_event_unix(raw_events[i])
                t = tr if tr is not None else (t if (it.date is not None and raw_events[i]["ole"] > 0) else None)
            on, cat = (None, "undated") if t is None else wall_to_data(t, gm)
            expected.append({"i": i, "t": t, "dur": float(it.duration or 0.0), "on": on, "cat": cat,
                             "type": it.IDStr, "survives": i in surv, "vendor_survives": i in vend,
                             "adj_on": adj_onset.get(i)})
        # classify survivors-vs-dropped: single-event probe separates a plain filter from a dedup collision
        for ex in expected:
            if not ex["survives"] and adj is not None:
                try:
                    one = ncli._adjust_events_for_gaps([tagged[ex["i"]]], h.Segments, h.startDateTime)
                except Exception:
                    one = []
                ex["dedup_collision"] = bool(one)
            else:
                ex["dedup_collision"] = False
        # Default runs only need the emitted key. Attribution also needs the
        # counterfactual key for filtered events with unchanged source text.
        for ex in expected:
            a = adj_obj.get(ex["i"])
            if a is None and getattr(args, "attribute_extras", False):
                a = items[ex["i"]]
            ex["key"] = None
            if a is not None and start_dt is not None and a.date is not None:
                try:
                    norm = hdr.normalize_events([replace(a)])[0]
                    tal = ew._format_event_tal(norm, start_dt)
                    body = tal.split(b"\x14", 1)[1]
                    ex["key"] = hasher(body[:-2] if body.endswith(b"\x14\x00") else body)
                except Exception:
                    ex["key"] = None
        # the type class is the controlled vocabulary only
        vocab = set(getattr(hdr, "_EVENT_GUID_LABELS", {}).values())
        for ex in expected:
            ex["type_cls"] = ex["type"] if ex["type"] in vocab else "other"
            ex["has_text"] = bool(items[ex["i"]].annotation)
            ex["ctl_text"] = bool(CTRL_BYTES.search(((items[ex["i"]].label or "") + (items[ex["i"]].annotation or "")).encode("utf-8", "replace")))
            if getattr(args, "attribute_extras", False):
                it = items[ex["i"]]
                aliases = [it.label, it.rawLabel, it.annotation]
                if pairs_by_pos and stream_ok:
                    raw = raw_events[ex["i"]]
                    aliases.extend(raw[field].decode("utf-16le", "replace")
                                   for field in ("label_raw", "text_raw"))
                ex["source_text"] = {text_signature(x) for x in aliases if x}


    # undated / range / negative clamp / duplicates (source-side facts)
    if expected:
        cats = Counter(e["cat"] for e in expected)
        m["event_categories"] = dict(cats)
        n_neg_clamp = sum(1 for e in expected if e["cat"] == "before_start" and e["adj_on"] is not None and abs(e["adj_on"]) < 1e-6)
        undated = cats["undated"]
        m["events_undated"] = undated
        flag(rec, "events_undated", undated > 0)
        chk(rec, "events.undated", "MISMATCH" if undated else "CONSISTENT", undated=undated, total=len(expected))
        post = cats["after_end"]
        before = cats["before_start"]
        ingap = cats["in_gap"]
        chk(rec, "events.range", "MISMATCH" if (post or before or ingap) else "CONSISTENT", after_end=post,
            before_start=before, in_removed_gap=ingap)
        flag(rec, "events_after_recording_end", post > 0)
        flag(rec, "events_before_first_sample", before > 0)
        flag(rec, "events_inside_removed_gap", ingap > 0)
        chk(rec, "events.negative_clamp", "MISMATCH" if n_neg_clamp else "CONSISTENT", clamped_to_zero=n_neg_clamp)
        flag(rec, "negative_onset_clamped_to_zero", n_neg_clamp > 0)
        ctl_src = sum(1 for e in expected if e["ctl_text"])
        m["events_source_text_with_control_chars"] = ctl_src
        flag(rec, "source_event_text_control_chars", ctl_src > 0)
        # duplicates by (time,duration,text) in the source
        keyd = Counter()
        for e in expected:
            if e["t"] is not None:
                it = items[e["i"]]
                keyd[(round(e["t"], 3), round(e["dur"], 6), hasher((it.label or "") + "\x00" + (it.annotation or "")), e["type_cls"])] += 1
        dup_excess = sum(v - 1 for v in keyd.values() if v > 1)
        m["event_duplicate_excess_source"] = dup_excess
    else:
        for n in ("events.undated", "events.range", "events.negative_clamp"):
            un(rec, n, "no_source_events_parsed" if not legacy else "legacy_no_raw_event_stream")

    # ---- raw events vs EDF ----
    if expected and edf is not None and edf["has_annotation_signal"]:
        window = max(2.0, gap_total + 2.0)
        bucket = defaultdict(list)
        for j, g in enumerate(edf_other):
            bucket[g["key"]].append(j)
        for k in bucket:
            bucket[k].sort(key=lambda j: edf_other[j]["onset"])
        pair = pair_events(expected, edf_other, bucket, window)
        used = set(pair.values())
        deltas, dur_err, on_wall = [], 0, 0
        wall0 = gm[0][0] if gm else None
        for e in expected:
            j = pair.get(e["i"])
            if j is None:
                continue
            g = edf_other[j]
            if e["on"] is not None:
                deltas.append(g["onset"] - e["on"])
                if gap_total > 0 and e["t"] is not None and wall0 is not None and \
                        abs(g["onset"] - (e["t"] - wall0)) <= TOL_MS and abs(e["on"] - (e["t"] - wall0)) > 0.5:
                    on_wall += 1
            if abs(g["dur"] - e["dur"]) > TOL_MS and e["dur"] >= 0:
                dur_err += 1
        missing = [e for e in expected if e["i"] not in pair]
        miss_cls = Counter()
        for e in missing:
            if e["t"] is None:
                miss_cls["undated_not_written"] += 1
            elif not e["survives"]:
                miss_cls["dedup_collapsed" if e.get("dedup_collision") else "intentional_converter_filter"] += 1
            elif not e["vendor_survives"]:
                miss_cls["explained_only_by_vendor_style_filter"] += 1
            else:
                miss_cls["unexplained_missing"] += 1
        # duplicates: collapsed copies whose siblings are present
        dup_exact = dup_distinct = 0
        by_key = defaultdict(list)
        for e in expected:
            if e["t"] is not None:
                by_key[(e["type"], round(e["adj_on"] if e["adj_on"] is not None else (e["on"] or 0), 3),
                        (items[e["i"]].label or ""))].append(e)
        for e in missing:
            if miss_cls and e.get("dedup_collision") and not e["survives"]:
                kk = (e["type"], round(e["on"] if e["on"] is not None else (e["adj_on"] or 0), 3), items[e["i"]].label or "")
                sib = [s for s in by_key.get(kk, []) if s["i"] != e["i"] and s["i"] in pair]
                it = items[e["i"]]
                if sib and all(abs(s["dur"] - e["dur"]) < 1e-9 and (items[s["i"]].annotation or "") == (it.annotation or "")
                               for s in sib):
                    dup_exact += 1
                else:
                    dup_distinct += 1
        extra = len(edf_other) - len(used)
        if getattr(args, "attribute_extras", False):
            by_text = defaultdict(list)
            for e in expected:
                if e["key"] is not None:
                    by_text[e["key"]].append(e)
            classes = Counter()
            unmatched = [g for j, g in enumerate(edf_other) if j not in used]
            records = []
            for j, g in enumerate(edf_other):
                if j in used:
                    continue
                candidates = by_text[g["key"]]
                if not candidates:
                    classes["no_source_writer_text_match"] += 1
                    evidence = attribute_unmatched(dict(g, unmatched_peers=unmatched), expected, wall0)
                    records.append(dict(evidence, tal_sha256=g["key"], onset=g["onset"], duration=g["dur"],
                                        record=g["record"]))
                    continue
                signatures = set()
                for e in candidates:
                    wall = e["t"] - wall0 if e["t"] is not None and wall0 is not None else None
                    clocks = [axis for axis, onset in (("data", e["adj_on"] if e["survives"] else e["on"]),
                                                       ("wall", wall))
                              if onset is not None and abs(onset - g["onset"]) <= TOL_MS]
                    if clocks and abs(e["dur"] - g["dur"]) <= TOL_MS:
                        policy = ("pinned_default_and_vendor" if e["vendor_survives"] else
                                  "pinned_default_only" if e["survives"] else
                                  "pinned_deduplicates" if e["dedup_collision"] else "pinned_filters")
                        signatures.add("|".join((policy, e["type_cls"], e["cat"], "+".join(clocks))))
                classes[next(iter(signatures)) if len(signatures) == 1 else
                        "ambiguous_source_signature" if signatures else "source_text_only"] += 1
            m["extra_tal_attribution"] = dict(classes)
            rec["unmatched_tal_evidence"] = records
        am = sorted(abs(d) for d in deltas)
        m["onset_matched"] = len(deltas)
        chk(rec, "events.count_vs_edf", "MISMATCH" if (miss_cls["unexplained_missing"] or extra or miss_cls["undated_not_written"]
                                                       or miss_cls["dedup_collapsed"]) else "CONSISTENT",
            raw_events=len(expected), edf_event_tals=len(edf_other), matched=len(pair), extra_in_edf=extra,
            missing=dict(miss_cls), converter_filter_note="intentional drops are listed, not counted as MISMATCH")
        flag(rec, "edf_events_missing_unexplained", miss_cls["unexplained_missing"] > 0)
        flag(rec, "edf_events_missing_only_if_vendor_style_off", miss_cls["explained_only_by_vendor_style_filter"] > 0)
        flag(rec, "edf_events_extra", extra > 0)
        chk(rec, "events.duplicates", "MISMATCH" if (dup_exact or dup_distinct) else "CONSISTENT",
            source_duplicate_excess=m.get("event_duplicate_excess_source", 0), collapsed_exact_duplicates=dup_exact,
            collapsed_distinct_payload=dup_distinct)
        flag(rec, "duplicates_collapsed", dup_exact > 0)
        flag(rec, "distinct_events_collapsed_by_dedup_key", dup_distinct > 0)
        if deltas:
            med = am[len(am) // 2]
            bad = am[-1] > TOL_MS
            chk(rec, "events.onset", "MISMATCH" if bad else "CONSISTENT", matched=len(deltas), max_abs_delta_s=am[-1],
                median_abs_delta_s=med, n_gt_1ms=sum(1 for d in am if d > TOL_MS), n_gt_1s=sum(1 for d in am if d > 1.0),
                edf_onset_equals_wall_clock_not_gap_adjusted=on_wall)
            flag(rec, "event_onset_delta", bad)
            flag(rec, "events_gap_not_applied", on_wall > 0)
        else:
            un(rec, "events.onset", "no_matched_events_with_defined_expected_onset")
        if pair:
            chk(rec, "events.duration", "MISMATCH" if dur_err else "CONSISTENT",
                matched=len(pair), matched_with_duration_error=dur_err)
        else:
            un(rec, "events.duration", "no_matched_events")
        flag(rec, "event_duration_error", dur_err > 0)
        max_on = max((g["onset"] for g in edf_other), default=0.0)
        if edf_dur is not None:
            beyond = sum(1 for g in edf_user if g["onset"] > edf_dur + 1e-6)
            flag(rec, "edf_annotation_beyond_edf_end", beyond > 0)
            m["edf_annotations_beyond_end"] = beyond
        m["edf_max_event_onset_s"] = max_on
    elif expected:
        for n in ("events.count_vs_edf", "events.duplicates", "events.onset", "events.duration"):
            un(rec, n, edf_reason if edf is None else "no_annotation_signal")
        if edf is not None and not edf["has_annotation_signal"]:
            flag(rec, "edf_has_no_annotation_signal_but_source_has_events", True)
    else:
        for n in ("events.count_vs_edf", "events.duplicates", "events.onset", "events.duration"):
            un(rec, n, "no_source_events_parsed" if not legacy else "legacy_no_raw_event_stream")

    # ---------------- (3) hypnogram ----------------
    raw_pk = []
    if hyp_blobs is None:
        for n in ("hypno.packets", "hypno.scorer", "hypno.first_section_only", "hypno.epoch_count_edf",
                  "hypno.partial_epoch", "hypno.clock"):
            un(rec, n, "legacy_or_raw_read_failed" if legacy else "raw_read_failed")
    else:
        sleep_info_present = any(p.IDStr == "SLEEPSCOREINFOGUID" for p in h.StaticPackets)
        for pk in hyp_blobs:
            if pk["capped"] or not pk["sections"]:
                raw_pk.append({"dist": pk["dist"], "valid": False, "why": "capped" if pk["capped"] else "no_index_entry"})
                continue
            first = decode_hypno(pk["sections"][0])
            allb = decode_hypno(b"".join(pk["sections"]))
            if first is None or allb is None:
                raw_pk.append({"dist": pk["dist"], "valid": False, "why": "shorter_than_header"})
                continue
            recs = allb["recs"]
            ok = bool(recs) and all(s <= 7 and 1 <= d <= 300 and i >= 1 for s, d, i in recs) and allb["trailing"] == 0
            raw_pk.append({"dist": pk["dist"], "valid": ok, "why": None if ok else "rejected_record_validation",
                           "scorer": allb["scorer"], "h1": allb["h1"], "start": allb["start"], "recs": recs,
                           "n_sections": len(pk["sections"]), "first_recs": first["recs"], "first_trailing": first["trailing"],
                           "trailing": allb["trailing"]})
        valid = [p for p in raw_pk if p["valid"]]
        m["hypno_packets_examined"] = len(raw_pk)
        m["hypno_packets_valid"] = len(valid)
        m["hypno_scorers"] = sorted({p["scorer"] for p in valid})
        if not sleep_info_present:
            for n in ("hypno.packets", "hypno.scorer", "hypno.first_section_only", "hypno.epoch_count_edf",
                      "hypno.partial_epoch", "hypno.clock"):
                un(rec, n, "no_hypnogram_in_source")
        else:
            sc = h.SleepScores or []
            chosen_epochs = sc[0].epochs if sc else None
            chosen_tuple = [(e.stage, e.duration, e.index) for e in chosen_epochs] if chosen_epochs else None
            chosen_pk = next((p for p in valid if chosen_tuple is not None and
                              [tuple(r) for r in p["first_recs"]] == chosen_tuple), None)
            flag(rec, "hypno_packet_rejected_by_converter", any(not p["valid"] or p.get("start", 0) != 0 for p in raw_pk))
            n_rejected = sum(1 for p in raw_pk if not p["valid"])
            n_partial_start = sum(1 for p in valid if p["start"] != 0)
            chk(rec, "hypno.packets", "MISMATCH" if (n_rejected or n_partial_start or (valid and not sc)) else "CONSISTENT",
                packets=len(raw_pk), valid=len(valid), rejected_by_validation=n_rejected, partial_start_offset=n_partial_start,
                converter_exported_sets=len(sc), search_window=args.hypno_window)
            if not valid:
                for n in ("hypno.scorer", "hypno.first_section_only", "hypno.epoch_count_edf", "hypno.partial_epoch", "hypno.clock"):
                    un(rec, n, "no_valid_raw_hypnogram_packet")
            else:
                scorers = sorted({p["scorer"] for p in valid})
                primary = min(valid, key=lambda p: (p["scorer"], p["dist"]))
                ch_scorer = chosen_pk["scorer"] if chosen_pk else None
                if len(scorers) > 1:
                    flag(rec, "hypno_multiple_scorers", True)
                    if sc and ch_scorer is not None and ch_scorer != scorers[0]:
                        chk(rec, "hypno.scorer", "MISMATCH", scorers_available=scorers, chosen_scorer=ch_scorer,
                            exported_sets=len(sc), unexported_scorers=len(scorers) - 1)
                        flag(rec, "hypno_scorer_not_lowest_index", True)
                    else:
                        chk(rec, "hypno.scorer", "UNASSESSABLE", "needs_vendor_reference",
                            reason="multiple_scorers_clinical_scorer_unknown", scorers_available=scorers,
                            chosen_scorer=ch_scorer, exported_sets=len(sc), unexported_scorers=len(scorers) - 1)
                else:
                    chk(rec, "hypno.scorer", "CONSISTENT", scorers_available=scorers, chosen_scorer=ch_scorer)
                # first-section-only truncation
                trunc = [p for p in valid if p["n_sections"] > 1 and len(p["first_recs"]) < len(p["recs"])]
                first_rejected = [p for p in valid if p["n_sections"] > 1 and p["first_trailing"]]
                chk(rec, "hypno.first_section_only", "MISMATCH" if (trunc or first_rejected) else "CONSISTENT",
                    multi_section_packets=sum(1 for p in valid if p["n_sections"] > 1),
                    truncated_packets=len(trunc), first_section_misaligned_packets=len(first_rejected),
                    records_lost=sum(len(p["recs"]) - len(p["first_recs"]) for p in trunc))
                flag(rec, "hypno_first_section_only", bool(trunc or first_rejected))
                # reference epochs: the packet the converter should have exported (primary scorer)
                ref = primary
                recs = ref["recs"]
                L = modal([d for _, d, _ in recs])
                m["hypno_epoch_len_modal"] = L
                m["hypno_header_u32_1"] = ref["h1"]
                m["hypno_epochs_raw"] = len(recs)
                idxs = [i for _, _, i in recs]
                part = [r for r in recs if r[1] != L]
                m["hypno_partial_epochs"] = len(part)
                m["hypno_index_duplicates"] = len(idxs) - len(set(idxs))
                m["hypno_index_nonmonotonic"] = sum(1 for a, b in zip(idxs, idxs[1:]) if b <= a)
                flag(rec, "hypno_index_duplicate_or_nonmonotonic", m["hypno_index_duplicates"] > 0 or m["hypno_index_nonmonotonic"] > 0)
                flag(rec, "hypno_unmapped_stage_codes", any(s in (6, 7) for s, _, _ in recs))
                if geom_ok and L:
                    m["hypno_expected_epochs_from_duration"] = math.ceil(data_total / L)
                    m["hypno_coverage_ratio"] = len(set(idxs)) / max(1, math.ceil(data_total / L))
                    flag(rec, "hypno_epoch_end_beyond_recording",
                         any((i - 1) * L + d > data_total + gap_total + 1e-6 for _, d, i in recs))
                if not edf_stage and edf is not None and edf["has_annotation_signal"]:
                    flag(rec, "hypno_absent_in_edf", True)
                if edf is None or not edf["has_annotation_signal"]:
                    for n in ("hypno.epoch_count_edf", "hypno.partial_epoch", "hypno.clock"):
                        un(rec, n, edf_reason if edf is None else "no_annotation_signal")
                else:
                    n_ref, n_edf = len(recs), len(edf_stage)
                    causes = []
                    if n_edf != n_ref:
                        if chosen_pk is None and not sc:
                            causes.append("not_exported")
                        if trunc:
                            causes.append("first_section_only")
                        if ch_scorer is not None and ch_scorer != ref["scorer"]:
                            causes.append("other_scorer_exported")
                        if part and n_edf == n_ref - len(part):
                            causes.append("partial_epoch_dropped")
                    chk(rec, "hypno.epoch_count_edf", "MISMATCH" if n_edf != n_ref else "CONSISTENT", raw_epochs=n_ref,
                        edf_stage_annotations=n_edf, causes=causes)
                    flag(rec, "hypno_epoch_count_mismatch", n_edf != n_ref)
                    # partial epoch
                    if not part:
                        chk(rec, "hypno.partial_epoch", "CONSISTENT", partial_epochs=0)
                    else:
                        last = part[-1]
                        exp_on = (last[2] - 1) * L
                        present = any(abs(g["onset"] - exp_on) <= TOL_MS and (g["cls"] == RAW_STAGE_CLASS.get(last[0], str(last[0])[:3]))
                                      for g in edf_stage)
                        wall_on = wall_to_data(exp_on + (gm[0][0] if gm else 0), gm)[0] if gm else None
                        present_w = wall_on is not None and any(abs(g["onset"] - wall_on) <= TOL_MS for g in edf_stage)
                        dur_ok = any(abs(g["dur"] - last[1]) <= TOL_MS for g in edf_stage)
                        ok = present or present_w
                        chk(rec, "hypno.partial_epoch", "CONSISTENT" if ok and dur_ok else "MISMATCH",
                            partial_epochs=len(part), last_partial_duration_s=last[1], present_on_fixed_grid=present,
                            present_on_gap_adjusted_grid=present_w, duration_preserved=dur_ok)
                        flag(rec, "hypno_partial_epoch_missing_or_misplaced", not (ok and dur_ok))
                    # clocks
                    expD = [((i - 1) * L, RAW_STAGE_CLASS.get(s, str(s)[:3]), d) for s, d, i in recs]
                    expW, wall_unplaced = [], 0
                    for (o, c, d) in expD:
                        w = wall_to_data(o + (gm[0][0] if gm else 0), gm)[0] if gm else None
                        if w is None:
                            wall_unplaced += 1
                        else:
                            expW.append((w, c, d))
                    got = [(g["onset"], g["cls"], g["dur"]) for g in edf_stage]
                    mD = match_onsets(expD, got)
                    mW = match_onsets(expW, got) if expW else {"pairs": [], "unmatched_expected": [], "unmatched_got": list(range(len(got)))}
                    fD = len(mD["pairs"]) / max(1, len(expD))
                    fW = len(mW["pairs"]) / max(1, len(expD))
                    stage_mis = sum(1 for i, j in mD["pairs"] if expD[i][1] != got[j][1])
                    # ratio for epochs that matched neither clock: expected onset / emitted onset of the leftover TAL
                    ratios, leftover = [], list(mD["unmatched_got"])
                    for i in mD["unmatched_expected"]:
                        cand = [j for j in leftover if got[j][1] == expD[i][1] and abs(got[j][2] - expD[i][2]) < 1e-6 and got[j][0] > 0]
                        if cand and expD[i][0] > 0:
                            j = min(cand, key=lambda jj: abs(got[jj][0] - expD[i][0]))
                            ratios.append(expD[i][0] / got[j][0])
                    gaps_present = gap_total > 0
                    detail = dict(epochs=len(expD), frac_match_recorded_time_clock=round(fD, 4),
                                  frac_match_gap_adjusted_wall_clock=round(fW, 4), epochs_in_removed_gap=wall_unplaced,
                                  stage_class_mismatch_on_matched=stage_mis, edf_onset_collisions=len(got) - len({round(g[0], 3) for g in got}),
                                  unmatched_epochs=len(mD["unmatched_expected"]),
                                  expected_over_emitted_onset_ratio_max=(round(max(ratios), 4) if ratios else None),
                                  expected_over_emitted_onset_ratio_min=(round(min(ratios), 4) if ratios else None),
                                  gaps_present=gaps_present, start_fraction_s=m.get("start_fraction_s"))
                    if getattr(args, "attribute_extras", False):
                        variable = [((i - 1) * d, RAW_STAGE_CLASS.get(s, str(s)[:3]), d)
                                    for s, d, i in recs]
                        detail["epochs_matching_pinned_duration_times_index"] = sum(
                            variable[i][1] == got[j][1] and abs(variable[i][2] - got[j][2]) <= TOL_MS
                            for i, j in match_onsets(variable, got)["pairs"])
                        detail["non_grid_duration_epochs"] = sum(d != L for _, d, _ in recs)
                    flag(rec, "hypno_clock_ratio_mismatch", bool(ratios))
                    if fD == 1.0 and (not gaps_present or fW == 1.0):
                        chk(rec, "hypno.clock", "CONSISTENT" if stage_mis == 0 else "MISMATCH", **detail)
                        flag(rec, "hypno_stage_class_mismatch", stage_mis > 0)
                    elif fD == 1.0 and gaps_present:
                        flag(rec, "hypno_gap_not_applied", True)
                        if args.hypno_index_clock == "data":
                            chk(rec, "hypno.clock", "CONSISTENT", "needs_vendor_reference", **detail)
                        elif args.hypno_index_clock == "wall":
                            chk(rec, "hypno.clock", "MISMATCH", "needs_vendor_reference", **detail)
                        else:
                            chk(rec, "hypno.clock", "UNASSESSABLE", "needs_vendor_reference",
                                reason="hypnogram_index_clock_vs_gaps_needs_vendor_reference", **detail)
                    else:
                        chk(rec, "hypno.clock", "MISMATCH", **detail)

    # ---------------- JSON sidecar ----------------
    if jdoc is None:
        for n in ("json.schema", "json.vs_edf", "json.hypnogram"):
            un(rec, n, json_reason)
    else:
        need = ("start_time", "duration_seconds", "sample_count", "sampling_rate_hz", "annotations", "events",
                "annotation_count", "event_count")
        miss = [k for k in need if not isinstance(jdoc, dict) or k not in jdoc]
        if miss:
            chk(rec, "json.schema", "MISMATCH", missing_keys=miss)
            un(rec, "json.vs_edf", "json_schema_unrecognised")
            un(rec, "json.hypnogram", "json_schema_unrecognised")
        else:
            ann, evs = jdoc["annotations"], jdoc["events"]
            cnt_bad = jdoc["annotation_count"] != len(ann) or jdoc["event_count"] != len(evs)
            chk(rec, "json.schema", "MISMATCH" if cnt_bad else "CONSISTENT", annotation_count=len(ann), event_count=len(evs),
                declared_counts_match=not cnt_bad)
            jt = [x.get("onset_seconds") for x in ann + evs]
            j_undated = sum(1 for x in jt if x is None)
            j_stage = [x for x in evs if str(x.get("label") or "").startswith(STAGE_PREFIX)]
            jstart = None
            try:
                jstart = ts(datetime.fromisoformat(jdoc["start_time"])) if jdoc["start_time"] else None
            except Exception:
                jstart = None
            if edf is None or not edf["has_annotation_signal"]:
                un(rec, "json.vs_edf", edf_reason if edf is None else "no_annotation_signal")
                un(rec, "json.hypnogram", edf_reason if edf is None else "no_annotation_signal")
            else:
                je = Counter(round(x, 3) for x in jt if x is not None)
                ee = Counter(round(g["onset"], 3) for g in edf_user)
                # +-1 ms tolerance from rounding both sides
                not_in_edf = sum(((je - ee).values()))
                start_delta = (jstart - start_t) if (jstart is not None and start_t is not None) else None
                dur_delta = abs(float(jdoc["duration_seconds"] or 0) - (edf_dur or 0)) if jdoc["duration_seconds"] is not None else None
                bad = not_in_edf > 0 or j_undated > 0 or (start_delta is not None and abs(start_delta) > 1e-3) or \
                    (dur_delta is not None and dur_delta > (rd or 1.0) + 1e-6)
                chk(rec, "json.vs_edf", "MISMATCH" if bad else "CONSISTENT", json_items=len(jt), json_onsets_not_in_edf=not_in_edf,
                    json_undated_onsets=j_undated, edf_tals_not_in_json=sum((ee - je).values()),
                    start_delta_vs_source_s=start_delta, duration_delta_vs_edf_s=dur_delta,
                    note="edf_tals_not_in_json includes events the sidecar deliberately omits")
                flag(rec, "json_edf_onset_mismatch", not_in_edf > 0)
                flag(rec, "json_start_mismatch", start_delta is not None and abs(start_delta) > 1e-3)
                flag(rec, "json_duration_mismatch", bool(dur_delta is not None and dur_delta > (rd or 1.0) + 1e-6))
                je_s = Counter(round(x["onset_seconds"], 3) for x in j_stage if x.get("onset_seconds") is not None)
                ee_s = Counter(round(g["onset"], 3) for g in edf_stage)
                chk(rec, "json.hypnogram", "MISMATCH" if (je_s != ee_s) else "CONSISTENT", json_stage_events=len(j_stage),
                    edf_stage_annotations=len(edf_stage), onsets_differ=sum(((je_s - ee_s) + (ee_s - je_s)).values()))
                flag(rec, "json_hypnogram_vs_edf_mismatch", je_s != ee_s)
    return rec


# --------------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--edf-map", type=Path, default=None)
    ap.add_argument("--deadline", type=int, default=120, help="per-recording seconds")
    ap.add_argument("--variant", default="unlabelled")
    ap.add_argument("--attribute-extras", action="store_true")
    ap.add_argument("--hypno-window", type=int, default=12, help="UNKNOWN packets examined after SLEEPSCOREINFOGUID (converter uses 9)")
    ap.add_argument("--hypno-index-clock", choices=("unknown", "wall", "data"), default="unknown",
                    help="vendor-confirmed meaning of hypnogram epoch indices when recorded gaps exist")
    ap.add_argument("--max-source-bytes", type=int, default=64 << 20, help="per-stream cap for raw source reads")
    ap.add_argument("--max-records", type=int, default=400_000, help="EDF data records whose annotation bytes are read")
    ap.add_argument("--max-edf-read-bytes", type=int, default=128 << 20)
    ap.add_argument("--max-json-bytes", type=int, default=64 << 20)
    ap.add_argument("--max-out-bytes", type=int, default=256 << 20, help="cap on the detailed JSONL")
    ap.add_argument("--hash-salt", default=None, help="fixed salt for hashed labels (default random per run)")
    a = ap.parse_args(argv)
    os.umask(0o077)
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(a.out, 0o700)
    salt = (a.hash_salt or os.urandom(8).hex()).encode()
    hasher = Hasher(salt)
    rows = [json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    if a.edf_map:
        emap = {}
        for line in a.edf_map.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                emap[r["id"]] = r
        for r in rows:
            if r["id"] in emap:
                r.setdefault("edf", emap[r["id"]].get("edf"))
                r.setdefault("json", emap[r["id"]].get("json"))
    agg: Counter = Counter()
    by_group: Counter = Counter()
    signal.signal(signal.SIGALRM, _alarm)
    t0 = time.time()
    written, tool_errors, capped = 0, 0, False
    with (a.out / "events_diag.jsonl").open("x", encoding="utf-8") as out:
        os.chmod(a.out / "events_diag.jsonl", 0o600)
        for row in rows:
            agg["manifest"] += 1
            if capped:
                agg["not_processed_output_cap"] += 1
                continue
            p = Path(row["path"])
            try:
                if not p.is_file():
                    raise FileNotFoundError
                signal.alarm(a.deadline)
                rec = analyze_one(row, a, hasher)
                signal.alarm(0)
            except Deadline:
                rec = {"parse": "timeout", "checks": {}, "flags": {}, "metrics": {}}
                tool_errors += 1
            except FileNotFoundError:
                rec = {"parse": "unavailable", "checks": {}, "flags": {}, "metrics": {}}
            except Exception as exc:
                signal.alarm(0)
                rec = {"parse": "tool_error:" + type(exc).__name__, "checks": {}, "flags": {}, "metrics": {}}
                tool_errors += 1
            rec["id"] = row["id"]
            rec["group"] = row.get("group")
            line = json.dumps(rec, default=str) + "\n"
            if written + len(line) > a.max_out_bytes:
                capped = True
                agg["not_processed_output_cap"] += 1
                continue
            out.write(line)
            written += len(line)
            agg["parse:" + rec["parse"].split(":")[0]] += 1
            if rec["parse"] != "ok":
                continue
            agg["legacy"] += int(bool(rec.get("legacy")))
            agg["edf_assessed"] += int(bool(rec.get("edf_ok")))
            agg["json_assessed"] += int(bool(rec.get("json_ok")))
            for name, c in rec["checks"].items():
                v = c["verdict"] + ("(%s)" % c["reason"].split(":")[0] if c["verdict"] == "UNASSESSABLE" and c.get("reason") else "")
                agg["check:%s:%s" % (name, v)] += 1
                by_group[(rec["group"], name, c["verdict"])] += 1
            for k, v in rec["flags"].items():
                if v is True:
                    agg["flag:" + k] += 1
                    by_group[(rec["group"], "flag:" + k, "True")] += 1
    print(f"variant={a.variant} manifest_rows={agg['manifest']} seconds={int(time.time() - t0)}")
    print(f"denominator parsed_ok={masked(agg['parse:ok'])} edf_readable={masked(agg['edf_assessed'])} "
          f"json_readable={masked(agg['json_assessed'])} legacy={masked(agg['legacy'])}")
    for k in sorted(agg):
        if k.startswith("parse:") or k in ("not_processed_output_cap",):
            print(f"{k}\t{masked(agg[k])}")
    for k in sorted(agg):
        if k.startswith("check:"):
            print(f"{k}\t{masked(agg[k])}")
    for k in sorted(agg):
        if k.startswith("flag:"):
            print(f"{k}\t{masked(agg[k])}")
    print("by manifest group (group, item, verdict, count):")
    for (g, n, v), c in sorted(by_group.items(), key=lambda kv: tuple(map(str, kv[0]))):
        print(f"{g}\t{n}\t{v}\t{masked(c)}")
    print(f"restricted per-recording results: {a.out}/events_diag.jsonl")
    if capped:
        print("FAIL-CLOSED: output byte cap reached; remaining recordings were not processed", file=sys.stderr)
    if tool_errors or capped:
        print(f"tool_errors_or_timeouts={masked(tool_errors)}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
