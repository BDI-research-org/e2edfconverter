#!/usr/bin/env python3
"""Read-only header census for the converter QA register (issue #128 checklist).

Reads ONLY headers and index extents of the originals listed in a manifest
(JSON lines ``{"id", "group", "path"}``, as written by the parser-impact manifest
tool) with whichever ``nicolet_e2edf`` is first on ``PYTHONPATH``. It reads no waveform
samples, writes nothing next to the originals, does no recursive scan, and prints
counts only (cells of 1-4 shown as ``<5``; no path, label, event text or identifier).
Exact per-recording results go to a new 0600 JSONL in a 0700 directory.

Every counter is keyed by the register ID it measures; the denominator is printed with
it. Counts from the enriched manifest are not corpus prevalence.

    PYTHONPATH=<converter checkout> python qa_census.py --manifest M --out DIR [--deadline 120]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import struct
import sys
import time
from datetime import timedelta
from collections import Counter
from pathlib import Path

import numpy as np

CTRL = re.compile("[\x00-\x08\x0b-\x1f]")


def masked(n: int):
    return "<5" if 0 < n < 5 else n


class Deadline(Exception):
    pass


def _alarm(_s, _f):
    raise Deadline()


def label16(text: str) -> str:
    return "".join(c for c in text if ord(c) < 128)[:16]


def census_one(path: Path) -> dict:
    from nicolet_e2edf.nicolet import data as nd
    from nicolet_e2edf.nicolet import header as hdr

    rec: dict = {"flags": {}}
    f = rec["flags"]
    rec["suffix_upper"] = path.suffix != path.suffix.lower()
    try:
        _pub, h = hdr.read_nervus_header(path)
    except Exception as exc:  # parse outcome is itself the measurement (PARSE-01, CH-02)
        rec["parse"] = "fail:" + type(exc).__name__
        msg = str(exc)
        rec["parse_reason"] = (
            "boolean_index" if "boolean index" in msg else "legacy_unsupported" if "legacy" in msg.lower() else "other"
        )
        return rec
    rec["parse"] = "ok"
    rec["format"] = h.format
    legacy = h.format != "nicolet-e"
    rec["legacy"] = legacy
    segs = h.Segments or []
    rec["n_segments"] = len(segs)
    if legacy or not segs:
        return rec

    # ---- SEG-01 / DSP-N2 / RATE / CH-02 / CAL-01 / AMP-1 --------------------------
    slots0 = len(segs[0].chName)
    rates = np.array([np.asarray(s.samplingRate, float) for s in segs if len(s.samplingRate) == slots0], dtype=object)
    f["slot_count_changes"] = any(len(s.chName) != slots0 for s in segs)
    f["rate_changes_over_time"] = bool(
        len(rates) > 1 and any(not np.allclose(np.asarray(r, float), np.asarray(rates[0], float)) for r in rates[1:])
    )
    all_rates = np.concatenate([np.asarray(s.samplingRate, float) for s in segs])
    frac = np.abs(all_rates - np.round(all_rates)) > 1e-6
    f["fractional_rate_any"] = bool(frac.any())
    modal = h.targetSamplingRate
    modal_frac = modal is not None and abs(modal - round(modal)) > 1e-6
    f["fractional_rate_modal_first_segment"] = bool(modal_frac)
    f["fractional_rate_minority_only"] = bool(frac.any() and not modal_frac)
    f["multirate_first_segment"] = bool(len(np.unique(np.round(segs[0].samplingRate, 6))) > 1)
    ident = 0
    for s in segs[1:]:
        if len(s.chName) == slots0 and (list(s.chName) != list(segs[0].chName) or list(s.refName) != list(segs[0].refName)):
            ident += 1
    f["identity_changes_between_segments"] = ident > 0
    f["tsinfo_by_segment_differs"] = any(
        [(e.label, e.activeSensor, e.refSensor, e.samplingRate) for e in t]
        != [(e.label, e.activeSensor, e.refSensor, e.samplingRate) for e in h.TSInfoBySegment[0]]
        for t in h.TSInfoBySegment[1:]
    )
    dur_gap = []
    ragged = False
    for s in segs:
        sc = np.asarray(s.sampleCount, float)
        sr = np.asarray(s.samplingRate, float)
        if sc.size and sr.size == sc.size:
            with np.errstate(divide="ignore", invalid="ignore"):
                dur_gap.append(float(np.nanmax(np.abs(s.duration - sc / sr))))
        if sc.size and sc.max() != sc.min():
            ragged = True
    rec["max_duration_minus_samples_over_rate_s"] = max(dur_gap) if dur_gap else None
    f["duration_inconsistent_gt_1s"] = bool(dur_gap and max(dur_gap) > 1.0)
    f["ragged_channel_counts_within_segment"] = ragged
    f["bad_segment_duration"] = any((not math.isfinite(s.duration)) or s.duration < 0 for s in segs)
    ents = [e for t in h.TSInfoBySegment[:1] for e in t]
    res = np.array([e.resolution for e in ents], float) if ents else np.array([])
    off = np.array([e.eeg_offset for e in ents], float) if ents else np.array([])
    f["scale_le_1e-8"] = bool(res.size and (np.abs(res) <= 1e-8).any())
    f["offset_invalid_or_gt_1e9"] = bool(off.size and ((~np.isfinite(off)) | (np.abs(off) > 1e9)).any())
    f["int16_full_scale_span_lt_1"] = bool(res.size and (np.abs(res) * 65535.0 < 1.0).any())
    f["int16_full_scale_span_lt_1_channels"] = int((np.abs(res) * 65535.0 < 1.0).sum()) if res.size else 0

    # ---- RAW-01: stored extent per channel stream vs declared sample counts -----------
    odd = short = long_ = missing_static = 0
    for slot in range(slots0):
        try:
            idx = nd._lookup_static_index(h, slot)
        except KeyError:
            missing_static += 1
            continue
        sections, lengths, _cum = nd._collect_sections(h, idx)
        odd += int(sum(1 for e in sections if e.sectionL % 2))
        declared = int(sum(int(s.sampleCount[slot]) for s in segs if slot < len(s.sampleCount)))
        stored = int(lengths.sum())
        short += int(stored < declared)
        long_ += int(stored > declared)
    f["odd_section_bytes"] = odd > 0
    f["stream_shorter_than_declared"] = short > 0
    f["stream_longer_than_declared"] = long_ > 0
    f["channel_without_static_stream"] = missing_static > 0
    rec["short_channels"] = short

    # ---- SEG-01: multi-section SegmentStream -------------------------------------------
    seg_static = [p for p in h.StaticPackets if p.IDStr == "SegmentStream"]
    n_seg_sections = sum(1 for e in h.MainIndex for p in seg_static if e.sectionIdx == p.index)
    f["segment_stream_multi_section"] = n_seg_sections > 1

    # ---- TS-01 / TS-02: dated packets and where they fall --------------------------------
    try:
        with path.open("rb") as handle:
            pk = hdr._read_tsinfo_packets(handle, h.StaticPackets, h.DynamicPackets, h.MainIndex)
        dated = [p["date"] for p in pk if p.get("date")]
        f["ts_packets_gt1"] = len(pk) > 1
        f["ts_sole_packet_dated_after_first_segment"] = bool(
            len(pk) == 1 and dated and dated[0] > segs[0].date
        )
        inside = 0
        for d in dated:
            for s in segs:
                if s.date < d < s.date + timedelta(seconds=s.duration):
                    inside += 1
        f["ts_packet_dated_inside_segment"] = inside > 0
        f["ts_static_fallback"] = any(p.get("source") == "static" for p in pk)
        f["ts_dated_epoch_1970"] = any(d.year < 1990 for d in dated)
    except Exception as exc:
        f["ts_probe_failed"] = type(exc).__name__

    # ---- DATE-01 ---------------------------------------------------------------------------
    years = [s.date.year for s in segs]
    f["segment_date_epoch_or_implausible"] = any(y < 1990 or y > 2100 for y in years)
    f["segment_start_fractional_second"] = any(abs(s.date.microsecond) > 0 for s in segs[:1])
    f["start_year_lt_1985_or_gt_2084"] = any(y < 1985 or y > 2084 for y in years[:1])

    # ---- CH-03 / LABEL / CHAN ----------------------------------------------------------------
    labels = list(segs[0].chName)
    f["numeric_placeholder_labels"] = any(re.fullmatch(r"\d+", (x or "").strip()) for x in labels)
    f["duplicate_label_raw"] = len({x for x in labels}) != len(labels)
    trunc = [label16(x) for x in labels]
    f["duplicate_label_after_16char_ascii"] = len(set(trunc)) != len(trunc) and not f["duplicate_label_raw"]
    f["non_ascii_label"] = any(any(ord(c) > 127 for c in (x or "")) for x in labels)
    f["channelinfo_count_mismatch"] = bool(h.ChannelInfo) and len(h.ChannelInfo) != slots0
    f["bOn_false_with_samples"] = bool(h.ChannelInfo and len(h.ChannelInfo) == slots0) and any(
        (not c.get("bOn", True)) and int(segs[0].sampleCount[i]) > 0 for i, c in enumerate(h.ChannelInfo)
    )
    f["ecg_exact_label_present"] = any((x or "").strip().upper() in ("EKG", "ECG") for x in labels)
    f["ecg_like_label_not_exact"] = any(
        re.match(r"(EKG|ECG)", (x or "").strip().upper()) and (x or "").strip().upper() not in ("EKG", "ECG")
        for x in labels
    )

    # ---- EDF record size (default 1 s records, all enabled channels at rounded rate) -----------
    rate_bytes = int(sum(round(float(r)) for r in segs[0].samplingRate) * 2)
    f["edf_record_bytes_gt_61440_before_tal"] = rate_bytes > 61440
    rec["edf_record_bytes_bucket"] = int(rate_bytes // 8192)

    # ---- EVENT / ANN / EVENT-02 --------------------------------------------------------------------
    ev = h.Events or []
    rec["n_events"] = len(ev)
    dated = [e for e in ev if getattr(e, "date", None) is not None]
    f["events_without_date"] = len(dated) != len(ev)
    rec["n_events_without_date"] = len(ev) - len(dated)
    ends = [s.date.timestamp() + s.duration for s in segs]
    starts = [s.date.timestamp() for s in segs]
    in_gap = before = after = no_seg = 0
    for e in dated:
        t = e.date.timestamp()
        if e.segmentIndex is None:
            no_seg += 1
        if t < starts[0]:
            before += 1
        elif t > ends[-1]:
            after += 1
        else:
            for k in range(len(segs) - 1):
                if ends[k] < t < starts[k + 1]:
                    in_gap += 1
                    break
    f["events_before_first_segment"] = before > 0
    f["events_after_last_segment"] = after > 0
    f["events_inside_gap"] = in_gap > 0
    f["events_without_segment_index"] = no_seg > 0
    f["event_label_control_char"] = any(CTRL.search((e.label or "") + (e.annotation or "")) for e in ev)
    f["event_label_non_ascii_only"] = any(
        e.rawLabel and e.rawLabel.strip() and not any(c.isascii() and c.isalnum() for c in e.rawLabel) for e in ev
    )
    keys = Counter((e.IDStr, round(e.date.timestamp(), 3), e.label) for e in dated)
    f["event_dedup_key_collisions"] = any(v > 1 for v in keys.values())
    rec["event_dedup_key_collision_count"] = int(sum(v - 1 for v in keys.values() if v > 1))
    rec["event_guid_count"] = len({e.GUID for e in ev})
    # EVENT-02: raw packets -> normalised -> gap-adjusted, counts only (drop reasons by stage)
    try:
        with path.open("rb") as handle:
            raw = hdr._read_events(handle, h.StaticPackets, h.MainIndex, h.Segments)
        norm = hdr.normalize_events(raw, event_type_info=h.EventTypeInfo)
        from nicolet_e2edf.nicolet import cli as ncli

        adj = ncli._adjust_events_for_gaps(norm, h.Segments, h.startDateTime or segs[0].date)
        rec["events_raw"] = len(raw)
        rec["events_after_normalize"] = len(norm)
        rec["events_after_gap_adjust"] = len(adj)
        f["events_dropped_by_normalize"] = len(norm) < len(raw)
        f["events_dropped_by_gap_adjust_or_dedup"] = len(adj) < len(norm)
        f["events_raw_differs_from_header_events"] = len(raw) != len(ev)
    except Exception as exc:
        f["event_pipeline_probe_failed"] = type(exc).__name__

    # ---- HYPNO ---------------------------------------------------------------------------------------
    ss = h.SleepScores or []
    rec["n_score_sets"] = len(ss)
    f["multiple_score_sets"] = len(ss) > 1
    f["hypnogram_non30_epoch_duration"] = any(s.epoch_duration != 30 for s in ss)
    f["hypnogram_short_final_epoch"] = any(
        s.epochs and s.epochs[-1].duration != s.epoch_duration for s in ss
    )
    f["hypnogram_nonmonotonic_index"] = any(
        any(b.index <= a.index for a, b in zip(s.epochs, s.epochs[1:])) for s in ss
    )
    f["sleepscoreinfo_packet_present"] = any(p.IDStr == "SLEEPSCOREINFOGUID" for p in h.StaticPackets)
    f["sleepscore_present_but_no_set_accepted"] = f["sleepscoreinfo_packet_present"] and not ss
    # HYPNO-03: every UNKNOWN packet within 12 positions after SLEEPSCOREINFOGUID, classified without content
    try:
        pos = next((i for i, p in enumerate(h.StaticPackets) if p.IDStr == "SLEEPSCOREINFOGUID"), None)
        reasons: Counter = Counter()
        scorers: Counter = Counter()
        unknown_run = 0
        if pos is not None:
            with path.open("rb") as handle:
                for dist in range(1, 13):
                    if pos + dist >= len(h.StaticPackets):
                        break
                    pk = h.StaticPackets[pos + dist]
                    if pk.IDStr != "UNKNOWN":
                        break
                    unknown_run += 1
                    ents = [e for e in h.MainIndex if e.sectionIdx == pk.index]
                    if not ents:
                        reasons["no_index_entry"] += 1
                        continue
                    if len(ents) > 1:
                        reasons["multi_section"] += 1
                    e0 = ents[0]
                    if e0.sectionL < 24:
                        reasons["too_short"] += 1
                        continue
                    handle.seek(e0.offset)
                    data = handle.read(e0.sectionL)
                    h0, _h1, h2 = struct.unpack_from("<III", data, 0)
                    scorers["scorer_%s" % (h0 if h0 < 3 else "other")] += 1
                    body = len(data) - 12
                    if dist > 9:
                        reasons["beyond_9_packet_window"] += 1
                    if h2 != 0:
                        reasons["partial_start_offset"] += 1
                    elif body % 12:
                        reasons["not_multiple_of_12"] += 1
                    elif hdr._try_parse_hypno(data) is None:
                        reasons["rejected_other"] += 1
                    else:
                        reasons["accepted"] += 1
        rec["hypno_unknown_run"] = unknown_run
        rec["hypno_packet_reasons"] = dict(reasons)
        rec["hypno_scorers"] = dict(scorers)
        for k in ("partial_start_offset", "multi_section", "beyond_9_packet_window", "rejected_other", "not_multiple_of_12"):
            f["hypno_packet_" + k] = reasons[k] > 0
        f["hypno_nonprimary_scorer_present"] = (scorers["scorer_1"] + scorers["scorer_2"] + scorers["scorer_other"]) > 0
    except Exception as exc:
        f["hypno_probe_failed"] = type(exc).__name__

    # ---- ID ----------------------------------------------------------------------------------------------
    pi = h.PatientInfo or {}
    alt = str(pi.get("altID", "") or "")
    rec["altid_shape"] = "digits10" if re.fullmatch(r"\d{10}", alt) else "empty" if not alt else "other"
    dob = pi.get("DOB")
    f["dob_sentinel_or_missing"] = bool(dob is None or getattr(dob, "year", 0) in (1899, 1970))
    f["patientinfo_missing"] = not pi
    nm = " ".join(str(pi.get(k, "") or "") for k in ("firstName", "lastName"))
    f["patient_name_non_ascii"] = any(ord(c) > 127 for c in nm)
    f["patient_field_gt_80"] = len(alt) + len(nm) + 20 > 80
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--deadline", type=int, default=120)
    ap.add_argument("--variant", default="unlabelled")
    a = ap.parse_args()
    os.umask(0o077)
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = [json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    agg: Counter = Counter()
    by_group: Counter = Counter()
    n = Counter()
    signal.signal(signal.SIGALRM, _alarm)
    t0 = time.time()
    with (a.out / "census.jsonl").open("x", encoding="utf-8") as out:
        for row in rows:
            p = Path(row["path"])
            n["manifest"] += 1
            try:
                if not p.is_file():
                    raise FileNotFoundError
                signal.alarm(a.deadline)
                rec = census_one(p)
                signal.alarm(0)
            except Deadline:
                rec = {"parse": "timeout", "flags": {}}
            except FileNotFoundError:
                rec = {"parse": "unavailable", "flags": {}}
            except Exception as exc:
                signal.alarm(0)
                rec = {"parse": "census_error:" + type(exc).__name__, "flags": {}}
            rec["id"] = row["id"]
            rec["group"] = row.get("group")
            out.write(json.dumps(rec, default=str) + "\n")
            agg["parse:" + rec["parse"]] += 1
            if rec["parse"] == "ok":
                agg["legacy"] += int(bool(rec.get("legacy")))
                agg["suffix_upper"] += int(bool(rec.get("suffix_upper")))
                for k, v in rec["flags"].items():
                    if v is True:
                        agg["flag:" + k] += 1
                        by_group[(rec["group"], k)] += 1
                if "parse_reason" in rec:
                    agg["parse_reason:" + rec["parse_reason"]] += 1
            elif rec.get("parse_reason"):
                agg["parse_reason:" + rec["parse_reason"]] += 1
    print(f"variant={a.variant} manifest_rows={n['manifest']} seconds={int(time.time() - t0)}")
    ok = agg["parse:ok"]
    print(f"denominator parsed_ok={masked(ok)} (flags below are counts over this denominator)")
    for k in sorted(agg):
        print(f"{k}\t{masked(agg[k])}")
    print("by manifest group (group, flag, count):")
    for (g, k), v in sorted(by_group.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        print(f"{g}\t{k}\t{masked(v)}")
    print(f"restricted per-recording results: {a.out}/census.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
