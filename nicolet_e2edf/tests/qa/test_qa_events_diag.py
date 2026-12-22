"""qa_events.py: independent event / hypnogram / temporal diagnostics, proven on synthetic inputs.

Clean conversions must read CONSISTENT; each known defect is reproduced (by the real converter
where it still has the defect, by a hand-built EDF otherwise) and must be detected; missing
artefacts must be UNASSESSABLE (never CONSISTENT); outputs must carry no event text.
"""

from __future__ import annotations

import json
import struct
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli, edf_writer, header as hdr
from nicolet_e2edf.nicolet.types import MainIndexEntry, NervusHeader, SegmentInfo, StaticPacket
from nicolet_e2edf.tests.qa import edf_oracle
from nicolet_e2edf.tests.qa.test_qa_events_hypno import (
    ANNOT_TYPE,
    evt_packet,
    hypno_blob,
    ole_for,
)
from nicolet_e2edf.tools import qa_events

T0 = datetime(2021, 5, 5, 8, 30, 0)
T0A = T0.replace(tzinfo=timezone.utc)
SECRET = "PATIENT_SECRET_TEXT"


# ----------------------------------------------------------------------------------------------
# fixture builder: a real byte layout (SegmentStream, Events, hypnogram packets) + parsed header
# ----------------------------------------------------------------------------------------------

class Case:
    pass


def build_case(tmp, segments, events=(), hypno=(), extra_event_bytes=b"", name="case.e"):
    """segments [(start_offset_s, duration_s)]; events [dict(off, label, text, dur)];
    hypno [bytes | list[bytes] (sections)]."""
    tmp = Path(tmp)
    blob = bytearray(b"\x00" * 64)
    static, index = [], []

    def put(section_idx, data):
        index.append(MainIndexEntry(sectionIdx=section_idx, offset=len(blob), blockL=len(data), sectionL=len(data)))
        blob.extend(data)

    seg_bytes = b""
    for off, dur in segments:
        ole, _ = ole_for(T0 + timedelta(seconds=off))
        seg_bytes += struct.pack("<ddd", ole, 0.0, float(dur)) + b"\x00" * 128
    static.append(StaticPacket(tag="s", index=1, IDStr="SegmentStream"))
    put(1, seg_bytes)
    stream = b"".join(
        evt_packet(T0 + timedelta(seconds=e["off"]), label=e.get("label", ""), text=e.get("text", ""),
                   duration=e.get("dur", 0.0), event_id=i + 1)
        for i, e in enumerate(events)
    ) + extra_event_bytes
    static.append(StaticPacket(tag="Events", index=2, IDStr="EVENTS"))
    put(2, stream)
    if hypno:
        static.append(StaticPacket(tag="x", index=3, IDStr="SLEEPSCOREINFOGUID"))
        for i, pieces in enumerate(hypno):
            sec = 10 + i
            static.append(StaticPacket(tag="u", index=sec, IDStr="UNKNOWN"))
            for piece in ([pieces] if isinstance(pieces, bytes) else pieces):
                put(sec, piece)
    path = tmp / name
    path.write_bytes(bytes(blob))
    segs = [
        SegmentInfo(dateOLE=0.0, date=T0A + timedelta(seconds=o), duration=float(d), chName=["C3"], refName=["REF"],
                    samplingRate=np.array([1.0]), scale=np.ones(1), sampleCount=np.array([int(d)]))
        for o, d in segments
    ]
    h = NervusHeader(filename=path, StaticPackets=static, MainIndex=index, Segments=segs, format="nicolet-e")
    h.matchingChannels = [1]
    h.targetSamplingRate = 1.0
    h.startDateTime = segs[0].date
    with path.open("rb") as fh:
        h.Events = hdr._read_events(fh, static, index, segs)
        h.SleepScores = hdr._read_hypnogram(fh, static, index)
    c = Case()
    c.path, c.h, c.n = path, h, int(sum(d for _, d in segments))
    c.tmp = tmp
    return c


def convert(monkeypatch, c, tag="conv"):
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **k: ({"Fs": 1.0}, c.h))
    monkeypatch.setattr(cli, "read_nervus_data",
                        lambda p, hh, channels=None, begsample=None, endsample=None: np.ones((1, c.n), dtype=np.float32))
    out = c.tmp / tag
    assert cli.main(["--in", str(c.path), "--out", str(out), "--json-sidecar"]) == 0
    return out / (c.path.stem + ".edf"), out / (c.path.stem + ".json")


def run_tool(monkeypatch, tmp, c, edf=None, js=None, extra=(), group="g", tag="diag", rows=None):
    monkeypatch.setattr(hdr, "read_nervus_header", lambda p, **k: ({}, c.h))
    row = {"id": "r0", "group": group, "path": str(c.path)}
    if edf is not None:
        row["edf"] = str(edf)
    if js is not None:
        row["json"] = str(js)
    man = Path(tmp) / (tag + ".jsonl")
    man.write_text("\n".join(json.dumps(r) for r in (rows or [row])) + "\n")
    out = Path(tmp) / (tag + "_out")
    rc = qa_events.main(["--manifest", str(man), "--out", str(out), *extra])
    recs = [json.loads(x) for x in (out / "events_diag.jsonl").read_text().splitlines()]
    return rc, recs[0], out


def verdict(rec, name):
    return rec["checks"][name]["verdict"]


def hyp_epochs(n, last_dur=30, stage=2, h0=0):
    return hypno_blob([(stage, 30, i) for i in range(1, n)] + [(stage, last_dur, n)], h0=h0)


EVS = [
    {"off": 20, "label": "Mark", "text": SECRET, "dur": 0.0},
    {"off": 45, "label": "Blink", "text": "", "dur": 2.5},
    {"off": 70, "label": "", "text": "free " + SECRET, "dur": 0.0},
]


# ----------------------------------------------------------------------------------------------
# clean conversion
# ----------------------------------------------------------------------------------------------

def test_clean_single_segment_is_consistent_everywhere(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 600)], EVS, hypno=[hyp_epochs(20)])
    edf, js = convert(monkeypatch, c)
    rc, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    assert rc == 0
    bad = {k: v for k, v in rec["checks"].items() if v["verdict"] != "CONSISTENT"}
    assert not bad, bad
    assert rec["checks"]["events.count_vs_edf"]["matched"] == 3
    assert rec["checks"]["hypno.clock"]["epochs"] == 20
    assert rec["checks"]["events.onset"]["max_abs_delta_s"] <= 0.0015
    assert not rec["flags"]


def test_tool_tal_decode_agrees_with_independent_oracle(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 600)], EVS, hypno=[hyp_epochs(20)])
    edf, _ = convert(monkeypatch, c)
    mine = qa_events.read_edf(edf, 10_000, 1 << 30)
    doc = edf_oracle.decode(edf)
    user_oracle = [(o, d, t) for o, d, t in doc.annotations if t]
    user_mine = [(t["onset"], t["dur"], [t["text"].decode()]) for t in mine["tals"]]
    assert len(user_oracle) == len(user_mine) == 23
    for a, b in zip(sorted(user_oracle, key=lambda x: x[0]), sorted(user_mine, key=lambda x: x[0])):
        assert abs(a[0] - b[0]) < 1e-9 and a[2] == b[2]
    assert len(mine["timekeepers"]) == doc.n_records_actual


# ----------------------------------------------------------------------------------------------
# gaps: events vs hypnogram clock
# ----------------------------------------------------------------------------------------------

GAP_SEGS = [(0, 100), (150, 100)]
GAP_EVS = [{"off": 180, "label": "Mark", "text": "g", "dur": 0.0}, {"off": 30, "label": "Early", "text": "", "dur": 0.0}]


def test_gap_hypnogram_clock_needs_vendor_reference_and_events_are_consistent(monkeypatch, tmp_path):
    c = build_case(tmp_path, GAP_SEGS, GAP_EVS, hypno=[hypno_blob([(2, 30, i) for i in range(1, 8)])])
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    assert verdict(rec, "events.onset") == "CONSISTENT"           # converter applies the gap to events
    assert verdict(rec, "time.edf_duration") == "CONSISTENT"
    assert rec["checks"]["time.edf_duration"]["edf_axis"] == "gap_removed"
    clk = rec["checks"]["hypno.clock"]
    assert clk["verdict"] == "UNASSESSABLE" and clk["kind"] == "needs_vendor_reference"
    assert clk["frac_match_recorded_time_clock"] == 1.0 and clk["frac_match_gap_adjusted_wall_clock"] < 1.0
    assert rec["flags"]["hypno_gap_not_applied"] and rec["metrics"]["gap_total_s"] == 50.0


def test_gap_hypnogram_clock_decided_by_vendor_option(monkeypatch, tmp_path):
    c = build_case(tmp_path, GAP_SEGS, GAP_EVS, hypno=[hypno_blob([(2, 30, i) for i in range(1, 8)])])
    edf, js = convert(monkeypatch, c)
    _, wall, _ = run_tool(monkeypatch, tmp_path, c, edf, js, extra=["--hypno-index-clock", "wall"], tag="w")
    _, data, _ = run_tool(monkeypatch, tmp_path, c, edf, js, extra=["--hypno-index-clock", "data"], tag="d")
    assert verdict(wall, "hypno.clock") == "MISMATCH"
    assert verdict(data, "hypno.clock") == "CONSISTENT"


def test_events_gap_not_applied_detected(monkeypatch, tmp_path):
    c = build_case(tmp_path, GAP_SEGS, GAP_EVS)
    # EDF with the raw (wall clock) onsets: what the converter would write if the gap were not applied
    raw = [replace(e, user="") for e in c.h.Events]
    edf = tmp_path / "nogap.edf"
    edf_writer.write_edf(edf, np.zeros((200, 1), np.float32), 1.0, ["C3"], None, recording_start=c.h.startDateTime,
                         annotations=raw)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf)
    assert verdict(rec, "events.onset") == "MISMATCH"
    d = rec["checks"]["events.onset"]
    assert d["max_abs_delta_s"] == pytest.approx(50.0, abs=0.01)
    assert d["edf_onset_equals_wall_clock_not_gap_adjusted"] == 1
    assert rec["flags"]["events_gap_not_applied"]
    assert verdict(rec, "json.vs_edf") == "UNASSESSABLE" and rec["checks"]["json.vs_edf"]["reason"] == "no_json"


# ----------------------------------------------------------------------------------------------
# hypnogram defects
# ----------------------------------------------------------------------------------------------

def test_hypno1_990_vs_2970_clock_detected_with_ratio(monkeypatch, tmp_path):
    blob = hypno_blob([(2, 30, i) for i in range(1, 100)] + [(2, 10, 100)])
    c = build_case(tmp_path, [(0, 2980)], hypno=[blob])
    corrected = cli._sleep_stage_events

    def historical(scores, start):
        events = corrected(scores, start)
        events[-1].date = start + timedelta(seconds=990)
        return events

    monkeypatch.setattr(cli, "_sleep_stage_events", historical)
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js, extra=("--attribute-extras",))
    clk = rec["checks"]["hypno.clock"]
    assert clk["verdict"] == "MISMATCH"
    assert clk["expected_over_emitted_onset_ratio_max"] == pytest.approx(3.0)
    assert clk["edf_onset_collisions"] == 1 and clk["unmatched_epochs"] == 1
    assert rec["flags"]["hypno_clock_ratio_mismatch"]
    assert verdict(rec, "hypno.partial_epoch") == "MISMATCH"
    assert rec["checks"]["hypno.partial_epoch"]["present_on_fixed_grid"] is False

    assert clk["epochs_matching_pinned_duration_times_index"] == clk["epochs"]


def test_scorer_ignored_and_secondary_exported(monkeypatch, tmp_path):
    first = hypno_blob([(1, 30, i) for i in range(1, 13)], h0=1)   # secondary scorer first
    second = hypno_blob([(2, 30, i) for i in range(1, 13)], h0=0)  # primary scorer second
    c = build_case(tmp_path, [(0, 400)], hypno=[first, second])
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    sc = rec["checks"]["hypno.scorer"]
    assert sc["verdict"] == "MISMATCH" and sc["chosen_scorer"] == 1 and sc["scorers_available"] == [0, 1]
    assert sc["unexported_scorers"] == 1
    assert verdict(rec, "hypno.clock") == "MISMATCH"                      # N1 stages where primary scored N2
    assert rec["checks"]["hypno.clock"]["stage_class_mismatch_on_matched"] == 12
    assert rec["flags"]["hypno_multiple_scorers"] and rec["flags"]["hypno_scorer_not_lowest_index"]


def test_two_scorers_with_primary_exported_is_vendor_question_not_zero(monkeypatch, tmp_path):
    a = hypno_blob([(2, 30, i) for i in range(1, 13)], h0=0)
    b = hypno_blob([(1, 30, i) for i in range(1, 13)], h0=1)
    c = build_case(tmp_path, [(0, 400)], hypno=[a, b])
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    sc = rec["checks"]["hypno.scorer"]
    assert sc["verdict"] == "UNASSESSABLE" and sc["kind"] == "needs_vendor_reference" and sc["unexported_scorers"] == 1


def test_first_section_only_truncation_detected(monkeypatch, tmp_path):
    blob = hypno_blob([(2, 30, i) for i in range(1, 21)])
    cut = 12 + 12 * 10
    c = build_case(tmp_path, [(0, 700)], hypno=[[blob[:cut], blob[cut:]]])
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    fs = rec["checks"]["hypno.first_section_only"]
    assert fs["verdict"] == "MISMATCH" and fs["records_lost"] == 10 and fs["truncated_packets"] == 1
    ec = rec["checks"]["hypno.epoch_count_edf"]
    assert ec["verdict"] == "MISMATCH" and ec["raw_epochs"] == 20 and ec["edf_stage_annotations"] == 10
    assert "first_section_only" in ec["causes"]
    assert rec["flags"]["hypno_first_section_only"]
    assert verdict(rec, "json.hypnogram") == "CONSISTENT"   # the sidecar is truncated identically to the EDF


def test_partial_last_epoch_dropped_in_edf_detected(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 400)], hypno=[hyp_epochs(12, last_dur=10)])
    stage = cli._sleep_stage_events(c.h.SleepScores, c.h.startDateTime)
    assert len(stage) == 12 and stage[-1].duration == 10.0
    edf = tmp_path / "dropped.edf"
    edf_writer.write_edf(edf, np.zeros((400, 1), np.float32), 1.0, ["C3"], None, recording_start=c.h.startDateTime,
                         annotations=stage[:-1])
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf)
    ec = rec["checks"]["hypno.epoch_count_edf"]
    assert ec["verdict"] == "MISMATCH" and ec["raw_epochs"] == 12 and ec["edf_stage_annotations"] == 11
    assert "partial_epoch_dropped" in ec["causes"]
    assert verdict(rec, "hypno.partial_epoch") == "MISMATCH"
    assert rec["flags"]["hypno_partial_epoch_missing_or_misplaced"]


def test_partial_start_offset_and_window_beyond_nine_are_reported(monkeypatch, tmp_path):
    partial = hypno_blob([(2, 30, i) for i in range(5, 17)], h2=4)
    c = build_case(tmp_path, [(0, 600)], hypno=[partial])
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    pk = rec["checks"]["hypno.packets"]
    assert pk["verdict"] == "MISMATCH" and pk["partial_start_offset"] == 1 and pk["converter_exported_sets"] == 0
    assert rec["flags"]["hypno_absent_in_edf"]
    assert verdict(rec, "hypno.epoch_count_edf") == "MISMATCH"


def test_unscored_recording_has_no_hypnogram_findings(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], EVS)
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    for n in ("hypno.packets", "hypno.scorer", "hypno.first_section_only", "hypno.epoch_count_edf",
              "hypno.partial_epoch", "hypno.clock"):
        assert verdict(rec, n) == "UNASSESSABLE"          # absence of a hypnogram is never reported as consistent
        assert "no_hypnogram_in_source" in rec["checks"][n]["reason"]


# ----------------------------------------------------------------------------------------------
# event defects
# ----------------------------------------------------------------------------------------------

def test_dedup_collapses_exact_duplicates_and_distinct_payload(monkeypatch, tmp_path):
    evs = [
        {"off": 40, "label": "Mark", "text": "same", "dur": 0.0},
        {"off": 40, "label": "Mark", "text": "same", "dur": 0.0},      # exact duplicate
        {"off": 90, "label": "Mark", "text": "alpha", "dur": 0.0},
        {"off": 90, "label": "Mark", "text": "beta", "dur": 3.0},      # distinct payload, same dedup key
    ]
    c = build_case(tmp_path, [(0, 300)], evs)
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    d = rec["checks"]["events.duplicates"]
    assert d["verdict"] == "MISMATCH" and d["collapsed_exact_duplicates"] == 1 and d["collapsed_distinct_payload"] == 1
    cc = rec["checks"]["events.count_vs_edf"]
    assert cc["verdict"] == "MISMATCH" and cc["missing"]["dedup_collapsed"] == 2 and cc["raw_events"] == 4
    assert rec["flags"]["duplicates_collapsed"] and rec["flags"]["distinct_events_collapsed_by_dedup_key"]


def test_negative_clamp_and_post_end_events(monkeypatch, tmp_path):
    evs = [
        {"off": -5, "label": "Early", "text": "", "dur": 0.0},        # before the first sample
        {"off": 60, "label": "Fine", "text": "", "dur": 0.0},
        {"off": 340, "label": "Late", "text": "", "dur": 0.0},        # after the 300 s recording
    ]
    c = build_case(tmp_path, [(0, 300)], evs)
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    assert verdict(rec, "events.negative_clamp") == "MISMATCH" and rec["checks"]["events.negative_clamp"]["clamped_to_zero"] == 1
    rg = rec["checks"]["events.range"]
    assert rg["verdict"] == "MISMATCH" and rg["before_start"] == 1 and rg["after_end"] == 1
    assert rec["flags"]["negative_onset_clamped_to_zero"] and rec["flags"]["events_after_recording_end"]
    ax = rec["checks"]["time.annotation_axis"]
    assert ax["verdict"] == "MISMATCH" and ax["annotations_outside_own_record"] >= 1
    assert rec["flags"]["tal_outside_own_record_window"]


def test_event_in_removed_gap_flagged(monkeypatch, tmp_path):
    c = build_case(tmp_path, GAP_SEGS, [{"off": 120, "label": "InGap", "text": "", "dur": 0.0}])
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    assert rec["checks"]["events.range"]["in_removed_gap"] == 1 and rec["flags"]["events_inside_removed_gap"]


def test_duration_error_and_missing_and_extra_events_detected(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], EVS)
    items = [replace(e) for e in c.h.Events]
    items[1] = replace(items[1], duration=9.0)                       # wrong duration
    items.pop(0)                                                     # lost event
    items.append(replace(items[0], date=items[0].date + timedelta(seconds=10), label="Phantom"))  # extra event
    edf = tmp_path / "tampered.edf"
    edf_writer.write_edf(edf, np.zeros((300, 1), np.float32), 1.0, ["C3"], None, recording_start=c.h.startDateTime,
                         annotations=items)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf)
    cc = rec["checks"]["events.count_vs_edf"]
    assert cc["verdict"] == "MISMATCH" and cc["extra_in_edf"] == 1 and cc["missing"]["unexplained_missing"] == 1
    assert verdict(rec, "events.duration") == "MISMATCH" and rec["checks"]["events.duration"]["matched_with_duration_error"] == 1
    assert rec["flags"]["edf_events_missing_unexplained"] and rec["flags"]["edf_events_extra"]


def test_control_chars_in_edf_tal_detected(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], [{"off": 20, "label": "MarkAAAA", "text": "", "dur": 0.0}])
    edf, js = convert(monkeypatch, c)
    raw = bytearray(edf.read_bytes())
    k = raw.index(b"MarkAAAA")
    raw[k + 4] = 0x01
    edf.write_bytes(bytes(raw))
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    assert rec["checks"]["events.edf_text_control_chars"]["annotations_with_control_bytes"] == 1
    assert rec["flags"]["tal_text_control_chars"]


def test_nul_inside_tal_text_is_reported_as_control_byte_not_dropped_silently(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], [{"off": 20, "label": "MarkAAAA", "text": "", "dur": 0.0}])
    edf, _ = convert(monkeypatch, c)
    raw = bytearray(edf.read_bytes())
    k = raw.index(b"MarkAAAA")
    raw[k + 4] = 0x00      # NUL inside the text truncates the TAL
    edf.write_bytes(bytes(raw))
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf)
    assert rec["checks"]["events.edf_text_control_chars"]["annotations_with_control_bytes"] == 1
    assert rec["checks"]["events.count_vs_edf"]["verdict"] == "MISMATCH"   # the corrupted event no longer pairs


def test_undated_events_reported(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], EVS)
    blob = bytearray(c.path.read_bytes())
    stream_entry = next(e for e in c.h.MainIndex if e.sectionIdx == 2)
    struct.pack_into("<d", blob, stream_entry.offset + 32, 0.0)     # first packet: OLE date 0
    c.path.write_bytes(bytes(blob))
    c.h.Events = hdr._read_events(c.path.open("rb"), c.h.StaticPackets, c.h.MainIndex, c.h.Segments)
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    assert rec["checks"]["events.undated"]["verdict"] == "MISMATCH" and rec["checks"]["events.undated"]["undated"] == 1
    assert rec["flags"]["events_undated"]


def test_raw_stream_has_signature_the_parser_never_returns(monkeypatch, tmp_path):
    junk = qa_events.EVT_GUID + struct.pack("<Q", 5) + b"\x00" * 40      # signature with an impossible length
    c = build_case(tmp_path, [(0, 300)], EVS, extra_event_bytes=junk)
    edf, js = convert(monkeypatch, c)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    r = rec["checks"]["events.raw_vs_parser"]
    assert r["verdict"] == "MISMATCH" and r["guid_signatures_in_stream"] == 4 and r["raw_packets"] == 3
    assert rec["flags"]["events_signature_count_exceeds_packets"]


# ----------------------------------------------------------------------------------------------
# temporal / geometry
# ----------------------------------------------------------------------------------------------

def test_start_time_delta_and_wrong_year(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], EVS)
    edf = tmp_path / "shifted.edf"
    edf_writer.write_edf(edf, np.zeros((300, 1), np.float32), 1.0, ["C3"], None,
                         recording_start=c.h.startDateTime + timedelta(hours=1), annotations=[])
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf)
    t = rec["checks"]["time.start"]
    assert t["verdict"] == "MISMATCH" and t["delta_s"] == 3600.0 and rec["flags"]["start_delta_nonzero"]


def test_year_outside_edf_two_digit_window_flagged(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], [])
    old = datetime(1975, 3, 1, 10, 0, 0, tzinfo=timezone.utc)
    c.h.startDateTime = old
    edf = tmp_path / "old.edf"
    edf_writer.write_edf(edf, np.zeros((300, 1), np.float32), 1.0, ["C3"], None, recording_start=old, annotations=[])
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf)
    assert verdict(rec, "time.start") == "MISMATCH" and rec["flags"]["start_year_wrap_or_clip"]


def test_edf_duration_vs_source_records(monkeypatch, tmp_path):
    c = build_case(tmp_path, GAP_SEGS, [])
    edf = tmp_path / "wall.edf"        # gap kept (250 s) instead of removed (200 s)
    edf_writer.write_edf(edf, np.zeros((250, 1), np.float32), 1.0, ["C3"], None, recording_start=c.h.startDateTime, annotations=[])
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf)
    d = rec["checks"]["time.edf_duration"]
    assert d["verdict"] == "MISMATCH" and d["edf_axis"] == "gap_kept"


def test_segment_stream_second_section_not_seen_by_parser(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 100), (150, 100)], [])
    # split the SegmentStream across two sections; the parser reads only the first
    entry = next(e for e in c.h.MainIndex if e.sectionIdx == 1)
    assert entry.sectionL == 304
    c.h.MainIndex = [e for e in c.h.MainIndex if e.sectionIdx != 1] + [
        MainIndexEntry(sectionIdx=1, offset=entry.offset, blockL=152, sectionL=152),
        MainIndexEntry(sectionIdx=1, offset=entry.offset + 152, blockL=152, sectionL=152),
    ]
    c.h.Segments = c.h.Segments[:1]
    _, rec, _ = run_tool(monkeypatch, tmp_path, c)
    s = rec["checks"]["seg.raw_crosscheck"]
    assert s["verdict"] == "MISMATCH" and s["raw_segments"] == 2 and s["parser_segments"] == 1
    assert rec["flags"]["seg_multi_section_truncated"]


def test_json_tampering_detected(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 600)], EVS, hypno=[hyp_epochs(20)])
    edf, js = convert(monkeypatch, c)
    doc = json.loads(js.read_text())
    doc["annotations"][0]["onset_seconds"] += 7
    doc["start_time"] = (datetime.fromisoformat(doc["start_time"]) + timedelta(hours=2)).isoformat()
    js.write_text(json.dumps(doc))
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    j = rec["checks"]["json.vs_edf"]
    assert j["verdict"] == "MISMATCH" and j["json_onsets_not_in_edf"] == 1 and j["start_delta_vs_source_s"] == 7200.0
    assert rec["flags"]["json_edf_onset_mismatch"] and rec["flags"]["json_start_mismatch"]


def test_json_schema_unrecognised_is_unassessable_not_zero(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], EVS)
    edf, js = convert(monkeypatch, c)
    js.write_text(json.dumps({"foo": 1}))
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf, js)
    assert verdict(rec, "json.schema") == "MISMATCH"
    assert rec["checks"]["json.vs_edf"]["reason"] == "json_schema_unrecognised"


# ----------------------------------------------------------------------------------------------
# absent artefacts, privacy, permissions, bounds
# ----------------------------------------------------------------------------------------------

def test_missing_artefacts_are_unassessable_never_consistent(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], EVS, hypno=[hyp_epochs(10)])
    _, none_rec, _ = run_tool(monkeypatch, tmp_path, c, tag="none")
    _, gone_rec, _ = run_tool(monkeypatch, tmp_path, c, edf=tmp_path / "nope.edf", js=tmp_path / "nope.json", tag="gone")
    garbage = tmp_path / "bad.edf"
    garbage.write_bytes(b"not an edf")
    _, bad_rec, _ = run_tool(monkeypatch, tmp_path, c, edf=garbage, tag="garb")
    edf_checks = ("time.start", "time.edf_duration", "time.annotation_axis", "events.count_vs_edf", "events.duplicates",
                  "events.onset", "events.duration", "events.edf_text_control_chars", "hypno.epoch_count_edf",
                  "hypno.partial_epoch", "hypno.clock", "json.schema", "json.vs_edf", "json.hypnogram")
    for rec, reason, jreason in ((none_rec, "no_edf", "no_json"), (gone_rec, "edf_missing", "json_missing")):
        for n in edf_checks:
            chk = rec["checks"][n]
            assert chk["verdict"] == "UNASSESSABLE", (n, chk)
            assert chk["reason"] in (reason, jreason), (n, chk)
    for n in ("time.start", "events.onset", "hypno.clock"):
        assert bad_rec["checks"][n]["verdict"] == "UNASSESSABLE" and bad_rec["checks"][n]["reason"].startswith("edf_unreadable")
    assert not none_rec["flags"].get("edf_events_missing_unexplained")


def test_edf_without_annotation_signal_is_flagged_when_source_has_events(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], EVS)
    edf = tmp_path / "plain.edf"
    edf_writer.write_edf(edf, np.zeros((300, 1), np.float32), 1.0, ["C3"], None, recording_start=c.h.startDateTime)
    _, rec, _ = run_tool(monkeypatch, tmp_path, c, edf)
    assert rec["checks"]["events.count_vs_edf"]["reason"] == "no_annotation_signal"
    assert rec["flags"]["edf_has_no_annotation_signal_but_source_has_events"]


def test_edf_map_supplies_sidecars_and_stdout_is_masked_and_text_free(monkeypatch, tmp_path, capsys):
    c = build_case(tmp_path, [(0, 600)], EVS, hypno=[hyp_epochs(20)])
    edf, js = convert(monkeypatch, c)
    monkeypatch.setattr(hdr, "read_nervus_header", lambda p, **k: ({}, c.h))
    man = tmp_path / "m.jsonl"
    man.write_text(json.dumps({"id": "r0", "group": "affected", "path": str(c.path)}) + "\n")
    emap = tmp_path / "map.jsonl"
    emap.write_text(json.dumps({"id": "r0", "edf": str(edf), "json": str(js)}) + "\n")
    out = tmp_path / "o"
    assert qa_events.main(["--manifest", str(man), "--out", str(out), "--edf-map", str(emap)]) == 0
    text = capsys.readouterr().out
    assert "check:events.onset:CONSISTENT\t<5" in text            # count of 1 is masked
    assert str(tmp_path) not in text.replace(str(out), "")
    assert SECRET not in text and "Mark" not in text
    jl = out / "events_diag.jsonl"
    body = jl.read_text()
    assert SECRET not in body and "Blink" not in body and "Mark" not in body
    assert (out.stat().st_mode & 0o777) == 0o700 and (jl.stat().st_mode & 0o777) == 0o600
    assert json.loads(body)["checks"]["json.vs_edf"]["verdict"] == "CONSISTENT"


def test_output_directory_must_be_new(monkeypatch, tmp_path):
    c = build_case(tmp_path, [(0, 300)], EVS)
    monkeypatch.setattr(hdr, "read_nervus_header", lambda p, **k: ({}, c.h))
    man = tmp_path / "m.jsonl"
    man.write_text(json.dumps({"id": "r0", "group": "g", "path": str(c.path)}) + "\n")
    (tmp_path / "exists").mkdir()
    with pytest.raises(FileExistsError):
        qa_events.main(["--manifest", str(man), "--out", str(tmp_path / "exists")])


def test_output_cap_fails_closed(monkeypatch, tmp_path, capsys):
    c = build_case(tmp_path, [(0, 300)], EVS)
    monkeypatch.setattr(hdr, "read_nervus_header", lambda p, **k: ({}, c.h))
    man = tmp_path / "m.jsonl"
    rows = [{"id": "r%d" % i, "group": "g", "path": str(c.path)} for i in range(3)]
    man.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rc = qa_events.main(["--manifest", str(man), "--out", str(tmp_path / "cap"), "--max-out-bytes", "10"])
    cap = capsys.readouterr()
    assert rc == 3 and "FAIL-CLOSED" in cap.err and "not_processed_output_cap\t<5" in cap.out


def test_unreadable_source_and_unavailable_path_are_recorded_not_skipped(monkeypatch, tmp_path):
    def boom(p, **k):
        raise IndexError("boolean index did not match")
    monkeypatch.setattr(hdr, "read_nervus_header", boom)
    p = tmp_path / "bad.e"
    p.write_bytes(b"x")
    man = tmp_path / "m.jsonl"
    man.write_text(json.dumps({"id": "a", "group": "g", "path": str(p)}) + "\n" +
                   json.dumps({"id": "b", "group": "g", "path": str(tmp_path / "gone.e")}) + "\n")
    out = tmp_path / "o"
    assert qa_events.main(["--manifest", str(man), "--out", str(out)]) == 0
    recs = [json.loads(x) for x in (out / "events_diag.jsonl").read_text().splitlines()]
    assert [r["parse"] for r in recs] == ["fail:IndexError", "unavailable"]


def test_edf_read_is_bounded_by_record_cap(tmp_path):
    edf = tmp_path / "long.edf"
    ev = [hdr_ev for hdr_ev in []]
    edf_writer.write_edf(edf, np.zeros((500, 1), np.float32), 1.0, ["C3"], None, recording_start=T0A, annotations=ev)
    out = qa_events.read_edf(edf, max_records=50, max_read=1 << 30)
    assert out["truncated"] is True and len(out["timekeepers"]) == 50


def test_missing_event_cannot_steal_reordered_exact_tal():
    from nicolet_e2edf.tools.qa_events import pair_events

    expected = [
        {"i": 0, "key": "same", "adj_on": 10.0, "dur": 4.0, "survives": True},
        {"i": 1, "key": "same", "adj_on": 11.0, "dur": 1.0, "survives": True},
        {"i": 2, "key": "same", "adj_on": 13.0, "dur": 2.0, "survives": True},
    ]
    observed = [{"onset": 13.0, "dur": 2.0}, {"onset": 11.0, "dur": 1.0}]
    assert pair_events(expected, observed, {"same": [1, 0]}, 5.0) == {1: 1, 2: 0}


def test_unmatched_tal_normalized_text_requires_unique_timestamp_and_duration():
    tal = {"normalized": "clinical marker", "onset": 90.0, "dur": 1.0, "unmatched_peers": []}
    source = {"i": 1, "t": 120.0, "on": 90.0, "adj_on": 90.0, "dur": 1.0,
              "cat": "in_segment", "type_cls": "other", "survives": True, "vendor_survives": True,
              "source_text": {qa_events.text_signature(" Clinical  MARKER\x00 ")}}
    classify = qa_events.attribute_unmatched
    assert classify(tal, [source], 0)["status"] == "normalized_source_text_and_time"
    assert classify(tal, [dict(source, source_text={"unrelated"})], 0)["status"] == "timing_only"
    assert classify(dict(tal, dur=2), [source], 0)["status"] == "no_source_candidate"
    assert classify(tal, [source, dict(source, i=2)], 0)["status"] == "ambiguous_normalized_match"
    assert classify(dict(tal, unmatched_peers=[tal, tal]), [source], 0)["status"] == "ambiguous_repeated_tal"
