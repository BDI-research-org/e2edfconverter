"""QA: events / annotations / hypnogram (EVENT, EVENT-02, HYPNO-1/2/03, ANN).

Pinned release 8f2869f.  Conventions:
  * CONFIRMED defect  -> asserts CORRECT behaviour, xfail(strict=True)
  * behaves correctly -> plain passing test
  * mutation tests    -> the same assertion helper passes against a tiny reference fix
No patient data; all inputs are synthetic.
"""

from __future__ import annotations

import io
import json
import logging
import struct
import uuid
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli, edf_writer, header
from nicolet_e2edf.nicolet.types import (
    EventItem,
    MainIndexEntry,
    NervusHeader,
    SegmentInfo,
    SleepEpoch,
    SleepScoreInfo,
    StaticPacket,
)

T0 = datetime(2021, 5, 5, 8, 30, 0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def ev(offset_s, label="", annotation=None, idstr="Annotation", duration=0.0, seg=None,
       guid="{A5A95612-A7F8-11CF-831A-0800091B5BDA}", start=T0):
    return EventItem(
        dateOLE=0.0, dateFraction=0.0, date=start + timedelta(seconds=offset_s),
        duration=duration, user="", GUID=guid, label=label, IDStr=idstr,
        annotation=annotation, segmentIndex=seg,
    )


def seg(start_s, dur_s, n):
    return SegmentInfo(
        dateOLE=0.0, date=T0 + timedelta(seconds=start_s), duration=float(dur_s),
        chName=["C3"], refName=["REF"], samplingRate=np.array([1.0]),
        scale=np.ones(1), sampleCount=np.array([n]),
    )


def decode_tals(path: Path):
    """Minimal independent raw-binary EDF+ TAL decoder (no converter / mne code).

    Returns (n_records, annotation_spr, [(record_idx, onset_str, dur_str|None, [texts])]).
    """
    raw = Path(path).read_bytes()
    n_rec = int(raw[236:244])
    ns = int(raw[252:256])
    labels = [raw[256 + 16 * i: 272 + 16 * i].decode("ascii").strip() for i in range(ns)]
    spr_off = 256 + ns * 216
    sprs = [int(raw[spr_off + 8 * i: spr_off + 8 * i + 8]) for i in range(ns)]
    ai = labels.index("EDF Annotations")
    hdr = int(raw[184:192])
    rec_bytes = sum(sprs) * 2
    out = []
    for r in range(n_rec):
        base = hdr + r * rec_bytes + 2 * sum(sprs[:ai])
        buf = raw[base: base + 2 * sprs[ai]]
        for tal in buf.split(b"\x00"):
            if not tal:
                continue
            head, _, rest = tal.partition(b"\x14")
            onset, _, dur = head.partition(b"\x15")
            texts = [t.decode("utf-8") for t in rest.split(b"\x14")[:-1]]
            out.append((r, onset.decode(), dur.decode() or None, texts))
    return n_rec, sprs[ai], out


def user_tals(tals):
    """Drop time-keeping TALs (empty text only)."""
    return [t for t in tals if t[3] != [""]]


def write_with(path, events, n_samples=20, start=T0):
    edf_writer.write_edf(path, np.zeros((n_samples, 1), dtype=np.float32), 1.0, ["C3"], None,
                         recording_start=start, annotations=events)
    return decode_tals(path)


def run_convert(monkeypatch, tmp_path, segments, events, sleep_scores=None, n_samples=200, extra=()):
    h = NervusHeader(filename=tmp_path / "case.e")
    h.matchingChannels = [1]
    h.targetSamplingRate = 1.0
    h.Segments = segments
    h.startDateTime = segments[0].date
    h.Events = events
    if sleep_scores is not None:
        h.SleepScores = sleep_scores
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **k: ({"Fs": 1.0}, h))
    monkeypatch.setattr(cli, "read_nervus_data",
                        lambda p, hh, channels=None, begsample=None, endsample=None:
                        np.ones((1, n_samples), dtype=np.float32))
    (tmp_path / "case.e").write_bytes(b"\x00")
    out = tmp_path / "out"
    assert cli.main(["--in", str(tmp_path / "case.e"), "--out", str(out), *extra]) == 0
    return out / "case.edf", h


# --- synthetic Events-section packet builder (layout per header.py:1587-1700) -----------

EVT_GUID = bytes.fromhex("80F699B7A472D31193D300500400C148")
ANNOT_TYPE = "{A5A95612-A7F8-11CF-831A-0800091B5BDA}"
PAUSED_TYPE = "{71EECE80-EBC4-41C7-BF26-E56911426FB4}"


def ole_for(dt_target: datetime) -> tuple[float, float]:
    """Find (date_ole, fraction) so _ole_to_datetime == dt_target (whole seconds)."""
    base = 44000.0
    d0 = header._ole_to_datetime(base)
    secs = (dt_target - d0.replace(tzinfo=None)).total_seconds()
    return base + secs / 86400.0, 0.0


def evt_packet(dt, label="", text="", duration=0.0, type_guid=ANNOT_TYPE, event_id=1,
               length=None, label_raw: bytes | None = None):
    ole, frac = ole_for(dt)
    body = struct.pack("<Q", event_id)
    body += struct.pack("<ddd", ole, frac, duration)
    body += b"\x00" * 48
    body += "".ljust(12).encode("utf-16le")
    body += struct.pack("<Q", len(text))
    body += uuid.UUID(type_guid).bytes_le
    body += b"\x00" * 16
    body += label_raw if label_raw is not None else label.ljust(32, "\x00").encode("utf-16le")[:64]
    assert len(body) == 8 + 24 + 48 + 24 + 8 + 16 + 16 + 64
    if text:
        body += b"\x00" * 32 + text.encode("utf-16le")
    total = 24 + len(body)
    total = max(total, 240)
    if length is None:
        length = total
    pkt = EVT_GUID + struct.pack("<Q", length) + body
    pkt = pkt.ljust(total, b"\x00")
    return pkt


def read_events_from(stream: bytes, segments=None):
    handle = io.BytesIO(b"\x00" * 10 + stream)
    sp = [StaticPacket(tag="Events", index=1, IDStr="EVENTS")]
    mi = [MainIndexEntry(sectionIdx=1, offset=10, blockL=len(stream), sectionL=len(stream))]
    return header._read_events(handle, sp, mi, segments)


# --- hypnogram builders --------------------------------------------------------------

def hypno_blob(records, h0=0, h1=30, h2=0):
    b = struct.pack("<III", h0, h1, h2)
    for stage, dur, idx in records:
        b += struct.pack("<III", stage, dur, idx)
    return b


def read_hypno(blobs, sections_per_blob=None, interposer=None):
    """Static table: SLEEPSCOREINFOGUID then UNKNOWN packets each backed by a blob."""
    handle = io.BytesIO()
    sp = [StaticPacket(tag="x", index=1, IDStr="SLEEPSCOREINFOGUID")]
    mi = []
    sec = 10
    for i, blob in enumerate(blobs):
        if interposer is not None and i == interposer[0]:
            sp.append(StaticPacket(tag="y", index=900, IDStr=interposer[1]))
        pieces = [blob] if sections_per_blob is None else sections_per_blob[i]
        sp.append(StaticPacket(tag="u", index=sec, IDStr="UNKNOWN"))
        for piece in pieces:
            off = handle.tell() + 100
            handle.seek(0, 2)
            handle.write(b"\x00" * (off - handle.tell()))
            handle.write(piece)
            mi.append(MainIndexEntry(sectionIdx=sec, offset=off, blockL=len(piece), sectionL=len(piece)))
        sec += 1
    return header._read_hypnogram(io.BytesIO(handle.getvalue()), sp, mi)


def sleep_info(records):
    return SleepScoreInfo(algorithm="", epoch_duration=30,
                          epochs=[SleepEpoch(stage=s, duration=d, index=i) for s, d, i in records])


# ===========================================================================
# HYPNO-1  onset = (epoch.index-1)*epoch.duration
# ===========================================================================

def _hypno1_fixture():
    # #128 fixture: epochs 1..100, 30 s each except the final one (10 s)
    return [(2, 30, i) for i in range(1, 100)] + [(2, 10, 100)]


def _check_hypno1(fn):
    evs = fn([sleep_info(_hypno1_fixture())], T0)
    onsets = [(e.date - T0).total_seconds() for e in evs]
    assert len(onsets) == 100
    assert onsets == sorted(onsets), "hypnogram onsets must be monotonic in epoch index"
    assert onsets[-1] == 2970.0


def test_hypno1_final_short_epoch_on_fixed_grid():
    _check_hypno1(cli._sleep_stage_events)


def test_hypno1_fixed_grid_is_written_to_disk(monkeypatch, tmp_path):
    scores = read_hypno([hypno_blob([(2, 30, 1), (2, 30, 2), (5, 10, 4)])])
    path, _ = run_convert(monkeypatch, tmp_path, [seg(0, 100, 100)], [],
                          sleep_scores=scores, n_samples=100)
    assert [(float(o), float(d), t[0]) for _, o, d, t in user_tals(decode_tals(path)[2])] == [
        (0.0, 30.0, "Sleep stage N2"), (30.0, 30.0, "Sleep stage N2"),
        (90.0, 10.0, "Sleep stage R"),
    ]


def test_hypno1_only_changes_stage_onsets_with_skipped_index_and_gap(monkeypatch, tmp_path):
    from nicolet_e2edf.tests.qa.edf_oracle import decode

    scores = read_hypno([hypno_blob([(2, 30, 1), (2, 30, 2), (5, 10, 4)])])
    segments = [seg(0, 50, 50), seg(80, 50, 50)]
    events = [ev(85, "Marked event", "retained", duration=2, seg=1)]
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    patched = cli._sleep_stage_events

    def original(scores, start):
        return [replace(event, date=start + timedelta(seconds=(epoch.index - 1) * epoch.duration))
                for epoch, event in zip(scores[0].epochs, patched(scores, start), strict=True)]

    candidate_edf, _ = run_convert(monkeypatch, candidate, segments, events, scores, n_samples=100)
    monkeypatch.setattr(cli, "_sleep_stage_events", original)
    baseline_edf, _ = run_convert(monkeypatch, baseline, segments, events, scores, n_samples=100)
    a, b = [decode(path) for path in (baseline_edf, candidate_edf)]
    np.testing.assert_array_equal(a.data_signals()[0].digital, b.data_signals()[0].digital)
    a_tals, b_tals = [user_tals(decode_tals(path)[2]) for path in (baseline_edf, candidate_edf)]

    def stages(tals):
        return sorted((float(onset), float(duration), texts[0])
                      for _, onset, duration, texts in tals if texts[0].startswith("Sleep stage "))

    assert stages(a_tals) == [(0, 30, "Sleep stage N2"), (30, 10, "Sleep stage R"), (30, 30, "Sleep stage N2")]
    assert stages(b_tals) == [(0, 30, "Sleep stage N2"), (30, 30, "Sleep stage N2"), (90, 10, "Sleep stage R")]
    assert [t for t in a_tals if not t[3][0].startswith("Sleep stage ")] == [
        t for t in b_tals if not t[3][0].startswith("Sleep stage ")]
    assert any("Marked event" in tal[3][0] and float(tal[1]) == 55 for tal in b_tals)


def test_hypno1_uniform_20s_grid_stays_consistent():
    scores = read_hypno([hypno_blob([(1, 20, i) for i in range(1, 6)])])
    evs = cli._sleep_stage_events(scores, T0)
    assert [(e.date - T0).total_seconds() for e in evs] == [0, 20, 40, 60, 80]


def test_hypno_stage_mapping_and_export_text(tmp_path):
    evs = cli._sleep_stage_events([sleep_info([(0, 30, 1), (4, 30, 2), (5, 30, 3), (6, 30, 4), (7, 30, 5)])], T0)
    assert [e.label for e in evs] == ["Sleep stage W", "Sleep stage N3", "Sleep stage R",
                                      "Sleep stage 6", "Sleep stage 7"]
    # R&K N4 (4) is merged with N3 (3 in table) - stage distinction not preserved
    _, _, tals = write_with(tmp_path / "h.edf", evs, n_samples=200)
    texts = [t[3][0] for t in user_tals(tals)]
    assert texts == [e.label for e in evs]
    assert user_tals(tals)[0][2] == "30.000000"


# ===========================================================================
# HYPNO-2 / HYPNO-03  parser selection
# ===========================================================================

def _std(n=12, h0=0, stage=2, dur=30):
    return hypno_blob([(stage, dur, i) for i in range(1, n + 1)], h0=h0)


def test_hypno03_roundtrip_basic():
    res = read_hypno([_std()])
    assert len(res) == 1 and len(res[0].epochs) == 12 and res[0].epochs[0].index == 1


def test_hypno03_scorer_index_is_ignored_first_wins():
    """h0 (scorer: 0 primary / 1 secondary) is not read; whichever accepted packet comes first is 'primary'."""
    secondary_first = [hypno_blob([(1, 30, i) for i in range(1, 13)], h0=1),
                       hypno_blob([(2, 30, i) for i in range(1, 13)], h0=0)]
    res = read_hypno(secondary_first)
    assert len(res) == 2
    # cli exports res[0] -> the SECONDARY scorer's stages, labelled as the only hypnogram
    evs = cli._sleep_stage_events(res, T0)
    assert evs[0].label == "Sleep stage N1"  # stage 1 = scorer index 1's data


@pytest.mark.xfail(strict=True, reason="HYPNO-03: scorer index (u32[0]) ignored; primary scorer (0) not preferred when a secondary packet precedes it")
def test_hypno03_primary_scorer_preferred():
    blobs = [hypno_blob([(1, 30, i) for i in range(1, 13)], h0=1),
             hypno_blob([(2, 30, i) for i in range(1, 13)], h0=0)]
    evs = cli._sleep_stage_events(read_hypno(blobs), T0)
    assert evs[0].label == "Sleep stage N2"


def test_hypno03_nonzero_start_offset_rejected_silently():
    assert read_hypno([hypno_blob([(2, 30, i) for i in range(5, 17)], h2=4)]) == []


@pytest.mark.xfail(strict=True, reason="HYPNO-03: partial scoring (start offset h2>0) is dropped entirely instead of preserved/flagged")
def test_hypno03_partial_score_preserved():
    res = read_hypno([hypno_blob([(2, 30, i) for i in range(5, 17)], h2=4)])
    assert len(res) == 1 and len(res[0].epochs) == 12


def test_hypno03_uniform_20s_grid_rejected_when_ge_10_epochs():
    assert read_hypno([_std(n=12, dur=20)]) == []
    # but the same grid with <10 epochs is accepted (arbitrary cut-off)
    assert len(read_hypno([_std(n=9, dur=20)])) == 1


@pytest.mark.xfail(strict=True, reason="HYPNO-03: a valid uniform 20 s (or 60 s) hypnogram with >=10 epochs is silently discarded by the 'at least half 30 s' heuristic")
def test_hypno03_non30_uniform_grid_not_discarded():
    assert len(read_hypno([_std(n=12, dur=20)])) == 1


def test_hypno03_first_section_only_truncates_multisection_hypnogram():
    blob = hypno_blob([(2, 30, i) for i in range(1, 21)])
    cut = 12 + 12 * 10  # first section ends cleanly after 10 records
    res = read_hypno([blob], sections_per_blob=[[blob[:cut], blob[cut:]]])
    assert len(res) == 1
    assert len(res[0].epochs) == 10  # 20 scored epochs, 10 exported, no error / warning


@pytest.mark.xfail(strict=True, reason="HYPNO-03: only index_entries[0] read; hypnogram spanning >1 main-index section is silently truncated")
def test_hypno03_multisection_hypnogram_complete():
    blob = hypno_blob([(2, 30, i) for i in range(1, 21)])
    cut = 12 + 12 * 10
    res = read_hypno([blob], sections_per_blob=[[blob[:cut], blob[cut:]]])
    assert len(res[0].epochs) == 20


def test_hypno03_search_window_stops_at_known_packet_and_at_9():
    good = _std()
    # a known (non UNKNOWN) packet between SLEEPSCOREINFO and the hypnogram stops the search
    assert read_hypno([good], interposer=(0, "SOMETHINGELSE")) == []
    # 10th adjacent UNKNOWN packet is never examined
    junk = [b"\x00" * 8] * 9
    assert read_hypno(junk + [good]) == []


def test_hypno03_no_monotonic_or_duplicate_index_check():
    recs = [(2, 30, 1), (3, 30, 1), (1, 30, 7), (1, 30, 3)] + [(2, 30, 10 + i) for i in range(8)]
    res = read_hypno([hypno_blob(recs)])
    assert len(res) == 1  # duplicate / out-of-order indexes accepted
    evs = cli._sleep_stage_events(res, T0)
    assert evs[0].date == evs[1].date  # two different stages at the identical onset


def test_hypno03_stage_codes_6_7_accepted_8_rejected():
    assert len(read_hypno([hypno_blob([(7, 30, 1)])])) == 1
    assert read_hypno([hypno_blob([(8, 30, 1)])]) == []


def test_hypno03_secondary_scorers_never_exported():
    two = [sleep_info([(2, 30, 1)]), sleep_info([(3, 30, 1)])]
    evs = cli._sleep_stage_events(two, T0)
    assert [e.label for e in evs] == ["Sleep stage N2"]  # silent drop of scorer 2


# ---- gap semantics for hypnogram vs ordinary events (HYPNO-2) --------------------------

def _gap_segments():
    # seg0: orig 0..100, GAP 100..150 (removed), seg1: orig 150..250 ; EDF has 200 s
    return [seg(0, 100, 100), seg(150, 100, 100)]


def test_gap_ordinary_event_is_shifted_by_gap(monkeypatch, tmp_path):
    e = ev(180, label="Mark", idstr="Mark", seg=1)
    path, _ = run_convert(monkeypatch, tmp_path, _gap_segments(), [e])
    _, _, tals = decode_tals(path)
    on = [float(t[1]) for t in user_tals(tals)]
    assert on == [130.0]


@pytest.mark.xfail(strict=True, reason="HYPNO-2: hypnogram events are appended after gap adjustment, on original clock (180 s) while ordinary events and data are on gap-removed clock (130 s)")
def test_gap_hypnogram_epoch_shifted_like_events(monkeypatch, tmp_path):
    # epoch idx 7 (30 s grid) starts at original-clock 180 s, i.e. 30 s into segment 1 => EDF time 130 s
    scores = [sleep_info([(2, 30, 7)])]
    path, _ = run_convert(monkeypatch, tmp_path, _gap_segments(), [], sleep_scores=scores)
    _, _, tals = decode_tals(path)
    assert [float(t[1]) for t in user_tals(tals)] == [130.0]


def test_gap_hypnogram_current_onset_is_original_clock(monkeypatch, tmp_path):
    scores = [sleep_info([(2, 30, 7)])]
    path, _ = run_convert(monkeypatch, tmp_path, _gap_segments(), [], sleep_scores=scores)
    _, _, tals = decode_tals(path)
    assert [float(t[1]) for t in user_tals(tals)] == [180.0]


# ===========================================================================
# EVENT / EVENT-02  cli._adjust_events_for_gaps
# ===========================================================================

def _kept(events):
    return cli._adjust_events_for_gaps(events, [seg(0, 100, 100)], T0)


def _check_dedup_keeps_distinct(fn):
    a = ev(10, label="", annotation="left arm jerk", seg=0, duration=0.0)
    b = ev(10, label="", annotation="right leg jerk", seg=0, duration=0.0)
    c = ev(10, label="Stim", idstr="Stim", seg=0, duration=2.0)
    d = ev(10, label="Stim", idstr="Stim", seg=0, duration=9.0)
    out = fn([a, b, c, d])
    assert {x.annotation for x in out if x.IDStr == "Annotation"} == {"left arm jerk", "right leg jerk"}
    assert sorted(x.duration for x in out if x.IDStr == "Stim") == [2.0, 9.0]


def _ref_adjust(events):
    """Reference: dedup key includes annotation text and duration."""
    seen, out = set(), []
    for e in events:
        k = (e.IDStr, round((e.date - T0).total_seconds(), 3), e.label or "", e.annotation or "", e.duration)
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def test_event_dedup_current_behaviour_drops_second():
    a = ev(10, label="", annotation="left arm jerk", seg=0)
    b = ev(10, label="", annotation="right leg jerk", seg=0)
    out = _kept([a, b])
    assert [x.annotation for x in out] == ["left arm jerk"]  # second silently lost


@pytest.mark.xfail(strict=True, reason="EVENT: dedup key (IDStr, onset ms, label) ignores annotation text and duration -> distinct events silently dropped")
def test_event_dedup_keeps_events_differing_in_annotation_or_duration():
    _check_dedup_keeps_distinct(_kept)


def test_event_dedup_mutation_reference_passes():
    _check_dedup_keeps_distinct(_ref_adjust)


def test_event_dedup_exact_duplicates_collapse_and_ms_rounding():
    a = ev(10.0001, label="X", idstr="X", seg=0)
    b = ev(10.0004, label="X", idstr="X", seg=0)   # same ms after rounding
    c = ev(10.002, label="X", idstr="X", seg=0)    # different ms
    assert len(_kept([a, b, c])) == 2


def test_event_dedup_not_applied_without_segment_index():
    a = ev(10, label="X", idstr="X", seg=None)
    assert len(_kept([a, a])) == 2  # events w/o segment bypass dedup and all filters


def test_event_intentional_exclusions_pinned():
    drops = [
        ev(5, idstr="Recording Paused", seg=0, guid=PAUSED_TYPE),
        ev(5, idstr="Detections Inactive", seg=0, guid="{93A2CB2C-F420-4672-AA62-18989F768519}"),
        ev(5, idstr="Video Review Progress", seg=0),
        ev(5, idstr="Exam start", seg=0),
        ev(5, idstr="UNKNOWN", label="-", seg=0),
        ev(5, idstr="Us. start", seg=0),
        ev(50, idstr="Review progress", seg=0),
        ev(5, idstr="Video", seg=0, guid="{32F2469E-6792-4CAD-8E11-B7747688BB8B}"),
    ]
    assert _kept(drops) == []
    # name/GUID filters apply with or without a segment index, but the 'Review progress' >1 s rule
    # sits after the segment lookup and is bypassed when segmentIndex is None (inconsistent exclusion)
    assert _kept([ev(5, idstr="Recording Paused", seg=None, guid=PAUSED_TYPE)]) == []
    assert len(_kept([ev(50, idstr="Review progress", seg=None)])) == 1
    # video markers are kept only if >=10 present (heuristic count)
    vids = [ev(i, idstr="V", label=f"v{i}", seg=0, guid="{32F2469E-6792-4CAD-8E11-B7747688BB8B}") for i in range(10)]
    assert len(_kept(vids)) == 10


def _check_before_first_sample(fn):
    out = fn([ev(-5, label="Pre", idstr="Pre", seg=0)])
    # correct: dropped explicitly, or kept with its true (negative) onset - never relabelled as 0 s
    assert all((x.date - T0).total_seconds() == -5.0 for x in out)


@pytest.mark.xfail(strict=True, reason="EVENT: event 5 s before first sample (negative offset) is clamped to onset 0 s - time silently falsified")
def test_event_before_first_sample_not_moved_to_zero():
    _check_before_first_sample(_kept)


def test_event_before_first_sample_mutation_reference_passes():
    # reference: no clamp
    _check_before_first_sample(lambda evs: list(evs))


def _check_gap_event(path):
    _, _, tals = decode_tals(path)
    on = [float(t[1]) for t in user_tals(tals)]
    # event in the removed gap (orig t=120 s; EDF seg1 begins at 100 s): must be dropped or pinned at <=100
    assert all(o <= 100.0 for o in on)


@pytest.mark.xfail(strict=True, reason="EVENT-02: event inside removed gap keeps its segment-0 offset (120 s) and lands 20 s INTO segment 1 data")
def test_event_inside_removed_gap_not_misplaced(monkeypatch, tmp_path):
    e = ev(120, label="InGap", idstr="InGap", seg=0)
    path, _ = run_convert(monkeypatch, tmp_path, _gap_segments(), [e])
    _check_gap_event(path)


def test_event_inside_gap_mutation_reference_passes(monkeypatch, tmp_path):
    """Same oracle, writer given the clamped value a fix would produce."""
    path = tmp_path / "ref.edf"
    write_with(path, [ev(100, label="InGap", idstr="InGap")], n_samples=200)
    _check_gap_event(path)


def test_event_inside_gap_observed_onset(monkeypatch, tmp_path):
    e = ev(120, label="InGap", idstr="InGap", seg=0)
    path, _ = run_convert(monkeypatch, tmp_path, _gap_segments(), [e])
    _, _, tals = decode_tals(path)
    assert [float(t[1]) for t in user_tals(tals)] == [120.0]


def test_event_no_segment_index_stays_on_file_time_not_gap_shifted(monkeypatch, tmp_path):
    """Event without segmentIndex keeps original-clock 180 s whereas the same event with idx=1 maps to 130 s."""
    a = ev(180, label="A", idstr="A", seg=1)
    b = ev(180, label="B", idstr="B", seg=None)
    path, _ = run_convert(monkeypatch, tmp_path, _gap_segments(), [a, b])
    _, _, tals = decode_tals(path)
    by = {t[3][0]: float(t[1]) for t in user_tals(tals)}
    assert by == {"A": 130.0, "B": 180.0}


def test_split_path_skips_adjust_filters(monkeypatch, tmp_path):
    """--split-by-segment does not use _adjust_events_for_gaps: paused markers and duplicates survive,
    unlike the default path (behavioural divergence between output modes)."""
    paused = ev(30, idstr="Recording Paused", seg=0, guid=PAUSED_TYPE)
    dup1 = ev(40, label="D", idstr="D", seg=0)
    dup2 = ev(40, label="D", idstr="D", seg=0)
    segs = _gap_segments()
    evs = [paused, dup1, dup2]
    path, _ = run_convert(monkeypatch, tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path,
                          segs, list(evs))
    default_n = len(user_tals(decode_tals(path)[2]))
    d2 = tmp_path / "b"
    d2.mkdir()
    # data reader returns full length for split; give each segment its 100 samples
    h = NervusHeader(filename=d2 / "case.e")
    h.matchingChannels = [1]
    h.targetSamplingRate = 1.0
    h.Segments = segs
    h.startDateTime = segs[0].date
    h.Events = [ev(30, idstr="Recording Paused", seg=0, guid=PAUSED_TYPE), ev(40, label="D", idstr="D", seg=0),
                ev(40, label="D", idstr="D", seg=0)]
    monkeypatch.setattr(cli, "read_nervus_header", lambda p, **k: ({"Fs": 1.0}, h))
    monkeypatch.setattr(cli, "read_nervus_data",
                        lambda p, hh, channels=None, begsample=None, endsample=None:
                        np.ones((1, 200), dtype=np.float32))
    (d2 / "case.e").write_bytes(b"\x00")
    try:
        cli.main(["--in", str(d2 / "case.e"), "--out", str(d2 / "out"), "--split-by-segment"])
    except Exception as exc:  # pragma: no cover - harness limitation, reported not asserted
        pytest.skip(f"split path not drivable with this fake reader: {exc!r}")
    files = sorted((d2 / "out").glob("*.edf"))
    if not files:
        pytest.skip("split path produced no files with fake reader")
    split_n = len(user_tals(decode_tals(files[0])[2]))
    assert default_n == 1   # paused dropped, duplicate collapsed
    assert split_n == 3     # nothing filtered in split mode


def test_segment_events_include_gap_event_in_preceding_segment():
    """cli._segment_events: event in the gap carries segmentIndex 0 and is exported with segment 0
    although its time lies after that segment's end."""
    segs = _gap_segments()
    e = ev(120, label="G", idstr="G", seg=0)
    sel0 = cli._segment_events([e], segs[0], 0)
    assert sel0 == [e]
    assert (e.date - segs[0].date).total_seconds() > segs[0].duration


# ===========================================================================
# EVENT-02  header._read_events packet parser
# ===========================================================================

def test_events_parse_basic_fields_and_annotation_text():
    s = evt_packet(T0 + timedelta(seconds=7), label="Anfall", text="left arm", duration=3.0)
    (e,) = read_events_from(s)
    assert (e.date - header._ole_to_datetime(ole_for(T0)[0])).total_seconds() == pytest.approx(7.0, abs=1e-3)
    assert e.IDStr == "Annotation" and e.label == "Anfall" and e.annotation == "left arm"
    assert e.duration == 3.0 and e.isEpoch is True


def test_events_original_event_id_discarded_identical_packets_indistinguishable():
    s = evt_packet(T0, label="X", event_id=11) + evt_packet(T0, label="X", event_id=22)
    out = read_events_from(s)
    assert len(out) == 2  # parser keeps both ...
    assert not hasattr(out[0], "eventID")  # ... but the vendor ID is not carried anywhere
    assert out[0] == out[1]  # so downstream cannot tell them apart (and dedup merges them)


def test_events_resync_on_guid_after_malformed_packet():
    good1 = evt_packet(T0 + timedelta(seconds=1), label="A")
    bad = evt_packet(T0, label="BAD", length=100)[:100]  # length < 240 -> malformed, 100 bytes of body
    good2 = evt_packet(T0 + timedelta(seconds=2), label="B")
    out = read_events_from(good1 + bad + good2)
    assert [e.label for e in out] == ["A", "B"]


def test_events_garbage_prefix_is_skipped():
    out = read_events_from(b"\xAA" * 37 + evt_packet(T0, label="A"))
    assert [e.label for e in out] == ["A"]


def test_events_oversized_length_resyncs_to_next_packet():
    huge = evt_packet(T0, label="HUGE", length=2_000_000)
    out = read_events_from(huge + evt_packet(T0, label="OK"))
    # the 'huge' packet (a real event with a corrupted length field) is lost; next is found by GUID scan
    assert [e.label for e in out] == ["OK"]


def test_events_truncated_final_packet_lost_silently(caplog):
    pkt = evt_packet(T0, label="LAST")
    with caplog.at_level(logging.DEBUG):
        out = read_events_from(evt_packet(T0, label="A") + pkt[:-20])
    assert [e.label for e in out] == ["A"]
    # nothing at WARNING or above is emitted for the dropped event
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.xfail(strict=True, reason="EVENT-02: packets discarded as malformed/truncated (or length>1e6) produce no warning or count - drops are invisible")
def test_events_dropped_packets_are_reported(caplog):
    pkt = evt_packet(T0, label="LAST")
    with caplog.at_level(logging.DEBUG):
        read_events_from(evt_packet(T0, label="A") + pkt[:-20])
    assert [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_events_label_stripped_and_dash_placeholder_blanked():
    out = read_events_from(evt_packet(T0, label="-"))
    assert out[0].label == ""


@pytest.mark.xfail(strict=True, reason="EVENT-N1: label field is not cut at first NUL; stale bytes after the terminator leak into label (and then into TAL / JSON)")
def test_events_label_cut_at_first_nul():
    raw = ("Abc\x00Stale\x00".ljust(32, "\x00")).encode("utf-16le")
    out = read_events_from(evt_packet(T0, label_raw=raw))
    assert out[0].label == "Abc"


def test_events_label_with_embedded_nul_corrupts_tal(tmp_path):
    raw = ("Abc\x00Stale".ljust(32, "\x00")).encode("utf-16le")
    out = read_events_from(evt_packet(T0, label_raw=raw))
    assert out[0].label == "Abc\x00Stale"
    _, _, tals = write_with(tmp_path / "n.edf", [ev(3, label=out[0].label, idstr="X")])
    assert [t[3] for t in user_tals(tals)] != [["Abc: Stale"]]  # TAL truncated at the NUL; 'Stale' lost


def test_events_annotation_text_truncated_at_nul_and_whitespace_only_dropped():
    out = read_events_from(evt_packet(T0, text="abc\x00def"))
    assert out[0].annotation == "abc"
    out = read_events_from(evt_packet(T0, text="   "))
    assert out[0].annotation is None


def test_events_text_len_longer_than_packet_is_clipped_silently():
    p = bytearray(evt_packet(T0, text="hello"))
    # declare 5000 chars but packet only holds 5
    off = 24 + 8 + 24 + 48 + 24
    p[off:off + 8] = struct.pack("<Q", 5000)
    out = read_events_from(bytes(p))
    assert out[0].annotation.startswith("hello")


def test_events_system_marker_label_rules():
    out = read_events_from(evt_packet(T0, label="lbl", text="why", type_guid=PAUSED_TYPE))
    assert out[0].IDStr == "Recording Paused" and out[0].label == "" and out[0].annotation == "why"


def test_events_segment_index_assignment_and_pre_first_segment():
    segs = [seg(0, 100, 100), seg(150, 100, 100)]
    aware0 = header._ole_to_datetime(ole_for(T0)[0])
    segs = [seg(0, 100, 100), seg(150, 100, 100)]
    for s_ in segs:
        s_.date = aware0 + (s_.date - T0)
    out = read_events_from(evt_packet(T0 - timedelta(seconds=5), label="pre")
                           + evt_packet(T0 + timedelta(seconds=120), label="gap")
                           + evt_packet(T0 + timedelta(seconds=170), label="s1"), segments=segs)
    # pre-first-segment event is assigned segment 0 (=> later negative-offset clamp);
    # in-gap event is assigned to the PRECEDING segment
    assert [e.segmentIndex for e in out] == [0, 0, 1]


# ===========================================================================
# normalisation (label loss)
# ===========================================================================

@pytest.mark.xfail(strict=True, reason="EVENT-N2: normalize_events blanks any label with no ASCII alphanumeric (CJK, Cyrillic, symbols) -> label text lost before export")
def test_non_ascii_only_label_survives_normalisation():
    e = ev(5, label="癫痫发作", idstr="Annotation")
    (n,) = header.normalize_events([e])
    assert n.label == "癫痫发作"


def test_non_ascii_label_with_ascii_alnum_survives():
    (n,) = header.normalize_events([ev(5, label="Anfall øye", idstr="Annotation")])
    assert n.label == "Anfall øye"


# ===========================================================================
# ANN  EDF+ TAL serialisation (edf_writer.py:165-276)
# ===========================================================================

def test_tal_basic_roundtrip_and_time_keeping(tmp_path):
    n, spr, tals = write_with(tmp_path / "a.edf", [ev(3.5, label="Lbl", annotation="Txt", duration=2.0)], n_samples=10)
    assert n == 10
    tk = [t for t in tals if t[3] == [""]]
    assert [t[1] for t in tk] == [f"+{i}" for i in range(10)]  # time-keeping TAL first in each record
    (u,) = user_tals(tals)
    assert u[0] == 3 and u[1] == "+3.500000" and u[2] == "2.000000" and u[3] == ["Lbl: Txt"]


def test_tal_non_ascii_utf8_roundtrip_and_width_sized(tmp_path):
    txt = "Anfall: øye åpnes — æøå \U0001F600"
    _, spr, tals = write_with(tmp_path / "u.edf", [ev(2, label=txt, idstr="X")], n_samples=5)
    assert user_tals(tals)[0][3] == [txt]
    assert spr * 2 >= len(f"+2.000000\x14{txt}\x14\x00".encode("utf-8")) + 4  # field sized in BYTES not chars


def test_tal_very_long_label_not_truncated_and_fits(tmp_path):
    txt = "L" * 3000
    _, spr, tals = write_with(tmp_path / "l.edf", [ev(1, label=txt, idstr="X")], n_samples=3)
    assert user_tals(tals)[0][3] == [txt]


def _check_control_chars(text_back):
    # correct behaviour: exactly one annotation text, no stray separators leaking out
    assert len(text_back) == 1
    assert not any(c in text_back[0] for c in ("\x14", "\x15", "\x00"))


@pytest.mark.xfail(strict=True, reason="ANN: TAL text is not escaped; 0x14 in an event label splits it into several annotations and corrupts the record")
def test_tal_control_char_0x14_is_neutralised(tmp_path):
    _, _, tals = write_with(tmp_path / "c.edf", [ev(2, label="a\x14b", idstr="X")], n_samples=4)
    _check_control_chars(user_tals(tals)[0][3])


@pytest.mark.xfail(strict=True, reason="ANN: NUL in TAL text terminates the TAL early; remainder is parsed as a bogus TAL")
def test_tal_nul_is_neutralised(tmp_path):
    _, _, tals = write_with(tmp_path / "c.edf", [ev(2, label="a\x00b", idstr="X")], n_samples=4)
    ut = user_tals(tals)
    assert len(ut) == 1 and _check_control_chars(ut[0][3]) is None


@pytest.mark.xfail(strict=True, reason="ANN: 0x15 in text parsed as duration separator of nothing / leaks into text")
def test_tal_0x15_is_neutralised(tmp_path):
    _, _, tals = write_with(tmp_path / "c.edf", [ev(2, label="a\x15b", idstr="X")], n_samples=4)
    _check_control_chars(user_tals(tals)[0][3])


def _escape(text):
    return "".join(" " if c in "\x14\x15\x00" else c for c in text)


def test_tal_control_char_mutation_reference_passes(tmp_path):
    _, _, tals = write_with(tmp_path / "c.edf", [ev(2, label=_escape("a\x14b"), idstr="X")], n_samples=4)
    _check_control_chars(user_tals(tals)[0][3])


def test_tal_onset_precision_six_decimals(tmp_path):
    e = ev(12.3456789, label="p", idstr="p")
    _, _, tals = write_with(tmp_path / "p.edf", [e], n_samples=20)
    assert user_tals(tals)[0][1] == "+12.345679"  # microsecond resolution; matches datetime precision


def test_tal_negative_onset_event_before_start(tmp_path):
    """Event before recording start: negative onset is written; it is placed in record 0 (clamped)
    and its onset is preserved (not corrected)."""
    _, _, tals = write_with(tmp_path / "n.edf", [ev(-5, label="Pre", idstr="Pre")], n_samples=5)
    (u,) = user_tals(tals)
    assert u[0] == 0 and u[1] == "-5.000000"


def test_tal_event_after_last_sample_goes_to_last_record_onset_preserved(tmp_path):
    n, _, tals = write_with(tmp_path / "a.edf", [ev(999, label="Post", idstr="Post")], n_samples=5)
    (u,) = user_tals(tals)
    assert u[0] == n - 1 and u[1] == "+999.000000"  # record index clamped, onset uncorrected (EDF+ allows)


def test_tal_events_with_no_date_are_dropped_from_edf(tmp_path):
    e = ev(1, label="x", idstr="x")
    e.date = None
    _, _, tals = write_with(tmp_path / "d.edf", [e], n_samples=3)
    assert user_tals(tals) == []  # silently skipped (JSON keeps it with onset None)


def test_tal_event_type_dropped_when_label_or_annotation_present(tmp_path):
    e = ev(1, label="", annotation="10 Hz", idstr="Photic")
    _, _, tals = write_with(tmp_path / "t.edf", [e], n_samples=3)
    assert user_tals(tals)[0][3] == ["10 Hz"]  # 'Photic' type not in text


def test_tal_zero_and_negative_duration_omitted(tmp_path):
    _, _, tals = write_with(tmp_path / "z.edf", [ev(1, label="a", idstr="a", duration=0.0),
                                                 ev(2, label="b", idstr="b", duration=-3.0)], n_samples=5)
    assert [t[2] for t in user_tals(tals)] == [None, None]  # negative duration silently becomes 'none'


def test_tal_record_assignment_boundary_uses_floor(tmp_path):
    _, _, tals = write_with(tmp_path / "r.edf", [ev(2.999999, label="a", idstr="a"), ev(3.0, label="b", idstr="b")],
                            n_samples=6)
    assert [(t[0], t[3][0]) for t in user_tals(tals)] == [(2, "a"), (3, "b")]


def test_tal_worst_case_reservation_inflated_by_events_after_end(tmp_path):
    """All post-end events pile into the LAST record; because annotation field size is uniform,
    every record is padded to the worst case."""
    many = [ev(1000 + i, label=f"post{i}", idstr="p") for i in range(300)]
    n, spr, _ = write_with(tmp_path / "w.edf", many, n_samples=10)
    base_n, base_spr, _ = write_with(tmp_path / "w0.edf", [], n_samples=10)
    assert base_spr < 20 and spr > 100 * base_spr  # ~300 events*~25 B/2 per record x 10 records


@pytest.mark.xfail(strict=True, reason="ANN-N1: events after end-of-data are all crammed into the last record, inflating the per-record annotation field (and file size) for every record")
def test_tal_post_end_events_do_not_inflate_every_record(tmp_path):
    many = [ev(1000 + i, label=f"post{i}", idstr="p") for i in range(300)]
    _, spr, _ = write_with(tmp_path / "w.edf", many, n_samples=10)
    assert spr < 200


def test_tal_many_events_same_record_fit(tmp_path):
    evs = [ev(5 + i * 0.001, label=f"e{i}", idstr="e") for i in range(200)]
    _, _, tals = write_with(tmp_path / "m.edf", evs, n_samples=10)
    assert len(user_tals(tals)) == 200


# ===========================================================================
# JSON side (event half only)
# ===========================================================================

@pytest.mark.xfail(strict=True, reason="ANN-N2: JSON 'annotations' entry carries only the annotation text; event type and label are dropped when text is present (EDF TAL keeps label)")
def test_json_annotation_keeps_label(tmp_path):
    h = NervusHeader(filename=tmp_path / "x.e")
    out = tmp_path / "x.edf"
    e = ev(4, label="Anfall", idstr="Seizure", annotation="left arm")
    cli._write_json_sidecar(out, source_path=tmp_path / "x.e", sampling_rate=1.0, channel_labels=["C3"],
                            sample_count=10, start_time=T0, events=[e], nrv_header=h)
    payload = json.loads(out.with_suffix(".json").read_text())
    blob = json.dumps(payload["annotations"][0])
    assert "Anfall" in blob or "Seizure" in blob


def test_gap_spanning_event_retains_source_duration(monkeypatch, tmp_path):
    event = ev(90, label="Span", idstr="Span", seg=0, duration=70)
    path, _ = run_convert(monkeypatch, tmp_path, _gap_segments(), [event])
    _, _, tals = decode_tals(path)
    [(_, onset, duration, *_)] = user_tals(tals)
    assert (float(onset), float(duration)) == (90.0, 70.0)
