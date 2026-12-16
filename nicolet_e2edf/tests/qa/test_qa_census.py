"""The read-only census tool: runs on synthetic headers, flags known shapes, prints counts only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from nicolet_e2edf.nicolet import header as hdr
from nicolet_e2edf.tools import qa_census
from nicolet_e2edf.tests.qa.test_qa_channels import build, finish_header


def test_census_flags_identity_change_ragged_and_prints_counts_only(tmp_path, monkeypatch, capsys):
    p, h = build(
        tmp_path,
        [{"labels": ["Fp1", "Fz"]}, {"labels": ["Fp1", "T3"]}],
        name="a.e",
    )
    finish_header(h)
    by = {str(p): h}
    monkeypatch.setattr(hdr, "read_nervus_header", lambda path, **kw: ({}, by[str(path)]))
    man = tmp_path / "m.jsonl"
    man.write_text(json.dumps({"id": "r0", "group": "control", "path": str(p)}) + "\n")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["qa_census", "--manifest", str(man), "--out", str(out)])
    assert qa_census.main() == 0
    text = capsys.readouterr().out
    assert str(tmp_path) not in text.replace(str(out), "")  # no source path on stdout
    rec = json.loads((out / "census.jsonl").read_text())
    assert rec["parse"] == "ok"
    assert rec["flags"]["identity_changes_between_segments"] is True
    assert rec["flags"]["fractional_rate_any"] is False
    assert (out.stat().st_mode & 0o777) == 0o700


def test_census_records_parse_failure_as_reason_code(tmp_path, monkeypatch, capsys):
    p = tmp_path / "bad.e"
    p.write_bytes(b"x")
    def boom(path, **kw):
        raise IndexError("boolean index did not match")
    monkeypatch.setattr(hdr, "read_nervus_header", boom)
    man = tmp_path / "m.jsonl"
    man.write_text(json.dumps({"id": "r0", "group": "affected", "path": str(p)}) + "\n")
    out = tmp_path / "o2"
    monkeypatch.setattr(sys, "argv", ["qa_census", "--manifest", str(man), "--out", str(out)])
    qa_census.main()
    rec = json.loads((out / "census.jsonl").read_text())
    assert rec["parse"] == "fail:IndexError" and rec["parse_reason"] == "boolean_index"


def _census(tmp_path, monkeypatch, h, p):
    monkeypatch.setattr(hdr, "read_nervus_header", lambda path, **kw: ({}, h))
    return qa_census.census_one(p)


def test_census_survives_events_without_date_and_uses_the_real_patientinfo_key(tmp_path, monkeypatch):
    from datetime import datetime

    from nicolet_e2edf.nicolet.types import EventItem

    p, h = build(tmp_path, [{"labels": ["Fp1", "Fz"]}], name="e.e")
    finish_header(h)
    t0 = h.Segments[0].date
    h.Events = [
        EventItem(dateOLE=0.0, dateFraction=0.0, date=None, duration=0.0, user="", GUID="g", label="A", IDStr="A"),
        EventItem(dateOLE=0.0, dateFraction=0.0, date=t0, duration=0.0, user="", GUID="g", label="B", IDStr="B", segmentIndex=0),
    ]
    h.PatientInfo = {"altID": "x", "DOB": datetime(1899, 12, 30)}
    rec = _census(tmp_path, monkeypatch, h, p)
    assert rec["parse"] == "ok", rec
    f = rec["flags"]
    assert f["events_without_date"] is True and rec["n_events_without_date"] == 1
    assert f["dob_sentinel_or_missing"] is True
    h.PatientInfo = {"altID": "x", "DOB": datetime(1980, 3, 4)}
    assert _census(tmp_path, monkeypatch, h, p)["flags"]["dob_sentinel_or_missing"] is False


def test_census_classifies_hypnogram_packets_by_rejection_reason(tmp_path, monkeypatch):
    import struct

    from nicolet_e2edf.nicolet.types import MainIndexEntry, StaticPacket

    p, h = build(tmp_path, [{"labels": ["Fp1"]}], name="h.e")
    finish_header(h)
    good = struct.pack("<III", 0, 30, 0) + b"".join(struct.pack("<III", 2, 30, i) for i in range(1, 4))
    partial = struct.pack("<III", 1, 30, 5) + struct.pack("<III", 2, 30, 6)
    blob = bytearray(p.read_bytes())
    h.StaticPackets += [
        StaticPacket(tag="x", index=900, IDStr="SLEEPSCOREINFOGUID"),
        StaticPacket(tag="u1", index=901, IDStr="UNKNOWN"),
        StaticPacket(tag="u2", index=902, IDStr="UNKNOWN"),
    ]
    for idx, payload in ((901, good), (902, partial)):
        h.MainIndex.append(MainIndexEntry(sectionIdx=idx, offset=len(blob), blockL=0, sectionL=len(payload)))
        blob += payload
    p.write_bytes(bytes(blob))
    rec = _census(tmp_path, monkeypatch, h, p)
    assert rec["hypno_packet_reasons"] == {"accepted": 1, "partial_start_offset": 1}
    assert rec["flags"]["hypno_packet_partial_start_offset"] is True
    assert rec["flags"]["hypno_nonprimary_scorer_present"] is True
