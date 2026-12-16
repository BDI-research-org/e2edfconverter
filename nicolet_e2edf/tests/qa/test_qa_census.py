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
