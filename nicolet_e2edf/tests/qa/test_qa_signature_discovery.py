"""QA: byte-signature discovery (nicolet_e2edf/tools/qa_signature_discovery.py).

Every synthetic image is built from bytes in the tests; the tool's class is cross-checked against the format the converter
really returns for the same bytes, so the signature predicates cannot drift from header.py.
"""

from __future__ import annotations

import json
import stat
import struct
from pathlib import Path

import pytest

from nicolet_e2edf.nicolet import header as hdr
from nicolet_e2edf.tests.qa.test_qa_legacy_raw import DATA0, LOC1, build, ramp
from nicolet_e2edf.tests.qa.test_qa_routing import INDEX_AT, modern_image
from nicolet_e2edf.tools import qa_signature_discovery as sig

SECRET = "SECRETSTEM"


def classify(data: bytes, suffix: str, size: int | None = None) -> dict:
    return sig.classify_prefix(data, len(data) if size is None else size, suffix)


def legacy_bytes(tmp_path, *, long=False, name="seed.eeg", **kw) -> bytes:
    raw = ramp(400) if long else ramp(64)
    return build(tmp_path, raw, name=name, fs=1 if long else 4, **kw).read_bytes()


# ------------------------------------------------------------ classes and the converter's format --

@pytest.fixture
def no_ts_table(monkeypatch):
    monkeypatch.setattr(hdr, "_read_tsinfo_packets", lambda *a: [])


def test_eeg_suffix_long_and_stub(tmp_path):
    long_, stub = classify(legacy_bytes(tmp_path, long=True), ".eeg"), classify(legacy_bytes(tmp_path), ".EEG")
    assert long_["class"] == "eeg_long" and "long" in long_["flags"]
    assert stub["class"] == "eeg_stub" and "stub" in stub["flags"]


def test_stub_threshold_is_the_shared_sixty_seconds(tmp_path):
    from nicolet_e2edf.tools import qa_legacy_raw
    assert sig.STUB_SECONDS == qa_legacy_raw.STUB_SECONDS == 60


def test_zero_index_without_a_modern_guard_but_with_legacy_tables_is_legacy_e(tmp_path):
    res = classify(legacy_bytes(tmp_path, name="z.e"), ".e")
    assert res["class"] == "legacy_e" and {"zero_header_index", "qi_guard_fail"} <= set(res["flags"])


def test_zero_index_with_valid_modern_tables_is_modern_probable():
    res = classify(bytes(modern_image(index24=0)), ".e")
    assert res["class"] == "modern" and {"zero_header_index", "qi_guard_pass"} <= set(res["flags"])


def test_nonzero_index_is_modern_even_with_legacy_looking_tables(tmp_path):
    img = bytearray(legacy_bytes(tmp_path, name="n.e"))
    struct.pack_into("<I", img, 24, 5)
    res = classify(bytes(img), ".e")
    assert res["class"] == "modern"
    assert {"nonzero_header_index", "legacy_tables_present_under_nonzero_index"} <= set(res["flags"])


@pytest.mark.parametrize("image, suffix, converter_format", [
    ("legacy_eeg", ".eeg", "nervus-eeg"),
    ("legacy_e", ".e", "nervus-legacy-e"),
    ("modern_zero", ".e", "nicolet-e"),
    ("modern_nonzero", ".e", "nicolet-e"),
])
def test_tool_class_agrees_with_the_converters_route(tmp_path, no_ts_table, image, suffix, converter_format):
    if image.startswith("legacy"):
        data = legacy_bytes(tmp_path, long=True, name="x" + suffix)
    else:
        data = bytes(modern_image(index24=0 if image == "modern_zero" else INDEX_AT))
    path = tmp_path / ("agree" + suffix)
    path.write_bytes(data)
    expected_class = {"nervus-eeg": "eeg_long", "nervus-legacy-e": "legacy_e", "nicolet-e": "modern"}[converter_format]
    assert sig.classify_file(path, sig.DEFAULT_PREFIX)["class"] == expected_class
    assert hdr.read_nervus_header(path)[1].format == converter_format


def test_no_date_is_consulted(tmp_path):
    a = classify(legacy_bytes(tmp_path, name="a.e", date=(1, 2, 1995)), ".e")
    b = classify(legacy_bytes(tmp_path, name="b.e", date=(1, 2, 2021)), ".e")
    assert a == b and a["class"] == "legacy_e"


# ------------------------------------------------------------------------ unknown, never guessed --

def test_prefix_too_short_for_the_qi_index_is_unknown_not_a_guess():
    img = bytes(modern_image(index24=0))
    res = sig.classify_prefix(img[:65_536], len(img), ".e")          # the 64 KiB prefix cannot reach byte 172_208
    assert res["class"] == "unknown" and "prefix_too_short_for_qi_index" in res["flags"]
    assert sig.DEFAULT_PREFIX > sig.QI_INDEX + sig.QI_FIXED


def test_channel_block_beyond_the_prefix_is_unknown(tmp_path):
    img = legacy_bytes(tmp_path, long=True)
    res = sig.classify_prefix(img[: LOC1 + 2], len(img), ".eeg")
    assert res["class"] == "unknown" and "prefix_too_short_for_channel_block" in res["flags"]


@pytest.mark.parametrize("data, suffix, size, flag", [
    (bytes(10), ".e", 10, "shorter_than_28_bytes"),
    (bytes(40_000), ".eeg", 40_000, "legacy_tables_absent:no_locations"),
    (bytes(40_000), ".e", 40_000, "legacy_tables_absent:no_locations"),
    (bytes(300), ".eeg", 300, "legacy_tables_absent:file_shorter_than_location_table"),
])
def test_unrecognised_bytes_are_unknown(data, suffix, size, flag):
    res = classify(data, suffix, size)
    assert res["class"] == "unknown" and flag in res["flags"]


def test_zero_index_with_failing_guard_and_no_legacy_tables_is_unknown():
    res = classify(bytes(modern_image(index24=0, n_entries=0)), ".e")
    assert res["class"] == "unknown" and {"qi_guard_fail", "qi_nr_entries_zero"} <= set(res["flags"])


def test_other_suffix_takes_the_dot_e_path_and_is_flagged():
    res = classify(bytes(modern_image(index24=INDEX_AT)), ".dat")
    assert res["class"] == "modern" and "suffix_outside_discovery" in res["flags"]


def test_structural_sub_flags_mirror_the_legacy_findings(tmp_path):
    dup = classify(legacy_bytes(tmp_path, long=True, extra_locs=[(1, LOC1, 6 + 3 * 48)]), ".eeg")
    assert "duplicate_location_ids" in dup["flags"]
    notlargest = classify(legacy_bytes(tmp_path, long=True, extra_locs=[(9, 50_000, 600)]), ".eeg")
    assert "waveform_location_not_largest" in notlargest["flags"]
    tail = classify(legacy_bytes(tmp_path, long=True, trailing=400), ".eeg")
    assert "undeclared_trailing_bytes" in tail["flags"]
    differs = classify(legacy_bytes(tmp_path, long=True, nch=2), ".eeg")
    assert "trace_count_differs_channel_count" in differs["flags"]
    trunc = classify(legacy_bytes(tmp_path, long=True, truncate=36), ".eeg")
    assert "waveform_stream_truncated" in trunc["flags"]


# ------------------------------------------------------------------------------ file access --

def test_classify_file_reads_only_the_prefix_and_never_raises(tmp_path):
    path = tmp_path / "big.eeg"
    path.write_bytes(legacy_bytes(tmp_path, long=True) + bytes(3_000_000))
    res = sig.classify_file(path, 100_000)
    assert res["prefix_bytes"] == 100_000 and res["size"] > 3_000_000 and res["class"] == "eeg_long"
    assert sig.classify_file(tmp_path / "gone.e", 1000) == {"class": "unreadable", "flags": ["os_error_ENOENT"]}
    assert sig.classify_file(tmp_path, 1000)["flags"] == ["not_a_regular_file"]      # a directory: no recursion


# ------------------------------------------------------------------------------------ the CLI --

def paths_file(tmp_path, rows):
    f = tmp_path / "paths.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return f


def test_cli_masks_counts_hides_paths_and_exits_zero_when_all_classified(tmp_path, capsys):
    rows = [{"path": str(tmp_path / f"{SECRET}{i}.eeg")} for i in range(6)]
    for r in rows:
        Path(r["path"]).write_bytes(legacy_bytes(tmp_path, long=True))
    stub = tmp_path / f"{SECRET}s.eeg"
    stub.write_bytes(legacy_bytes(tmp_path))
    rows.append({"path": str(stub), "id": "known-id"})
    out = tmp_path / "o"
    assert sig.main(["--paths-jsonl", str(paths_file(tmp_path, rows)), "--out-dir", str(out)]) == 0
    text = capsys.readouterr().out
    assert "class.eeg_long\t6" in text and "class.eeg_stub\t<5" in text and "UNASSESSABLE" not in text
    assert SECRET not in text and str(tmp_path) not in text and "known-id" not in text
    assert stat.S_IMODE(out.stat().st_mode) == 0o700 and stat.S_IMODE((out / "signatures.jsonl").stat().st_mode) == 0o600
    recs = [json.loads(x) for x in (out / "signatures.jsonl").read_text().splitlines()]
    assert [r["id"] for r in recs] == [f"row{i}" for i in range(6)] + ["known-id"]
    assert SECRET not in json.dumps(recs) and not any("path" in r for r in recs)


def test_cli_unknown_or_unreadable_is_unassessable_and_exits_3(tmp_path, capsys):
    junk = tmp_path / "junk.eeg"
    junk.write_bytes(bytes(40_000))
    rows = [{"path": str(junk)}, {"path": str(tmp_path / "missing.e")}, {"nopath": 1}]
    assert sig.main(["--paths-jsonl", str(paths_file(tmp_path, rows)), "--out-dir", str(tmp_path / "o")]) == 3
    text = capsys.readouterr().out
    assert "class.unknown\t<5" in text and "class.unreadable\t<5" in text and "UNASSESSABLE\t<5" in text
    assert "FileNotFound" not in text and "No such file" not in text and "missing" not in text


def test_cli_refuses_existing_output_dir_and_bad_prefix(tmp_path, capsys):
    (tmp_path / "o").mkdir()
    f = paths_file(tmp_path, [])
    assert sig.main(["--paths-jsonl", str(f), "--out-dir", str(tmp_path / "o")]) == 1
    assert "output_dir_exists" in capsys.readouterr().out
    assert sig.main(["--paths-jsonl", str(f), "--out-dir", str(tmp_path / "p"), "--prefix-bytes", "0"]) == 1
    assert not (tmp_path / "p").exists()


def test_cli_never_writes_next_to_the_originals(tmp_path):
    path = tmp_path / "keep.eeg"
    path.write_bytes(legacy_bytes(tmp_path, long=True))
    before = (sorted(p.name for p in tmp_path.iterdir()), path.read_bytes())
    sig.classify_file(path, sig.DEFAULT_PREFIX)
    assert (sorted(p.name for p in tmp_path.iterdir()), path.read_bytes()) == before


def test_channel_block_beyond_prefix_uses_one_bounded_read(tmp_path, monkeypatch):
    path = build(tmp_path, ramp(400), name="offset.eeg", fs=1)
    original = sig.os.pread
    requests = []

    def tracked(fd, length, offset):
        requests.append((length, offset))
        return original(fd, length, offset)

    monkeypatch.setattr(sig.os, "pread", tracked)
    assert sig.classify_file(path, LOC1 + 2)["class"] == "eeg_long"
    assert requests == [(LOC1 + 2, 0), (6, LOC1)]
