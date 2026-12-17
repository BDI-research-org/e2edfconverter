"""QA: route selection in ``header.read_nervus_header`` (pinned release 8f2869f).

The route is chosen only from the file suffix and two byte fields, never from a date:

  * ``.eeg`` (case-insensitive)               -> legacy_eeg.py          (header.py:2171)
  * u32 at byte 24 != 0                         -> modern reader, no fallback (header.py:2182-2186, 2267+)
  * u32 at byte 24 == 0 ("zero header index")   -> modern attempt at the FIXED offsets 172 / 172_208 (route B), guarded
    by ``indexIdx > 0 and nrEntries > 0 and indexIdx < file_size`` (header.py:2196-2201); any exception (``except
    Exception: pass``, header.py:2254-2255) or a failed guard falls to legacy.py (header.py:2256-2265).

Already covered elsewhere and NOT repeated here: PARSE-01 (test_qa_parse.py:366 fallback not logged, :382 modern error
lost when both parsers fail). New here: route B on a synthetic modern file, the date-independence of the route, and
ROUTE-02 (wrong data, not just a missing log line).

Defect convention: confirmed defect = xfail(strict=True) with its id in the name and reason; unverifiable real-data
hypothesis = visible skip.
"""

from __future__ import annotations

import ast
import inspect
import struct
import textwrap
from pathlib import Path

import pytest

from nicolet_e2edf.nicolet import header as hdr
from nicolet_e2edf.tests.qa.test_qa_parse import build_legacy

INDEX_AT = 172_300          # synthetic main-index block (any offset inside the file works)


def modern_image(*, index24=0, n_entries=1, index_idx=INDEX_AT, size=172_400, with_block=True) -> bytearray:
    """A minimal modern-layout image: zero static packets, QI index at 172_208, one empty main-index record."""
    buf = bytearray(size)
    struct.pack_into("<I", buf, 24, index24)
    struct.pack_into("<I", buf, 172, 0)
    struct.pack_into("<IIIIQ", buf, 172_208, n_entries, 0, index_idx, 0, 0)
    if with_block and index_idx + 40 <= size:
        struct.pack_into("<Q", buf, index_idx, 1)
        struct.pack_into("<QQQ", buf, index_idx + 8, 0, 0, 0)
        struct.pack_into("<Q", buf, index_idx + 32, 0)
    return buf


@pytest.fixture
def no_ts_table(monkeypatch):
    # a synthetic file carries no TSInfo packet; the existing release-boundary tests patch it the same way
    monkeypatch.setattr(hdr, "_read_tsinfo_packets", lambda *a: [])


def test_route_b_zero_index_with_valid_modern_tables_is_modern(tmp_path, no_ts_table):
    p = tmp_path / "z.e"
    p.write_bytes(modern_image(index24=0))
    _, h = hdr.read_nervus_header(p)
    assert h.format == "nicolet-e" and h.QIIndex["indexIdx"] == INDEX_AT


def test_route_b_and_nonzero_index_give_the_same_modern_format_pinned(tmp_path, no_ts_table):
    a, b = tmp_path / "zero.e", tmp_path / "nonzero.e"
    a.write_bytes(modern_image(index24=0))
    b.write_bytes(modern_image(index24=INDEX_AT))
    assert hdr.read_nervus_header(a)[1].format == hdr.read_nervus_header(b)[1].format == "nicolet-e"


def test_route_b_ignores_include_qi_index2_pinned(tmp_path, no_ts_table, monkeypatch):
    """Route B never calls _read_qi_index2 (header.py:2186-2252 vs :2267): QIIndex2 is [] even by default."""
    monkeypatch.setattr(hdr, "_read_qi_index2", lambda h, q: [{"sentinel": True}])
    a, b = tmp_path / "zero.e", tmp_path / "nonzero.e"
    a.write_bytes(modern_image(index24=0))
    b.write_bytes(modern_image(index24=INDEX_AT))
    assert hdr.read_nervus_header(b)[1].QIIndex2 == [{"sentinel": True}]
    assert hdr.read_nervus_header(a)[1].QIIndex2 == []


@pytest.mark.parametrize("kwargs", [dict(n_entries=0), dict(index_idx=0), dict(index_idx=10**9, with_block=False)])
def test_zero_index_with_failing_guard_is_reported_as_unsupported_legacy_pinned(tmp_path, no_ts_table, kwargs):
    """nrEntries == 0, indexIdx == 0 or indexIdx >= file size: the guard fails and the file is rejected as 'legacy'."""
    p = tmp_path / "g.e"
    p.write_bytes(modern_image(index24=0, **kwargs))
    with pytest.raises(ValueError, match="Unsupported legacy Nicolet file format"):
        hdr.read_nervus_header(p)


def test_legacy_structure_routes_legacy_whatever_its_date_pinned(tmp_path):
    """No date is consulted: the default 2021 date of build_legacy still takes the legacy route."""
    _, h = hdr.read_nervus_header(build_legacy(tmp_path / "recent.e", date=(15, 6, 2021)))
    assert h.format == "nervus-legacy-e"
    _, h = hdr.read_nervus_header(build_legacy(tmp_path / "old.e", date=(15, 6, 1995)))
    assert h.format == "nervus-legacy-e"


def test_nonzero_index_is_modern_whatever_the_legacy_looking_tables_or_date(tmp_path):
    img = bytearray(build_legacy(tmp_path / "l.e", date=(1, 2, 1995)).read_bytes())
    struct.pack_into("<I", img, 24, 5)
    p = tmp_path / "nz.e"
    p.write_bytes(bytes(img))
    with pytest.raises(Exception) as info:                 # modern reader on legacy bytes: loud, never the legacy route
        hdr.read_nervus_header(p)
    assert "legacy" not in str(info.value).lower()


def test_route_selection_source_has_no_date_predicate():
    """No branch condition of read_nervus_header mentions a date/year/time (the header.date uses are data, not routing)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(hdr.read_nervus_header)))
    tests = [ast.dump(n.test).lower() for n in ast.walk(tree) if isinstance(n, ast.If)]
    assert tests and not [t for t in tests if any(w in t for w in ("date", "year", "time"))]
    assert any("suffix" in t for t in tests) and any("index_idx" in t for t in tests)


def _legacy_looking_modern(tmp_path) -> Path:
    """Valid modern QI/main-index tables (guard passes) PLUS plausible legacy tables at 336 / 24914."""
    legacy = build_legacy(tmp_path / "l.e").read_bytes()
    img = modern_image(index24=0)
    img[336:26_128] = legacy[336:26_128]                  # legacy section/location tables, start/channel blocks, samples
    struct.pack_into("<I", img, 172, 0)
    p = tmp_path / "both.e"
    p.write_bytes(bytes(img))
    return p


@pytest.mark.xfail(strict=True, reason="ROUTE-02: zero-index route B passed its guard (valid QI index, main index read) and a later "
                                       "modern reader raised; `except Exception: pass` (header.py:2254) then lets a plausible legacy "
                                       "table win, returning format nervus-legacy-e with legacy-decoded WRONG data instead of "
                                       "surfacing the modern failure (distinct from PARSE-01, which is only the missing log line)")
def test_route02_late_modern_failure_must_not_return_a_legacy_header(tmp_path, monkeypatch, no_ts_table):
    def boom(*a, **k):
        raise RuntimeError("MODERN-LATE-FAILURE-MARKER")

    monkeypatch.setattr(hdr, "_read_events", boom)
    p = _legacy_looking_modern(tmp_path)
    try:
        _, h = hdr.read_nervus_header(p)
    except Exception:
        return                                              # loud failure is the acceptable behaviour
    assert h.format != "nervus-legacy-e"


@pytest.mark.skip(reason="needs the real files: 5 catalogue-sampled .e with u32@24 == 0 whose modern tables parsed. Measure per file "
                         "(no path/label): u32@24, QI nrEntries/indexIdx (u32@172_208/172_216), whether u32@24 == indexIdx for "
                         "non-zero-index files of the same producer, and file size; that settles whether u32@24 == 0 is a "
                         "producer variant (expected behaviour) or a header the converter should repair")
def test_real_zero_header_index_modern_files_hypothesis():
    raise AssertionError("unreachable")
