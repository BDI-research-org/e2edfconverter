"""Acceptance of the combined release: complete binary ``.e`` files through the unpatched command line.

Other tests replace the header reader or call single functions. Here the file has static packets, a main
index, dynamic channel tables, segments, a hypnogram and int16 streams, and only ``cli.main`` is called.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from nicolet_e2edf.nicolet import cli
from nicolet_e2edf.nicolet import header as hdr
from nicolet_e2edf.tests.qa.edf_oracle import decode
from nicolet_e2edf.tests.test_info_change_stream import OLE_BASE_DAYS, TS_GUID, guid_bytes, ts_entry

SLEEP_GUID = next(guid for guid, name in hdr.STATIC_PACKET_ID_MAP.items() if name == "SLEEPSCOREINFOGUID")
RATE, SCALE = 8, 0.5
SEGMENTS = ((0, 100), (150, 100))  # clock start and length in seconds: 50 s are missing between them


def table(labels, sensors=None):
    entries = b"".join(
        ts_entry(label, float(RATE), SCALE).replace("Sens".encode("utf-16le"), sensor.encode("utf-16le"), 1)
        for label, sensor in zip(labels, sensors or ["Sens"] * len(labels), strict=True)
    )
    body = bytearray(760)
    body[16:24] = struct.pack("<Q", 760 + len(entries) - 24)
    body[752:756] = struct.pack("<I", len(labels))
    return bytes(body) + entries


def recording(path, later=None, sensors=None, first=("C3", "C4"), seed=0, zero_index=False, epochs=(1, 2, 4, 6)):
    """``later``: labels from the second segment on. Returns the stored counts, channels by samples."""
    tables = [table(first)] + ([table(later or first, sensors)] if later or sensors else [])
    slots = max(len(first), len(later or first))
    counts = np.random.default_rng(seed).integers(-900, 900, (slots, RATE * sum(s for _, s in SEGMENTS)), "<i2", endpoint=True)
    changes, start = b"", 0
    for number, stored in enumerate(tables):
        # The second table is dated between the two segments.
        changes += struct.pack("<16sddQQ", guid_bytes(TS_GUID), OLE_BASE_DAYS, (-60.0, 120.0)[number], start, len(stored))
        start += len(stored)
    segments = b"".join(struct.pack("<ddd", OLE_BASE_DAYS + at / 86400, 0, seconds) + bytes(128) for at, seconds in SEGMENTS)
    hypnogram = struct.pack("<III", 0, 30, 0) + b"".join(struct.pack("<III", 2, 30, n) for n in epochs)
    # InfoChangeStream is found by its position in the main index, so it is section 1 and comes first.
    sections = [("InfoChangeStream", changes), (TS_GUID, b"".join(tables)), ("SegmentStream", segments), (SLEEP_GUID, b""),
                ("{11111111-2222-3333-4444-555555555555}", hypnogram), *((str(i), counts[i].tobytes()) for i in range(slots))]
    image = bytearray(172_300)
    struct.pack_into("<I", image, 172, len(sections))
    index = b""
    for number, (tag, payload) in enumerate(sections, 1):
        at = 176 + 84 * (number - 1)
        image[at:at + 84] = tag.encode("utf-16le").ljust(80, b"\0") + struct.pack("<I", number)
        index += struct.pack("<QQQ", number, len(image), len(payload) << 32 | len(payload))
        image += payload
    struct.pack_into("<IIIIQ", image, 172_208, len(sections), 0, len(image), 0, 0)
    struct.pack_into("<I", image, 24, 0 if zero_index else len(image))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(image) + struct.pack("<Q", len(sections)) + index + bytes(8))
    return counts


def run(source, out, *options):
    return cli.main(["--in", str(source), "--out", str(out), "--json-sidecar", *options])


def content(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()} if folder.exists() else {}


REFUSED = {
    "relabelled": dict(later=("C3", "T3")),
    "other sensor": dict(sensors=("Sens", "Othr")),
    "fewer slots": dict(later=("C3",)),
    "more slots": dict(later=("C3", "C4", "Cz")),
}


@pytest.mark.parametrize("zero_index", [False, True])
def test_constant_table_is_converted_exactly(tmp_path, caplog, zero_index):
    counts = recording(tmp_path / "in/a.e", zero_index=zero_index)
    assert run(tmp_path / "in/a.e", tmp_path / "out") == 0
    assert sorted(content(tmp_path / "out")) == ["a.edf", "a.json"]
    edf = decode(tmp_path / "out/a.edf")
    signals = edf.data_signals()
    assert [s.label for s in signals] == ["C3", "C4"]
    for stored, signal in zip(counts, signals, strict=True):
        step = (signal.physmax - signal.physmin) / (signal.digmax - signal.digmin)
        physical = signal.physmin + (signal.digital.astype(float).ravel() - signal.digmin) * step
        assert np.abs(physical - stored * SCALE).max() <= step / 2 * (1 + 1e-9)
    from nicolet_e2edf.tests.qa.test_qa_events_hypno import decode_tals, user_tals

    marks = sorted((float(t[1]), t[3][0].split(":")[0]) for t in user_tals(decode_tals(tmp_path / "out/a.edf")[2]))
    # Epoch 4 lies in the gap by the clock and epoch 6 after it. Both stay where production puts them (HYPNO-2 is open).
    assert marks == [(0.0, "Sleep stage N2"), (30.0, "Sleep stage N2"), (90.0, "Sleep stage N2"), (100.0, "Recording gap"),
                     (150.0, "Sleep stage N2")]
    assert any("not established" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("zero_index", [False, True])
@pytest.mark.parametrize("change", REFUSED)
def test_changed_table_is_refused_and_its_metadata_stays_readable(tmp_path, change, zero_index):
    source = tmp_path / "in/b.e"
    recording(source, zero_index=zero_index, **REFUSED[change])
    public, header = hdr.read_nervus_header(source)
    assert public["Fs"] == RATE and public["label"] == ["C3", "C4"] and header.startDateTime == header.Segments[0].date
    assert [segment.duration for segment in header.Segments] == [100.0, 100.0] and len(header.SleepScores[0].epochs) == 4
    assert (public["nSamples"] is None) == ("slots" in change)
    for options in ((), ("--split-by-segment",), ("--resample-to", "4"), ("--overwrite",)):
        assert run(source, tmp_path / "out", *options) == 1
        assert content(tmp_path / "out") == {}


def test_batch_reports_the_refusal_converts_the_rest_and_replaces_only_with_permission(tmp_path):
    folder, out = tmp_path / "in", tmp_path / "out"
    recording(folder / "a.e")
    recording(folder / "b.e")
    recording(folder / "c.e", seed=2)
    assert run(folder, out) == 0
    first = content(out)
    assert sorted(first) == ["a.edf", "a.json", "b.edf", "b.json", "c.edf", "c.json"]

    # The originals change: a has other samples, b now has a table that changes.
    recording(folder / "a.e", seed=1)
    recording(folder / "b.e", later=("C3", "T3"))
    assert run(folder, out) == 1 and content(out) == first
    assert run(folder, out, "--overwrite") == 1  # because of b, whose earlier pair stays
    second = content(out)
    assert sorted(second) == sorted(first)
    assert {name for name in first if first[name] != second[name]} == {"a.edf"}
