"""InfoChangeStream entries, fragmented dynamic packets and TSInfo table completeness."""

from __future__ import annotations

import struct
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import BytesIO

import numpy as np
import pytest

from nicolet_e2edf.nicolet import header as hdr
from nicolet_e2edf.nicolet.types import MainIndexEntry, SegmentInfo, StaticPacket

TS_GUID = "{A271CCCB-515D-4590-B6A1-DC170C8D6EE2}"
DERIVATION_GUID = "{8A19AA48-BEA0-40D5-B89F-667FC578D635}"
UNKNOWN_GUID = "{11111111-2222-3333-4444-555555555555}"
INFO_SECTION = 1
TS_SECTION = 2
OTHER_SECTION = 3
OLE_BASE_DAYS = 44_000.0  # 2020-06-18 00:00 UTC


def guid_bytes(pretty: str) -> bytes:
    """Inverse of ``_mixed_endian_guid`` (first three fields are little-endian)."""
    h = pretty.strip("{}").replace("-", "")
    raw = bytes.fromhex(h)
    return raw[3::-1] + raw[5:3:-1] + raw[7:5:-1] + raw[8:]


def utf16(text: str, units: int) -> bytes:
    return text.encode("utf-16le").ljust(units * 2, b"\x00")


def ts_entry(label: str, rate: float, resolution: float = 0.5) -> bytes:
    body = utf16(label, 64) + utf16("Sens", 32) + utf16("Ref", 4)
    body += bytes(hdr.TS_ENTRY_RESERVED)
    body += struct.pack("<dddd", 0.5, 70.0, rate, resolution)
    body += struct.pack("<HH", 0, 0) + struct.pack("<d", 0.0)
    return body.ljust(hdr.TS_ENTRY_STRIDE, b"\x00")


def ts_packet(labels: list[str]) -> bytes:
    """A dynamic TSInfo packet: 24-byte prefix, count at 752, entries at 760."""
    entries = b"".join(ts_entry(label, 256.0) for label in labels)
    body = bytearray(760)
    body[16:24] = struct.pack("<Q", 760 + len(entries) - 24)
    body[752:756] = struct.pack("<I", len(labels))
    return bytes(body) + entries


class Container:
    """A byte image with an InfoChangeStream and sectioned packet streams."""

    def __init__(self) -> None:
        self.image = bytearray(b"\xee" * 64)
        self.index: list[MainIndexEntry] = []

    def place(self, section_idx: int, payload: bytes) -> None:
        offset = len(self.image)
        self.image.extend(payload)
        self.image.extend(b"\xee" * 7)  # gap, so fragments are not contiguous in the file
        self.index.append(MainIndexEntry(section_idx, offset, len(payload), len(payload)))

    def stream(self, section_idx: int, payload: bytes, cuts: list[int]) -> None:
        bounds = [0, *cuts, len(payload)]
        for a, b in zip(bounds, bounds[1:], strict=False):
            self.place(section_idx, payload[a:b])

    def read(self, statics: list[StaticPacket]):
        handle = BytesIO(bytes(self.image))
        return hdr._read_dynamic_packets(handle, statics, self.index)


def info_entry(guid: str, start: int, size: int, frac: float = 0.25) -> bytes:
    return struct.pack("<16sddQQ", guid_bytes(guid), OLE_BASE_DAYS, frac, start, size)


def statics(*extra: StaticPacket) -> list[StaticPacket]:
    return [
        StaticPacket(tag="InfoChangeStream", index=1, IDStr="InfoChangeStream"),
        StaticPacket(tag=TS_GUID, index=TS_SECTION, IDStr="TSGUID"),
        *extra,
    ]


def build(
    packet: bytes,
    *,
    cuts: list[int],
    start: int = 0,
    size: int | None = None,
    lead: int = 0,
    extra_entries: bytes = b"",
) -> Container:
    c = Container()
    entries = info_entry(TS_GUID, lead + start, len(packet) if size is None else size)
    c.place(INFO_SECTION, entries + extra_entries)
    # InfoChangeStream is main-index position 1 (static packet index 1).
    c.index[0] = MainIndexEntry(
        INFO_SECTION, c.index[0].offset, len(entries + extra_entries), len(entries + extra_entries)
    )
    c.stream(TS_SECTION, bytes(lead) + packet, cuts)
    return c


def test_entries_are_forty_eight_bytes_and_decode_without_a_third_date() -> None:
    packet = ts_packet(["Fp1", "Fp2"])
    second = info_entry(UNKNOWN_GUID, 5, 0, frac=0.75)
    c = build(packet, cuts=[300], extra_entries=second)
    dynamic = c.read(statics())
    assert [p["guidAsStr"] for p in dynamic] == [TS_GUID, UNKNOWN_GUID]
    assert [p["IDStr"] for p in dynamic] == ["TSGUID", "UNKNOWN"]
    assert dynamic[1]["internalOffsetStart"] == 5 and dynamic[1]["packetSize"] == 0
    assert dynamic[0]["packetSize"] == len(packet)
    assert dynamic[0]["datefrac"] is None
    assert dynamic[0]["offset"] == c.index[0].offset + 48
    assert dynamic[1]["offset"] == c.index[0].offset + 96


def test_timestamp_semantics_are_unchanged() -> None:
    c = build(ts_packet(["Fp1"]), cuts=[])
    (packet,) = c.read(statics())
    seconds = OLE_BASE_DAYS * hdr.DAY_SECONDS + 0.25 - hdr.DATETIME_MINUS_FACTOR
    assert packet["date"] == hdr._safe_posix_datetime(seconds)
    ole_epoch = datetime(1899, 12, 30, tzinfo=timezone.utc)
    expected = ole_epoch + timedelta(days=OLE_BASE_DAYS, seconds=0.25)
    assert packet["date"].replace(tzinfo=None) == expected.replace(tzinfo=None)


@pytest.mark.parametrize("cuts", [[], [100], [759], [760], [700, 1400], [1, 2, 3, 1500]])
def test_fragmented_packet_reassembles_complete_with_every_entry(cuts: list[int]) -> None:
    labels = ["Fp1", "Fp2", "C3", "C4"]
    packet = ts_packet(labels)
    cuts = [cut for cut in cuts if cut < len(packet)]
    c = build(packet, cuts=cuts, lead=0)
    (dynamic,) = c.read(statics())
    assert dynamic["data"] == packet
    assert dynamic["dataComplete"] is True
    entries = hdr._parse_tsinfo_entries(dynamic["data"], 752, 760)
    assert [e.label for e in entries] == labels
    assert [e.samplingRate for e in entries] == [256.0] * 4


def test_packet_that_starts_inside_a_section_and_spans_three_sections() -> None:
    packet = ts_packet(["A1", "A2", "B1"])
    lead = 321
    c = build(packet, cuts=[lead + 200, lead + 900], start=0, lead=lead)
    (dynamic,) = c.read(statics())
    assert dynamic["data"] == packet and dynamic["dataComplete"]


def test_two_packets_from_one_stream_keep_their_own_ranges() -> None:
    first, second = ts_packet(["Fp1", "Fp2"]), ts_packet(["O1", "O2", "Cz"])
    stream = first + second
    c = Container()
    entries = info_entry(TS_GUID, 0, len(first)) + info_entry(TS_GUID, len(first), len(second))
    c.place(INFO_SECTION, entries)
    c.stream(TS_SECTION, stream, [500, len(first) + 10])
    dynamic = c.read(statics())
    assert [p["data"] for p in dynamic] == [first, second]
    tables = [[e.label for e in hdr._parse_tsinfo_entries(p["data"], 752, 760)] for p in dynamic]
    assert tables == [["Fp1", "Fp2"], ["O1", "O2", "Cz"]]


def test_a_tsinfo_packet_the_sections_cannot_cover_is_rejected() -> None:
    packet = ts_packet(["Fp1", "Fp2"])
    c = build(packet, cuts=[400], size=len(packet) + 552)
    with pytest.raises(hdr.IncompleteDynamicPacketError, match="of .* declared bytes"):
        c.read(statics())


def test_a_truncated_non_tsinfo_packet_is_flagged_not_rejected() -> None:
    c = Container()
    c.place(INFO_SECTION, info_entry(DERIVATION_GUID, 0, 500))
    c.stream(OTHER_SECTION, b"x" * 300, [])
    extra = StaticPacket(tag=DERIVATION_GUID, index=OTHER_SECTION, IDStr="DERIVATIONGUID")
    (dynamic,) = c.read(statics(extra))
    assert dynamic["data"] == b"x" * 300 and dynamic["dataComplete"] is False


@pytest.mark.parametrize("length", [1, 47, 49, 56, 100])
def test_partial_info_change_entry_is_rejected(length: int) -> None:
    c = Container()
    c.place(INFO_SECTION, bytes(length))
    with pytest.raises(ValueError, match="not a multiple of the 48-byte entry"):
        c.read(statics())


def test_truncated_tsinfo_table_is_rejected_not_shortened() -> None:
    packet = ts_packet(["Fp1", "Fp2", "C3"])
    assert len(hdr._parse_tsinfo_entries(packet, 752, 760)) == 3
    for cut in (1, 100, 551, 552, 553, 1104):
        with pytest.raises(ValueError, match="declares 3 entries"):
            hdr._parse_tsinfo_entries(packet[: len(packet) - cut], 752, 760)


def test_count_larger_than_the_data_is_rejected() -> None:
    packet = bytearray(ts_packet(["Fp1"]))
    packet[752:756] = struct.pack("<I", 0xFFFFFFFF)
    with pytest.raises(ValueError, match="holds only 1 complete entries"):
        hdr._parse_tsinfo_entries(bytes(packet), 752, 760)


def test_buffer_without_a_count_field_still_parses_as_empty() -> None:
    assert hdr._parse_tsinfo_entries(b"\x00" * 100, 752, 760) == []


def test_tsinfo_packets_use_every_complete_dynamic_table() -> None:
    packet = ts_packet(["Fp1", "Fp2", "C3"])
    c = build(packet, cuts=[400, 1000])
    dynamic = c.read(statics())
    tables = hdr._read_tsinfo_packets(BytesIO(bytes(c.image)), statics(), dynamic, c.index)
    assert [len(t["entries"]) for t in tables] == [3]
    assert tables[0]["source"] == "dynamic"


def test_static_tsinfo_table_must_also_be_complete() -> None:
    static_buffer = bytearray(736) + b"".join(ts_entry(x, 256.0) for x in ("Fp1", "Fp2"))
    static_buffer[728:732] = struct.pack("<I", 2)
    payload = bytes(16) + struct.pack("<Q", len(static_buffer)) + bytes(static_buffer)
    c = Container()
    c.place(TS_SECTION, payload)
    ok = hdr._read_tsinfo_packets(BytesIO(bytes(c.image)), statics(), [], c.index)
    assert [e.label for e in ok[0]["entries"]] == ["Fp1", "Fp2"]
    short = bytearray(payload)
    short[16:24] = struct.pack("<Q", len(static_buffer) - 552)
    c2 = Container()
    c2.place(TS_SECTION, bytes(short[: len(short) - 552]))
    with pytest.raises(ValueError, match="declares 2 entries"):
        hdr._read_tsinfo_packets(BytesIO(bytes(c2.image)), statics(), [], c2.index)


def test_corrected_tsinfo_can_change_width_between_segments(tmp_path):
    from nicolet_e2edf.nicolet import cli
    from nicolet_e2edf.nicolet.types import NervusHeader

    first, second = ts_packet(["Fp1", "Fp2"]), ts_packet(["Fp1"])
    c = build(first + second, cuts=[500], size=len(first),
              extra_entries=info_entry(TS_GUID, len(first), len(second), frac=2.0))
    c.place(3, b"".join(struct.pack("<ddd", OLE_BASE_DAYS + t / 86400, 0, 1)
                       + bytes(128) for t in (1, 3)))
    packets = statics(StaticPacket("SegmentStream", 3, "SegmentStream"))
    with BytesIO(bytes(c.image)) as handle:
        dynamic = hdr._read_dynamic_packets(handle, packets, c.index)
        tables = hdr._read_tsinfo_packets(handle, packets, dynamic, c.index)
        segments = hdr._read_segments(handle, packets, c.index, tables)
    assert [len(seg.sampleCount) for seg in segments] == [2, 1]
    header = NervusHeader(filename=tmp_path / "fixture.e", Segments=segments)
    assert hdr._build_public_header(header)["label"] == ["Fp1", "Fp2"]
    with pytest.raises(ValueError, match="Segment 2 has 1 channel slots"):
        cli._require_constant_identity(header, [1, 2])


def test_zero_index_modern_parser_error_survives(tmp_path, monkeypatch):
    path = tmp_path / "modern.e"
    path.write_bytes(bytes(1024))
    monkeypatch.setattr(hdr, "_read_static_packets", lambda _: statics())
    monkeypatch.setattr(hdr, "_read_qi_index", lambda *_: {"indexIdx": 128, "nrEntries": 1})
    monkeypatch.setattr(hdr, "_read_main_index", lambda *_: [MainIndexEntry(1, 64, 56, 56)])
    monkeypatch.setattr(hdr, "_read_info_guids", lambda *_: [])
    with pytest.raises(ValueError, match="no unique supported entry layout"):
        hdr.read_nervus_header(path)


@pytest.mark.parametrize("stride", [48, 56])
def test_fixed_qi_info_changes_are_fragmented_by_section_and_validate_layout(stride):
    c = Container()
    c.place(OTHER_SECTION, b"wrong positional entry")
    payload = ts_packet(["Fp1"])
    if stride == 48:
        entry = info_entry(TS_GUID, 11, len(payload))
    else:
        entry = struct.pack("<16sdddQQ", guid_bytes(TS_GUID), OLE_BASE_DAYS, 0.25, 0.5,
                            11, len(payload))
    c.stream(INFO_SECTION, entry, [19])
    c.stream(TS_SECTION, b"\x00" * 11 + payload, [400, 900])
    (decoded,) = hdr._read_dynamic_packets(
        BytesIO(c.image), statics(), c.index, fixed_qi_file_size=len(c.image)
    )
    assert decoded["guidAsStr"] == TS_GUID
    assert decoded["data"] == payload and decoded["dataComplete"]
    assert decoded["datefrac"] == (None if stride == 48 else 0.5)


@pytest.mark.parametrize(("guid", "offset"), [(UNKNOWN_GUID, 0), (TS_GUID, 1)])
def test_fixed_qi_layout_rejects_bad_guid_or_range(guid, offset):
    payload = ts_packet(["Fp1"])
    c = Container()
    c.place(INFO_SECTION, info_entry(guid, offset, len(payload)))
    c.place(TS_SECTION, payload)
    with pytest.raises(ValueError, match="no unique supported entry layout"):
        hdr._read_dynamic_packets(BytesIO(c.image), statics(), c.index, fixed_qi_file_size=len(c.image))


@pytest.mark.parametrize("changed", ["label", "activeSensor", "refSensor", None])
def test_changed_sensor_table_keeps_metadata_readable_but_is_not_converted(tmp_path, monkeypatch, changed):
    """The second slot is switched off, so only the table comparison can see its change."""
    from nicolet_e2edf.nicolet import cli
    from nicolet_e2edf.nicolet.types import NervusHeader

    first = hdr._parse_tsinfo_entries(ts_packet(["Fp1", "Fp2"]), 752, 760)
    assert [e.label for e in first] == ["Fp1", "Fp2"]
    second = [first[0], replace(first[1], **{changed: "X"})] if changed else list(first)
    segments = [SegmentInfo(
        dateOLE=0.0, date=datetime(2020, 1, 1) + timedelta(seconds=t), duration=1.0,
        chName=["Fp1", "Fp2"], refName=["REF"] * 2, samplingRate=np.array([4.0, 4.0]), scale=np.ones(2),
        sampleCount=np.array([4, 4]), eegOffset=np.zeros(2)) for t in (0, 1)]
    header = NervusHeader(filename=tmp_path / "x.e", Segments=segments, TSInfoBySegment=[first, second],
                          ChannelInfo=[{"bOn": True}, {"bOn": False}])
    public = hdr._build_public_header(header)
    assert public["Fs"] == 4.0
    monkeypatch.setattr(cli, "read_nervus_header", lambda *_, **__: (public, header))
    monkeypatch.setattr(cli, "read_nervus_data", lambda p, h, channels=None, **_: np.zeros((len(channels), 8), np.float32))
    if changed:
        with pytest.raises(RuntimeError, match="Channel table lists other"):
            cli.convert_file(tmp_path / "x.e", tmp_path, [])
        assert not list(tmp_path.glob("*.edf"))
    else:
        assert cli.convert_file(tmp_path / "x.e", tmp_path, []).exists()
