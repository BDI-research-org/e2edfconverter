"""QA: legacy annotation-section parsing (legacy_eeg.py:78-159, legacy.py:75-156).

The walk reads ``sections[id 4].rec`` records, dispatching on a leading u16 record type (1, 2, 3). Types 1 and 2 are
skipped without an event, type 3 yields one event, and ANY OTHER TYPE hits ``else: break`` (legacy_eeg.py:157-158,
legacy.py:154-155): the remaining records are dropped with no log, no warning and no error, and the header is accepted.
A record's size is only known per type, so the walk cannot resynchronise: the correct behaviour is to say so.

Defect ids: LEG-ANN-01 (.eeg route), LEG-ANN-02 (.e route). Synthetic mechanism only: whether real files contain unknown
record types is a real-data hypothesis (visible skip at the end).
"""

from __future__ import annotations

import logging
import warnings

import pytest

from nicolet_e2edf.nicolet import header as hdr
from nicolet_e2edf.tests.qa.test_qa_legacy_raw import ann_record, build, ramp

ROUTES = [("a.eeg", "nervus-eeg"), ("a.e", "nervus-legacy-e")]


def events_of(tmp_path, name, records):
    _, h = hdr.read_nervus_header(build(tmp_path, ramp(), name=name, annotations=records))
    return h


@pytest.mark.parametrize("name, fmt", ROUTES)
def test_known_record_types_yield_only_type3_events_pinned(tmp_path, name, fmt):
    h = events_of(tmp_path, name, [ann_record(3), ann_record(2), ann_record(1), ann_record(3)])
    assert h.format == fmt and len(h.Events) == 2


@pytest.mark.parametrize("name, fmt", ROUTES)
def test_unknown_record_type_drops_the_rest_silently_pinned(tmp_path, name, fmt):
    """What happens today: [3, 7, 3] -> one event, header accepted, nothing logged (documents the mechanism)."""
    h = events_of(tmp_path, name, [ann_record(3), ann_record(7), ann_record(3)])
    assert h.format == fmt and len(h.Events) == 1


def _loud(tmp_path, name, caplog):
    records = [ann_record(3), ann_record(7), ann_record(3)]
    with warnings.catch_warnings(record=True) as caught, caplog.at_level(logging.DEBUG):
        warnings.simplefilter("always")
        try:
            h = events_of(tmp_path, name, records)
        except Exception:
            return True                                       # refusing the file is loud
        complete = len(h.Events) == 2
    return complete or bool(caught) or any(r.levelno >= logging.WARNING for r in caplog.records)


@pytest.mark.xfail(strict=True, reason="LEG-ANN-01: legacy_eeg.py:157-158 `else: break` stops the annotation walk at an unknown "
                                       "record type with no warning/log/error; later type-3 events are lost without trace")
def test_leg_ann_01_eeg_route_unknown_record_type_must_not_stop_silently(tmp_path, caplog):
    assert _loud(tmp_path, "a.eeg", caplog)


@pytest.mark.xfail(strict=True, reason="LEG-ANN-02: legacy.py:154-155 `else: break` stops the annotation walk at an unknown "
                                       "record type with no warning/log/error; later type-3 events are lost without trace")
def test_leg_ann_02_e_route_unknown_record_type_must_not_stop_silently(tmp_path, caplog):
    assert _loud(tmp_path, "a.e", caplog)


@pytest.mark.parametrize("name, fmt", ROUTES)
def test_overdeclared_record_count_over_zero_padding_stops_silently_pinned(tmp_path, name, fmt):
    """Same mechanism: a declared count above the records present reads zero padding as record type 0 -> silent break."""
    _, h = hdr.read_nervus_header(build(tmp_path, ramp(), name=name, annotations=[ann_record(3)], ann_rec=3))
    assert h.format == fmt and len(h.Events) == 1


@pytest.mark.skip(reason="real-data hypothesis: whether any real legacy recording carries an annotation record type other than 1/2/3. "
                         "Measure per file with qa_legacy_raw ANNOT (reason unknown_record_type_stops_reading_silently, count of "
                         "walked vs declared records and the offending type value, no text). The record size of a type outside "
                         "1/2/3 is not in the repo: needs_vendor_reference")
def test_real_files_with_unknown_annotation_record_types_hypothesis():
    raise AssertionError("unreachable")
