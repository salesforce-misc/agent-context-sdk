import json
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from agentic_context import Record, SessionManager
from agentic_context.lineage import (
    LINEAGE_ATTRIBUTE_KEY,
    LineageEvent,
    UnitReference,
    lineage_content_digest,
    observe_model_admission,
    observe_model_citations,
)


def coverage():
    return LineageEvent(kind="coverage", boundary="sdk", config_digest="a" * 64,
                        run_id="a" * 32, request_id="b" * 32, attempt_id="c" * 32,
                        complete=False, lost_count=0)


def record(event, **overrides):
    return Record(**{
        "event_id": "legacy-adapter-fallback", "session_id": "session", "agent_id": "agent",
        "category": "Trace", "interaction_id": "turn", "event_type": "context_lineage",
        "timestamp": datetime.now(timezone.utc), "lineage": event,
        **overrides,
    })


def test_attribute_text_preserves_existing_values_and_retry_identity():
    old = '{"test_probe":{"precise":0.1234567890123456789,"items":[null,true,1]}}'
    r = record(coverage(), variable={"AttributeText": old, "Name": "trace"},
               metadata={"internal": "never-export-this"})
    first, = SessionManager._to_beacon_entries([r], "owner")
    second, = SessionManager._to_beacon_entries([r], "owner")
    assert first == second
    assert first["id"] == r.lineage.entry_id
    assert "additionalText" not in first
    assert "0.1234567890123456789" in first["variable"]["AttributeText"]
    attrs = json.loads(first["variable"]["AttributeText"])
    assert attrs["test_probe"]["items"] == [None, True, 1]
    assert attrs[LINEAGE_ATTRIBUTE_KEY]["complete"] is False
    assert type(attrs[LINEAGE_ATTRIBUTE_KEY]["lostCount"]) is int
    assert attrs[LINEAGE_ATTRIBUTE_KEY]["eventId"] == r.lineage.event_id
    assert "never-export-this" not in json.dumps(first)
    next_event, = SessionManager._to_beacon_entries([record(coverage())], "owner")
    assert first["id"] != next_event["id"]
    assert "id" not in SessionManager._to_beacon_entries([record(None)], "owner")[0]


@pytest.mark.parametrize("existing", ["[]", '{"x":NaN}', '{"x":0,"x":1}',
                                     '{"ace.context_lineage":null}', "invalid", " " * 8193])
def test_attribute_text_refuses_ambiguous_or_occupied_namespace(existing):
    with pytest.raises(ValueError):
        record(coverage(), variable={"AttributeText": existing})


def test_scope_and_carrier_fail_before_network():
    client = Mock()
    manager = SessionManager(client, agent_id="agent", owner_id="owner")
    with pytest.raises(ValueError, match="bound agent and session"):
        manager.ingest([record(coverage(), agent_id="other")])
    assert manager.session_id is None
    assert client.mock_calls == []
    with pytest.raises(ValueError, match="requires a Trace"):
        record(coverage(), category="Message")


def test_model_admission_binds_exact_message_and_actual_citation():
    first, second = (
        UnitReference(unit_id=k * 64, path=f"/items/{i}", disposition="returned",
                      content_digest=lineage_content_digest(text))
        for i, (k, text) in enumerate((("a", b"context"), ("b", b"omitted")))
    )
    params = dict(config_digest="c" * 64, run_id="d" * 32, request_id="e" * 32,
                  returned_units=(first, second), message_indices={first.unit_id: 0},
                  assembly_event_id="f" * 32)
    request = b'{"messages":[{"role":"system","content":"context"}]}'
    attempt = observe_model_admission(request, **params)
    retry = observe_model_admission(request, **params)
    assert attempt.request_id == retry.request_id and attempt.attempt_id != retry.attempt_id
    assert attempt.payload_digest == lineage_content_digest(request)
    assert [unit.disposition for unit in attempt.units] == ["admitted", "dropped"]
    output = observe_model_citations(json.dumps({"citations": [first.unit_id, second.unit_id,
                                                               "c" * 64, "bad"]}).encode(), attempt)
    assert output.related_event_id == attempt.event_id
    assert [citation.state for citation in output.citations] == [
        "valid_admitted", "not_admitted", "outside_scope_or_unknown", "malformed",
    ]
    with pytest.raises(ValueError, match="content hash mismatch"):
        observe_model_admission(request.replace(b"context", b"different"), **params)
