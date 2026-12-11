"""Opt-in, content-free context lineage records from an instrumented agent host."""

from __future__ import annotations

import json
from datetime import datetime
from hashlib import sha256
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

LINEAGE_SCHEMA = "ace-context-lineage.v1"
ATTRIBUTE_TEXT_FIELD = "AttributeText"
LINEAGE_ATTRIBUTE_KEY = "ace.context_lineage"
MAX_LINEAGE_BYTES = 8192
Id = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Path = Annotated[str, StringConstraints(pattern=r"^/(items|messages|arguments)/[0-9]{1,4}(/content)?$")]


class _Value(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class UnitReference(_Value):
    unit_id: Digest = Field(alias="unitId")
    content_digest: Digest = Field(alias="contentDigest")
    path: Path
    disposition: Literal["returned", "admitted", "dropped", "explicit_argument", "carried"]


class CitationReference(_Value):
    reference_digest: Digest = Field(alias="referenceDigest")
    state: Literal["valid_admitted", "not_admitted", "outside_scope_or_unknown", "malformed"]


class LineageEvent(_Value):
    """Metadata for one observation. Payloads and arbitrary adapter metadata stay local."""

    schema_version: Literal["ace-context-lineage.v1"] = Field(LINEAGE_SCHEMA, alias="schema")
    event_id: Id = Field(default_factory=lambda: uuid4().hex, alias="eventId")
    revision: int = Field(default=1, strict=True, ge=1, le=1_000_000)
    state: Literal["observed", "partial", "unknown", "failed", "deleted"] = "observed"
    kind: Literal["assembly", "model_admission", "model_output", "tool_action", "coverage"]
    boundary: Literal["assembly_response", "client_request", "client_response", "tool_host", "sdk"]
    config_digest: Digest = Field(alias="configDigest")
    run_id: Id = Field(alias="runId")
    request_id: Id = Field(alias="requestId")
    attempt_id: Id = Field(alias="attemptId")
    payload_digest: Digest | None = Field(default=None, alias="payloadDigest")
    related_event_id: Id | None = Field(default=None, alias="relatedEventId")
    complete: bool | None = Field(default=None, strict=True)
    units: tuple[UnitReference, ...] = Field(default=(), max_length=32)
    citations: tuple[CitationReference, ...] = Field(default=(), max_length=32)
    lost_count: int | None = Field(default=None, strict=True, ge=0, le=1_000_000, alias="lostCount")

    @model_validator(mode="after")
    def check_boundary(self):
        boundaries = {
            "assembly": "assembly_response", "model_admission": "client_request",
            "model_output": "client_response", "tool_action": "tool_host", "coverage": "sdk",
        }
        if boundaries[self.kind] != self.boundary:
            raise ValueError("lineage boundary mismatch")
        permitted = {
            "assembly": {"returned"}, "model_admission": {"admitted", "dropped", "carried"},
            "model_output": set(), "tool_action": {"explicit_argument"}, "coverage": set(),
        }
        if any(unit.disposition not in permitted[self.kind] for unit in self.units):
            raise ValueError("lineage unit disposition mismatch")
        if (self.citations and self.kind != "model_output") or (
            self.lost_count is not None and self.kind != "coverage"
        ):
            raise ValueError("lineage evidence kind mismatch")
        if self.state == "deleted" and (self.revision == 1 or self.units or self.citations):
            raise ValueError("invalid lineage tombstone")
        if len({unit.unit_id for unit in self.units}) != len(self.units):
            raise ValueError("duplicate lineage unit")
        return self

    @property
    def entry_id(self) -> str:
        return f"ace-ln-{self.event_id}-r{self.revision}"

    def to_json(self) -> str:
        """Stable JSON bytes for this event/revision, including numeric types."""
        value = json.dumps(self.model_dump(mode="json", by_alias=True, exclude_none=True),
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(value.encode("utf-8")) > MAX_LINEAGE_BYTES:
            raise ValueError("lineage envelope exceeds byte budget")
        return value

    def merge_attribute_text(self, existing: str | None) -> str:
        """Insert the reserved key while preserving every existing JSON value and key."""
        field = json.dumps(LINEAGE_ATTRIBUTE_KEY) + ":" + self.to_json()
        if existing is None:
            result = "{" + field + "}"
        else:
            if type(existing) is not str or len(existing.encode("utf-8")) > MAX_LINEAGE_BYTES:
                raise ValueError("AttributeText must be bounded JSON object text")
            old = _document(existing.encode("utf-8"))
            if LINEAGE_ATTRIBUTE_KEY in old:
                raise ValueError("AttributeText already contains reserved lineage key")
            closing_index = len(existing.rstrip()) - 1
            result = existing[:closing_index] + ("," if old else "") + field + existing[closing_index:]
        if len(result.encode("utf-8")) > MAX_LINEAGE_BYTES:
            raise ValueError("AttributeText exceeds lineage byte budget")
        return result


def lineage_content_digest(content: bytes) -> str:
    return sha256(content).hexdigest()


def source_time(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("lineage source time requires a timezone")
    return value


def _document(payload: bytes) -> dict:
    if not isinstance(payload, bytes) or len(payload) > 2_000_000:
        raise ValueError("lineage requires bounded serialized JSON bytes")
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("ambiguous lineage payload")
        return result
    def invalid_constant(_value):
        raise ValueError("invalid JSON number")

    try:
        value = json.loads(payload.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid_constant)
    except (ValueError, RecursionError):
        raise ValueError("invalid serialized lineage payload") from None
    if not isinstance(value, dict):
        raise ValueError("lineage request must be a JSON object")
    return value


def observe_model_admission(
    serialized_request: bytes,
    *,
    config_digest: str,
    run_id: str,
    request_id: str,
    returned_units: tuple[UnitReference, ...],
    message_indices: dict[str, int],
    assembly_event_id: str,
) -> LineageEvent:
    """Bind whole returned values to their exact outgoing JSON message contents.

    Call at the transport boundary with the same bytes that will be sent. This
    sees the client request and declares provider-internal history unobserved.
    """
    messages = _document(serialized_request).get("messages")
    if not isinstance(messages, list):
        raise ValueError("lineage request messages are unavailable")
    if not set(message_indices) <= {unit.unit_id for unit in returned_units}:
        raise ValueError("lineage admission references an unreturned unit")
    units = []
    for unit in returned_units:
        if unit.disposition != "returned":
            raise ValueError("lineage admission requires returned source units")
        if unit.unit_id not in message_indices:
            units.append(UnitReference(unit_id=unit.unit_id, content_digest=unit.content_digest,
                                       path=unit.path, disposition="dropped"))
            continue
        index = message_indices[unit.unit_id]
        if type(index) is not int or not 0 <= index < len(messages):
            raise ValueError("lineage admission path does not resolve")
        message = messages[index]
        text = message.get("content") if isinstance(message, dict) else None
        if type(text) is not str or lineage_content_digest(text.encode()) != unit.content_digest:
            raise ValueError("lineage admission content hash mismatch")
        units.append(UnitReference(unit_id=unit.unit_id, content_digest=unit.content_digest,
                                   path=f"/messages/{index}/content", disposition="admitted"))
    return LineageEvent(kind="model_admission", boundary="client_request",
                        config_digest=config_digest, run_id=run_id, request_id=request_id,
                        attempt_id=uuid4().hex, payload_digest=lineage_content_digest(serialized_request),
                        related_event_id=assembly_event_id, complete=False, units=tuple(units))


def observe_model_citations(serialized_output: bytes, admission: LineageEvent) -> LineageEvent:
    """Validate output citations from an actual finalized JSON answer at this attempt."""
    if admission.kind != "model_admission":
        raise ValueError("lineage output requires its model admission")
    citations = _document(serialized_output).get("citations")
    if not isinstance(citations, list) or len(citations) > 32 or any(
        type(ref) is not str or len(ref) > 256 for ref in citations
    ):
        raise ValueError("lineage citation inventory is unavailable")
    units = {unit.unit_id: unit.disposition for unit in admission.units}
    references = []
    for ref in citations:
        if len(ref) != 64 or any(char not in "0123456789abcdef" for char in ref):
            state = "malformed"
        elif ref not in units:
            state = "outside_scope_or_unknown"
        else:
            state = "valid_admitted" if units[ref] in ("admitted", "carried") else "not_admitted"
        references.append(CitationReference(reference_digest=lineage_content_digest(ref.encode()), state=state))
    return LineageEvent(kind="model_output", boundary="client_response",
                        config_digest=admission.config_digest, run_id=admission.run_id,
                        request_id=admission.request_id, attempt_id=admission.attempt_id,
                        related_event_id=admission.event_id,
                        payload_digest=lineage_content_digest(serialized_output),
                        complete=True, citations=tuple(references))
