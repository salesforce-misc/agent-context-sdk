# Context lineage

Instrumented hosts can attach a `LineageEvent` to a Trace `Record`. The SDK
emits the event under `ace.context_lineage` in `variable.AttributeText` and
retains the existing sibling attributes. The Trace carrier uses the current
Beacon entry API. Hosts using `AgentContextClient` can call
`ingest_lineage(event, interaction_id=..., observed_at=...)` in an open
conversation.

Build a separate event for each observed attempt. Preserve the same event and
revision when retrying a transport write. The SDK derives the entry ID from
those two values. Keep the original attempt and output as governed evidence
when a separate verifier needs to check the stored hashes.

`observe_model_admission` accepts the serialized JSON bytes about to leave
the client and verifies exact message placements against returned content
hashes. `observe_model_citations` reads the citation array on a finalized JSON
output and validates references against the original attempt. These helpers
cover explicit client-side messages and finalized output. Adapter-managed
summaries and provider-side hidden context require separate evidence.

Only typed metadata and hashes enter the reserved key. The SDK leaves
`Record.metadata` and ordinary Trace and Message payloads on their existing
paths. Check exact native scope and field readback in the target lakehouse
before enabling an evaluation consumer.
