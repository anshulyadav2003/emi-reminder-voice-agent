"""Outbound EMI reminder voice agent for Lumen Finance.

Module map:
    agent       LiveKit entrypoint, provider wiring, session lifecycle, run modes
    config      agent.yaml and environment loading into typed settings
    models      Borrower, CallState, OutcomeRecord and the shared enums
    borrowers   fixture loading and lookup
    call_flow   the call state machine and its gates
    guardrails  verification checking, disclosure gating, log redaction
    prompt      system prompt assembly
    tools       the mock tools exposed to the model
    outcomes    outcome building and the JSONL sink
    metrics     per-turn latency instrumentation
"""
