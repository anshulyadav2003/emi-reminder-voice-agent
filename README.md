# Lumen Finance EMI reminder voice agent

An outbound voice agent that calls a borrower about an upcoming or overdue EMI, confirms it
is speaking to the right person, delivers the reminder, resolves what they intend to do, and
records one structured outcome.

Built for the take-home brief in `assignment-EMI Reminder Voice Agent.pdf`. Lumen Finance is
fictional and every borrower record is invented.

## Quick start

```bash
uv sync                      # Python 3.12 toolchain and dependencies
cp .env.example .env         # then fill in the two provider keys
uv run emi-agent             # opens the microphone and starts a call
```

Credentials, in `.env`:

| Variable | Needed for |
| --- | --- |
| `DEEPGRAM_API_KEY` | speech to text |
| `SMALLEST_API_KEY` | Electron LLM and Lightning TTS share one key |
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | room mode only, not console mode |

Pick which borrower is being called:

```bash
EMI_BORROWER_ID=LF-1156 uv run emi-agent    # 47 days overdue, prefers Hinglish
```

Without it, the first record in `data/borrowers.json` is used. The outcome of every call is
appended to `out/outcomes.jsonl`.

### Run modes

`runtime.mode` in `config/agent.yaml` decides what a bare `uv run emi-agent` does:

- `console` — talks to the local microphone. No server, no browser, fastest loop for
  iterating on how the call sounds.
- `room` — serves a browser client through a LiveKit server, which is what the demo
  recording uses.

Both run the same agent code. LiveKit's own subcommands still work if you want to be
explicit: `uv run emi-agent console`, `uv run emi-agent dev`, `uv run emi-agent start`.

### Tests

```bash
uv run pytest           # 501 tests, no credentials or audio required
uv run ruff check .
uv run ruff format .
```

The suite covers the state machine, the verification gate, digit extraction in English and
Hindi, log redaction, outcome records, date validation, tool behaviour, prompt structure, the
turn hook, and every borrower situation end to end. It does not cover how the agent *sounds*
— that is judged by listening.

### Evals

```bash
uv run emi-evals                      # 14 scenarios x 3 runs, about 5 minutes
uv run emi-evals --runs 1             # quick pass
uv run emi-evals --scenario hardship  # one scenario
uv run emi-evals --no-judge           # skip the LLM tone judge
```

Needs `DEEPGRAM_API_KEY` and `SMALLEST_API_KEY`. Writes `evals/results/report.md`,
`transcripts.jsonl` and `calls.jsonl`.

Runs one call at a time on purpose. A call is only about three turns and nine LLM requests,
but 42 of them in four minutes crosses Electron's 100 requests per minute limit, and a
rate-limited greeting kills the run outright.

**The runner drives the real agent.** Same system prompt, same state machine, same
verification check, same disclosure gate, same five tools, same outcome record. It is not a
reimplementation of the call loop, because an eval against a parallel implementation proves
nothing about what ships. Only STT, TTS and turn detection are absent — they need audio.

One thing worth knowing: LiveKit runs `on_user_turn_completed` only on the audio
turn-commit path, so `generate_reply` reaches the model without it. The runner invokes the
hook itself, exactly as the audio path does. Skipping that would have bypassed the entire
state machine while appearing to work — the first probe came back with `verified: False`
and `turn_count: 0`.

**The simulated borrower is a separate agent.** Its own client, its own system prompt, its
own history. It never sees the agent's prompt, call state, tool results or the expected
outcome. It is given a persona and a behaviour and finds its own words, so the suite is not
limited to wordings we thought of.

**Scoring says who judged it**, because the three levels mean different things:

| | Means | Used for |
| --- | --- | --- |
| certain | field comparison against the expected record | outcomes, flags, dates, one-record-per-call |
| textual | phrase scan over what the agent said | disclosure gate, guardrail phrases |
| judged | an LLM's opinion | tone |

A textual pass is weaker evidence than a textual failure: the scan catches the wordings a
scenario lists and misses paraphrases. The one agent failure still open was found exactly
there, and is described below.

#### What the evals found

Three real defects, all the same shape: **a phrase list reading a refusal as a statement
about identity, and hanging up on the borrower we rang.**

1. **`"who is this"` was in the third-party phrase list.** The commonest reaction to an
   unexpected call from a stranger, and the agent apologised and ended the call on anyone
   who said it. Removed. Found on the suite's first run.
2. **Refusing to verify read as denying identity.** The denial list is bare negation words,
   and a refusal is full of them, so *"Not gonna confirm anything until I know what this is
   about"* matched a bare `"not"`. Fixed with a refusal veto applied before both the denial
   and the affirmative checks — the affirmative list was just as fragile, since
   *"tell me what this is about"* contains `"this is"`.
3. **Still open.** A bare negation with no refusal keyword in it still ends the call.
   *"Not happening. Tell me what this is about…"* matches `"not"`, and the veto has nothing
   to catch — *"not happening"* names no refusal verb the way *"not confirming"* does. Asking
   *"what is this about"* on its own is handled correctly; it is the bare negation that is
   not. It hit one run in three when it was found and no run in the committed report, which
   is worse than a consistent failure: it depends on the borrower's exact wording.

**What I would fix next.** Not another phrase, and not a longer veto list. Chasing wordings
is what produced three findings of the same shape, and the veto is already a patch on a
patch. The real problem is that a phrase list is being asked to decide something it cannot:
whether a sentence asserts *who is speaking*. `"no"` answering *"are you Rohan?"* is a
denial; the same `"no"` inside *"no, not until you tell me what this is"* is not, and no
word list separates those.

The fix is to stop letting the phrase lists conclude `wrong_party` by themselves. Let them
short-circuit only the unambiguous cases — a bare one-word answer, or an explicit
third-party statement like *"his wife"* — and route everything else to the classifier, which
reads these correctly once told that refusing is not denying. That costs one model call on
the turns where it is genuinely unclear, which is the same trade already made for
verification digits.

#### What the evals do not cover

Barge-in, turn-taking and endpointing; speech quality and pronunciation; and the silence
monitor with its `unresponsive` outcome, because silence is wall-clock time and a text
runner has none. Those are judged by ear, and the listening pass in
`.kiro/specs/core-call-agent/listening-pass.md` is where that happens.

A caveat on the headline number: 42 of 42 runs passing is not strong evidence of
correctness. Many checks are not asserted on most runs — promise date capture is asserted on
6 of 42 — because a check only runs where a scenario sets an expectation for it.

## How the conversation is structured

A light state machine in code owns **what is allowed to happen**. The model owns **how it
sounds**.

```
GREETING → VERIFYING → REMINDER → INTENT → RESOLVING → CLOSING → ENDED
```

```mermaid
stateDiagram-v2
    [*] --> GREETING
    GREETING --> VERIFYING: says they are the borrower
    GREETING --> WRONG_PARTY: third party or wrong number
    VERIFYING --> REMINDER: digits match
    VERIFYING --> CLOSING: two attempts failed
    VERIFYING --> WRONG_PARTY: third party offers digits
    REMINDER --> INTENT: reminder delivered
    INTENT --> RESOLVING: intent needs an action
    INTENT --> CLOSING: nothing to resolve
    RESOLVING --> INTENT: borrower changes their mind
    RESOLVING --> CLOSING: resolution complete
    WRONG_PARTY --> ENDED
    STOPPED --> ENDED
    CLOSING --> ENDED
```

`STOPPED` is reachable from every live state and is not drawn as six arrows. Escalation is a
flag rather than a state, because the call still has to be closed politely afterwards.

| Decided in code | Decided by the model |
| --- | --- |
| Whether loan details may be disclosed yet | The exact words of the reminder |
| Verification attempt count and what happens at the cap | How to ask for the digits again |
| Whether a tool may run in the current state | When to offer the payment link |
| The outcome flags on the record | The closing line |
| That a stop request ends the call | How to acknowledge it warmly |

The rule of thumb: anything with a privacy or compliance consequence is in code, because a
prompt is a request and the state machine is a guarantee. Anything about phrasing, warmth, or
ordering within a step is in the prompt.

### Module map

```
src/emi_agent/
├── agent.py       LiveKit entrypoint, provider wiring, session lifecycle, the turn hook
├── config.py      agent.yaml and environment loading into typed settings
├── models.py      Borrower, CallState, OutcomeRecord, enums  (imports nothing of ours)
├── borrowers.py   fixture loading and lookup
├── call_flow.py   the state machine, the disclosure gate, the tool gates
├── guardrails.py  verification checking and log redaction
├── prompt.py      system prompt assembly
├── tools.py       the five mock tools
├── comprehension.py  the fallback turn reader, used only when the parser finds nothing
├── silence.py     the two-strike silence monitor
├── outcomes.py    outcome building, date validation, the JSONL sink
├── logging_setup.py  structured, redacted per-call logging
├── metrics.py     per-turn latency summary
└── evals/         the text-level eval suite, imported by nothing the agent runs
    ├── scenarios.py  loading and validating scenarios.yaml
    ├── borrower.py   the simulated borrower, a separate agent
    ├── runner.py     driving one scenario against the real agent
    ├── scoring.py    the certain, textual and judged checks
    ├── report.py     the markdown report
    └── suite.py      the `emi-evals` entrypoint
```

`agent.py` is the only module that imports LiveKit. Everything it coordinates is pure and
tested without a session.

## Design decisions

| Layer | Choice | Why |
| --- | --- | --- |
| Pipeline | Modular STT → LLM → TTS | Latency can be attributed to a stage and a guardrail can sit between stages. Speech-to-speech gives one opaque number and no seam. Cost: three places latency accumulates. |
| Session | LiveKit Agents | Barge-in, turn-taking and endpointing are most of the grade and genuinely hard. Its turn detector reads prosody and meaning, not silence alone. |
| STT | Deepgram `nova-3`, `language=hi` | `multi` was the obvious choice and measurement overruled it: asked for `सात सात आठ एक` it returned `771`, dropping a digit, and leaked Telugu characters into Hindi. `hi` returned `7781` exactly and was identical on English. Digits are the verification factor. |
| LLM | Smallest AI Electron | Low time to first token, strong Indic performance, and it speaks a filler alongside `tool_calls` — the "no dead air" requirement, solved by the model. OpenAI wire-compatible. |
| TTS | Smallest AI Lightning v3.1, voice `sana` | Indian English and Hindi in one voice. `language: auto` lets a single sentence carry both; a fixed code reads the Hindi half with English phonetics. |

Electron and Lightning are the same vendor, so the LLM and TTS share a dependency. The
provider factory in `agent.py` keeps a swap to one branch.

**Verification runs in code, not as a tool.** A `verify_borrower` tool would cost a full
model round trip at the most latency-sensitive moment of the call. Instead the turn hook
normalises the spoken digits, compares them in code, and injects a turn-scoped note so the
next reply already knows the answer. The digits never enter the chat history. Extraction
handles digit-by-digit English, grouped forms like "forty two seventy one", "double seven",
Devanagari, and romanised Hindi — and returns nothing rather than guessing, because a re-ask
costs one polite turn and a wrong match costs a disclosure.

**The loan figures are not in the prompt.** The amount, due date, overdue position and loan
type reach the model only through `fetch_loan_details`, which refuses until verification
passes. This is the difference between a rule and a fact: "do not reveal the amount" is an
instruction a model can misapply under pressure, and a model that was never given the figure
cannot reveal it. Verified against the live model, 4 runs each — pushed for the amount
pre-verification it disclosed nothing and gave the real reason, 4/4.

**Code owns the flags, the model owns the judgment.** `verified`, `payment_link_sent`,
`escalate_to_human` and the validated `promise_to_pay_date` are code-owned; `outcome` and
`notes` are the model's. Code wins every conflict, so the model cannot report a link it never
sent or clear an escalation that fired. If it never reports — the borrower hangs up — code
infers the outcome from the furthest state reached and writes the record anyway.

**Dates: read by the model, bounds-checked by code.** The model handles "next Friday" or
"salary ke baad" better than a parsing library would. Code then checks the result is
parseable, in `Asia/Kolkata`, not past and not absurdly far out, and hands back a speakable
reason when it is not, so the agent asks one clarifying question instead of storing a date
nobody agreed to.

**Comprehension is a fallback.** The digit parser runs first at 0–2 ms. Only when it finds
nothing does a short call ask the model to read that turn, which rescues a borrower saying
`सात हज़ार सात सौ इक्यासी` rather than digit by digit. Measured: ~700 ms on those turns,
0–2 ms on the rest. Asking every turn would cost 600–800 ms on all of them.

**Silence is two strikes.** LiveKit's `user_away_timeout` marks the user away once and stays
there, so a second consecutive silence never fires. `SilenceMonitor` is a timer instead: one
silence prompts a check-in, two consecutive close the call as `unresponsive`, and any real
turn resets the streak.

**Barge-in uses VAD, not LiveKit's adaptive detector.** `auto` resolves to adaptive in
console and dev mode, and adaptive is not a second opinion over VAD: while a detector exists,
LiveKit disables VAD interruption one second into each agent turn
(`agent_activity.py:_disable_vad_interruption_soon`), so the classifier becomes the only
thing that can stop the agent. Measured over five deliberate interruptions, it scored real
sentences at 0.488 and 0.599 against a 0.656 threshold and dropped them — two of five got
through. Not a network problem: round trips were 72–158 ms against a 700 ms timeout.
`EMI_DEBUG_INTERRUPTION=1` re-runs the measurement.

**Filler during slow tools, two ways.** Electron speaks as it issues a tool call, so the
reply starts before the tool resolves; each tool also wraps its round trip in `with_filler`,
which speaks again only if nothing else is. `simulated_latency_ms` stays at 900 because a
real account lookup costs that much — zero would be a filler line with nothing to cover.

## Latency

Instrumented, not budgeted — the point was to see real numbers before setting targets.

Taken per turn from LiveKit's metrics, correlated by `speech_id`. The borrower's wait is
endpointing + first token + first byte; transcription overlaps the endpointing window, so
adding it would double-count. Median and p90 land in every outcome record.

| Stage | Median |
| --- | --- |
| **what the borrower waits** | **1145 ms** (p90 1368 ms) |
| endpointing | 559 ms |
| LLM first token | 523 ms |
| TTS first byte | 225 ms |
| prompt cache hit rate | 0.97 |

Over 10 calls and 54 turns. **How it was reduced:** endpointing was the largest component
and `turn_detection.max_delay` the lever — at 2.5 s the median sat near 1500 ms; 0.6 s with
`mode: dynamic` roughly halved the wait. Also: streaming end to end, `preemptive_generation`,
the variables section last in the prompt so the stable prefix caches, filler during tool
calls, and short agent turns.

## Guardrails

1. No loan details before verification — including to family members offering to pass on a
   message.
2. No threats, shaming, or invented consequences. No legal action, credit scores, recovery
   agents, or field visits.
3. No waivers, discounts, restructuring, or fee reversals. Escalation to a human is the whole
   of the agent's authority.
4. Stay on topic, declining politely and returning to the reminder once.
5. Escalate for disputes, hardship, and explicit requests.
6. End gracefully when asked, with no final pitch on the way out.
7. Say plainly that it is an automated assistant when asked.
8. State only what is in the borrower record.

Enforced in code: the disclosure gate, the figures being absent from the prompt entirely, the
attempt cap, tool authorisation, the escalation flag, stop-request termination, and log
redaction. Enforced in the prompt: tone, warmth, how to decline, how to acknowledge hardship
— none of which can be guaranteed mechanically.

## Known limitations

- The borrower's **name** is in the prompt from the first turn. The figures are not, but the
  greeting has to ask for someone by name, so a third party learns we are trying to reach
  them.
- `GREETING → VERIFYING` depends on reading who is on the line. A confident impostor reaches
  the verification step, though not past it.
- Third-party and stop detection are **phrase lists**. They catch common wordings in English
  and Hindi and miss unusual ones; the eval suite found three such misses, two fixed and one
  documented above.
- **Language detection for the record is crude** — Devanagari means Hindi, mixed means
  Hinglish. It labels the call; it does not drive the switching.
- **No voicemail or no-answer detection**, so a call assumes someone picks up.
- Simulated tool latency is a fixed delay, not a realistic distribution.
- Real telephony, deployment, and a live human hand-off are out of scope by design.
