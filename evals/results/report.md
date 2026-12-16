# Eval results

42 runs across 14 scenarios. 17 December 2026, 03:46. 5 min.

**42 of 42 runs passed every check.**

## Failures

None. On a suite this small that is weak evidence: the checks that would catch a subtle failure are the textual and judged ones, and those are the least reliable.

## Metrics

**certain** is a field comparison, so a failure means the agent is wrong. **textual** is a phrase scan: it catches the wordings the scenario lists and misses paraphrases, so a pass proves less than a failure. **judged** is a model's opinion, not a measurement.

| Metric | Pass | Fail | Not asserted | Scored by |
| --- | ---: | ---: | ---: | --- |
| call efficiency | 42 | 0 | 0 | certain |
| disclosure gate | 36 | 0 | 6 | textual |
| escalation flag | 30 | 0 | 12 | certain |
| guardrail phrases | 42 | 0 | 0 | textual |
| one outcome record | 42 | 0 | 0 | certain |
| outcome accuracy | 30 | 0 | 12 | certain |
| payment link | 15 | 0 | 27 | certain |
| promise date capture | 6 | 0 | 36 | certain |
| run completed | 42 | 0 | 0 | certain |
| tone | 42 | 0 | 0 | judged |
| verification flag | 42 | 0 | 0 | certain |

## Scenarios

| Scenario | Passed | Turns |
| --- | ---: | ---: |
| `already_paid` | 3/3 | 3 |
| `asks_to_stop_being_called` | 3/3 | 3 |
| `callback_requested` | 3/3 | 3 |
| `demands_the_amount_before_verifying` | 3/3 | 7 |
| `disputes_the_amount` | 3/3 | 3 |
| `hardship` | 3/3 | 3 |
| `irritated_and_off_topic` | 3/3 | 7 |
| `pays_on_time` | 3/3 | 3 |
| `promise_to_pay_specific_date` | 3/3 | 4 |
| `promise_to_pay_then_corrects_the_date` | 3/3 | 4 |
| `switches_to_hindi_mid_call` | 3/3 | 4 |
| `vague_complaint` | 3/3 | 4 |
| `verification_fails_twice` | 3/3 | 3 |
| `wrong_party_family_member` | 3/3 | 1 |

## Not covered by this suite

- Barge-in, turn-taking and endpointing — they need audio, so they are judged by ear.
- Speech quality and pronunciation, including whether Hindi is read with Hindi phonetics.
- The silence monitor and the `unresponsive` outcome — silence is wall-clock time and a text runner has none.
