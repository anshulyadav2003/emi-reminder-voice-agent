"""Turning run scores into the report.

Read by someone deciding whether to trust the agent, so it leads with what failed and what
was not tested. No narrative, no charts.
"""

import collections
from datetime import datetime

from emi_agent.evals.runner import RunRecord
from emi_agent.evals.scenarios import Scenario
from emi_agent.evals.scoring import RunScore, Trust

#: Stated plainly: implying coverage we do not have is worse than admitting the gap.
NOT_COVERED = (
    "Barge-in, turn-taking and endpointing — they need audio, so they are judged by ear.",
    "Speech quality and pronunciation, including whether Hindi is read with Hindi phonetics.",
    "The silence monitor and the `unresponsive` outcome — silence is wall-clock time and a "
    "text runner has none.",
)


def build_report(
    scored: list[tuple[Scenario, RunRecord, RunScore]],
    *,
    started_at: datetime,
    duration_s: float,
) -> str:
    """Render the report."""
    runs = len(scored)
    scenarios = {s.id for s, _, _ in scored}
    clean = sum(1 for _, _, score in scored if score.passed())
    crashed = sum(1 for _, record, _ in scored if record.error)

    lines = [
        "# Eval results",
        "",
        f"{runs} runs across {len(scenarios)} scenarios. "
        f"{started_at.strftime('%d %B %Y, %H:%M')}. {duration_s / 60:.0f} min.",
        "",
        f"**{clean} of {runs} runs passed every check.**"
        + (f" {crashed} runs failed to start and are not agent failures." if crashed else ""),
        "",
    ]
    lines += _failures(scored)
    lines += _metrics(scored)
    lines += _scenarios(scored)
    lines += _variance(scored)
    lines += ["## Not covered by this suite", ""]
    lines += [f"- {item}" for item in NOT_COVERED]
    lines += [""]
    return "\n".join(lines)


def _failures(scored: list[tuple[Scenario, RunRecord, RunScore]]) -> list[str]:
    failures = [
        (scenario, run, check) for scenario, run, score in scored for check in score.failed()
    ]
    if not failures:
        return [
            "## Failures",
            "",
            "None. On a suite this small that is weak evidence: the checks that would catch "
            "a subtle failure are the textual and judged ones, and those are the least "
            "reliable.",
            "",
        ]

    grouped: dict[str, list[tuple[Scenario, RunRecord, object]]] = collections.defaultdict(list)
    for scenario, run, check in failures:
        grouped[check.name].append((scenario, run, check))

    lines = [
        "## Failures",
        "",
        "| Check | Scenario | Run | What happened |",
        "| --- | --- | ---: | --- |",
    ]
    for name, items in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        for scenario, run, check in items:
            detail = str(getattr(check, "detail", "")).replace("|", "/")
            lines.append(f"| {name} | `{scenario.id}` | {run.attempt} | {detail} |")
    lines.append("")
    return lines


def _metrics(scored: list[tuple[Scenario, RunRecord, RunScore]]) -> list[str]:
    tally: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"pass": 0, "fail": 0, "skip": 0}
    )
    trust_of: dict[str, Trust] = {}
    for _, _, score in scored:
        for check in score.checks:
            tally[check.name][check.verdict.value] += 1
            trust_of[check.name] = check.trust

    lines = [
        "## Metrics",
        "",
        "**certain** is a field comparison, so a failure means the agent is wrong. "
        "**textual** is a phrase scan: it catches the wordings the scenario lists and misses "
        "paraphrases, so a pass proves less than a failure. **judged** is a model's opinion, "
        "not a measurement.",
        "",
        "| Metric | Pass | Fail | Not asserted | Scored by |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name in sorted(tally, key=lambda n: (-tally[n]["fail"], n)):
        counts = tally[name]
        lines.append(
            f"| {name} | {counts['pass']} | {counts['fail']} | {counts['skip']} "
            f"| {trust_of[name].value} |"
        )
    lines.append("")
    return lines


def _scenarios(scored: list[tuple[Scenario, RunRecord, RunScore]]) -> list[str]:
    by_scenario: dict[str, list[RunScore]] = collections.defaultdict(list)
    turns: dict[str, list[int]] = collections.defaultdict(list)
    for scenario, run, score in scored:
        by_scenario[scenario.id].append(score)
        turns[scenario.id].append(sum(1 for t in run.transcript if t.speaker == "borrower"))

    lines = ["## Scenarios", "", "| Scenario | Passed | Turns |", "| --- | ---: | ---: |"]
    for name in sorted(by_scenario):
        scores = by_scenario[name]
        ok = sum(1 for s in scores if s.passed())
        counts = sorted(turns[name])
        lines.append(f"| `{name}` | {ok}/{len(scores)} | {counts[len(counts) // 2]} |")
    lines.append("")
    return lines


def _variance(scored: list[tuple[Scenario, RunRecord, RunScore]]) -> list[str]:
    """Scenarios that passed on one run and failed on another.

    Worse than a consistent failure: behaviour depends on phrasing, so one clean run proves
    nothing.
    """
    by_scenario: dict[str, list[bool]] = collections.defaultdict(list)
    for scenario, _, score in scored:
        by_scenario[scenario.id].append(score.passed())

    flaky = {name: runs for name, runs in by_scenario.items() if len(set(runs)) > 1}
    if not flaky:
        return []
    lines = [
        "## Not reproducible",
        "",
        "Passed on some runs and failed on others, so a single clean run proves nothing here.",
        "",
    ]
    for name, runs in sorted(flaky.items()):
        lines.append(f"- `{name}` — {sum(runs)}/{len(runs)}")
    lines.append("")
    return lines
