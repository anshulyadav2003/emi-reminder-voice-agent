"""The eval entrypoint: run every scenario, score it, write the report.

Concurrency is bounded to finish in a couple of minutes without load-testing anyone's API.
Each run is independent — its own agent, session and borrower — so it changes no results.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import openai as openai_sdk

from emi_agent.borrowers import load_borrowers
from emi_agent.config import ConfigError, RunMode, load_credentials, load_settings
from emi_agent.evals.report import build_report
from emi_agent.evals.runner import RunRecord, run_scenario
from emi_agent.evals.scenarios import Scenario, ScenarioError, load_scenarios
from emi_agent.evals.scoring import RunScore, judge_tone, score_run
from emi_agent.outcomes import OutcomeSink, today_in

#: One call at a time. 42 runs in four minutes crossed Electron's 100-per-minute limit and a
#: 429 on the greeting kills the run; serial holds the suite near 50 a minute.
CONCURRENCY = 1

DEFAULT_SCENARIOS = Path("evals/scenarios.yaml")
DEFAULT_RESULTS = Path("evals/results")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="emi-evals",
        description="Run the EMI reminder agent against the scenario set and report.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="runs per scenario; more than one because conversations vary (default: 3)",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        default=None,
        metavar="ID",
        help="run only this scenario; repeatable",
    )
    parser.add_argument(
        "--scenarios-file", type=Path, default=DEFAULT_SCENARIOS, help="path to scenarios.yaml"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS, help="where to write output"
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="skip the LLM tone judge and run entirely offline-scored",
    )
    return parser.parse_args(argv)


async def _run_all(
    scenarios: tuple[Scenario, ...],
    *,
    runs_each: int,
    settings,
    credentials,
    borrowers,
    sink: OutcomeSink,
) -> list[tuple[Scenario, RunRecord]]:
    semaphore = asyncio.Semaphore(CONCURRENCY)
    done = 0
    total = len(scenarios) * runs_each

    async def one(scenario: Scenario, attempt: int) -> tuple[Scenario, RunRecord]:
        nonlocal done
        async with semaphore:
            record = await run_scenario(
                scenario,
                attempt=attempt,
                settings=settings,
                credentials=credentials,
                borrowers=borrowers,
                sink=sink,
            )
        done += 1
        status = (
            "error" if record.error else (record.record.outcome.value if record.record else "—")
        )
        print(f"  [{done:>2}/{total}] {scenario.id} run {attempt}: {status}", flush=True)
        return scenario, record

    tasks = [
        one(scenario, attempt) for scenario in scenarios for attempt in range(1, runs_each + 1)
    ]
    return list(await asyncio.gather(*tasks))


async def _main_async(args: argparse.Namespace) -> int:
    settings = load_settings(os.environ.get("EMI_AGENT_CONFIG", "config/agent.yaml"))
    credentials = load_credentials(RunMode.CONSOLE)
    borrowers = load_borrowers(settings.runtime.borrowers_path)
    scenarios = load_scenarios(args.scenarios_file, set(borrowers))

    if args.scenario:
        wanted = set(args.scenario)
        unknown = wanted - {s.id for s in scenarios}
        if unknown:
            print(f"unknown scenario id(s): {sorted(unknown)}", file=sys.stderr)
            return 2
        scenarios = tuple(s for s in scenarios if s.id in wanted)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=settings.agent.tzinfo)
    # Their own sink: the real outcomes file is evidence of what the agent did on real calls.
    sink = OutcomeSink(args.results_dir / "calls.jsonl")

    print(
        f"{len(scenarios)} scenarios x {args.runs} runs "
        f"= {len(scenarios) * args.runs} calls, {CONCURRENCY} at a time\n",
        flush=True,
    )
    started = time.perf_counter()
    results = await _run_all(
        scenarios,
        runs_each=args.runs,
        settings=settings,
        credentials=credentials,
        borrowers=borrowers,
        sink=sink,
    )

    today = today_in(settings.agent.tzinfo)
    scored: list[tuple[Scenario, RunRecord, RunScore]] = []
    judge = (
        None
        if args.no_judge
        else openai_sdk.AsyncOpenAI(
            api_key=credentials.smallest_api_key, base_url=settings.llm.base_url
        )
    )

    print("\nscoring", flush=True)
    for scenario, record in results:
        score = score_run(record, scenario, today)
        if judge is not None:
            tone = await judge_tone(record, judge, settings.llm.model)
            score = score.model_copy(update={"checks": (*score.checks, tone)})
        scored.append((scenario, record, score))

    duration = time.perf_counter() - started
    report = build_report(scored, started_at=stamp, duration_s=duration)
    report_path = args.results_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")

    transcripts = args.results_dir / "transcripts.jsonl"
    with transcripts.open("w", encoding="utf-8") as handle:
        for scenario, record, score in scored:
            handle.write(
                json.dumps(
                    {
                        "scenario": scenario.id,
                        "attempt": record.attempt,
                        "tests": scenario.tests.strip(),
                        "transcript": [t.model_dump() for t in record.transcript],
                        "tools": list(record.tools_called()),
                        "record": record.record.model_dump(mode="json")
                        if record.record
                        else None,
                        "checks": [c.model_dump() for c in score.checks],
                        "error": record.error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    failures = sum(len(score.failed()) for _, _, score in scored)
    clean = sum(1 for _, _, score in scored if score.passed())
    print(f"\n{clean}/{len(scored)} runs passed every check, {failures} failed checks")
    print(f"report       {report_path}")
    print(f"transcripts  {transcripts}")

    # A failing check is a finding, not a broken suite, so only a crashed run exits non-zero.
    # CI would want the opposite; a report you read does not.
    crashed = sum(1 for _, record, _ in scored if record.error)
    return 1 if crashed else 0


def main() -> None:
    args = _parse_args()
    try:
        raise SystemExit(asyncio.run(_main_async(args)))
    except (ConfigError, ScenarioError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
