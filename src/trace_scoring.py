"""Trace-scoring eligibility, evaluator resolution, and the claim/invoke/settle engine.

Shared by agent opt-in, ingest-time run creation, and the scoring loop. Lives
outside `routers/` so `db.py` can import it without a db→router cycle; `db`
imports here are function-local for the same reason.

There is no worker loop here — callers drive `claim_and_score_batch`.
"""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from llm_judge import _scale_bounds, build_test_evaluators_payload
from read_calibrate_run_output import cli_error_line
from shared_enums import (
    REQUIRED_EVALUATOR_TYPE_BY_TEST_TYPE,
    AgentInteractionType,
    EvaluatorType,
)
from utils import (
    TOOL_CALL_EVALUATOR_TYPE,
    evaluators_fitting_row,
    get_calibrate_agent_cli,
    is_blank,
    is_tool_call_evaluator,
    kill_process_group,
    utc_now,
)

logger = logging.getLogger(__name__)

# Stored on a skipped `trace_eval_runs.error`.
TraceEvalSkipReason = Literal[
    "unsupported_interaction_type",
    "no_usable_evaluators",
    "no_tool_call_evaluator",
    "over_limit",
]


class TraceEvalSettleSkipReason(str, Enum):
    """Why a claimed run was abandoned. Also stored on `error`."""

    TRACE_DELETED = "trace_deleted"
    AGENT_DELETED = "agent_deleted"
    SCORING_DISABLED = "scoring_disabled"
    MISSING_TRACE_VALUES = "missing_trace_values"


# Subset of TestType that traces can score.
TraceScorableEvaluationType = Literal["response", "general"]

TRACE_SCORING_MODE_BY_INTERACTION_TYPE: dict[
    AgentInteractionType,
    tuple[TraceScorableEvaluationType, EvaluatorType],
] = {
    "conversation": ("response", REQUIRED_EVALUATOR_TYPE_BY_TEST_TYPE["response"]),
    "general": ("general", REQUIRED_EVALUATOR_TYPE_BY_TEST_TYPE["general"]),
}


class IneligibleReason(str, Enum):
    """Why a linked evaluator cannot score this agent's traces."""

    WRONG_TYPE = "wrong_type_for_agent"
    NO_LIVE_VERSION = "no_live_version"
    DECLARES_VARIABLES = "declares_variables"


# Lifecycle of one `trace_eval_runs` row.
class TraceEvalRunStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


# DB partial index ux_trace_eval_active is unique on trace_uuid for only these statuses, so a trace can have many
# completed/failed/skipped runs but at most one still open.
OPEN_TRACE_EVAL_RUN_STATUSES: tuple[TraceEvalRunStatus, ...] = (
    TraceEvalRunStatus.PENDING,
    TraceEvalRunStatus.PROCESSING,
)


TRACE_VARIABLE_SOURCES = (
    "input",
    "output.response",
    "output.tool_calls",
    "labels",
    "conversation_id",
    "message_id",
    "feedback.comment",
)
METADATA_SOURCE_PREFIX = "metadata."
MAX_METADATA_KEY_CHARS = 256
# A value typed by the user, used unchanged for every trace.
FIXED_SOURCE_PREFIX = "fixed:"
MAX_FIXED_VALUE_CHARS = 10000


def fixed_value_problem(source: str) -> str | None:
    """Why a `fixed:` source cannot be used, or None when it can or is not one."""
    if not source.startswith(FIXED_SOURCE_PREFIX):
        return None
    value = source[len(FIXED_SOURCE_PREFIX) :]
    if not value.strip():
        return "is empty"
    if len(value) > MAX_FIXED_VALUE_CHARS:
        return f"is longer than {MAX_FIXED_VALUE_CHARS} characters"
    return None


def is_trace_variable_source(source: str) -> bool:
    if source.startswith(FIXED_SOURCE_PREFIX):
        return fixed_value_problem(source) is None
    return source in TRACE_VARIABLE_SOURCES or (
        source.startswith(METADATA_SOURCE_PREFIX)
        and 0 < len(source) - len(METADATA_SOURCE_PREFIX) <= MAX_METADATA_KEY_CHARS
    )


def evaluator_trace_sources(
    evaluator: dict[str, Any], live_version: dict[str, Any] | None
) -> tuple[dict[str, str], list[str]]:
    """The saved trace source for each variable the live version declares, and
    the declared variables with no source saved on the agent."""
    mapping = evaluator.get("trace_variables") or {}
    declared = [v["name"] for v in (live_version or {}).get("variables") or []]
    return (
        {name: mapping[name] for name in declared if name in mapping},
        [name for name in declared if name not in mapping],
    )


def trace_variable_value(trace: dict[str, Any], source: str) -> str | None:
    """The text a trace holds at `source`, or None when it holds none."""
    output = trace.get("output") or {}
    value: Any = None
    if source == "input":
        value = trace.get("input")
        if isinstance(value, list):
            value = "\n".join(
                f"{turn.get('role')}: {turn['content']}"
                for turn in value
                if turn.get("content")
            )
    elif source == "output.response":
        value = output.get("response")
    elif source == "output.tool_calls":
        calls = output.get("tool_calls")
        value = json.dumps(calls, ensure_ascii=False) if calls else None
    elif source == "labels":
        value = ", ".join(trace.get("labels") or [])
    elif source in ("conversation_id", "message_id"):
        value = trace.get(source)
    elif source == "feedback.comment":
        value = ((trace.get("feedback") or {}).get("comment") or "").strip()
    elif source.startswith(FIXED_SOURCE_PREFIX):
        value = source[len(FIXED_SOURCE_PREFIX) :]
    elif is_trace_variable_source(source):
        key = source[len(METADATA_SOURCE_PREFIX) :]
        value = next(
            (
                entry["value"]
                for entry in trace.get("metadata") or []
                if entry["key"] == key
            ),
            None,
        )
    return value if isinstance(value, str) and value.strip() else None


def scale_bounds_from_output_config(raw: Any) -> tuple[float | None, float | None]:
    """Numeric min/max of a rating rubric, from the stored JSON TEXT or a dict."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return (None, None)
    if not isinstance(raw, dict):
        return (None, None)
    return _scale_bounds(raw)


def trace_evaluator_passed(
    output_type: str | None, value: Any, scale_max: Any
) -> bool:
    """CLI pass rule (`_evaluator_passed`): binary passes on 1, rating at scale_max."""
    if value is None:
        return False
    if output_type == "rating":
        if scale_max is None:
            return False
        try:
            return int(value) == int(scale_max)
        except (TypeError, ValueError):
            return False
    return bool(value)


@dataclass(frozen=True)
class TraceScoringEligible:
    """An evaluator that can score this agent's traces, at its live version,
    with the execution definition the CLI payload is built from. Resolution
    already reads both rows, so nothing re-reads them to build it."""

    evaluator_uuid: str
    evaluator_version_id: str
    name: str
    execution: dict[str, Any]


@dataclass(frozen=True)
class TraceScoringIneligible:
    evaluator_uuid: str
    name: str
    reason: IneligibleReason


@dataclass(frozen=True)
class TraceScoringResolution:
    evaluation_type: TraceScorableEvaluationType | None
    eligible: list[TraceScoringEligible] = field(default_factory=list)
    ineligible: list[TraceScoringIneligible] = field(default_factory=list)


def resolve_trace_scoring(
    interaction_type: AgentInteractionType | None,
    live_evaluators: list[tuple[dict[str, Any], dict[str, Any] | None]],
) -> TraceScoringResolution:
    """Partition linked evaluators for this interaction type.

    `live_evaluators` is `(evaluators row, live evaluator_versions row or None)`
    from `resolve_live_evaluators`. Never raises.
    """
    mode = TRACE_SCORING_MODE_BY_INTERACTION_TYPE.get(interaction_type) if interaction_type is not None else None
    if mode is None:
        return TraceScoringResolution(
            evaluation_type=None,
            eligible=[],
            ineligible=[
                TraceScoringIneligible(
                    evaluator_uuid=ev["uuid"],
                    name=ev.get("name") or ev["uuid"],
                    reason=IneligibleReason.WRONG_TYPE,
                )
                for ev, _ in live_evaluators
            ],
        )

    evaluation_type, required_evaluator_type = mode
    eligible: list[TraceScoringEligible] = []
    ineligible: list[TraceScoringIneligible] = []
    for ev, version in live_evaluators:
        name = ev.get("name") or ev["uuid"]
        sources, unset = evaluator_trace_sources(ev, version)
        evaluator_type = ev.get("evaluator_type")
        if evaluator_type not in (required_evaluator_type, TOOL_CALL_EVALUATOR_TYPE):
            reason = IneligibleReason.WRONG_TYPE
        elif not version:
            reason = IneligibleReason.NO_LIVE_VERSION
        elif unset:
            reason = IneligibleReason.DECLARES_VARIABLES
        else:
            reason = None
        if reason is not None:
            ineligible.append(
                TraceScoringIneligible(
                    evaluator_uuid=ev["uuid"], name=name, reason=reason
                )
            )
            continue
        eligible.append(
            TraceScoringEligible(
                evaluator_uuid=ev["uuid"],
                evaluator_version_id=version["uuid"],
                name=name,
                execution={
                    "uuid": ev["uuid"],
                    "name": name,
                    "evaluator_type": evaluator_type,
                    "output_type": ev.get("output_type") or "binary",
                    "judge_model": version.get("judge_model"),
                    "system_prompt": version.get("system_prompt") or "",
                    "output_config": version.get("output_config"),
                    "evaluator_version_id": version["uuid"],
                    "trace_variables": sources,
                },
            )
        )
    return TraceScoringResolution(
        evaluation_type=evaluation_type,
        eligible=eligible,
        ineligible=ineligible,
    )


_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


def add_seconds(ts: str, seconds: int) -> str:
    return (datetime.strptime(ts, _TIMESTAMP_FORMAT) + timedelta(seconds=seconds)).strftime(
        _TIMESTAMP_FORMAT
    )


# The lease must outlast the CLI timeout, or a still-running invocation's runs
# are reclaimed and double-scored while the first worker is mid-flight.
CLI_TIMEOUT_SECONDS = 25 * 60
# Headroom over the CLI covers reading each trace before the call and settling
# each run after it, every one of which can wait out the busy timeout. Too
# little and another worker reclaims runs this one is still settling.
CLAIM_LEASE_SECONDS = 45 * 60
assert CLAIM_LEASE_SECONDS > CLI_TIMEOUT_SECONDS

# A trace is held rather than judged the moment it lands: starting the judging
# CLI costs the same for one trace or twenty, so a quiet workspace would
# otherwise pay that startup per trace. Each new arrival for the same agent
# restarts WAIT_SECONDS; MAX_WAIT_SECONDS is measured from the oldest waiting
# arrival and never restarts, so a steady drip arriving faster than the wait
# cannot hold the first trace indefinitely. Set WAIT_SECONDS to 0 to judge on
# arrival.
WAIT_SECONDS = int(os.getenv("TRACE_SCORING_WAIT_SECONDS", "15"))
MAX_WAIT_SECONDS = int(os.getenv("TRACE_SCORING_MAX_WAIT_SECONDS", "600"))

CLI_PARALLEL = 4
MAX_ATTEMPTS = 5
ERROR_MAX_CHARS = 2000
_BACKOFF_BASE_SECONDS = 30
_BACKOFF_CAP_SECONDS = 15 * 60


@dataclass(frozen=True)
class EvalOnlyCliResult:
    returncode: int
    timed_out: bool
    results: list[Any]
    error: str = ""


@dataclass(frozen=True)
class PreparedRun:
    """A claimed run whose trace and agent are still live, with the evaluators
    that fit its trace once the batch's evaluators are known."""

    run: dict[str, Any]
    trace: dict[str, Any]
    evaluators: list[dict[str, Any]] = field(default_factory=list)
    is_tool_call: bool = False


@dataclass(frozen=True)
class BatchEvaluators:
    """Every evaluator the runs in one claimed batch can be scored against.
    `evaluators_fitting_row` picks each run's own from `hydrated`.

    A claim only ever returns runs of a single agent, so the agent's evaluators
    are resolved once for the batch rather than once for each run.
    """

    evaluation_type: TraceScorableEvaluationType
    hydrated: list[dict[str, Any]]
    has_tool_call_evaluator: bool
    # Linked evaluators of a fitting type with a variable no trace part was
    # chosen for, each as {uuid, evaluator_type}.
    unconfigured: list[dict[str, Any]] = field(default_factory=list)


def resolve_batch_evaluators(
    agent_id: str,
) -> BatchEvaluators | TraceEvalSkipReason | TraceEvalSettleSkipReason:
    """Work out what this agent's traces are scored against, at judge time."""
    from db import get_agent, resolve_live_evaluators
    from utils import trace_scoring_enabled

    agent = get_agent(agent_id)
    if agent is None:
        return TraceEvalSettleSkipReason.AGENT_DELETED
    # Re-read rather than trust the run: scoring can be switched off in the
    # instant between ingest reading the agent and committing the run, which
    # leaves a pending run the off-switch found nothing to delete.
    if not trace_scoring_enabled(agent):
        return TraceEvalSettleSkipReason.SCORING_DISABLED
    live = resolve_live_evaluators(agent["uuid"])
    resolution = resolve_trace_scoring(agent.get("interaction_type"), live)
    if resolution.evaluation_type is None:
        return "unsupported_interaction_type"
    types = {ev["uuid"]: ev.get("evaluator_type") for ev, _ in live}
    # An agent with no usable evaluator still resolves, so each trace settles
    # with its own skip reason.
    return BatchEvaluators(
        evaluation_type=resolution.evaluation_type,
        hydrated=[item.execution for item in resolution.eligible],
        has_tool_call_evaluator=any(
            is_tool_call_evaluator(ev) for ev, _ in live
        ),
        unconfigured=[
            {"uuid": item.evaluator_uuid, "evaluator_type": types[item.evaluator_uuid]}
            for item in resolution.ineligible
            if item.reason == IneligibleReason.DECLARES_VARIABLES
        ],
    )


def _trace_output(trace: dict[str, Any]) -> dict[str, Any]:
    output = trace.get("output")
    return output if isinstance(output, dict) else {}


def trace_has_tool_call(trace: dict[str, Any]) -> bool:
    """At least one tool call with a named `tool`."""
    calls = _trace_output(trace).get("tool_calls")
    return isinstance(calls, list) and any(
        isinstance(call, dict) and call.get("tool") for call in calls
    )


def trace_has_reply(trace: dict[str, Any]) -> bool:
    return not is_blank(_trace_output(trace).get("response"))


def trace_evaluators(
    trace: dict[str, Any], hydrated: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """The evaluators this trace can be judged by, each carrying its values, and
    one entry for each variable the trace has no value for. An evaluator missing
    any value is left out."""
    included: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    for ev in hydrated:
        sources = ev.get("trace_variables") or {}
        values = {
            name: trace_variable_value(trace, source)
            for name, source in sources.items()
        }
        gaps = [
            {"evaluator_uuid": ev["uuid"], "variable": name, "source": sources[name]}
            for name, value in values.items()
            if value is None
        ]
        if gaps:
            missing.extend(gaps)
        else:
            included.append({**ev, "variable_values": values})
    return included, missing


def build_dataset_item(
    run_uuid: str,
    evaluation_type: TraceScorableEvaluationType,
    trace: dict[str, Any],
    criteria_refs: list[dict[str, Any]],
    tool_call_trace: bool,
) -> dict[str, Any]:
    """One eval-only dataset item. `test_case.id` is the run uuid, which the
    runner echoes back as `test_case_id` — the only thing results are mapped
    by, so a reordered or partial results file still lands correctly."""
    output = trace.get("output") if isinstance(trace.get("output"), dict) else {}
    response = output.get("response")
    tool_calls = output.get("tool_calls")
    test_case: dict[str, Any] = {
        "id": run_uuid,
        "evaluation": {
            "type": "tool_call_judge" if tool_call_trace else evaluation_type,
            "criteria": criteria_refs,
        },
    }
    if evaluation_type == "general":
        raw_input = trace.get("input")
        test_case["input"] = (
            raw_input if isinstance(raw_input, str) else str(raw_input or "")
        )
    else:
        history = trace.get("input")
        test_case["history"] = history if isinstance(history, list) else []
    item_output: dict[str, Any] = {"response": "" if response is None else str(response)}
    if evaluation_type != "general" or tool_call_trace:
        item_output["tool_calls"] = tool_calls if isinstance(tool_calls, list) else []
    return {"test_case": test_case, "output": item_output}


def build_eval_only_batch(
    prepared: Sequence[PreparedRun],
    evaluation_type: TraceScorableEvaluationType,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Assemble one invocation covering the whole batch.

    Returns `(config, dataset, manifest)`. The manifest maps the runtime name
    calibrate keys its output by (uuid-suffixed on a display-name collision)
    back to the evaluator uuid.
    """
    top_level, criteria_per_run = build_test_evaluators_payload(
        [
            {
                "test_uuid": item.run["uuid"],
                "evaluators": item.evaluators,
            }
            for item in prepared
        ]
    )
    dataset = [
        build_dataset_item(
            item.run["uuid"],
            evaluation_type,
            item.trace,
            criteria_per_run.get(item.run["uuid"]) or [],
            item.is_tool_call,
        )
        for item in prepared
    ]
    manifest = {
        ev["name"]: ev["id"] for ev in top_level if ev.get("name") and ev.get("id")
    }
    return {"evaluators": top_level}, dataset, manifest


def _run_uuid_from_result(entry: Any) -> str | None:
    if not isinstance(entry, dict):
        return None
    run_uuid = entry.get("test_case_id")
    if run_uuid:
        return str(run_uuid)
    test_case = entry.get("test_case")
    if isinstance(test_case, dict) and test_case.get("id"):
        return str(test_case["id"])
    return None


def index_cli_results(results: Any) -> dict[str, dict[str, Any]]:
    """Map `test_case_id` → entry. A duplicated id drops both copies: there is
    no way to tell which one belongs to the run, and guessing would persist a
    score against the wrong trace."""
    indexed: dict[str, dict[str, Any]] = {}
    if not isinstance(results, list):
        return indexed
    duplicated: set[str] = set()
    for entry in results:
        run_uuid = _run_uuid_from_result(entry)
        if not run_uuid:
            continue
        if run_uuid in indexed or run_uuid in duplicated:
            indexed.pop(run_uuid, None)
            duplicated.add(run_uuid)
            continue
        indexed[run_uuid] = entry
    return indexed


def _typed_score(judgement: dict[str, Any], output_type: str) -> dict[str, Any] | None:
    """One judge verdict as the `value` + `output_type` the schema stores.

    None for anything the CHECK constraints would reject — a null rating, a
    non-numeric one, a non-boolean binary. Rejecting here rather than at INSERT
    keeps a malformed verdict a deferrable run instead of an IntegrityError
    raised inside the settle transaction.
    """
    reasoning = judgement.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, str):
        reasoning = str(reasoning)
    if output_type == "rating":
        score = judgement.get("score")
        if score is None or isinstance(score, bool):
            return None
        try:
            value = float(score)
        except (TypeError, ValueError):
            return None
        return {"value": value, "output_type": "rating", "reasoning": reasoning}
    match = judgement.get("match")
    if match is True or match == 1:
        return {"value": 1, "output_type": "binary", "reasoning": reasoning}
    if match is False or match == 0:
        return {"value": 0, "output_type": "binary", "reasoning": reasoning}
    return None


def map_item_scores(
    entry: dict[str, Any],
    *,
    name_to_uuid: dict[str, str],
    hydrated_by_uuid: dict[str, dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Map one result onto the run's pinned evaluators, or None if it cannot settle.

    Keys by `evaluator_id`, falling back to the runtime name — never by
    position. A result that names an evaluator the run did not pin, repeats one,
    carries an unreadable verdict, or covers only part of the snapshot leaves
    the run open for a retry rather than settling it half-scored.
    """
    expected = hydrated_by_uuid.keys()
    metrics = entry.get("metrics")
    if not isinstance(metrics, dict):
        return None
    judge_results = metrics.get("judge_results")
    if not isinstance(judge_results, dict) or not judge_results:
        return None
    mapped: dict[str, dict[str, Any]] = {}
    for runtime_name, judgement in judge_results.items():
        if not isinstance(judgement, dict):
            return None
        evaluator_uuid = judgement.get("evaluator_id") or name_to_uuid.get(runtime_name)
        if evaluator_uuid not in expected or evaluator_uuid in mapped:
            return None
        hydrated = hydrated_by_uuid[evaluator_uuid]
        score = _typed_score(judgement, hydrated["output_type"])
        if score is None:
            return None
        mapped[evaluator_uuid] = {
            "evaluator_uuid": evaluator_uuid,
            "evaluator_version_id": hydrated["evaluator_version_id"],
            "variable_values": hydrated.get("variable_values") or None,
            **score,
        }
    if set(mapped) != set(expected):
        return None
    return [mapped[uid] for uid in expected]


def parse_results_json(path: Path) -> list[Any]:
    """Best-effort read of a possibly partial `results.json`.

    The runner rewrites the whole array after each item with no atomic replace,
    so a read landing mid-rewrite hits invalid JSON. Unreadable means "nothing
    finished yet" — the next attempt picks it up.
    """
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def backoff_available_at(
    attempts: int,
    now: str,
    rng: random.Random | None = None,
) -> str:
    """Exponential backoff plus jitter. The jitter is not decorative: without it
    a whole-invocation failure defers every run in the batch to the same
    instant, and the next claim reassembles and re-fails the identical batch."""
    roller = rng or random
    delay = min(
        _BACKOFF_BASE_SECONDS * (2 ** max(attempts - 1, 0)), _BACKOFF_CAP_SECONDS
    )
    return add_seconds(now, delay + roller.randint(0, max(delay // 2, 1)))


def errored_row_reason(entry: Any) -> str | None:
    """Why calibrate could not judge this row, on one line, or None.

    calibrate marks such a row `error: true` and puts the provider's error in
    `metrics.reasoning`. When the judge retried, the text ends with a
    `<last_exception>` block, which is the error worth keeping. pydantic ends
    its errors with a docs link, which says nothing about this run.
    """
    if not entry or not entry.get("error"):
        return None
    metrics = entry.get("metrics")
    text = str((metrics.get("reasoning") if isinstance(metrics, dict) else None) or "")
    text = text.rsplit("<last_exception>", 1)[-1]
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
        and not line.strip().startswith(("<", "For further information visit"))
    ]
    return " ".join(lines) or None


def _truncate_error(detail: str) -> str:
    text = (detail or "").strip() or "scoring failed"
    if len(text) <= ERROR_MAX_CHARS:
        return text
    return text[: ERROR_MAX_CHARS - 3] + "..."


def _wait_cli_process(proc: subprocess.Popen, timeout: float) -> None:
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


def _reap_cli_process(proc: subprocess.Popen) -> None:
    """Kill the process group, then the child directly if it outlives that.

    Mirrors the simulation abort fallback. Callers must not delete the temp dir
    until this leaves `poll()` non-None — a surviving child still writes there.
    """
    if proc.poll() is not None:
        return
    group_killed = kill_process_group(proc.pid, "trace-scoring")
    _wait_cli_process(proc, 5)
    if proc.poll() is not None:
        return
    logger.warning(
        "trace-scoring: pid %s survived the process-group kill (ok=%s); "
        "falling back to process.kill()",
        proc.pid,
        group_killed,
    )
    try:
        proc.kill()
    except OSError:
        pass
    _wait_cli_process(proc, 5)


def _cleanup_cli_tempdir(tmp_path: Path, proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        logger.error(
            "trace-scoring: leaving temp dir %s behind because pid %s is still running",
            tmp_path,
            proc.pid,
        )
        return
    shutil.rmtree(tmp_path, ignore_errors=True)


def invoke_eval_only_cli(
    config: dict[str, Any],
    dataset: list[dict[str, Any]],
    *,
    timeout_seconds: int = CLI_TIMEOUT_SECONDS,
    parallel: int = CLI_PARALLEL,
    env: dict[str, str] | None = None,
) -> EvalOnlyCliResult:
    """Score one batch with `calibrate-agent llm --eval-only`.

    stdio goes to files rather than pipes so a chatty run cannot deadlock on a
    full buffer. Results are read even on timeout or a non-zero exit: the runner
    rewrites `results.json` after every item, so the runs that finished before
    the failure can still settle.
    """
    tmp_path = Path(tempfile.mkdtemp(prefix="trace-scoring-"))
    proc: subprocess.Popen | None = None
    timed_out = False
    try:
        config_path = tmp_path / "config.json"
        dataset_path = tmp_path / "dataset.json"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        config_path.write_text(json.dumps(config), encoding="utf-8")
        dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
        stdout_path = output_dir / "stdout.log"
        stderr_path = output_dir / "stderr.log"
        cli = get_calibrate_agent_cli()
        cmd = [
            cli,
            "llm",
            "-c",
            str(config_path),
            "--eval-only",
            "--dataset",
            str(dataset_path),
            "-o",
            str(output_dir),
            "-n",
            str(parallel),
        ]
        with open(stdout_path, "w") as out_f, open(stderr_path, "w") as err_f:
            proc = subprocess.Popen(
                cmd,
                stdout=out_f,
                stderr=err_f,
                text=True,
                start_new_session=True,
                cwd=str(tmp_path),
                env=env,
            )
            try:
                proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                _reap_cli_process(proc)
        returncode = proc.returncode
        if returncode is None:
            returncode = -9 if timed_out else 0
        try:
            stderr = stderr_path.read_text(encoding="utf-8").strip()
        except OSError:
            stderr = ""
        error = ""
        if timed_out:
            error = f"calibrate-agent llm --eval-only timed out after {timeout_seconds}s"
        elif returncode != 0:
            if stderr:
                error = stderr.splitlines()[-1]
            else:
                try:
                    stdout = stdout_path.read_text(encoding="utf-8")
                except OSError:
                    stdout = ""
                error = cli_error_line(stdout, "", returncode)
        return EvalOnlyCliResult(
            returncode=returncode,
            timed_out=timed_out,
            results=parse_results_json(output_dir / "results.json"),
            error=error,
        )
    finally:
        _cleanup_cli_tempdir(tmp_path, proc)


def _fail_run(run: dict[str, Any], error: str, now: str) -> None:
    from db import settle_trace_eval_run_terminal

    settle_trace_eval_run_terminal(
        run["uuid"],
        status=TraceEvalRunStatus.FAILED,
        error=_truncate_error(error),
        now=now,
        attempts=run.get("attempts"),
    )


def _defer_or_fail(
    run: dict[str, Any],
    *,
    now: str,
    error: str,
    rng: random.Random | None,
    max_attempts: int,
) -> None:
    """Hand an unfinished run back for a retry, or bury it at the ceiling.

    Never leaves the run `processing`: a leftover there is invisible to the
    attempt ceiling and reassembles into the same poison batch every lease.
    """
    from db import defer_trace_eval_run

    attempts = int(run.get("attempts") or 0)
    if attempts >= max_attempts:
        _fail_run(run, error, now)
        return
    defer_trace_eval_run(
        run["uuid"],
        available_at=backoff_available_at(attempts, now, rng),
        now=now,
        error=_truncate_error(error),
        attempts=attempts,
    )


def _swallow_settle(fn: Callable[..., Any], run: dict[str, Any], **kwargs: Any) -> None:
    """Settle one run, logging rather than raising. A raise here would strand
    every run after it in `processing`, where the attempt ceiling cannot see
    them until their lease expires."""
    try:
        fn(run, **kwargs)
    except Exception:
        logger.exception("trace-scoring: settling run %s raised", run["uuid"])


def _settle_or_defer_terminal(
    run: dict[str, Any], *, reason: TraceEvalSkipReason | TraceEvalSettleSkipReason,
    now: str, rng: random.Random | None, max_attempts: int,
) -> None:
    from db import settle_trace_eval_run_terminal

    try:
        settle_trace_eval_run_terminal(
            run["uuid"], status=TraceEvalRunStatus.SKIPPED, error=reason, now=now,
            attempts=run.get("attempts"),
        )
    except Exception as exc:
        logger.exception("trace-scoring: skipping run %s raised", run["uuid"])
        _swallow_settle(
            _defer_or_fail, run, now=now, error=str(exc), rng=rng,
            max_attempts=max_attempts,
        )


def _settle_completed_or_defer(
    run: dict[str, Any], scores: list[dict[str, Any]], *,
    now: str, rng: random.Random | None, max_attempts: int,
) -> None:
    """A settle failure (a busy write, say) must not raise through the batch:
    the run would stay `processing`, invisible to the attempt ceiling until its
    lease expires, and strand every run after it."""
    from db import settle_trace_eval_run_completed

    try:
        settle_trace_eval_run_completed(
            run["uuid"], scores, now=now, attempts=run.get("attempts"),
        )
    except Exception as exc:
        logger.exception("trace-scoring: settling run %s raised", run["uuid"])
        _swallow_settle(
            _defer_or_fail, run, now=now, error=str(exc), rng=rng,
            max_attempts=max_attempts,
        )


def _prepare_claimed_run(run: dict[str, Any], now: str) -> PreparedRun | None:
    """Settle everything a claimed run can be settled by without a judge call."""
    from db import get_trace, settle_trace_eval_run_terminal, trace_scoring_skip_reason

    def skip(reason: TraceEvalSettleSkipReason) -> None:
        settle_trace_eval_run_terminal(
            run["uuid"],
            status=TraceEvalRunStatus.SKIPPED,
            error=reason,
            now=now,
            attempts=run.get("attempts"),
        )

    deleted = trace_scoring_skip_reason(
        run["org_uuid"], run["trace_uuid"], run["agent_id"]
    )
    if deleted is not None:
        skip(deleted)
        return None
    trace = get_trace(run["org_uuid"], run["trace_uuid"])
    if trace is None:
        skip(TraceEvalSettleSkipReason.TRACE_DELETED)
        return None
    if run.get("only_evaluators"):
        from db import get_previous_run_gaps

        unconfigured, missing = get_previous_run_gaps(run["uuid"])
        run = {
            **run,
            "only_evaluators": json.loads(run["only_evaluators"]),
            "previous_unconfigured": unconfigured,
            "previous_missing": missing,
        }
    return PreparedRun(run=run, trace=trace)


def process_claimed_runs(
    claimed: Sequence[dict[str, Any]],
    *,
    now: str | None = None,
    invoke: Callable[..., EvalOnlyCliResult] | None = None,
    rng: random.Random | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    timeout_seconds: int = CLI_TIMEOUT_SECONDS,
) -> None:
    """Resolve the agent's evaluators once, score the batch in one invocation,
    settle by id.

    `now` stamps preparation only. Everything after the CLI returns re-reads the
    clock, because an invocation can run for many minutes and reusing the claim
    time would write a backoff `available_at` that is already in the past.
    """
    import provider_keys
    from db import (
        set_trace_eval_run_missing_values,
        settle_trace_eval_run_terminal,
    )

    prepare_now = now or utc_now()
    prepared: list[PreparedRun] = []
    for run in claimed:
        try:
            item = _prepare_claimed_run(run, prepare_now)
        except Exception as exc:
            # A run left in `processing` is invisible to the attempt ceiling, so
            # one whose preparation always raises (a trace holding unreadable
            # JSON, say) would be reclaimed forever. Defer it like any other.
            logger.exception("trace-scoring: preparing run %s raised", run["uuid"])
            _swallow_settle(
                _defer_or_fail, run, now=prepare_now, error=str(exc), rng=rng,
                max_attempts=max_attempts,
            )
            continue
        if item is not None:
            prepared.append(item)
    if not prepared:
        return

    # Every claimed run belongs to one agent, so this resolves once per batch.
    # A claim that ever widened would judge each trace against another agent's
    # evaluators and store the wrong pins as real scores, with nothing logged.
    agent_ids = {run["agent_id"] for run in claimed}
    try:
        if len(agent_ids) != 1:
            # Judging each trace against another agent's evaluators would store
            # the wrong verdicts as real scores, so refuse rather than guess.
            raise RuntimeError(f"a batch must be one agent's runs, got {agent_ids}")
        evaluators = resolve_batch_evaluators(claimed[0]["agent_id"])
    except Exception as exc:
        logger.exception("trace-scoring: resolving evaluators raised")
        for item in prepared:
            _swallow_settle(
                _defer_or_fail, item.run, now=prepare_now, error=str(exc),
                rng=rng, max_attempts=max_attempts,
            )
        return
    if not isinstance(evaluators, BatchEvaluators):
        for item in prepared:
            _settle_or_defer_terminal(
                item.run, reason=evaluators, now=prepare_now, rng=rng,
                max_attempts=max_attempts,
            )
        return

    scorable: list[PreparedRun] = []
    for item in prepared:
        tool_call, reply = trace_has_tool_call(item.trace), trace_has_reply(item.trace)
        fitting = evaluators_fitting_row(evaluators.hydrated, tool_call, reply)
        only = item.run.get("only_evaluators")
        if only:
            # A rescore with only_evaluators judges only the listed evaluators. The run
            # already holds the previous run's scores for the rest.
            fitting = [ev for ev in fitting if ev["uuid"] in only]
            judged = {ev["uuid"] for ev in fitting}
            unconfigured = [
                ev for ev in item.run["previous_unconfigured"] if ev not in judged
            ]
            kept_missing = [
                m for m in item.run["previous_missing"]
                if m["evaluator_uuid"] not in judged
            ]
        else:
            kept_missing = []
            unconfigured = [
                ev["uuid"]
                for ev in evaluators_fitting_row(evaluators.unconfigured, tool_call, reply)
            ]
        included, missing = trace_evaluators(item.trace, fitting)
        # A rescore keeps what the last run said about the evaluators it skips.
        missing = kept_missing + missing
        if missing or unconfigured:
            _swallow_settle(
                lambda run: set_trace_eval_run_missing_values(
                    run["uuid"], missing, unconfigured,
                    attempts=run.get("attempts"),
                ),
                item.run,
            )
        if included:
            scorable.append(
                replace(item, evaluators=included, is_tool_call=tool_call)
            )
            continue
        if only:
            _settle_completed_or_defer(
                item.run, [], now=prepare_now, rng=rng, max_attempts=max_attempts,
            )
            continue
        if fitting:
            reason = TraceEvalSettleSkipReason.MISSING_TRACE_VALUES.value
        elif tool_call and not reply and not evaluators.has_tool_call_evaluator:
            reason = "no_tool_call_evaluator"
        else:
            reason = "no_usable_evaluators"
        _settle_or_defer_terminal(
            item.run, reason=reason, now=prepare_now, rng=rng,
            max_attempts=max_attempts,
        )
    prepared = scorable
    if not prepared:
        return

    try:
        config, dataset, manifest = build_eval_only_batch(
            prepared, evaluators.evaluation_type
        )
    except Exception as exc:
        logger.exception("trace-scoring: building the batch raised")
        build_now = utc_now()
        for item in prepared:
            _swallow_settle(
                _defer_or_fail, item.run, now=build_now, error=str(exc),
                rng=rng, max_attempts=max_attempts,
            )
        return

    invoke_fn = invoke or invoke_eval_only_cli
    try:
        cli_result = invoke_fn(
            config, dataset, timeout_seconds=timeout_seconds, parallel=CLI_PARALLEL,
            env=provider_keys.provider_env(claimed[0]["org_uuid"]),
        )
    except Exception as exc:
        logger.exception("trace-scoring: eval-only invocation raised")
        settle_now = utc_now()
        for item in prepared:
            _swallow_settle(
                _defer_or_fail, item.run, now=settle_now, error=str(exc),
                rng=rng, max_attempts=max_attempts,
            )
        return

    indexed = index_cli_results(cli_result.results)
    scored: dict[str, list[dict[str, Any]]] = {}
    for item in prepared:
        entry = indexed.get(item.run["uuid"])
        if entry is None:
            continue
        scores = map_item_scores(
            entry,
            name_to_uuid=manifest,
            hydrated_by_uuid={ev["uuid"]: ev for ev in item.evaluators},
        )
        if scores is not None:
            scored[item.run["uuid"]] = scores

    settle_now = utc_now()
    leftover_error = cli_result.error or "incomplete evaluator results"
    for item in prepared:
        scores = scored.get(item.run["uuid"])
        if scores is None:
            _swallow_settle(
                _defer_or_fail, item.run, now=settle_now,
                error=errored_row_reason(indexed.get(item.run["uuid"]))
                or leftover_error,
                rng=rng, max_attempts=max_attempts,
            )
            continue
        _settle_completed_or_defer(
            item.run, scores, now=settle_now, rng=rng, max_attempts=max_attempts,
        )


def claim_and_score_batch(
    *,
    now: str | None = None,
    batch_size: int | None = None,
    lease_seconds: int = CLAIM_LEASE_SECONDS,
    invoke: Callable[..., EvalOnlyCliResult] | None = None,
    rng: random.Random | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    timeout_seconds: int = CLI_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Claim one batch and score it. No loop — the caller decides when to run.

    The claim reads each workspace's own batch size and concurrency limit;
    `batch_size` only replaces the fallback for a workspace that set neither.
    """
    # Imported here, not at module scope: db.py imports this module, so a
    # router import at import time would be a cycle.
    from routers.org_limits import (
        DEFAULT_MAX_CONCURRENT_TRACE_SCORING_BATCHES,
        DEFAULT_TRACE_SCORING_BATCH_SIZE,
    )

    from db import claim_trace_eval_runs

    now = now or utc_now()
    claimed = claim_trace_eval_runs(
        now=now,
        lease_seconds=lease_seconds,
        default_batch_size=(
            DEFAULT_TRACE_SCORING_BATCH_SIZE if batch_size is None else batch_size
        ),
        default_max_batches_per_org=DEFAULT_MAX_CONCURRENT_TRACE_SCORING_BATCHES,
        max_attempts=max_attempts,
    )
    process_claimed_runs(
        claimed,
        now=now,
        invoke=invoke,
        rng=rng,
        max_attempts=max_attempts,
        timeout_seconds=timeout_seconds,
    )
    return claimed
