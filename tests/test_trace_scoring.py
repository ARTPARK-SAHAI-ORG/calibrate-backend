"""Unit tests for trace-scoring eligibility, judge-time evaluator resolution,
and the pure engine helpers.

Anything touching the claim transaction lives in `test_trace_eval_claim.py`.
"""

from __future__ import annotations

import json
import random
import sqlite3
import uuid

import pytest

import db
import trace_scoring as ts
from llm_judge import build_test_evaluators_payload


def test_trace_eval_run_status_is_the_closed_set():
    assert tuple(s.value for s in ts.TraceEvalRunStatus) == (
        "pending",
        "processing",
        "completed",
        "failed",
        "skipped",
    )
    assert ts.OPEN_TRACE_EVAL_RUN_STATUSES == (
        ts.TraceEvalRunStatus.PENDING,
        ts.TraceEvalRunStatus.PROCESSING,
    )


def _ev(evaluator_type, *, live=None, name="ev", ev_uuid=None):
    return {
        "uuid": ev_uuid or str(uuid.uuid4()),
        "name": name,
        "evaluator_type": evaluator_type,
        "live_version_id": live,
    }


def _version(version_uuid, *, variables=None):
    return {"uuid": version_uuid, "variables": variables}


def test_conversation_agent_maps_to_response_llm():
    live = str(uuid.uuid4())
    ev = _ev("llm", live=live, name="clean")
    result = ts.resolve_trace_scoring("conversation", [(ev, _version(live))])
    assert result.evaluation_type == "response"
    assert [p.evaluator_uuid for p in result.eligible] == [ev["uuid"]]
    assert result.eligible[0].evaluator_version_id == live
    assert result.ineligible == []


def test_general_agent_maps_to_general_llm_general():
    live = str(uuid.uuid4())
    ev = _ev("llm-general", live=live, name="gen")
    result = ts.resolve_trace_scoring("general", [(ev, _version(live))])
    assert result.evaluation_type == "general"
    assert result.eligible[0].evaluator_uuid == ev["uuid"]


def test_mixed_evaluator_types_are_filtered_before_validation():
    """Wrong-type evaluators are ineligible even if they also declare variables
    or lack a live version — type is checked first so a mixed set never raises."""
    live = str(uuid.uuid4())
    vars_id = str(uuid.uuid4())
    clean = _ev("llm", live=live, name="clean")
    wrong_with_vars = _ev("llm-general", live=vars_id, name="general-vars")
    wrong_no_live = _ev("stt", live=None, name="stt")
    conversation = _ev("conversation", live=live, name="sim")
    result = ts.resolve_trace_scoring(
        "conversation",
        [
            (clean, _version(live)),
            (wrong_with_vars, _version(vars_id, variables=[{"name": "criteria"}])),
            (wrong_no_live, None),
            (conversation, _version(live)),
        ],
    )
    assert [p.name for p in result.eligible] == ["clean"]
    by_name = {i.name: i.reason for i in result.ineligible}
    assert by_name == {
        "general-vars": ts.IneligibleReason.WRONG_TYPE,
        "stt": ts.IneligibleReason.WRONG_TYPE,
        "sim": ts.IneligibleReason.WRONG_TYPE,
    }


def test_no_live_version_disqualifies():
    ev_none = _ev("llm", live=None, name="none")
    ev_missing = _ev("llm", live=str(uuid.uuid4()), name="missing")
    result = ts.resolve_trace_scoring(
        "conversation", [(ev_none, None), (ev_missing, None)]
    )
    assert result.eligible == []
    assert {i.name: i.reason for i in result.ineligible} == {
        "none": ts.IneligibleReason.NO_LIVE_VERSION,
        "missing": ts.IneligibleReason.NO_LIVE_VERSION,
    }


def test_declares_variables_disqualifies():
    live = str(uuid.uuid4())
    ev = _ev("llm", live=live, name="criteria")
    result = ts.resolve_trace_scoring(
        "conversation",
        [(ev, _version(live, variables=[{"name": "criteria"}]))],
    )
    assert result.eligible == []
    assert result.ineligible[0].reason == ts.IneligibleReason.DECLARES_VARIABLES


@pytest.mark.parametrize("interaction_type", ["conversation", "general"])
def test_a_tool_call_evaluator_is_eligible_on_both_agent_types(
    interaction_type,
):
    live = str(uuid.uuid4())
    ev = _ev("tool-call", live=live)
    result = ts.resolve_trace_scoring(interaction_type, [(ev, _version(live))])
    assert [p.evaluator_uuid for p in result.eligible] == [ev["uuid"]]
    assert result.eligible[0].execution["evaluator_type"] == "tool-call"
    assert result.ineligible == []


def test_tool_call_evaluator_ineligible_reasons():
    live = str(uuid.uuid4())
    no_live = _ev("tool-call", name="no-live")
    with_vars = _ev("tool-call", live=live, name="vars")
    result = ts.resolve_trace_scoring(
        "conversation",
        [
            (no_live, None),
            (with_vars, _version(live, variables=[{"name": "x"}])),
        ],
    )
    assert {i.name: i.reason for i in result.ineligible} == {
        "no-live": ts.IneligibleReason.NO_LIVE_VERSION,
        "vars": ts.IneligibleReason.DECLARES_VARIABLES,
    }


_NAMED_CALL = {"tool": "get_schedule", "arguments": {"weeks": 14}}


@pytest.mark.parametrize(
    ("output", "tool_call", "reply"),
    [
        ({"tool_calls": [_NAMED_CALL]}, True, False),
        ({"response": None, "tool_calls": [_NAMED_CALL]}, True, False),
        ({"response": "", "tool_calls": [_NAMED_CALL]}, True, False),
        ({"response": "   ", "tool_calls": [_NAMED_CALL]}, True, False),
        ({"response": "\n", "tool_calls": [_NAMED_CALL]}, True, False),
        ({"response": " \t\r\n", "tool_calls": [_NAMED_CALL]}, True, False),
        ({"response": "\tok\n", "tool_calls": [_NAMED_CALL]}, True, True),
        ({"response": "Week 14.", "tool_calls": [_NAMED_CALL]}, True, True),
        ({"response": "", "tool_calls": [{"tool": ""}]}, False, False),
        ({"response": "", "tool_calls": [{"arguments": {}}]}, False, False),
        ({"response": "", "tool_calls": [{"tool": ""}, _NAMED_CALL]}, True, False),
        ({"response": "", "tool_calls": []}, False, False),
        ({"response": "", "tool_calls": None}, False, False),
        ({"response": "Week 14."}, False, True),
    ],
)
def test_trace_tool_call_and_reply_agree_with_the_output_type_filter(
    output, tool_call, reply
):
    trace = {"output": output}
    assert ts.trace_has_tool_call(trace) is tool_call
    assert ts.trace_has_reply(trace) is reply
    with sqlite3.connect(":memory:") as conn:
        in_sql = conn.execute(
            f"SELECT {db.TRACE_OUTPUT_TYPE_SQL['tool_call']} FROM (SELECT ? AS output)",
            (json.dumps(output),),
        ).fetchone()[0]
    assert bool(in_sql) is (tool_call and not reply)


@pytest.mark.parametrize("trace", [{}, {"output": None}, {"output": "text"}])
def test_trace_with_no_output_object_has_no_tool_call_or_reply(trace):
    assert ts.trace_has_tool_call(trace) is False
    assert ts.trace_has_reply(trace) is False


def test_each_trace_gets_the_evaluators_for_what_it_holds():
    tool_ev = {"uuid": "t", "evaluator_type": "tool-call"}
    llm_ev = {"uuid": "l", "evaluator_type": "llm"}
    evs = [tool_ev, llm_ev]

    def fitting(output):
        trace = {"output": output}
        return ts.evaluators_fitting_row(
            evs, ts.trace_has_tool_call(trace), ts.trace_has_reply(trace)
        )

    assert fitting({"tool_calls": [_NAMED_CALL]}) == [tool_ev]
    assert fitting({"response": " \n", "tool_calls": [_NAMED_CALL]}) == [tool_ev]
    assert fitting({"response": "Week 14.", "tool_calls": [_NAMED_CALL]}) == evs
    assert fitting({"response": "Week 14."}) == [llm_ev]


def test_a_conversation_tool_call_trace_goes_to_the_tool_call_judge():
    history = [
        {"role": "user", "content": "when?"},
        {"role": "assistant", "tool_calls": [{"tool": "lookup", "arguments": {"a": 1}}]},
        {"role": "user", "content": "and now?"},
    ]
    item = ts.build_dataset_item(
        "run-1",
        "response",
        {"input": history, "output": {"response": None, "tool_calls": [_NAMED_CALL]}},
        [{"name": "Tools"}],
        True,
    )
    assert item == {
        "test_case": {
            "id": "run-1",
            "evaluation": {"type": "tool_call_judge", "criteria": [{"name": "Tools"}]},
            "history": history,
        },
        "output": {"response": "", "tool_calls": [_NAMED_CALL]},
    }


def test_a_general_tool_call_trace_goes_to_the_tool_call_judge_with_its_input():
    item = ts.build_dataset_item(
        "run-1",
        "general",
        {"input": "When?", "output": {"tool_calls": [_NAMED_CALL]}},
        [{"name": "Tools"}],
        True,
    )
    assert item == {
        "test_case": {
            "id": "run-1",
            "evaluation": {"type": "tool_call_judge", "criteria": [{"name": "Tools"}]},
            "input": "When?",
        },
        "output": {"response": "", "tool_calls": [_NAMED_CALL]},
    }


def test_a_reply_trace_with_tool_calls_is_sent_unchanged():
    history = [
        {"role": "assistant", "tool_calls": [{"tool": "lookup"}]},
        {"role": "user", "content": "when?", "extra": 1},
    ]
    item = ts.build_dataset_item(
        "run-1",
        "response",
        {"input": history, "output": {"response": "Week 14.", "tool_calls": [_NAMED_CALL]}},
        [],
        False,
    )
    assert item["test_case"]["history"] == history
    assert item["output"] == {"response": "Week 14.", "tool_calls": [_NAMED_CALL]}


def test_the_evaluator_type_is_not_sent_to_the_cli():
    live = str(uuid.uuid4())
    ev = _ev("tool-call", live=live, name="Tools")
    execution = ts.resolve_trace_scoring(
        "conversation", [(ev, _version(live))]
    ).eligible[0].execution
    config, dataset, manifest = ts.build_eval_only_batch(
        [
            ts.PreparedRun(
                {"uuid": "run-1"},
                {"input": [], "output": {"tool_calls": [_NAMED_CALL]}},
                [execution],
                is_tool_call=True,
            )
        ],
        "response",
    )
    assert "evaluator_type" not in config["evaluators"][0]
    assert dataset[0]["test_case"]["evaluation"]["criteria"] == [{"name": "Tools"}]
    assert manifest == {"Tools": ev["uuid"]}


def test_empty_variables_list_is_eligible():
    live = str(uuid.uuid4())
    ev = _ev("llm", live=live)
    result = ts.resolve_trace_scoring(
        "conversation", [(ev, _version(live, variables=[]))]
    )
    assert len(result.eligible) == 1


def test_unsupported_interaction_type_skips_and_marks_wrong_type():
    live = str(uuid.uuid4())
    ev = _ev("llm", live=live, name="ok")
    result = ts.resolve_trace_scoring("voice", [(ev, _version(live))])
    assert result.evaluation_type is None
    assert result.eligible == []
    assert result.ineligible[0].reason == ts.IneligibleReason.WRONG_TYPE


def test_empty_linked_set_is_not_usable():
    result = ts.resolve_trace_scoring("conversation", [])
    assert result.eligible == []
    assert result.ineligible == []


def test_resolve_live_evaluators_pairs_version_or_none():
    org = str(uuid.uuid4())
    agent_uuid = str(uuid.uuid4())
    with db.get_db_connection() as conn:
        conn.execute(
            "INSERT INTO agents (uuid, org_uuid, name, config, interaction_type) "
            "VALUES (?, ?, ?, ?, ?)",
            (agent_uuid, org, "score-me", "{}", "general"),
        )
        conn.commit()
    live_ev = db.create_evaluator(
        name=f"gen-{uuid.uuid4().hex[:6]}",
        evaluator_type="llm-general",
        org_uuid=org,
    )
    version = db.create_evaluator_version(live_ev, "openai/gpt-4.1", "Judge it.")
    db.set_evaluator_live_version(live_ev, version["uuid"])
    db.add_evaluator_to_agent(agent_uuid, live_ev)

    bare_ev = db.create_evaluator(
        name=f"bare-{uuid.uuid4().hex[:6]}",
        evaluator_type="llm-general",
        org_uuid=org,
    )
    db.add_evaluator_to_agent(agent_uuid, bare_ev)

    pairs = db.resolve_live_evaluators(agent_uuid)
    by_uuid = {ev["uuid"]: version_row for ev, version_row in pairs}
    assert by_uuid[live_ev]["uuid"] == version["uuid"]
    assert by_uuid[bare_ev] is None

    agent = db.get_agent(agent_uuid)
    result = ts.resolve_trace_scoring(agent["interaction_type"], pairs)
    assert result.evaluation_type == "general"
    assert [p.evaluator_uuid for p in result.eligible] == [live_ev]
    assert result.eligible[0].evaluator_version_id == version["uuid"]
    assert result.ineligible[0].evaluator_uuid == bare_ev
    assert result.ineligible[0].reason == ts.IneligibleReason.NO_LIVE_VERSION


def test_results_are_indexed_by_id_and_a_repeated_id_drops_both():
    entries = [
        {"test_case_id": "run-1", "metrics": {}},
        {"test_case": {"id": "run-2"}, "metrics": {}},
        {"test_case_id": "run-3", "metrics": {}},
        {"test_case_id": "run-3", "metrics": {}},
    ]
    indexed = ts.index_cli_results(entries)
    assert sorted(indexed) == ["run-1", "run-2"]


def test_entries_with_no_id_and_a_non_list_file_are_ignored():
    assert ts.index_cli_results("not a list") == {}
    assert ts.index_cli_results([{"metrics": {}}, "junk", None]) == {}


def _hydrated(uuid_: str, output_type: str) -> dict:
    return {
        "uuid": uuid_,
        "output_type": output_type,
        "evaluator_version_id": f"{uuid_}-version",
    }


def test_a_verdict_maps_by_evaluator_id_ahead_of_its_runtime_name():
    entry = {
        "metrics": {
            "judge_results": {
                "renamed since the run": {
                    "evaluator_id": "ev-1",
                    "match": True,
                    "reasoning": "ok",
                }
            }
        }
    }
    scores = ts.map_item_scores(
        entry,
        name_to_uuid={},
        hydrated_by_uuid={"ev-1": _hydrated("ev-1", "binary")},
    )
    assert scores == [
        {
            "evaluator_uuid": "ev-1",
            "evaluator_version_id": "ev-1-version",
            "variable_values": None,
            "value": 1,
            "output_type": "binary",
            "reasoning": "ok",
        }
    ]


def test_a_verdict_falls_back_to_the_runtime_name_when_the_runner_sends_no_id():
    entry = {"metrics": {"judge_results": {"Correctness-ab12": {"score": 3}}}}
    scores = ts.map_item_scores(
        entry,
        name_to_uuid={"Correctness-ab12": "ev-1"},
        hydrated_by_uuid={"ev-1": _hydrated("ev-1", "rating")},
    )
    assert scores == [
        {
            "evaluator_uuid": "ev-1",
            "evaluator_version_id": "ev-1-version",
            "variable_values": None,
            "value": 3.0,
            "output_type": "rating",
            "reasoning": None,
        }
    ]


@pytest.mark.parametrize(
    "judge_results",
    [
        {"Unknown": {"match": True}},
        {"A": {"match": True}, "B": {"evaluator_id": "ev-1", "match": False}},
        {"A": "not a dict"},
        {"A": {"reasoning": "no verdict at all"}},
        {"A": {"match": "maybe"}},
        {},
    ],
)
def test_a_result_that_cannot_be_read_cleanly_leaves_the_run_unsettled(judge_results):
    entry = {"metrics": {"judge_results": judge_results}}
    assert (
        ts.map_item_scores(
            entry,
            name_to_uuid={"A": "ev-1", "B": "ev-1"},
            hydrated_by_uuid={"ev-1": _hydrated("ev-1", "binary")},
        )
        is None
    )


@pytest.mark.parametrize("entry", [{}, {"metrics": "nope"}, {"metrics": {"judge_results": []}}])
def test_a_result_with_no_judge_block_leaves_the_run_unsettled(entry):
    assert (
        ts.map_item_scores(
            entry,
            name_to_uuid={},
            hydrated_by_uuid={"ev-1": _hydrated("ev-1", "binary")},
        )
        is None
    )


def test_a_result_missing_one_of_two_pinned_evaluators_is_unsettleable():
    entry = {"metrics": {"judge_results": {"A": {"evaluator_id": "ev-1", "match": True}}}}
    assert (
        ts.map_item_scores(
            entry,
            name_to_uuid={},
            hydrated_by_uuid={
                "ev-1": _hydrated("ev-1", "binary"),
                "ev-2": _hydrated("ev-2", "binary"),
            },
        )
        is None
    )


@pytest.mark.parametrize(
    "judgement,output_type",
    [
        ({"score": None}, "rating"),
        ({"reasoning": "no score key"}, "rating"),
        ({"score": "high"}, "rating"),
        ({"score": True}, "rating"),
    ],
)
def test_a_rating_without_a_usable_number_is_rejected_before_the_insert(
    judgement, output_type
):
    """`trace_eval_scores.value` is NOT NULL, so a verdict the schema would
    reject has to fail here — inside the settle transaction it would be an
    IntegrityError, not a retryable run."""
    assert ts._typed_score(judgement, output_type) is None


def test_a_binary_verdict_normalizes_truthy_and_falsy_forms():
    assert ts._typed_score({"match": 1}, "binary")["value"] == 1
    assert ts._typed_score({"match": 0}, "binary")["value"] == 0


def test_non_string_reasoning_is_coerced_rather_than_dropped():
    assert ts._typed_score({"match": True, "reasoning": 7}, "binary")["reasoning"] == "7"


def test_backoff_grows_with_attempts_and_never_lands_on_one_instant():
    """Without jitter a whole-batch failure defers every run to the same
    moment, and the next claim reassembles the identical failing batch."""
    t0 = "2026-01-01 00:00:00"
    delays = {ts.backoff_available_at(1, t0, random.Random(seed)) for seed in range(20)}
    assert len(delays) > 1
    assert min(delays) >= ts.add_seconds(t0, ts._BACKOFF_BASE_SECONDS)
    assert ts.backoff_available_at(6, t0, random.Random(1)) >= ts.add_seconds(
        t0, ts._BACKOFF_CAP_SECONDS
    )


def test_add_seconds_carries_across_minute_and_day_boundaries():
    assert ts.add_seconds("2026-01-01 00:00:59", 2) == "2026-01-01 00:01:01"
    assert ts.add_seconds("2026-01-31 23:59:30", 45) == "2026-02-01 00:00:15"
    assert ts.add_seconds("2026-01-01 00:00:00", 0) == "2026-01-01 00:00:00"


def test_a_long_error_is_truncated_and_an_empty_one_still_says_something():
    assert ts._truncate_error("") == "scoring failed"
    truncated = ts._truncate_error("x" * (ts.ERROR_MAX_CHARS + 500))
    assert len(truncated) == ts.ERROR_MAX_CHARS
    assert truncated.endswith("...")


def test_a_results_file_that_is_missing_or_mid_rewrite_reads_as_nothing_finished(tmp_path):
    assert ts.parse_results_json(tmp_path / "missing.json") == []
    partial = tmp_path / "results.json"
    partial.write_text('[{"test_case_id": "run-1"')
    assert ts.parse_results_json(partial) == []
    partial.write_text('{"not": "a list"}')
    assert ts.parse_results_json(partial) == []


def test_trace_evaluator_passed_matches_cli_rule():
    assert ts.trace_evaluator_passed("binary", 1, None) is True
    assert ts.trace_evaluator_passed("binary", 0, None) is False
    assert ts.trace_evaluator_passed("binary", None, None) is False
    assert ts.trace_evaluator_passed("rating", 5, 5) is True
    assert ts.trace_evaluator_passed("rating", 5.0, 5) is True
    assert ts.trace_evaluator_passed("rating", 4, 5) is False
    assert ts.trace_evaluator_passed("rating", 0, 5) is False
    assert ts.trace_evaluator_passed("rating", 5, None) is False
    assert ts.trace_evaluator_passed("rating", None, 5) is False
    assert ts.trace_evaluator_passed("rating", "high", 5) is False


def test_scale_bounds_read_stored_text_and_tolerate_junk():
    assert ts.scale_bounds_from_output_config(
        '{"scale": [{"value": 1, "name": "Low"}, {"value": 5, "name": "High"}]}'
    ) == (1, 5)
    assert ts.scale_bounds_from_output_config(
        {"scale": [{"value": 2}, {"value": 4}]}
    ) == (2, 4)
    assert ts.scale_bounds_from_output_config("not json") == (None, None)
    assert ts.scale_bounds_from_output_config(None) == (None, None)
    assert ts.scale_bounds_from_output_config({"scale": []}) == (None, None)


def _agent_with_traces(n=1, *, evaluator_type="llm", link_evaluator=True):
    """An agent, `n` traces of it, and one pending run each."""
    org = str(uuid.uuid4())
    agent_uuid = db.create_agent(
        name=f"a-{uuid.uuid4().hex[:6]}",
        org_uuid=org,
        interaction_type="conversation",
        link_default_evaluator=False,
    )
    version_uuid = None
    evaluator_uuid = None
    if link_evaluator:
        evaluator_uuid = db.create_evaluator(
            name=f"ev-{uuid.uuid4().hex[:6]}",
            evaluator_type=evaluator_type,
            output_type="binary",
            org_uuid=org,
            owner_user_id=str(uuid.uuid4()),
        )
        version = db.create_evaluator_version(evaluator_uuid, "openai/gpt-4.1", "Judge.")
        db.set_evaluator_live_version(evaluator_uuid, version["uuid"])
        db.add_evaluator_to_agent(agent_uuid, evaluator_uuid)
        version_uuid = version["uuid"]
    now = ts.utc_now()
    claimed = []
    for _ in range(n):
        trace = db.create_trace(
            org, agent_uuid, [{"role": "user", "content": "hi"}], {"response": "hello"}
        )
        run_uuid = str(uuid.uuid4())
        with db.get_db_connection() as conn:
            conn.execute(
                "INSERT INTO trace_eval_runs (uuid, trace_uuid, org_uuid, agent_id, "
                "status, available_at, attempts, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'processing', ?, 1, ?, ?)",
                (run_uuid, trace["uuid"], org, agent_uuid, now, now, now),
            )
            conn.commit()
        claimed.append(
            {
                "uuid": run_uuid,
                "trace_uuid": trace["uuid"],
                "org_uuid": org,
                "agent_id": agent_uuid,
                "attempts": 1,
            }
        )
    return claimed, evaluator_uuid, version_uuid


def _binary_pass(run_uuid, evaluator_uuid):
    return {
        "test_case_id": run_uuid,
        "metrics": {
            "judge_results": {
                "any name": {
                    "evaluator_id": evaluator_uuid,
                    "match": True,
                    "reasoning": "fine",
                }
            }
        },
    }


def test_a_batch_whose_agent_has_no_usable_evaluator_is_skipped_without_a_judge_call():
    claimed, _, _ = _agent_with_traces(2, link_evaluator=False)

    def never(*args, **kwargs):
        raise AssertionError("the judge must not be invoked")

    ts.process_claimed_runs(claimed, invoke=never)
    for run in claimed:
        row = db.get_trace_eval_run(run["uuid"])
        assert row["status"] == "skipped"
        assert row["error"] == "no_usable_evaluators"


def test_an_agent_whose_interaction_type_cannot_be_scored_is_skipped_with_that_reason():
    claimed, _, _ = _agent_with_traces(1)
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE agents SET interaction_type = 'voice' WHERE uuid = ?",
            (claimed[0]["agent_id"],),
        )
        conn.commit()

    ts.process_claimed_runs(claimed, invoke=lambda *a, **k: None)
    row = db.get_trace_eval_run(claimed[0]["uuid"])
    assert row["status"] == "skipped"
    assert row["error"] == "unsupported_interaction_type"


def test_a_wrong_type_evaluator_leaves_nothing_usable():
    claimed, _, _ = _agent_with_traces(1, evaluator_type="llm-general")
    ts.process_claimed_runs(claimed, invoke=lambda *a, **k: None)
    row = db.get_trace_eval_run(claimed[0]["uuid"])
    assert row["status"] == "skipped"
    assert row["error"] == "no_usable_evaluators"


def test_evaluators_are_resolved_once_for_the_whole_batch(monkeypatch):
    claimed, evaluator_uuid, _ = _agent_with_traces(3)
    calls = []
    real = ts.resolve_trace_scoring

    def counting(interaction_type, live_evaluators):
        calls.append(interaction_type)
        return real(interaction_type, live_evaluators)

    monkeypatch.setattr(ts, "resolve_trace_scoring", counting)
    ts.process_claimed_runs(
        claimed,
        invoke=lambda *a, **k: ts.EvalOnlyCliResult(
            returncode=0,
            timed_out=False,
            results=[_binary_pass(r["uuid"], evaluator_uuid) for r in claimed],
        ),
    )
    assert calls == ["conversation"]
    assert [db.get_trace_eval_run(r["uuid"])["status"] for r in claimed] == [
        "completed"
    ] * 3


def test_a_score_records_the_live_version_it_was_judged_against():
    claimed, evaluator_uuid, version_uuid = _agent_with_traces(1)
    run_uuid = claimed[0]["uuid"]
    ts.process_claimed_runs(
        claimed,
        invoke=lambda *a, **k: ts.EvalOnlyCliResult(
            returncode=0,
            timed_out=False,
            results=[_binary_pass(run_uuid, evaluator_uuid)],
        ),
    )
    assert db.get_trace_eval_run(run_uuid)["status"] == "completed"
    scores = db.get_trace_eval_scores(run_uuid)
    assert [(s["evaluator_uuid"], s["evaluator_version_id"], s["value"]) for s in scores] == [
        (evaluator_uuid, version_uuid, 1)
    ]


def test_a_new_live_version_is_what_the_next_run_is_judged_against():
    """Nothing is pinned at ingest, so editing an evaluator changes what its
    agent's next trace is scored with."""
    claimed, evaluator_uuid, first_version = _agent_with_traces(1)
    second = db.create_evaluator_version(evaluator_uuid, "openai/gpt-4.1", "Judge harder.")
    db.set_evaluator_live_version(evaluator_uuid, second["uuid"])
    run_uuid = claimed[0]["uuid"]
    ts.process_claimed_runs(
        claimed,
        invoke=lambda *a, **k: ts.EvalOnlyCliResult(
            returncode=0,
            timed_out=False,
            results=[_binary_pass(run_uuid, evaluator_uuid)],
        ),
    )
    scores = db.get_trace_eval_scores(run_uuid)
    assert scores[0]["evaluator_version_id"] == second["uuid"]
    assert second["uuid"] != first_version


def test_a_deleted_agent_settles_its_claimed_runs_as_skipped():
    claimed, _, _ = _agent_with_traces(1)
    db.delete_agent(claimed[0]["agent_id"])
    ts.process_claimed_runs(claimed, invoke=lambda *a, **k: None)
    row = db.get_trace_eval_run(claimed[0]["uuid"])
    assert row["status"] == "skipped"
    assert row["error"] == ts.TraceEvalSettleSkipReason.AGENT_DELETED.value


def test_a_batch_resolving_to_a_settle_reason_stores_its_text(monkeypatch):
    claimed, _, _ = _agent_with_traces(1)
    monkeypatch.setattr(
        ts, "resolve_batch_evaluators",
        lambda *a, **k: ts.TraceEvalSettleSkipReason.SCORING_DISABLED,
    )
    ts.process_claimed_runs(claimed, invoke=lambda *a, **k: None)
    row = db.get_trace_eval_run(claimed[0]["uuid"])
    assert row["status"] == "skipped"
    assert row["error"] == "scoring_disabled"


def test_hydrated_evaluators_carry_the_execution_fields_the_cli_needs():
    claimed, evaluator_uuid, version_uuid = _agent_with_traces(1)
    resolved = ts.resolve_batch_evaluators(claimed[0]["agent_id"])
    assert resolved.evaluation_type == "response"
    assert [ev["uuid"] for ev in resolved.hydrated] == [evaluator_uuid]
    assert resolved.hydrated[0]["judge_model"] == "openai/gpt-4.1"
    assert resolved.hydrated[0]["system_prompt"] == "Judge."
    assert resolved.hydrated[0]["output_type"] == "binary"
    assert resolved.hydrated[0]["evaluator_version_id"] == version_uuid


def test_an_unknown_agent_resolves_to_the_deleted_skip_reason():
    assert (
        ts.resolve_batch_evaluators(str(uuid.uuid4()))
        == ts.TraceEvalSettleSkipReason.AGENT_DELETED
    )


def test_a_resolution_that_raises_defers_the_batch_rather_than_stranding_it(monkeypatch):
    claimed, _, _ = _agent_with_traces(1)

    def boom(agent_id):
        raise RuntimeError("evaluator lookup exploded")

    monkeypatch.setattr(ts, "resolve_batch_evaluators", boom)
    ts.process_claimed_runs(claimed, invoke=lambda *a, **k: None)
    row = db.get_trace_eval_run(claimed[0]["uuid"])
    assert row["status"] == "pending"
    assert row["error"] == "evaluator lookup exploded"


@pytest.mark.parametrize("env", [None, {"OPENAI_API_KEY": "sk-org"}])
def test_batch_invokes_the_cli_with_the_workspace_provider_env(monkeypatch, env):
    import provider_keys

    run = {"uuid": "r1", "agent_id": "a1", "org_uuid": "org-1"}
    seen = {}

    def fake_env(org):
        seen["org"] = org
        return env

    def invoke(config, dataset, **kw):
        seen.update(kw)
        return ts.EvalOnlyCliResult(returncode=0, timed_out=False, results=[])

    monkeypatch.setattr(provider_keys, "provider_env", fake_env)
    monkeypatch.setattr(ts, "_prepare_claimed_run", lambda r, now: ts.PreparedRun(r, {}))
    monkeypatch.setattr(
        ts, "resolve_batch_evaluators",
        lambda agent_id: ts.BatchEvaluators(
            evaluation_type="response",
            hydrated=[{"uuid": "e1", "evaluator_type": "llm"}],
            has_tool_call_evaluator=False,
        ),
    )
    monkeypatch.setattr(ts, "build_eval_only_batch", lambda prepared, ev: ({}, [], {}))
    monkeypatch.setattr(ts, "_swallow_settle", lambda *a, **k: None)

    ts.process_claimed_runs([run], invoke=invoke)

    assert seen["org"] == "org-1"
    assert seen["env"] == env


def test_invoke_eval_only_cli_passes_env_to_the_subprocess(monkeypatch):
    seen = {}

    class _Proc:
        returncode = 0

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    def popen(cmd, **kw):
        seen.update(kw)
        return _Proc()

    monkeypatch.setattr(ts.subprocess, "Popen", popen)
    ts.invoke_eval_only_cli({}, [], env={"OPENAI_API_KEY": "sk-org"})

    assert seen["env"] == {"OPENAI_API_KEY": "sk-org"}


_FULL_TRACE = {
    "input": [
        {"role": "user", "content": "Is a fever normal?"},
        {"role": "assistant", "tool_calls": [{"id": "1"}]},
        {"role": "assistant", "content": "Sometimes."},
    ],
    "output": {
        "response": "Yes, after a vaccine.",
        "tool_calls": [{"tool": "lookup", "arguments": {"q": "बुखार"}}],
    },
    "labels": ["prod", "hindi"],
    "conversation_id": "conv-1",
    "message_id": "msg-1",
    "feedback": {"is_correct": False, "comment": "  Should say fluids.  ", "at": None},
    "metadata": [
        {"key": "expert_answer", "value": "Give fluids."},
        {"key": "expert_answer", "value": "A later entry."},
        {"key": "a.b", "value": "dotted"},
        {"key": "blank", "value": "   "},
    ],
}


@pytest.mark.parametrize(
    "source,expected",
    [
        ("input", "user: Is a fever normal?\nassistant: Sometimes."),
        ("output.response", "Yes, after a vaccine."),
        ("output.tool_calls", '[{"tool": "lookup", "arguments": {"q": "बुखार"}}]'),
        ("labels", "prod, hindi"),
        ("conversation_id", "conv-1"),
        ("message_id", "msg-1"),
        ("feedback.comment", "Should say fluids."),
        ("metadata.expert_answer", "Give fluids."),
        ("metadata.a.b", "dotted"),
        ("metadata.blank", None),
        ("metadata.absent", None),
        ("fixed: Visit a health centre ", " Visit a health centre "),
        ("fixed:metadata.expert_answer", "metadata.expert_answer"),
        ("unknown", None),
    ],
)
def test_trace_variable_value_reads_each_source(source, expected):
    assert ts.trace_variable_value(_FULL_TRACE, source) == expected


def test_trace_variable_value_keeps_a_string_input():
    assert ts.trace_variable_value({"input": "Summarize"}, "input") == "Summarize"


@pytest.mark.parametrize(
    "source",
    [
        "input",
        "output.response",
        "output.tool_calls",
        "labels",
        "conversation_id",
        "message_id",
        "feedback.comment",
        "metadata.expert_answer",
    ],
)
@pytest.mark.parametrize(
    "trace",
    [
        {},
        {"feedback": {"is_correct": True, "comment": None}},
        {
            "input": "  ",
            "feedback": {"is_correct": False, "comment": "   "},
            "output": {"response": " \n", "tool_calls": []},
            "labels": [],
            "conversation_id": None,
            "message_id": " ",
            "metadata": None,
        },
        {"input": [{"role": "user"}], "output": None, "metadata": []},
    ],
)
def test_trace_variable_value_reads_absent_and_blank_as_none(trace, source):
    assert ts.trace_variable_value(trace, source) is None


@pytest.mark.parametrize(
    "source,valid",
    [
        ("input", True),
        ("output.response", True),
        ("output.tool_calls", True),
        ("labels", True),
        ("conversation_id", True),
        ("message_id", True),
        ("metadata.expert_answer", True),
        ("metadata.a.b", True),
        ("metadata." + "k" * 256, True),
        ("metadata." + "k" * 257, False),
        ("metadata.", False),
        ("metadata", False),
        ("fixed:Visit a health centre", True),
        ("fixed:" + "v" * 10000, True),
        ("fixed:" + "v" * 10001, False),
        ("fixed:", False),
        ("fixed:  \n", False),
        ("output", False),
        ("", False),
    ],
)
def test_is_trace_variable_source(source, valid):
    assert ts.is_trace_variable_source(source) is valid


def _mapped_pair(variables, mapping, *, prompt="Compare {{nurse_reply}}.", name="ev"):
    live = str(uuid.uuid4())
    ev = {**_ev("llm", live=live, name=name), "trace_variables": mapping}
    return ev, {
        "uuid": live,
        "variables": [{"name": v} for v in variables],
        "system_prompt": prompt,
        "judge_model": "m",
    }


@pytest.mark.parametrize(
    "variables,mapping,eligible",
    [
        (["nurse_reply"], {}, False),
        (["nurse_reply"], {"nurse_reply": "metadata.expert_answer"}, True),
        (["nurse_reply", "ai_reply"], {"nurse_reply": "metadata.expert_answer"}, False),
        (["nurse_reply"], {"nurse_reply": "fixed:Give fluids."}, True),
        ([], {}, True),
    ],
)
def test_a_variable_with_no_mapping_is_what_disqualifies(variables, mapping, eligible):
    result = ts.resolve_trace_scoring(
        "conversation", [_mapped_pair(variables, mapping)]
    )
    assert bool(result.eligible) is eligible
    assert [r.reason for r in result.ineligible] == (
        [] if eligible else [ts.IneligibleReason.DECLARES_VARIABLES]
    )


def test_a_fixed_value_reaches_every_trace_unchanged():
    ev = {"uuid": "e", "trace_variables": {"criteria": "fixed:Tell them to visit a clinic"}}
    for trace in ({}, _FULL_TRACE):
        included, missing = ts.trace_evaluators(trace, [ev])
        assert missing == []
        assert included[0]["variable_values"] == {"criteria": "Tell them to visit a clinic"}


def test_a_missing_mapping_key_reads_as_no_mapping():
    live = str(uuid.uuid4())
    result = ts.resolve_trace_scoring(
        "conversation",
        [(_ev("llm", live=live), _version(live, variables=[{"name": "x"}]))],
    )
    assert result.ineligible[0].reason == ts.IneligibleReason.DECLARES_VARIABLES


def test_execution_keeps_only_declared_mappings_and_tidies_placeholders():
    pair = _mapped_pair(
        ["nurse_reply"],
        {"nurse_reply": "metadata.expert_answer", "gone": "labels"},
        prompt="Compare {{ nurse_reply }} and {{nurse_reply}}.",
    )
    execution = ts.resolve_trace_scoring("conversation", [pair]).eligible[0].execution
    assert execution["trace_variables"] == {"nurse_reply": "metadata.expert_answer"}
    top_level, _ = build_test_evaluators_payload(
        [{"test_uuid": "r", "evaluators": [execution]}]
    )
    assert top_level[0]["system_prompt"] == "Compare {{nurse_reply}} and {{nurse_reply}}."


def test_execution_has_an_empty_mapping_without_variables():
    execution = (
        ts.resolve_trace_scoring("conversation", [_mapped_pair([], {"stale": "labels"})])
        .eligible[0]
        .execution
    )
    assert execution["trace_variables"] == {}


def _two_run_batch():
    """Two evaluators, one needing `expert_answer`, and two traces, one holding it."""
    resolution = ts.resolve_trace_scoring(
        "conversation",
        [
            _mapped_pair(
                ["nurse_reply"],
                {"nurse_reply": "metadata.expert_answer"},
                name="Matches nurse",
            ),
            _mapped_pair([], {}, prompt="Is it polite?", name="Polite"),
        ],
    )
    reply = {"response": "hello"}
    turns = [{"role": "user", "content": "hi"}]
    prepared = [
        ts.PreparedRun(
            run={"uuid": "with-answer"},
            trace={
                "input": turns,
                "output": reply,
                "metadata": [{"key": "expert_answer", "value": "Give fluids."}],
            },
        ),
        ts.PreparedRun(
            run={"uuid": "without-answer"},
            trace={"input": turns, "output": reply, "metadata": None},
        ),
    ]
    evaluators = ts.BatchEvaluators(
        evaluation_type="response",
        hydrated=[e.execution for e in resolution.eligible],
        has_tool_call_evaluator=False,
    )
    prepared = [
        ts.PreparedRun(
            p.run, p.trace, ts.trace_evaluators(p.trace, evaluators.hydrated)[0]
        )
        for p in prepared
    ]
    return ts.build_eval_only_batch(prepared, evaluators)


def test_each_dataset_row_carries_only_the_evaluators_its_trace_can_fill():
    config, dataset, _ = _two_run_batch()
    assert sorted(ev["name"] for ev in config["evaluators"]) == ["Matches nurse", "Polite"]
    assert all("trace_variables" not in ev for ev in config["evaluators"])
    with_answer, without_answer = (
        row["test_case"]["evaluation"]["criteria"] for row in dataset
    )
    assert with_answer == [
        {"name": "Matches nurse", "arguments": {"nurse_reply": "Give fluids."}},
        {"name": "Polite"},
    ]
    assert without_answer == [{"name": "Polite"}]


def test_the_real_cli_fills_the_prompt_from_the_row_arguments():
    from calibrate_agent.llm.run_tests import (
        _get_name_to_evaluator_dict,
        _resolve_evaluators_for_test_case,
    )

    config, dataset, _ = _two_run_batch()
    rendered = _resolve_evaluators_for_test_case(
        dataset[0]["test_case"]["evaluation"], _get_name_to_evaluator_dict(config)
    )
    prompts = {ev["name"]: ev["system_prompt"] for ev in rendered}
    assert "Give fluids." in prompts["Matches nurse"]
    assert "{{" not in prompts["Matches nurse"]
