"""Seeding evaluator scores through POST /annotation-tasks/{uuid}/items."""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    import main as main_mod

    with patch("main.recover_pending_jobs"):
        with TestClient(main_mod.app) as c:
            yield c


def _signup(client):
    suffix = uuid.uuid4().hex[:8]
    body = client.post(
        "/auth/signup",
        json={
            "first_name": "A",
            "last_name": "U",
            "email": f"er-{suffix}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {"Authorization": f"Bearer {body['access_token']}"}


def _llm_ev(client, h):
    """The org's default next-reply evaluator, a binary judge."""
    evs = client.get("/evaluators", headers=h).json()["items"]
    return next(
        e for e in evs if e.get("source_default_slug") == "default-llm-next-reply"
    )


def _rating_ev(client, h):
    evs = client.get("/evaluators", headers=h).json()["items"]
    return next(
        e for e in evs if e.get("source_default_slug") == "default-helpfulness"
    )


def _task(client, h, ev_uuid):
    return client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [ev_uuid],
        },
        headers=h,
    ).json()["uuid"]


def _item(name="i1", **extra):
    return {
        "payload": {
            "name": name,
            "chat_history": [{"role": "user", "content": "hi"}],
            "agent_response": "hello",
        },
        **extra,
    }


def test_scores_are_stored_against_a_finished_job(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])

    body = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [
                {
                    **_item("i1", evaluator_results={ev["uuid"]: {"value": True, "reasoning": "good"}}),
                    "metadata": [{"key": "source", "value": "prod"}],
                },
                _item("i2"),
            ]
        },
        headers=h,
    ).json()

    assert body["evaluator_result_count"] == 1
    job_uuid = body["evaluator_run_job_id"]

    run = client.get(
        f"/annotation-tasks/{task}/evaluator-runs/{job_uuid}", headers=h
    ).json()
    assert run["status"] == "completed"
    assert run["details"]["item_count"] == 1
    assert [i["uuid"] for i in run["items"]] == [body["item_ids"][0]]
    assert run["items"][0]["metadata"] == [{"key": "source", "value": "prod"}]
    assert len(run["runs"]) == 1
    assert [e["uuid"] for e in run["evaluators"]] == [ev["uuid"]]

    from db import get_evaluator_runs_for_job

    rows = get_evaluator_runs_for_job(job_uuid)
    assert len(rows) == 1
    assert rows[0]["value"] == {"value": True, "reasoning": "good"}
    assert rows[0]["evaluator_version_id"] == ev["live_version"]["uuid"]


def test_unlinked_evaluator_rejects_and_writes_nothing(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])
    other = client.get("/evaluators", headers=h).json()["items"]
    unlinked = next(e for e in other if e["uuid"] != ev["uuid"])["uuid"]

    r = client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [_item("i1", evaluator_results={unlinked: {"value": True}})]},
        headers=h,
    )
    assert r.status_code == 400
    assert "not linked" in r.json()["detail"]
    assert client.get(f"/annotation-tasks/{task}/items", headers=h).json() == []


def test_wrong_value_type_for_binary_is_rejected(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])

    r = client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [_item("i1", evaluator_results={ev["uuid"]: {"value": 3}})]},
        headers=h,
    )
    assert r.status_code == 400
    assert "must be a bool" in r.json()["detail"]


def test_value_outside_the_rating_scale_is_rejected(client):
    h = _signup(client)
    ev = _rating_ev(client, h)
    task = _task(client, h, ev["uuid"])

    r = client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [_item("i1", evaluator_results={ev["uuid"]: {"value": 99}})]},
        headers=h,
    )
    assert r.status_code == 400
    assert "outside this evaluator's scale" in r.json()["detail"]

    ok = client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [_item("i1", evaluator_results={ev["uuid"]: {"value": 3}})]},
        headers=h,
    ).json()
    assert ok["evaluator_result_count"] == 1


def test_unknown_version_number_is_rejected(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])

    r = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [
                _item("i1", evaluator_results={ev["uuid"]: {"value": True, "version_number": 99}})
            ]
        },
        headers=h,
    )
    assert r.status_code == 400
    assert "no version 99" in r.json()["detail"]


def _tool_call_item(name="tc"):
    return {
        "payload": {
            "name": name,
            "chat_history": [{"role": "user", "content": "hi"}],
            "agent_response": "",
            "expected_tool_calls": [{"tool": "search", "arguments": {}}],
        }
    }


def _tool_call_ev(client, h):
    evs = client.get("/evaluators", headers=h).json()["items"]
    return next(e for e in evs if e.get("evaluator_type") == "tool-call")


def test_a_tool_call_row_is_scored_by_the_tool_call_evaluator(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])
    tc_ev = _tool_call_ev(client, h)

    item = _tool_call_item()
    item["evaluator_results"] = {tc_ev["uuid"]: {"value": True, "reasoning": "calls match"}}
    body = client.post(
        f"/annotation-tasks/{task}/items", json={"items": [item]}, headers=h
    ).json()
    assert body["evaluator_result_count"] == 1

    from db import get_evaluator_runs_for_job

    rows = get_evaluator_runs_for_job(body["evaluator_run_job_id"])
    assert [r["evaluator_id"] for r in rows] == [tc_ev["uuid"]]
    assert rows[0]["value"] == {"value": True, "reasoning": "calls match"}


def test_any_other_evaluator_on_a_tool_call_row_is_rejected(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])

    item = _tool_call_item()
    item["evaluator_results"] = {ev["uuid"]: {"value": True}}
    r = client.post(
        f"/annotation-tasks/{task}/items", json={"items": [item]}, headers=h
    )
    assert r.status_code == 400
    assert "only a tool-call evaluator scores" in r.json()["detail"]


def test_the_tool_call_evaluator_on_a_reply_row_is_rejected(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])
    tc_ev = _tool_call_ev(client, h)
    # Linking it requires a tool-call row in the task first.
    client.post(
        f"/annotation-tasks/{task}/items", json={"items": [_tool_call_item()]}, headers=h
    )

    r = client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [_item("i1", evaluator_results={tc_ev["uuid"]: {"value": True}})]},
        headers=h,
    )
    assert r.status_code == 400
    assert "records no tool call" in r.json()["detail"]


def test_a_reply_with_tool_calls_takes_both_kinds_of_evaluator(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])
    tc_ev = _tool_call_ev(client, h)

    item = _tool_call_item()
    item["payload"]["agent_response"] = "I searched"
    item["evaluator_results"] = {
        ev["uuid"]: {"value": True}, tc_ev["uuid"]: {"value": False},
    }
    r = client.post(
        f"/annotation-tasks/{task}/items", json={"items": [item]}, headers=h
    )
    assert r.status_code == 200, r.text
    assert r.json()["evaluator_result_count"] == 2


def test_scores_on_an_item_that_already_exists_are_refused(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])
    annotator = client.post(
        "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()["uuid"]

    client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [_item("i1", evaluator_results={ev["uuid"]: {"value": True}})]},
        headers=h,
    )
    # Annotations are what let a repeat name through, so this is the one path
    # that could otherwise have scored the item that already exists.
    r = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [
                _item(
                    "i1",
                    annotations={ev["uuid"]: {"value": False}},
                    evaluator_results={ev["uuid"]: {"value": False}},
                )
            ],
            "annotator_id": annotator,
        },
        headers=h,
    )
    assert r.status_code == 409
    assert r.json()["detail"]["code"] == "ITEM_NAME_CONFLICT_WITH_EVALUATOR_RESULTS"
    assert r.json()["detail"]["conflicting_names"] == ["i1"]

    from db import get_evaluator_runs_for_task

    assert len(get_evaluator_runs_for_task(task)) == 1


def test_a_repeat_name_without_scores_still_goes_through(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])
    annotator = client.post(
        "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()["uuid"]

    first = client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [_item("i1", evaluator_results={ev["uuid"]: {"value": True}})]},
        headers=h,
    ).json()
    second = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [_item("i1", annotations={ev["uuid"]: {"value": False}})],
            "annotator_id": annotator,
        },
        headers=h,
    ).json()
    assert second["item_ids"] == first["item_ids"]


def test_items_without_scores_create_no_job(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])

    body = client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [_item("i1")]},
        headers=h,
    ).json()
    assert "evaluator_run_job_id" not in body
    assert client.get(f"/annotation-tasks/{task}/evaluator-runs", headers=h).json()[
        "runs"
    ] == []


def test_two_items_on_one_evaluator_share_a_single_job_entry(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])

    body = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [
                _item("i1", evaluator_results={ev["uuid"]: {"value": True}}),
                _item("i2", evaluator_results={ev["uuid"]: {"value": False}}),
            ]
        },
        headers=h,
    ).json()
    assert body["evaluator_result_count"] == 2

    run = client.get(
        f"/annotation-tasks/{task}/evaluator-runs/{body['evaluator_run_job_id']}",
        headers=h,
    ).json()
    assert len(run["evaluators"]) == 1
    assert run["details"]["item_count"] == 2


# ---- Direct unit tests for the malformed shapes the endpoint can't reach ----


class _FakeItem:
    def __init__(self, evaluator_results, payload=None):
        self.payload = payload or {"name": "i1"}
        self.evaluator_results = evaluator_results


@pytest.fixture
def resolve(monkeypatch):
    from fastapi import HTTPException

    import routers.annotation_tasks as mod

    monkeypatch.setattr(
        mod, "get_evaluators_for_annotation_task", lambda _t: [{"uuid": "ev-1"}]
    )

    def _call(evaluator_results, **overrides):
        for name, value in overrides.items():
            monkeypatch.setattr(mod, name, value)
        try:
            item = _FakeItem(evaluator_results)
            mod._resolve_evaluator_results("task-1", [item], [item.payload])
        except HTTPException as e:
            return e
        return None

    return _call


def test_evaluator_results_must_be_an_object(resolve):
    err = resolve(["not", "a", "dict"])
    assert err.status_code == 400 and "must be an object" in err.detail


def test_entry_must_be_an_object(resolve):
    err = resolve({"ev-1": "yes"})
    assert err.status_code == 400 and "must be an object" in err.detail


def test_entry_must_carry_a_value(resolve):
    err = resolve({"ev-1": {"reasoning": "why"}})
    assert err.status_code == 400 and "missing required key `value`" in err.detail


def test_missing_evaluator_row_is_rejected(resolve):
    err = resolve({"ev-1": {"value": True}}, get_evaluator=lambda _i: None)
    assert err.status_code == 400 and "not found" in err.detail


def test_evaluator_without_a_live_version_is_rejected(resolve):
    err = resolve(
        {"ev-1": {"value": True}},
        get_evaluator=lambda _i: {"uuid": "ev-1", "name": "E", "output_type": "binary"},
    )
    assert err.status_code == 400 and "no live version" in err.detail


def test_missing_live_version_row_is_rejected(resolve):
    err = resolve(
        {"ev-1": {"value": True}},
        get_evaluator=lambda _i: {
            "uuid": "ev-1",
            "name": "E",
            "output_type": "binary",
            "live_version_id": "v-1",
        },
        get_evaluator_version=lambda _v: None,
    )
    assert err.status_code == 400 and "live version not found" in err.detail


def test_rating_value_must_be_a_number(resolve):
    err = resolve(
        {"ev-1": {"value": "high"}},
        get_evaluator=lambda _i: {
            "uuid": "ev-1",
            "name": "E",
            "output_type": "rating",
            "live_version_id": "v-1",
        },
        get_evaluator_version=lambda _v: {"uuid": "v-1", "output_config": None},
    )
    assert err.status_code == 400 and "must be a number" in err.detail


def test_scores_can_name_an_older_version(client):
    h = _signup(client)
    ev = _llm_ev(client, h)
    v1 = ev["live_version"]["uuid"]
    client.post(
        f"/evaluators/{ev['uuid']}/versions",
        json={
            "judge_model": ev["live_version"]["judge_model"],
            "system_prompt": "second version {{criteria}}",
        },
        headers=h,
    )
    task = _task(client, h, ev["uuid"])

    body = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [
                _item("i1", evaluator_results={ev["uuid"]: {"value": True, "version_number": 1}})
            ]
        },
        headers=h,
    ).json()

    from db import get_evaluator_runs_for_job

    rows = get_evaluator_runs_for_job(body["evaluator_run_job_id"])
    assert [r["evaluator_version_id"] for r in rows] == [v1]


def test_a_rolled_back_request_leaves_no_run(client, monkeypatch):
    h = _signup(client)
    ev = _llm_ev(client, h)
    task = _task(client, h, ev["uuid"])
    annotator = client.post(
        "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()["uuid"]

    import routers.annotation_tasks as mod

    # Stand in for an evaluator unlinked between validation and job creation,
    # the one path that rolls the whole request back near the end.
    monkeypatch.setattr(mod, "get_evaluators_for_job", lambda j, **kw: [])

    r = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [
                _item(
                    "i1",
                    annotations={ev["uuid"]: {"value": False}},
                    evaluator_results={ev["uuid"]: {"value": True}},
                )
            ],
            "annotator_id": annotator,
        },
        headers=h,
    )
    assert r.status_code == 409
    assert client.get(f"/annotation-tasks/{task}/items", headers=h).json() == []
    assert (
        client.get(f"/annotation-tasks/{task}/evaluator-runs", headers=h).json()["runs"]
        == []
    )


def test_human_score_must_be_an_option_of_the_rating(client):
    """The labelling form has no button for 2 on a 1, 3, 5 rating."""
    h = _signup(client)
    ev = client.post(
        "/evaluators",
        json={
            "name": "Answer quality",
            "evaluator_type": "llm",
            "data_type": "text",
            "output_type": "rating",
            "version": {
                "judge_model": "openai/gpt-4.1",
                "system_prompt": "Rate the reply",
                "output_config": {
                    "scale": [
                        {"value": 1, "name": "Bad"},
                        {"value": 3, "name": "Okay"},
                        {"value": 5, "name": "Good"},
                    ]
                },
            },
        },
        headers=h,
    ).json()["uuid"]
    task = _task(client, h, ev)
    annotator = client.post("/annotators", json={"name": "Meera"}, headers=h).json()[
        "uuid"
    ]

    def upload(value):
        return client.post(
            f"/annotation-tasks/{task}/items",
            json={
                "annotator_id": annotator,
                "items": [_item(annotations={ev: {"value": value}})],
            },
            headers=h,
        )

    for wrong in (2, True, "3", None):
        refused = upload(wrong)
        assert refused.status_code == 400, wrong
        assert "Use one of [1, 3, 5]" in refused.json()["detail"]
    items = client.get(f"/annotation-tasks/{task}/items", headers=h).json()
    assert items == []

    assert upload(3).status_code == 200
