"""An annotator can flag a row as wrong or impossible to rate."""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from conftest import llm_item_payload
from db import _without_flagged_judgements


@pytest.fixture(scope="module")
def client():
    import main as main_mod

    with patch("main.recover_pending_jobs"):
        with TestClient(main_mod.app) as c:
            yield c


def _setup(client, item_count=2):
    body = client.post(
        "/auth/signup",
        json={
            "first_name": "A",
            "last_name": "U",
            "email": f"cr-{uuid.uuid4().hex[:8]}@example.com",
            "password": "passw0rd",
        },
    ).json()
    h = {"Authorization": f"Bearer {body['access_token']}"}
    evs = client.get("/evaluators", headers=h).json()["items"]
    ev = next(e for e in evs if e.get("evaluator_type") == "llm")
    task = client.post(
        "/annotation-tasks",
        json={"name": f"t-{uuid.uuid4().hex[:6]}", "type": "llm", "evaluator_ids": [ev["uuid"]]},
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task}/items",
        json={"items": [{"payload": llm_item_payload(f"i{n}")} for n in range(item_count)]},
        headers=h,
    ).json()["item_ids"]
    annotator = client.post("/annotators", json={"name": "rater"}, headers=h).json()
    job = client.post(
        f"/annotation-tasks/{task}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers=h,
    ).json()["jobs"][0]
    return h, ev, task, items, annotator, job


def _post(client, token, item, entries):
    return client.post(
        f"/public/annotation-jobs/{token}/annotations",
        json={"item_id": item, "annotations": entries},
    )


def _flag(reason="the reply is in the wrong language"):
    return {
        "evaluator_id": None,
        "value": {"comment": "", "cannot_rate": True, "cannot_rate_reason": reason},
    }


def test_flag_needs_a_reason(client):
    _, _, _, items, _, job = _setup(client)
    for value in (
        {"cannot_rate": True},
        {"cannot_rate": True, "cannot_rate_reason": "   "},
        {"cannot_rate": False, "cannot_rate_reason": "why"},
        {"cannot_rate_reason": "why"},
    ):
        r = _post(client, job["public_token"], items[0], [{"evaluator_id": None, "value": value}])
        assert r.status_code == 422, value


def test_flag_only_on_the_row_level_entry(client):
    _, ev, _, items, _, job = _setup(client)
    r = _post(
        client,
        job["public_token"],
        items[0],
        [{"evaluator_id": ev["uuid"], "value": {"cannot_rate": True, "cannot_rate_reason": "x"}}],
    )
    assert r.status_code == 400


def test_flagged_items_finish_the_job_without_answers(client):
    _, ev, _, items, _, job = _setup(client)
    token = job["public_token"]
    assert _post(client, token, items[0], [_flag()]).json()["status"] == "in_progress"
    done = _post(client, token, items[1], [_flag("cannot tell")])
    assert done.json()["status"] == "completed"
    saved = client.get(f"/public/annotation-jobs/{token}").json()["annotations"]
    row = next(a for a in saved if a["item_id"] == items[0])
    assert row["value"]["cannot_rate"] is True
    assert row["value"]["cannot_rate_reason"] == "the reply is in the wrong language"


def test_unflagging_puts_the_answers_back_in_play(client):
    _, ev, _, items, _, job = _setup(client, item_count=1)
    token = job["public_token"]
    assert _post(client, token, items[0], [_flag()]).json()["status"] == "completed"
    back = _post(client, token, items[0], [{"evaluator_id": None, "value": {"comment": "ok"}}])
    assert back.json()["status"] == "in_progress"


def test_summary_lists_flags_and_leaves_their_answers_out(client):
    h, ev, task, items, annotator, job = _setup(client)
    token = job["public_token"]
    _post(client, token, items[0], [{"evaluator_id": ev["uuid"], "value": {"value": True}}])
    _post(client, token, items[0], [_flag("wrong")])
    summary = client.get(f"/annotation-tasks/{task}/summary", headers=h).json()
    assert summary["cannot_rate_items"] == {items[0]: {annotator["uuid"]: "wrong"}}
    row = next(r for r in summary["rows"] if r["item_id"] == items[0])
    assert not any((row.get("annotations") or {}).values())

    _post(client, token, items[0], [{"evaluator_id": None, "value": {"comment": "fine"}}])
    again = client.get(f"/annotation-tasks/{task}/summary", headers=h).json()
    assert again["cannot_rate_items"] == {}


def test_filter_keeps_row_level_entries_and_other_annotators():
    def row(item, annotator, evaluator, value):
        return {"item_id": item, "annotator_id": annotator, "evaluator_id": evaluator, "value": value}

    rows = [
        row("i", "a", "e", {"value": True}),
        row("i", "b", "e", {"value": False}),
        row("i", "a", None, {"cannot_rate": True, "cannot_rate_reason": "x"}),
        row("j", "a", "e", {"value": True}),
        row("k", "a", None, "not a dict"),
    ]
    kept = _without_flagged_judgements(rows)
    assert [(r["item_id"], r["annotator_id"], r["evaluator_id"]) for r in kept] == [
        ("i", "b", "e"),
        ("i", "a", None),
        ("j", "a", "e"),
        ("k", "a", None),
    ]
    assert _without_flagged_judgements(rows[:2]) is rows[:2] or len(_without_flagged_judgements(rows[:2])) == 2
