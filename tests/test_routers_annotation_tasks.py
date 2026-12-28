"""Tests for the annotation-task LIST endpoint's all-time `has_agreement` flag."""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from conftest import llm_item_payload


@pytest.fixture(scope="module")
def app():
    import main as main_mod

    return main_mod.app


@pytest.fixture(scope="module")
def client(app):
    with patch("main.recover_pending_jobs"):
        with TestClient(app) as c:
            yield c


def _signup(client):
    suffix = uuid.uuid4().hex[:8]
    body = client.post(
        "/auth/signup",
        json={
            "first_name": "A",
            "last_name": "U",
            "email": f"at-{suffix}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {"Authorization": f"Bearer {body['access_token']}"}


def _llm_ev(client, h):
    evs = client.get("/evaluators", headers=h).json()["items"]
    return next(e for e in evs if e.get("evaluator_type") == "llm")


def _create_task(client, h, llm_ev):
    return client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]


def _create_annotator(client, h):
    return client.post(
        "/annotators",
        json={"name": f"ann-{uuid.uuid4().hex[:6]}"},
        headers=h,
    ).json()


def test_list_has_agreement_flag(client):
    h = _signup(client)
    llm_ev = _llm_ev(client, h)

    # Task with no annotations / no comparable pairs.
    empty_task = _create_task(client, h, llm_ev)

    # Task with a human-vs-human pair: two annotators label the same
    # (item, evaluator) slot.
    paired_task = _create_task(client, h, llm_ev)
    item_id = client.post(
        f"/annotation-tasks/{paired_task}/items",
        json={
            "items": [
                {"payload": llm_item_payload("i1")}
            ]
        },
        headers=h,
    ).json()["item_ids"][0]

    tokens = []
    for _ in range(2):
        annotator = _create_annotator(client, h)
        jobs = client.post(
            f"/annotation-tasks/{paired_task}/jobs",
            json={"annotator_ids": [annotator["uuid"]], "item_ids": [item_id]},
            headers=h,
        ).json()["jobs"]
        tokens.append(jobs[0]["public_token"])

    for token in tokens:
        resp = client.post(
            f"/public/annotation-jobs/{token}/annotations",
            json={
                "item_id": item_id,
                "annotations": [
                    {"evaluator_id": llm_ev["uuid"], "value": {"value": True}}
                ],
            },
        )
        assert resp.status_code == 200

    all_items = client.get("/annotation-tasks", headers=h).json()["items"]
    # Field present on every list item.
    assert all(("has_agreement" in t) for t in all_items)

    by_uuid = {t["uuid"]: t for t in all_items}
    assert by_uuid[empty_task]["has_agreement"] is False
    assert by_uuid[paired_task]["has_agreement"] is True

    # The single-task detail endpoint reports the same flag as the list.
    empty_detail = client.get(f"/annotation-tasks/{empty_task}", headers=h).json()
    assert empty_detail["has_agreement"] is False
    paired_detail = client.get(f"/annotation-tasks/{paired_task}", headers=h).json()
    assert paired_detail["has_agreement"] is True


def test_has_agreement_human_evaluator_path(client):
    # One human annotation plus one live-version evaluator run on the same slot
    # (no second human) must still flag has_agreement via the human-vs-evaluator
    # branch, exercising the live-version filter end-to-end.
    import db

    h = _signup(client)
    llm_ev = _llm_ev(client, h)
    live_version_id = llm_ev["live_version"]["uuid"]

    task = _create_task(client, h, llm_ev)
    item_id = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [
                {"payload": llm_item_payload("i1")}
            ]
        },
        headers=h,
    ).json()["item_ids"][0]

    annotator = _create_annotator(client, h)
    token = client.post(
        f"/annotation-tasks/{task}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": [item_id]},
        headers=h,
    ).json()["jobs"][0]["public_token"]
    assert (
        client.post(
            f"/public/annotation-jobs/{token}/annotations",
            json={
                "item_id": item_id,
                "annotations": [
                    {"evaluator_id": llm_ev["uuid"], "value": {"value": True}}
                ],
            },
        ).status_code
        == 200
    )

    db.create_evaluator_runs(
        [
            {
                "job_id": "eval-run-" + uuid.uuid4().hex[:8],
                "item_id": item_id,
                "evaluator_id": llm_ev["uuid"],
                "evaluator_version_id": live_version_id,
                "value": {"value": True},
                "status": "completed",
            }
        ]
    )

    detail = client.get(f"/annotation-tasks/{task}", headers=h).json()
    assert detail["has_agreement"] is True
    listed = client.get("/annotation-tasks", headers=h).json()["items"]
    assert next(t for t in listed if t["uuid"] == task)["has_agreement"] is True


def test_task_settings_merge_per_key_and_null_follows_the_workspace(client):
    h = _signup(client)
    task = _create_task(client, h, _llm_ev(client, h))
    url = f"/annotation-tasks/{task}"
    unset = {"welcome_heading": None, "welcome_description": None, "show_example_image": None}
    assert client.get(url, headers=h).json()["settings"] == unset

    def put(settings):
        return client.put(url, json={"settings": settings}, headers=h)

    first = put({"welcome_heading": "Hi", "show_example_image": False})
    assert first.status_code == 200, first.text
    put({"welcome_description": "<p>Read</p>"})
    assert put({"welcome_heading": None}).json()["settings"] == {
        "welcome_heading": None,
        "welcome_description": "<p>Read</p>",
        "show_example_image": False,
    }
    assert client.get(url, headers=h).json()["settings"]["welcome_description"] == "<p>Read</p>"
    listed = client.get("/annotation-tasks", headers=h).json()["items"]
    assert next(t for t in listed if t["uuid"] == task)["settings"]["show_example_image"] is False

    for bad in ({"colour": "red"}, {"welcome_heading": "x" * 201}, {"welcome_description": "x" * 20001}):
        assert put(bad).status_code == 422, bad
    assert client.put(url, json={}, headers=h).status_code == 400
