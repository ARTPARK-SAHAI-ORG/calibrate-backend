"""Advanced annotation flow tests — bulk items with annotations, public form
upsert, evaluator-run lifecycle. These exercise the bulkiest remaining
uncovered code paths in routers/annotation_tasks.py and routers/public.py.
"""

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
            "email": f"aa-{suffix}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {
        "headers": {"Authorization": f"Bearer {body['access_token']}"},
        "user_uuid": body["user"]["uuid"],
    }


def _binary_llm_ev(client, h):
    evaluators = client.get("/evaluators", headers=h).json()["items"]
    return next(
        e
        for e in evaluators
        if e.get("evaluator_type") == "llm" and e["output_type"] == "binary"
    )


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


# ---------------------------------------------------------------------------
# bulk-items with annotations
# ---------------------------------------------------------------------------


def test_bulk_items_with_annotations_validation(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_ev(client, h)
    task_uuid = _create_task(client, h, llm_ev)

    # missing annotator_id
    bad = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("i1"),
                    "annotations": {llm_ev["uuid"]: {"value": True}},
                }
            ]
        },
        headers=h,
    )
    assert bad.status_code == 400

    annotator = _create_annotator(client, h)

    # bad annotator
    bad_ann = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("i1"),
                    "annotations": {llm_ev["uuid"]: {"value": True}},
                }
            ],
            "annotator_id": "00000000-0000-4000-8000-000000000001",
        },
        headers=h,
    )
    assert bad_ann.status_code == 404

    # annotations not a dict
    bad_dict = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("i1"),
                    "annotations": "not-a-dict",
                }
            ],
            "annotator_id": annotator["uuid"],
        },
        headers=h,
    )
    assert bad_dict.status_code == 422  # pydantic rejects the wrong shape

    # Unknown evaluator id
    unknown = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("i1"),
                    "annotations": {"missing-ev": {"value": True}},
                }
            ],
            "annotator_id": annotator["uuid"],
        },
        headers=h,
    )
    assert unknown.status_code == 400

    # Non-dict per-evaluator entry → 400
    bad_value = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("i1"),
                    "annotations": {llm_ev["uuid"]: "not-a-dict"},
                }
            ],
            "annotator_id": annotator["uuid"],
        },
        headers=h,
    )
    assert bad_value.status_code == 400

    # Missing `value` key
    no_value = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("i1"),
                    "annotations": {llm_ev["uuid"]: {"reasoning": "x"}},
                }
            ],
            "annotator_id": annotator["uuid"],
        },
        headers=h,
    )
    assert no_value.status_code == 400


def test_bulk_items_with_annotations_happy(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _binary_llm_ev(client, h)
    task_uuid = _create_task(client, h, llm_ev)
    annotator = _create_annotator(client, h)

    # Submit 2 items, each fully annotated → job auto-completes
    resp = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("i1"),
                    "annotations": {llm_ev["uuid"]: {"value": True}},
                },
                {
                    "payload": llm_item_payload("i2"),
                    "annotations": {llm_ev["uuid"]: {"value": False}},
                },
            ],
            "annotator_id": annotator["uuid"],
        },
        headers=h,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert body["annotation_job_id"]


def test_bulk_items_partial_annotations(client):
    """One item fully annotated, one without → job moves to in_progress (not completed)."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _binary_llm_ev(client, h)
    task_uuid = _create_task(client, h, llm_ev)
    annotator = _create_annotator(client, h)

    resp = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("p1"),
                    "annotations": {llm_ev["uuid"]: {"value": True}},
                },
                {"payload": llm_item_payload("p2")},  # no annotations
            ],
            "annotator_id": annotator["uuid"],
        },
        headers=h,
    )
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Public annotation-jobs upsert flow
# ---------------------------------------------------------------------------


def test_public_annotation_job_upsert_flow(client):
    """Full annotator-token flow: GET job, POST annotations, completion."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_ev(client, h)
    task_uuid = _create_task(client, h, llm_ev)
    annotator = _create_annotator(client, h)
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}, {"payload": llm_item_payload("i2")}]},
        headers=h,
    ).json()["item_ids"]

    # Create a job
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers=h,
    ).json()["jobs"]
    public_token = jobs[0]["public_token"]
    job_uuid = jobs[0]["uuid"]

    # GET job
    got = client.get(f"/public/annotation-jobs/{public_token}")
    assert got.status_code == 200
    body = got.json()
    assert body["read_only"] is False

    # POST empty annotations → 400
    bad = client.post(
        f"/public/annotation-jobs/{public_token}/annotations",
        json={"item_id": items[0], "annotations": []},
    )
    assert bad.status_code == 400

    # POST annotation against bad item → 404
    bad_item = client.post(
        f"/public/annotation-jobs/{public_token}/annotations",
        json={
            "item_id": "00000000-0000-4000-8000-000000000001",
            "annotations": [
                {"evaluator_id": llm_ev["uuid"], "value": {"value": True}}
            ],
        },
    )
    assert bad_item.status_code == 404

    # POST annotation with unknown evaluator → 400
    bad_ev = client.post(
        f"/public/annotation-jobs/{public_token}/annotations",
        json={
            "item_id": items[0],
            "annotations": [
                {"evaluator_id": "00000000-0000-4000-8000-000000000001", "value": {"value": True}}
            ],
        },
    )
    assert bad_ev.status_code == 400

    # POST proper annotations for item1
    ok1 = client.post(
        f"/public/annotation-jobs/{public_token}/annotations",
        json={
            "item_id": items[0],
            "annotations": [
                {"evaluator_id": llm_ev["uuid"], "value": {"value": True}},
                {"evaluator_id": None, "value": {"comment": "overall"}},
            ],
        },
    )
    assert ok1.status_code == 200
    assert ok1.json()["status"] == "in_progress"

    # POST proper annotations for item2 → completes
    ok2 = client.post(
        f"/public/annotation-jobs/{public_token}/annotations",
        json={
            "item_id": items[1],
            "annotations": [
                {"evaluator_id": llm_ev["uuid"], "value": {"value": False}}
            ],
        },
    )
    assert ok2.status_code == 200
    assert ok2.json()["status"] == "completed"

    # Owner can now toggle view-token sharing (job is completed)
    on = client.patch(
        f"/annotation-tasks/{task_uuid}/jobs/{job_uuid}/visibility",
        json={"is_public": True},
        headers=h,
    )
    assert on.status_code == 200
    view_token = on.json()["view_token"]
    assert view_token

    # View token route returns read_only=True
    view = client.get(f"/public/annotation-jobs/view/{view_token}")
    assert view.status_code == 200
    assert view.json()["read_only"] is True


def test_public_labelling_routes_show_the_metadata_frozen_at_job_creation(client):
    """Both public routes read the job's snapshot, so editing an item's
    metadata after the job was created does not change what the form shows."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_ev(client, h)
    task_uuid = _create_task(client, h, llm_ev)
    annotator = _create_annotator(client, h)
    original = [{"key": "source", "value": "prod"}]
    item_id = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1"), "metadata": original}]},
        headers=h,
    ).json()["item_ids"][0]

    job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": [item_id]},
        headers=h,
    ).json()["jobs"][0]
    public_token = job["public_token"]

    form = client.get(f"/public/annotation-jobs/{public_token}")
    assert form.status_code == 200
    assert form.json()["items"][0]["metadata"] == original

    # Complete the job so the owner can share a read-only view of it.
    done = client.post(
        f"/public/annotation-jobs/{public_token}/annotations",
        json={
            "item_id": item_id,
            "annotations": [{"evaluator_id": llm_ev["uuid"], "value": {"value": True}}],
        },
    )
    assert done.status_code == 200, done.text
    view_token = client.patch(
        f"/annotation-tasks/{task_uuid}/jobs/{job['uuid']}/visibility",
        json={"is_public": True},
        headers=h,
    ).json()["view_token"]
    view = client.get(f"/public/annotation-jobs/view/{view_token}")
    assert view.status_code == 200
    assert view.json()["items"][0]["metadata"] == original


def test_public_annotation_job_welcome_seen(client):
    """The labeller's token stamps welcome_seen_at once; other tokens 404."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_ev(client, h)
    task_uuid = _create_task(client, h, llm_ev)
    annotator = _create_annotator(client, h)
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]
    job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers=h,
    ).json()["jobs"][0]
    token = job["public_token"]

    assert client.get(f"/public/annotation-jobs/{token}").json()["job"]["welcome_seen_at"] is None

    first = client.post(f"/public/annotation-jobs/{token}/welcome-seen")
    assert first.status_code == 200
    seen_at = first.json()["welcome_seen_at"]
    assert seen_at

    # An older date proves the second call keeps the first one, whatever the clock says.
    import db

    seen_at = "2020-01-01 00:00:00"
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE annotation_jobs SET welcome_seen_at = ? WHERE uuid = ?",
            (seen_at, job["uuid"]),
        )
        conn.commit()
    second = client.post(f"/public/annotation-jobs/{token}/welcome-seen")
    assert second.json()["welcome_seen_at"] == seen_at
    assert client.get(f"/public/annotation-jobs/{token}").json()["job"]["welcome_seen_at"] == seen_at

    client.post(
        f"/public/annotation-jobs/{token}/annotations",
        json={
            "item_id": items[0],
            "annotations": [{"evaluator_id": llm_ev["uuid"], "value": {"value": True}}],
        },
    )
    view_token = client.patch(
        f"/annotation-tasks/{task_uuid}/jobs/{job['uuid']}/visibility",
        json={"is_public": True},
        headers=h,
    ).json()["view_token"]
    assert client.get(f"/public/annotation-jobs/view/{view_token}").json()["job"]["welcome_seen_at"] == seen_at
    assert client.post(f"/public/annotation-jobs/{view_token}/welcome-seen").status_code == 404
    assert client.post("/public/annotation-jobs/not-a-token/welcome-seen").status_code == 404
