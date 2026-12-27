"""Integration tests for /annotation-tasks and /annotation-agreement routers."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from conftest import NONEXISTENT_UUID, llm_item_payload, NONEXISTENT_UUID_2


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
            "email": f"ann-{suffix}@example.com",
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


def _llm_evaluator(client, h):
    evaluators = client.get("/evaluators", headers=h).json()["items"]
    return next(e for e in evaluators if e.get("evaluator_type") == "llm")


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------


def test_annotation_task_crud(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)

    # invalid type — rejected at the schema level by AnnotationTaskTypeLiteral
    bad_type = client.post(
        "/annotation-tasks",
        json={"name": "x", "type": "bogus"},
        headers=h,
    )
    assert bad_type.status_code == 422

    # invalid evaluator
    bad_ev = client.post(
        "/annotation-tasks",
        json={"name": "x", "type": "llm", "evaluator_ids": ["00000000-0000-4000-8000-000000000001"]},
        headers=h,
    )
    assert bad_ev.status_code == 404

    # create
    name = f"task-{uuid.uuid4().hex[:6]}"
    create = client.post(
        "/annotation-tasks",
        json={
            "name": name,
            "type": "llm",
            "description": "d",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    )
    assert create.status_code == 200
    task_uuid = create.json()["uuid"]

    # list
    listing = client.get("/annotation-tasks", headers=h)
    assert listing.status_code == 200
    assert any(t["uuid"] == task_uuid for t in listing.json()["items"])

    # detail
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h)
    assert detail.status_code == 200
    assert detail.json()["item_count"] == 0

    # update
    upd = client.put(
        f"/annotation-tasks/{task_uuid}",
        json={"name": f"{name}-new", "description": "nd"},
        headers=h,
    )
    assert upd.status_code == 200

    # update with no fields
    no_op = client.put(f"/annotation-tasks/{task_uuid}", json={}, headers=h)
    assert no_op.status_code == 400

    # missing task
    assert client.get("/annotation-tasks/missing", headers=h).status_code == 404
    assert (
        client.put(
            "/annotation-tasks/missing", json={"name": "x"}, headers=h
        ).status_code
        == 404
    )

    # other workspace denied (403 — task uuid is in the path)
    other = _signup(client)
    assert (
        client.get(
            f"/annotation-tasks/{task_uuid}", headers=other["headers"]
        ).status_code
        == 403
    )

    # list task evaluators — must mirror GET /evaluators/{uuid} detail shape
    list_ev = client.get(f"/annotation-tasks/{task_uuid}/evaluators", headers=h)
    assert list_ev.status_code == 200
    detail_list = list_ev.json()
    assert isinstance(detail_list, list) and detail_list
    one = detail_list[0]
    # Spot-check the same fields the per-evaluator detail returns: full
    # version history + live_version (with rubric).
    assert one["uuid"] == llm_ev["uuid"]
    assert "versions" in one and isinstance(one["versions"], list) and one["versions"]
    # Detail shape intentionally has NO inline `live_version` — clients
    # resolve it via `live_version_index` (or `live_version_id`) into
    # `versions[]`. The index is the cheap path; the id is the fallback
    # for when the id-list relationship needs to be re-verified.
    assert "live_version" not in one
    assert one["live_version_id"]
    assert isinstance(one["live_version_index"], int)
    live = one["versions"][one["live_version_index"]]
    assert live["uuid"] == one["live_version_id"]
    assert "output_config" in live
    # Compare against the canonical detail endpoint so the two shapes don't
    # drift apart silently.
    canonical = client.get(f"/evaluators/{llm_ev['uuid']}", headers=h).json()
    assert set(one.keys()) == set(canonical.keys())

    # Versions never expose a null output_config for binary evaluators —
    # they get the Correct/Wrong default when stored as null. Rating
    # versions may still be null (no enumerable default without bounds).
    for v in one["versions"]:
        if one["output_type"] == "binary":
            assert v["output_config"] is not None
            assert v["output_config"].get("scale")

    # unlink evaluator
    unlink = client.delete(
        f"/annotation-tasks/{task_uuid}/evaluators/{llm_ev['uuid']}", headers=h
    )
    assert unlink.status_code == 200
    # again → 404
    assert (
        client.delete(
            f"/annotation-tasks/{task_uuid}/evaluators/{llm_ev['uuid']}",
            headers=h,
        ).status_code
        == 404
    )

    # Relink via the set-replace endpoint (after unlink)
    relink = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [llm_ev["uuid"]]},
        headers=h,
    )
    assert relink.status_code == 200

    # delete task
    deleted = client.delete(f"/annotation-tasks/{task_uuid}", headers=h)
    assert deleted.status_code == 200
    assert client.delete(f"/annotation-tasks/{task_uuid}", headers=h).status_code == 404


def _tts_evaluator(client, h):
    evaluators = client.get("/evaluators", headers=h).json()["items"]
    return next(e for e in evaluators if e.get("evaluator_type") == "tts")


def test_tts_task_type_evaluator_run_launches(client, monkeypatch):
    """`tts` tasks accept evaluator runs once items carry `text` + `audio_path`."""
    auth = _signup(client)
    h = auth["headers"]
    tts_ev = _tts_evaluator(client, h)

    name = f"tts-task-{uuid.uuid4().hex[:6]}"
    create = client.post(
        "/annotation-tasks",
        json={"name": name, "type": "tts", "evaluator_ids": [tts_ev["uuid"]]},
        headers=h,
    )
    assert create.status_code == 200
    task_uuid = create.json()["uuid"]

    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": {
                        "name": "clip-1",
                        "text": "Hello world",
                        "audio_path": "s3://test-bucket/tts/media/abc.wav",
                    }
                }
            ]
        },
        headers=h,
    ).json()["item_ids"]

    monkeypatch.setenv("FAKE_AI_PROVIDERS", "1")
    with patch(
        "annotation_eval_runner.download_file_from_s3",
        side_effect=lambda _s3, _b, _k, local: Path(local).write_bytes(b"wav"),
    ):
        run = client.post(
            f"/annotation-tasks/{task_uuid}/evaluator-runs",
            json={
                "evaluators": [{"evaluator_id": tts_ev["uuid"]}],
                "item_ids": item_ids,
            },
            headers=h,
        )
    assert run.status_code == 200, run.text
    body = run.json()
    assert body["evaluator_count"] == 1
    assert body["item_count"] == 1
    assert body["status"] in ("in_progress", "queued")


def test_tts_item_audio_path_signed_on_reads(client):
    """TTS items store `audio_path` as an S3 key; every read path signs it into a
    presigned URL so the clip plays — including the unauthenticated public
    labelling form."""
    auth = _signup(client)
    h = auth["headers"]
    tts_ev = _tts_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"tts-{uuid.uuid4().hex[:6]}",
            "type": "tts",
            "evaluator_ids": [tts_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": {
                        "name": "clip",
                        "text": "Hello",
                        "audio_path": "s3://test-bucket/tts/media/abc.wav",
                    }
                }
            ]
        },
        headers=h,
    ).json()["item_ids"]

    signed = "https://signed.example/audio"
    with patch("utils.generate_presigned_download_url", return_value=signed):
        # Admin: task detail (Items tab).
        detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
        assert detail["items"][0]["payload"]["audio_path"] == signed

        # Admin: summary rows (item detail dialog).
        summ = client.get(f"/annotation-tasks/{task_uuid}/summary", headers=h).json()
        assert summ["rows"][0]["payload"]["audio_path"] == signed

        # Annotator: unauthenticated public labelling form (no bearer).
        annotator = client.post(
            "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
        ).json()
        job = client.post(
            f"/annotation-tasks/{task_uuid}/jobs",
            json={"annotator_ids": [annotator["uuid"]], "item_ids": item_ids},
            headers=h,
        ).json()["jobs"][0]
        form = client.get(f"/public/annotation-jobs/{job['public_token']}")
        assert form.status_code == 200
        assert form.json()["items"][0]["payload"]["audio_path"] == signed


def test_list_annotation_tasks_batched_evaluators_match_per_task(client):
    """GET /annotation-tasks batches evaluator enrichment into one query; the
    per-task evaluator data on a multi-item page must be byte-for-byte identical
    to fetching each task's evaluators individually (the old N+1 path)."""
    import db

    auth = _signup(client)
    h = auth["headers"]
    evaluators = client.get("/evaluators", headers=h).json()["items"]
    llm_evs = [e for e in evaluators if e.get("evaluator_type") == "llm"][:2]
    assert len(llm_evs) == 2

    # Three tasks with different evaluator sets (incl. one with none) so the
    # bucketing has to key correctly and preserve per-task ordering.
    task_uuids = []
    for ev_ids in ([llm_evs[0]["uuid"], llm_evs[1]["uuid"]], [llm_evs[1]["uuid"]], []):
        created = client.post(
            "/annotation-tasks",
            json={
                "name": f"task-{uuid.uuid4().hex[:6]}",
                "type": "llm",
                "evaluator_ids": ev_ids,
            },
            headers=h,
        )
        assert created.status_code == 200
        task_uuids.append(created.json()["uuid"])

    # The batched DB helper must equal the single-task helper for every task.
    batched = db.get_evaluators_for_annotation_tasks(task_uuids)
    for tu in task_uuids:
        assert batched.get(tu) == db.get_evaluators_for_annotation_task(tu)

    # And the list endpoint (which uses the batched helper) must return the same
    # evaluators for each of our tasks as the per-task helper produced.
    listing = client.get("/annotation-tasks", headers=h).json()["items"]
    by_uuid = {t["uuid"]: t for t in listing}
    for tu in task_uuids:
        assert tu in by_uuid
        assert by_uuid[tu]["evaluators"] == db.get_evaluators_for_annotation_task(tu)


def test_annotation_task_evaluator_ordering(client):
    """PUT /annotation-tasks/{uuid}/evaluators/order re-numbers the display
    order, and every surface that lists task evaluators honors it."""
    auth = _signup(client)
    h = auth["headers"]
    evaluators = client.get("/evaluators", headers=h).json()["items"]
    llm_evs = [e for e in evaluators if e.get("evaluator_type") == "llm"]
    # Need at least two evaluators to assert ordering meaningfully.
    assert len(llm_evs) >= 2, "expected ≥2 seeded LLM evaluators"
    ev_a, ev_b = llm_evs[0], llm_evs[1]

    create = client.post(
        "/annotation-tasks",
        json={
            "name": f"order-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [ev_a["uuid"], ev_b["uuid"]],
        },
        headers=h,
    )
    assert create.status_code == 200
    task_uuid = create.json()["uuid"]

    # Initial order matches link order on create.
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert [e["uuid"] for e in detail["evaluators"]] == [
        ev_a["uuid"],
        ev_b["uuid"],
    ]

    # Flip the order.
    reorder = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators/order",
        json={"evaluator_ids": [ev_b["uuid"], ev_a["uuid"]]},
        headers=h,
    )
    assert reorder.status_code == 200
    assert [e["uuid"] for e in reorder.json()["evaluators"]] == [
        ev_b["uuid"],
        ev_a["uuid"],
    ]

    # Detail endpoint reflects the new order.
    detail2 = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert [e["uuid"] for e in detail2["evaluators"]] == [
        ev_b["uuid"],
        ev_a["uuid"],
    ]

    # /evaluators (detail-shape) endpoint also reflects the new order.
    list_ev = client.get(
        f"/annotation-tasks/{task_uuid}/evaluators", headers=h
    ).json()
    assert [e["uuid"] for e in list_ev] == [ev_b["uuid"], ev_a["uuid"]]

    # Mismatched set → 400.
    bad = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators/order",
        json={"evaluator_ids": [ev_a["uuid"]]},
        headers=h,
    )
    assert bad.status_code == 400

    # Other workspace → 403 (task uuid is in the path).
    other = _signup(client)
    forbidden = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators/order",
        json={"evaluator_ids": [ev_b["uuid"], ev_a["uuid"]]},
        headers=other["headers"],
    )
    assert forbidden.status_code == 403

    # Newly-linked evaluator appends at the end (does NOT jump to front).
    third = next(
        e for e in llm_evs if e["uuid"] not in {ev_a["uuid"], ev_b["uuid"]}
    ) if len(llm_evs) >= 3 else None
    if third is not None:
        link = client.put(
            f"/annotation-tasks/{task_uuid}/evaluators",
            json={"evaluator_ids": [ev_b["uuid"], ev_a["uuid"], third["uuid"]]},
            headers=h,
        )
        assert link.status_code == 200
        detail3 = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
        assert [e["uuid"] for e in detail3["evaluators"]] == [
            ev_b["uuid"],
            ev_a["uuid"],
            third["uuid"],
        ]


def test_annotation_items_crud(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    create = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    )
    task_uuid = create.json()["uuid"]

    # empty list
    empty = client.post(
        f"/annotation-tasks/{task_uuid}/items", json={"items": []}, headers=h
    )
    assert empty.status_code == 400

    # empty payload: the typed model rejects it before the handler runs
    bad = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": {}}]},
        headers=h,
    )
    assert bad.status_code == 422

    # blank name
    blank = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("")}]},
        headers=h,
    )
    assert blank.status_code == 422

    # duplicate names in request
    dup = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": llm_item_payload("x")},
                {"payload": llm_item_payload("x")},
            ]
        },
        headers=h,
    )
    assert dup.status_code == 409

    # create items
    created = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}, {"payload": llm_item_payload("i2")}]},
        headers=h,
    )
    assert created.status_code == 200
    item_ids = created.json()["item_ids"]

    # conflict on duplicate name
    conflict = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    )
    assert conflict.status_code == 409

    # GET items
    listed = client.get(f"/annotation-tasks/{task_uuid}/items", headers=h)
    assert listed.status_code == 200
    assert len(listed.json()) >= 2

    # GET item detail
    detail = client.get(f"/annotation-tasks/{task_uuid}/items/{item_ids[0]}", headers=h)
    assert detail.status_code == 200
    missing = client.get(f"/annotation-tasks/{task_uuid}/items/missing", headers=h)
    assert missing.status_code == 404

    # Item annotations list
    anns = client.get(
        f"/annotation-tasks/{task_uuid}/items/{item_ids[0]}/annotations",
        headers=h,
    )
    assert anns.status_code == 200
    # Missing item
    missing_anns = client.get(
        f"/annotation-tasks/{task_uuid}/items/missing/annotations",
        headers=h,
    )
    assert missing_anns.status_code == 404

    # Item evaluator-runs list
    eval_runs = client.get(
        f"/annotation-tasks/{task_uuid}/items/{item_ids[0]}/evaluator-runs",
        headers=h,
    )
    assert eval_runs.status_code == 200

    # Bulk-update — empty
    bu_empty = client.put(
        f"/annotation-tasks/{task_uuid}/items",
        json={"updates": []},
        headers=h,
    )
    assert bu_empty.status_code == 400

    # Bulk-update — duplicate names
    bu_dup = client.put(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "updates": [
                {"uuid": item_ids[0], "payload": llm_item_payload("dup")},
                {"uuid": item_ids[1], "payload": llm_item_payload("dup")},
            ]
        },
        headers=h,
    )
    assert bu_dup.status_code == 409

    # Bulk-update
    bu = client.put(
        f"/annotation-tasks/{task_uuid}/items",
        json={"updates": [{"uuid": item_ids[0], "payload": llm_item_payload("renamed")}]},
        headers=h,
    )
    assert bu.status_code == 200

    # Bulk-update — a replacement payload without a name is rejected (an update
    # replaces the whole payload, so a missing name would leave the item nameless).
    noname = llm_item_payload("x")
    del noname["name"]
    bu_noname = client.put(
        f"/annotation-tasks/{task_uuid}/items",
        json={"updates": [{"uuid": item_ids[1], "payload": noname}]},
        headers=h,
    )
    assert bu_noname.status_code == 422

    # Bulk-delete — empty
    bd_empty = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/items",
        json={"item_ids": []},
        headers=h,
    )
    assert bd_empty.status_code == 400

    # Bulk-delete
    bd = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/items",
        json={"item_ids": [item_ids[0]]},
        headers=h,
    )
    assert bd.status_code == 200


def test_item_reads_flag_tool_call_rows(client):
    """Every item read path reports `is_tool_call`, so no client re-derives it.
    An item built from a tool-call test counts even when the agent answered in
    words instead of calling the tool."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    created = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": {
                        "name": "missed-the-call",
                        "chat_history": [{"role": "user", "content": "book it"}],
                        "agent_response": "I cannot do that",
                        "expected_tool_calls": [{"tool": "book", "arguments": {}}],
                        "actual_tool_calls": [],
                    }
                },
                {
                    "payload": {
                        "name": "plain-text",
                        "chat_history": [{"role": "user", "content": "hi"}],
                        "agent_response": "hello",
                    }
                },
            ]
        },
        headers=h,
    )
    assert created.status_code == 200
    tool_call_item, text_item = created.json()["item_ids"]

    listed = client.get(f"/annotation-tasks/{task_uuid}/items", headers=h).json()
    by_uuid = {i["uuid"]: i for i in listed}
    assert by_uuid[tool_call_item]["is_tool_call"] is True
    assert by_uuid[text_item]["is_tool_call"] is False

    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    by_uuid = {i["uuid"]: i for i in detail["items"]}
    assert by_uuid[tool_call_item]["is_tool_call"] is True
    assert by_uuid[text_item]["is_tool_call"] is False

    one = client.get(
        f"/annotation-tasks/{task_uuid}/items/{tool_call_item}", headers=h
    ).json()
    assert one["is_tool_call"] is True


def test_bulk_delete_items_select_all(client):
    """`select_all=True` (with optional `q` filter) replaces the per-row
    item_ids list — useful for FE 'select all matching filter' actions."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": llm_item_payload("alpha-1")},
                {"payload": llm_item_payload("alpha-2")},
                {"payload": llm_item_payload("beta-1")},
            ]
        },
        headers=h,
    )

    # `q` matches no items — 400.
    no_match = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/items",
        json={"select_all": True, "q": "zzzzz"},
        headers=h,
    )
    assert no_match.status_code == 400

    # `select_all=True` + `q="alpha"` → 2 items deleted.
    resp = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/items",
        json={"select_all": True, "q": "alpha"},
        headers=h,
    )
    assert resp.status_code == 200
    assert resp.json()["deleted_count"] == 2

    # `select_all=True` with no q → remaining 1 item deleted.
    resp_all = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/items",
        json={"select_all": True},
        headers=h,
    )
    assert resp_all.status_code == 200
    assert resp_all.json()["deleted_count"] == 1

    # Empty body (no item_ids, select_all=false default) → 400.
    nothing = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/items",
        json={},
        headers=h,
    )
    assert nothing.status_code == 400


def test_annotation_jobs_crud(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    # Need items
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}, {"payload": llm_item_payload("i2")}]},
        headers=h,
    ).json()["item_ids"]

    # Need an annotator
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()

    # Empty annotator_ids
    empty_a = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [], "item_ids": items},
        headers=h,
    )
    assert empty_a.status_code == 400

    # Empty item_ids
    empty_i = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": []},
        headers=h,
    )
    assert empty_i.status_code == 400

    # Duplicate item_ids
    dup_i = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator["uuid"]],
            "item_ids": [items[0], items[0]],
        },
        headers=h,
    )
    assert dup_i.status_code == 400

    # Bad annotator
    bad_a = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": ["00000000-0000-4000-8000-000000000001"], "item_ids": items},
        headers=h,
    )
    assert bad_a.status_code == 404

    # Bad item
    bad_i = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": ["00000000-0000-4000-8000-000000000001"]},
        headers=h,
    )
    assert bad_i.status_code == 400

    # Create
    create = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers=h,
    )
    assert create.status_code == 200
    job_uuid = create.json()["jobs"][0]["uuid"]

    # List jobs
    listing = client.get(f"/annotation-tasks/{task_uuid}/jobs", headers=h)
    assert listing.status_code == 200

    # Detail
    detail = client.get(f"/annotation-tasks/{task_uuid}/jobs/{job_uuid}", headers=h)
    assert detail.status_code == 200
    missing = client.get(f"/annotation-tasks/{task_uuid}/jobs/missing", headers=h)
    assert missing.status_code == 404

    # Cannot share an incomplete job
    bad_share = client.patch(
        f"/annotation-tasks/{task_uuid}/jobs/{job_uuid}/visibility",
        json={"is_public": True},
        headers=h,
    )
    assert bad_share.status_code == 400

    # Visibility off → 200 (always permitted)
    off = client.patch(
        f"/annotation-tasks/{task_uuid}/jobs/{job_uuid}/visibility",
        json={"is_public": False},
        headers=h,
    )
    assert off.status_code == 200

    # Public save against an unknown labelling link
    bad_upsert = client.post(
        "/public/annotation-jobs/no-such-token/annotations",
        json={"item_id": items[0], "annotations": [{"evaluator_id": llm_ev["uuid"], "value": {"value": True}}]},
    )
    assert bad_upsert.status_code == 404

def test_create_jobs_public_surface(client):
    """POST /jobs is Public API: an API key can mint an annotator's labelling link."""
    auth = _signup(client)
    h = auth["headers"]
    raw = client.post("/api-keys", json={"name": "ci"}, headers=h).json()["key"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()

    r = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers={"X-API-Key": raw},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == 1
    job = body["jobs"][0]
    assert job["status"] == "pending"
    assert job["item_ids"] == items
    assert job["evaluator_ids"] == [llm_ev["uuid"]]

    # The token opens the annotator's labelling page with no auth at all.
    public = client.get(f"/public/annotation-jobs/{job['public_token']}")
    assert public.status_code == 200, public.text

    bad = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers={"X-API-Key": "sk_not-a-real-key"},
    )
    assert bad.status_code == 401, bad.text


def test_create_jobs_select_all(client):
    """`select_all=True` on POST /jobs expands the assignment target to every
    matching item; `q` narrows the set the same way the FE search field
    does."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": llm_item_payload("alpha-1")},
                {"payload": llm_item_payload("alpha-2")},
                {"payload": llm_item_payload("beta-1")},
            ]
        },
        headers=h,
    ).json()["item_ids"]
    assert len(items) == 3
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()

    # `select_all=True` with no q → assigns all 3 items.
    resp_all = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator["uuid"]],
            "select_all": True,
        },
        headers=h,
    )
    assert resp_all.status_code == 200
    job_all = resp_all.json()["jobs"][0]
    assert job_all["item_count"] == 3
    assert set(job_all["item_ids"]) == set(items)

    # `select_all=True` + `q="alpha"` → assigns only the 2 alpha items.
    annotator2 = client.post(
        "/annotators", json={"name": f"ann2-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    resp_q = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator2["uuid"]],
            "select_all": True,
            "q": "alpha",
        },
        headers=h,
    )
    assert resp_q.status_code == 200
    job_q = resp_q.json()["jobs"][0]
    assert job_q["item_count"] == 2

    # `select_all=True` + `q` matching nothing → 400.
    miss = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator["uuid"]],
            "select_all": True,
            "q": "zzzzz",
        },
        headers=h,
    )
    assert miss.status_code == 400

    # Default (select_all=false) with no item_ids → 400.
    none = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]]},
        headers=h,
    )
    assert none.status_code == 400


def test_create_jobs_evaluator_subset(client):
    """`evaluator_ids` on POST /jobs restricts the snapshotted (and therefore
    labelled) evaluator set to a subset of the task's linked evaluators;
    omitting it snapshots all of them."""
    auth = _signup(client)
    h = auth["headers"]
    evaluators = client.get("/evaluators", headers=h).json()["items"]
    llm_evs = [e for e in evaluators if e.get("evaluator_type") == "llm"]
    assert len(llm_evs) >= 2, "expected ≥2 seeded LLM evaluators"
    ev_a, ev_b = llm_evs[0], llm_evs[1]

    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [ev_a["uuid"], ev_b["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()

    # Subset: only ev_b → job (and labelling form) shows only ev_b.
    subset = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator["uuid"]],
            "item_ids": items,
            "evaluator_ids": [ev_b["uuid"]],
        },
        headers=h,
    )
    assert subset.status_code == 200
    job = subset.json()["jobs"][0]
    assert job["evaluator_ids"] == [ev_b["uuid"]]
    # The public labelling form reflects the same snapshot.
    token = job["public_token"]
    form = client.get(f"/public/annotation-jobs/{token}")
    assert form.status_code == 200
    assert [e["uuid"] for e in form.json()["evaluators"]] == [ev_b["uuid"]]

    # Omitted evaluator_ids → snapshots every linked evaluator.
    full = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers=h,
    )
    assert full.status_code == 200
    assert set(full.json()["jobs"][0]["evaluator_ids"]) == {
        ev_a["uuid"],
        ev_b["uuid"],
    }

    # Empty evaluator_ids list (provided but empty) → 400.
    empty = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator["uuid"]],
            "item_ids": items,
            "evaluator_ids": [],
        },
        headers=h,
    )
    assert empty.status_code == 400

    # Evaluator not linked to the task → 400.
    unlinked = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator["uuid"]],
            "item_ids": items,
            "evaluator_ids": ["not-a-real-evaluator"],
        },
        headers=h,
    )
    assert unlinked.status_code == 400


def test_evaluator_run_select_all_and_q(client):
    """`select_all=True` (with optional `q`) replaces the previous null-means-all
    convention on POST /evaluator-runs."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": {"name": "alpha-1", "chat_history": [], "agent_response": "x"}},
                {"payload": {"name": "beta-1", "chat_history": [], "agent_response": "x"}},
            ]
        },
        headers=h,
    )

    # No select_all + no item_ids → 400 (was: null meant "all").
    bare = client.post(
        f"/annotation-tasks/{task_uuid}/evaluator-runs",
        json={"evaluators": [{"evaluator_id": llm_ev["uuid"]}]},
        headers=h,
    )
    assert bare.status_code == 400

    # `select_all=True` → runs on every item.
    with patch("routers.annotation_tasks.can_start_job", return_value=False):
        resp = client.post(
            f"/annotation-tasks/{task_uuid}/evaluator-runs",
            json={
                "evaluators": [{"evaluator_id": llm_ev["uuid"]}],
                "select_all": True,
            },
            headers=h,
        )
    assert resp.status_code == 200
    assert resp.json()["item_count"] == 2

    # `select_all=True` + `q="alpha"` → runs on only the alpha item.
    with patch("routers.annotation_tasks.can_start_job", return_value=False):
        resp_q = client.post(
            f"/annotation-tasks/{task_uuid}/evaluator-runs",
            json={
                "evaluators": [{"evaluator_id": llm_ev["uuid"]}],
                "select_all": True,
                "q": "alpha",
            },
            headers=h,
        )
    assert resp_q.status_code == 200
    assert resp_q.json()["item_count"] == 1

    # `select_all=True` + q with no match → 400.
    miss = client.post(
        f"/annotation-tasks/{task_uuid}/evaluator-runs",
        json={
            "evaluators": [{"evaluator_id": llm_ev["uuid"]}],
            "select_all": True,
            "q": "zzzzz",
        },
        headers=h,
    )
    assert miss.status_code == 400


def test_delete_annotation_job(client):
    """Soft-delete one annotator's labelling job. Verify:
    - 404 when the job doesn't belong to the path's task
    - 404 when not owned by the caller
    - happy path: job vanishes from list + detail, its annotations stop
      contributing to inter-annotator agreement, and double-delete is 404."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]

    # Two annotators so we can observe agreement collapsing after delete.
    ann_a = client.post(
        "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    ann_b = client.post(
        "/annotators", json={"name": f"b-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [ann_a["uuid"], ann_b["uuid"]],
            "item_ids": items,
        },
        headers=h,
    ).json()["jobs"]
    job_a = next(j for j in jobs if j["annotator_id"] == ann_a["uuid"])
    job_b = next(j for j in jobs if j["annotator_id"] == ann_b["uuid"])

    # Both annotators agree on the same slot → pairwise agreement should be 1.0.
    for job in (job_a, job_b):
        client.post(
            f"/public/annotation-jobs/{job['public_token']}/annotations",
            json={
                "item_id": items[0],
                "annotations": [
                    {"evaluator_id": llm_ev["uuid"], "value": {"value": True}},
                ],
            },
        )

    # Sanity: pre-delete pairwise agreement is 1.0 (both annotators agreed).
    import db as db_mod
    from annotation_metrics import agreement_and_kappa_between_annotators

    pre = db_mod.get_annotations_for_task(task_uuid)
    pre_pairwise, _ = agreement_and_kappa_between_annotators(pre)[:2]
    assert pre_pairwise == 1.0

    # 404 when job UUID doesn't match path task
    other_task = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    mismatch = client.delete(
        f"/annotation-tasks/{other_task}/jobs/{job_a['uuid']}", headers=h
    )
    assert mismatch.status_code == 404

    # 403 when the task lives in another workspace (its uuid is in the path)
    other_auth = _signup(client)
    other = client.delete(
        f"/annotation-tasks/{task_uuid}/jobs/{job_a['uuid']}",
        headers=other_auth["headers"],
    )
    assert other.status_code == 403

    # Happy path
    ok = client.delete(f"/annotation-tasks/{task_uuid}/jobs/{job_a['uuid']}", headers=h)
    assert ok.status_code == 200

    # Job vanishes from list + detail
    listing = client.get(f"/annotation-tasks/{task_uuid}/jobs", headers=h).json()
    assert all(j["uuid"] != job_a["uuid"] for j in listing)
    gone = client.get(f"/annotation-tasks/{task_uuid}/jobs/{job_a['uuid']}", headers=h)
    assert gone.status_code == 404

    # Annotator B's job survives
    survivor = client.get(
        f"/annotation-tasks/{task_uuid}/jobs/{job_b['uuid']}", headers=h
    )
    assert survivor.status_code == 200

    # Pairwise agreement: ann_a's contribution is gone, so the slot now has
    # only one annotator and contributes nothing — `agreement_and_kappa_between_annotators`
    # returns None when there are no overlapping pairs.
    annotations = db_mod.get_annotations_for_task(task_uuid)
    pairwise, _ = agreement_and_kappa_between_annotators(annotations)[:2]
    assert pairwise is None

    # Double-delete → 404
    again = client.delete(
        f"/annotation-tasks/{task_uuid}/jobs/{job_a['uuid']}", headers=h
    )
    assert again.status_code == 404


def test_bulk_delete_annotation_jobs(client):
    """Bulk soft-delete labelling jobs. Verify silent-skip for foreign /
    already-deleted / unknown UUIDs, non-empty enforcement, and that the
    cascade through `j.deleted_at IS NULL` removes the deleted jobs'
    annotations from agreement output."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]

    # Three annotators on the same slot, all agreeing → pre-delete agreement is 1.0
    ann_uuids = []
    for _ in range(3):
        a = client.post(
            "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
        ).json()
        ann_uuids.append(a["uuid"])
    created = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": ann_uuids, "item_ids": items},
        headers=h,
    ).json()["jobs"]
    for job in created:
        client.post(
            f"/public/annotation-jobs/{job['public_token']}/annotations",
            json={
                "item_id": items[0],
                "annotations": [
                    {"evaluator_id": llm_ev["uuid"], "value": {"value": True}},
                ],
            },
        )

    import db as db_mod
    from annotation_metrics import agreement_and_kappa_between_annotators

    pre_pairwise, _ = agreement_and_kappa_between_annotators(db_mod.get_annotations_for_task(task_uuid))[:2]
    assert pre_pairwise == 1.0

    # Empty payload → 400
    empty = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"job_uuids": []},
        headers=h,
    )
    assert empty.status_code == 400

    # Foreign task: ensure jobs in a different task are silently skipped
    other_task = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    other_items = client.post(
        f"/annotation-tasks/{other_task}/items",
        json={"items": [{"payload": llm_item_payload("x")}]},
        headers=h,
    ).json()["item_ids"]
    other_ann = client.post(
        "/annotators", json={"name": f"x-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    other_job = client.post(
        f"/annotation-tasks/{other_task}/jobs",
        json={"annotator_ids": [other_ann["uuid"]], "item_ids": other_items},
        headers=h,
    ).json()["jobs"][0]

    # Delete two of the three jobs in `task_uuid`, mixed in with an unknown
    # UUID and a foreign-task UUID. Expect deleted_count=2.
    targets = [created[0]["uuid"], created[1]["uuid"], "00000000-0000-4000-8000-000000000001", other_job["uuid"]]
    bulk = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"job_uuids": targets},
        headers=h,
    )
    assert bulk.status_code == 200
    assert bulk.json()["deleted_count"] == 2

    # Foreign job is untouched
    assert (
        client.get(
            f"/annotation-tasks/{other_task}/jobs/{other_job['uuid']}", headers=h
        ).status_code
        == 200
    )

    # Only one annotator left → no pairwise overlap → None.
    post_pairwise, _ = agreement_and_kappa_between_annotators(db_mod.get_annotations_for_task(task_uuid))[:2]
    assert post_pairwise is None

    # Re-running with the same payload now transitions zero rows.
    again = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"job_uuids": targets},
        headers=h,
    )
    assert again.status_code == 200
    assert again.json()["deleted_count"] == 0

    # Caller from another workspace gets 403 on the task scope.
    other_auth = _signup(client)
    forbidden = client.request(
        "DELETE",
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"job_uuids": [created[2]["uuid"]]},
        headers=other_auth["headers"],
    )
    assert forbidden.status_code == 403


def test_annotated_check(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()

    # Empty names → 400
    empty = client.post(
        f"/annotation-tasks/{task_uuid}/items/annotated-check",
        json={"annotator_id": annotator["uuid"], "names": []},
        headers=h,
    )
    assert empty.status_code == 400

    # Missing annotator
    bad = client.post(
        f"/annotation-tasks/{task_uuid}/items/annotated-check",
        json={"annotator_id": "00000000-0000-4000-8000-000000000001", "names": ["x"]},
        headers=h,
    )
    assert bad.status_code == 404

    # Successful (all new)
    ok = client.post(
        f"/annotation-tasks/{task_uuid}/items/annotated-check",
        json={"annotator_id": annotator["uuid"], "names": ["never-seen"]},
        headers=h,
    )
    assert ok.status_code == 200
    assert ok.json()["all_new"] is True


def test_annotation_agreement_endpoints(client):
    auth = _signup(client)
    h = auth["headers"]

    # Account-wide trend (no tasks)
    trend = client.get("/annotation-agreement", headers=h)
    assert trend.status_code == 200

    # With task_id filter (missing task)
    missing_task = client.get(
        "/annotation-agreement", params={"task_id": "missing"}, headers=h
    )
    assert missing_task.status_code == 404

    # Per-evaluator trend
    llm_ev = _llm_evaluator(client, h)
    ev_trend = client.get(
        f"/annotation-agreement/evaluator/{llm_ev['uuid']}/trend", headers=h
    )
    assert ev_trend.status_code == 200

    # Per-evaluator trend with missing task
    ev_with_task = client.get(
        f"/annotation-agreement/evaluator/{llm_ev['uuid']}/trend",
        params={"task_id": "missing"},
        headers=h,
    )
    assert ev_with_task.status_code == 404

    # Per-evaluator trend with missing evaluator
    missing_ev = client.get("/annotation-agreement/evaluator/missing/trend", headers=h)
    assert missing_ev.status_code == 404


def test_list_versions_applies_binary_default_output_config(client):
    """GET /evaluators/{uuid}/versions must also apply the Correct/Wrong
    default when a stored binary version has output_config=null —
    consistent with the detail / list / annotation-tasks endpoints."""
    import db as db_mod

    auth = _signup(client)
    h = auth["headers"]
    # Create a binary evaluator, then directly insert a NULL-rubric
    # version to simulate a legacy row.
    create = client.post(
        "/evaluators",
        json={
            "name": f"e-{uuid.uuid4().hex[:6]}",
            "evaluator_type": "llm",
            "data_type": "text",
            "kind": "single",
            "output_type": "binary",
            "version": {
                "judge_model": "openai/gpt-4",
                "system_prompt": "p",
                "variables": [],
                "output_config": {
                    "scale": [
                        {"value": True, "name": "Custom"},
                        {"value": False, "name": "Other"},
                    ]
                },
            },
        },
        headers=h,
    )
    assert create.status_code == 200, create.text
    ev_uuid = create.json()["uuid"]
    db_mod.create_evaluator_version(
        evaluator_uuid=ev_uuid,
        judge_model="openai/gpt-4",
        system_prompt="legacy",
        output_config=None,
        variables=None,
    )
    versions = client.get(f"/evaluators/{ev_uuid}/versions", headers=h).json()
    legacy = next(v for v in versions if v["system_prompt"] == "legacy")
    # output_config is typed as OutputConfig now, so each scale entry carries the
    # optional description/color keys (null when unset) rather than being omitted.
    assert legacy["output_config"] == {
        "scale": [
            {"value": True, "name": "Correct", "description": None, "color": None},
            {"value": False, "name": "Wrong", "description": None, "color": None},
        ]
    }


def test_default_output_config_helper():
    """Binary evaluators get a Correct/Wrong fallback rubric; rating evaluators
    stay null because no meaningful default exists without bounds."""
    from llm_judge import default_output_config

    cfg = default_output_config("binary")
    assert cfg == {
        "scale": [
            {"value": True, "name": "Correct"},
            {"value": False, "name": "Wrong"},
        ]
    }
    # Mutating returned config must not bleed into subsequent calls.
    cfg["scale"][0]["name"] = "X"
    assert default_output_config("binary")["scale"][0]["name"] == "Correct"

    assert default_output_config("rating") is None
    assert default_output_config(None) is None
    assert default_output_config("unknown") is None


def test_evaluator_value_name_mapping():
    from routers.annotation_tasks import _evaluator_value_name

    # Null value → None regardless of type.
    assert _evaluator_value_name(None, "binary", None) is None

    # Binary defaults when no scale name is provided.
    assert _evaluator_value_name(True, "binary", None) == "Correct"
    assert _evaluator_value_name(False, "binary", {"scale": []}) == "Wrong"

    # Rating default is the stringified score.
    assert _evaluator_value_name(3, "rating", None) == "3"

    # Explicit scale `name` wins over defaults for both types.
    binary_cfg = {
        "scale": [
            {"value": True, "name": "passes"},
            {"value": False, "name": "fails"},
        ]
    }
    assert _evaluator_value_name(True, "binary", binary_cfg) == "passes"
    assert _evaluator_value_name(False, "binary", binary_cfg) == "fails"

    rating_cfg = {
        "scale": [
            {"value": 1, "name": "Poor"},
            {"value": 2},  # no name → fall back to stringified score
            {"value": 3, "name": "Great"},
        ]
    }
    assert _evaluator_value_name(1, "rating", rating_cfg) == "Poor"
    assert _evaluator_value_name(2, "rating", rating_cfg) == "2"
    assert _evaluator_value_name(3, "rating", rating_cfg) == "Great"


def test_annotation_task_agreement_and_summary(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    # Empty agreement
    agree = client.get(f"/annotation-tasks/{task_uuid}/agreement", headers=h)
    assert agree.status_code == 200
    assert agree.json()["evaluators"][0]["result"] == {
        "count": 0,
        "true_count": None,
        "mean": None,
    }
    # missing task
    assert (
        client.get("/annotation-tasks/missing/agreement", headers=h).status_code == 404
    )

    # Summary (no items)
    summary = client.get(f"/annotation-tasks/{task_uuid}/summary", headers=h)
    assert summary.status_code == 200

    # Add an item then filter by it
    item_uuid = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"][0]
    summary_filtered = client.get(
        f"/annotation-tasks/{task_uuid}/summary",
        params={"item_id": item_uuid, "live_only": True},
        headers=h,
    )
    assert summary_filtered.status_code == 200

    # ---- Top-level evaluators[] / row shape contract --------------------
    body = summary_filtered.json()
    assert "evaluators" in body and len(body["evaluators"]) == 1
    ev_entry = body["evaluators"][0]
    # Enriched per-evaluator block carries identity + every version's rubric.
    assert ev_entry["uuid"] == llm_ev["uuid"]
    assert ev_entry["output_type"] in ("binary", "rating")
    assert "description" in ev_entry
    assert "live_version_id" in ev_entry
    assert isinstance(ev_entry["versions"], list) and ev_entry["versions"]
    # `live_version_index` indexes into versions[] (or None if no live).
    if ev_entry["live_version_id"]:
        assert isinstance(ev_entry["live_version_index"], int)
        live_v = ev_entry["versions"][ev_entry["live_version_index"]]
        assert live_v["is_live"] is True
        assert live_v["uuid"] == ev_entry["live_version_id"]
    # Rubric exposed once per version (binary defaults to Correct/Wrong).
    for v in ev_entry["versions"]:
        if ev_entry["output_type"] == "binary" and v["uuid"] is not None:
            assert v["output_config"] is not None
            assert v["output_config"]["scale"]

    # Rows are minimal — evaluator-level / version-level fields live on the
    # top-level evaluators[] block and MUST NOT be duplicated per row.
    for row in body["rows"]:
        assert row["evaluator_id"] == llm_ev["uuid"]
        for forbidden in (
            "evaluator_name",
            "output_type",
            "evaluator_version_number",
            "scale_min",
            "scale_max",
            "is_live_version",
        ):
            assert forbidden not in row, (
                f"row should not duplicate {forbidden} — read it from "
                f"evaluators[] via evaluator_id/evaluator_version_id"
            )
    # Missing item id → 404
    missing_summary = client.get(
        f"/annotation-tasks/{task_uuid}/summary",
        params={"item_id": "00000000-0000-4000-8000-000000000001"},
        headers=h,
    )
    assert missing_summary.status_code == 404


def test_summary_surfaces_item_comments(client):
    """Row-level (evaluator_id IS NULL) annotations carry per-(item, annotator)
    free-text comments. The summary endpoint exposes them in a top-level
    `item_comments` block, expands the `annotators[]` union to include
    comment-only annotators, applies latest-wins per (item, annotator), and
    drops the block to `{}` for items outside an `item_id` filter."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    # Five items: two carry real comments, three carry one malformed shape
    # each so every guard branch in the comment reader fires under coverage.
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": llm_item_payload("i1")},
                {"payload": llm_item_payload("i2")},
                {"payload": llm_item_payload("i3-empty-string")},
                {"payload": llm_item_payload("i4-non-string")},
                {"payload": llm_item_payload("i5-non-dict")},
            ]
        },
        headers=h,
    ).json()["item_ids"]
    item_a, item_b, item_empty, item_non_string, item_non_dict = items

    # Two annotators. `ann_rater` writes both an evaluator annotation AND a
    # comment so it should appear in `annotators[]` via the per-evaluator
    # path. `ann_commenter` writes only a comment — it must still appear in
    # `annotators[]` via the comment-union path.
    ann_rater = client.post("/annotators", json={"name": "rater"}, headers=h).json()
    ann_commenter = client.post(
        "/annotators", json={"name": "commenter"}, headers=h
    ).json()
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [ann_rater["uuid"], ann_commenter["uuid"]],
            "item_ids": items,
        },
        headers=h,
    ).json()["jobs"]
    job_rater = next(j for j in jobs if j["annotator_id"] == ann_rater["uuid"])
    job_commenter = next(j for j in jobs if j["annotator_id"] == ann_commenter["uuid"])

    # Per-evaluator annotation by `ann_rater` on item_a.
    assert (
        client.post(
            f"/public/annotation-jobs/{job_rater['public_token']}/annotations",
            json={
                "item_id": item_a,
                "annotations": [{"evaluator_id": llm_ev["uuid"], "value": {"value": True}}],
            },
        ).status_code
        == 200
    )

    # Comment by `ann_rater` on item_a, then overwrite to test latest-wins.
    for comment in ("first take", "final take"):
        assert (
            client.post(
                f"/public/annotation-jobs/{job_rater['public_token']}/annotations",
                json={
                    "item_id": item_a,
                    "annotations": [{"evaluator_id": None, "value": {"comment": comment}}],
                },
            ).status_code
            == 200
        )

    # Comment-only annotator on item_a and item_b.
    for it, comment in ((item_a, "from commenter"), (item_b, "on item b")):
        assert (
            client.post(
                f"/public/annotation-jobs/{job_commenter['public_token']}/annotations",
                json={
                    "item_id": it,
                    "annotations": [{"evaluator_id": None, "value": {"comment": comment}}],
                },
            ).status_code
            == 200
        )

    # Malformed comment shapes must be ignored, not crash the response. One
    # shape per item so the upsert keeps each row distinct (otherwise they
    # collapse onto a single (job, item, evaluator=NULL) slot and only the
    # final value persists, leaving the other guard branches uncovered).
    malformed_by_item = {
        item_empty: {"comment": ""},  # empty-string guard
        item_non_string: {"comment": None},  # non-string guard
        item_non_dict: None,  # non-dict guard
    }
    for malformed_item, bad_value in malformed_by_item.items():
        assert (
            client.post(
                f"/public/annotation-jobs/{job_rater['public_token']}/annotations",
                json={
                    "item_id": malformed_item,
                    "annotations": [{"evaluator_id": None, "value": bad_value}],
                },
            ).status_code
            == 200
        )

    # ---- Full summary ----------------------------------------------------
    body = client.get(f"/annotation-tasks/{task_uuid}/summary", headers=h).json()

    # Annotator union includes the comment-only annotator.
    union_uuids = {a["uuid"] for a in body["annotators"]}
    assert ann_rater["uuid"] in union_uuids
    assert ann_commenter["uuid"] in union_uuids

    # item_comments shape: sparse, latest-wins, only valid string comments.
    item_comments = body["item_comments"]
    assert item_comments[item_a][ann_rater["uuid"]] == "final take"
    assert item_comments[item_a][ann_commenter["uuid"]] == "from commenter"
    assert item_comments[item_b] == {ann_commenter["uuid"]: "on item b"}
    # Each malformed shape exercises a different guard branch in the reader
    # and must produce an empty cell for that item (the key simply absent).
    for malformed_item in (item_empty, item_non_string, item_non_dict):
        assert (
            malformed_item not in item_comments
        ), f"malformed shape on {malformed_item!r} leaked into item_comments"

    # ---- Filtered by item_id ----------------------------------------------
    filtered = client.get(
        f"/annotation-tasks/{task_uuid}/summary",
        params={"item_id": item_a},
        headers=h,
    ).json()
    # Only the filtered item appears in item_comments.
    assert set(filtered["item_comments"].keys()) == {item_a}
    # But annotators[] still reflects the task-wide union (per docstring).
    assert {a["uuid"] for a in filtered["annotators"]} >= {
        ann_rater["uuid"],
        ann_commenter["uuid"],
    }


def test_summary_drops_comments_from_soft_deleted_annotator(client):
    """`get_annotators_by_uuids` filters soft-deleted annotators, so any
    `item_comments` entry keyed by a deleted UUID would have no matching
    name in `annotators[]`. Two items pin both branches of the survival
    filter: `item_shared` (both annotators comment) keeps the deleted
    annotator out but leaves the item — exercising the "cells still
    survive" branch — and `item_doomed_only` (only the deleted annotator
    commented) disappears entirely, exercising the "no cells survive"
    branch where the item gets dropped from the response."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": llm_item_payload("shared")},
                {"payload": llm_item_payload("doomed-only")},
            ]
        },
        headers=h,
    ).json()["item_ids"]
    item_shared, item_doomed_only = item_ids
    kept = client.post("/annotators", json={"name": "kept"}, headers=h).json()
    doomed = client.post("/annotators", json={"name": "doomed"}, headers=h).json()
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [kept["uuid"], doomed["uuid"]],
            "item_ids": item_ids,
        },
        headers=h,
    ).json()["jobs"]
    job_kept = next(j for j in jobs if j["annotator_id"] == kept["uuid"])
    job_doomed = next(j for j in jobs if j["annotator_id"] == doomed["uuid"])

    # Shared item: both annotators comment.
    for job in (job_kept, job_doomed):
        assert (
            client.post(
                f"/public/annotation-jobs/{job['public_token']}/annotations",
                json={
                    "item_id": item_shared,
                    "annotations": [{"evaluator_id": None, "value": {"comment": f"shared-from-{job['annotator_id']}"}}],
                },
            ).status_code
            == 200
        )

    # Doomed-only item: only the about-to-be-deleted annotator comments.
    assert (
        client.post(
            f"/public/annotation-jobs/{job_doomed['public_token']}/annotations",
            json={
                "item_id": item_doomed_only,
                "annotations": [{"evaluator_id": None, "value": {"comment": "doomed-only"}}],
            },
        ).status_code
        == 200
    )

    # Soft-delete the annotator.
    assert client.delete(f"/annotators/{doomed['uuid']}", headers=h).status_code == 200

    body = client.get(f"/annotation-tasks/{task_uuid}/summary", headers=h).json()
    annotator_uuids = {a["uuid"] for a in body["annotators"]}
    assert doomed["uuid"] not in annotator_uuids
    assert kept["uuid"] in annotator_uuids
    # Shared item survives with only the kept annotator's comment.
    assert body["item_comments"][item_shared] == {
        kept["uuid"]: f"shared-from-{kept['uuid']}"
    }
    # Doomed-only item drops from item_comments entirely — no orphan key.
    assert item_doomed_only not in body["item_comments"]


def _post_answers(client, job, evaluator_uuid, item_to_value):
    for item_uuid, value in item_to_value.items():
        assert (
            client.post(
                f"/public/annotation-jobs/{job['public_token']}/annotations",
                json={
                    "item_id": item_uuid,
                    "annotations": [{"evaluator_id": evaluator_uuid, "value": {"value": value}}],
                },
            ).status_code
            == 200
        )


def _evaluator_with_scale(client, h, output_type, scale):
    return client.post(
        "/evaluators",
        json={
            "name": f"{output_type}-{uuid.uuid4().hex[:6]}",
            "evaluator_type": "llm",
            "output_type": output_type,
            "version": {
                "judge_model": "openai/gpt-4",
                "system_prompt": "Judge it",
                "output_config": {"scale": scale},
            },
        },
        headers=h,
    ).json()


_PASS_FAIL_SCALE = [{"value": True, "name": "Pass"}, {"value": False, "name": "Fail"}]
_ONE_TO_FIVE_SCALE = [{"value": value, "name": str(value)} for value in range(1, 6)]


def _store_judge_scores(user_uuid, task_uuid, scores):
    """Store a finished evaluator-run job on `task_uuid` with one completed
    judge score per `(item_id, evaluator_id, evaluator_version_id, value)`,
    without running calibrate. Returns the job's ID."""
    import db as db_mod
    from annotation_eval_runner import ANNOTATION_EVAL_JOB_TYPE

    job_id = db_mod.create_job(
        job_type=ANNOTATION_EVAL_JOB_TYPE,
        org_uuid=db_mod.get_personal_org_for_user(user_uuid)["uuid"],
        user_id=user_uuid,
        status="done",
        details={"task_id": task_uuid},
    )
    db_mod.create_evaluator_runs([
        {
            "job_id": job_id,
            "item_id": item_id,
            "evaluator_id": evaluator_id,
            "evaluator_version_id": evaluator_version_id,
            "status": "completed",
            "value": value,
        }
        for item_id, evaluator_id, evaluator_version_id, value in scores
    ])
    return job_id


def test_deleted_annotator_stops_counting_in_agreement(client):
    import db as db_mod

    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={"name": f"t-{uuid.uuid4().hex[:6]}", "type": "llm", "evaluator_ids": [llm_ev["uuid"]]},
        headers=h,
    ).json()["uuid"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("one")}, {"payload": llm_item_payload("two")}]},
        headers=h,
    ).json()["item_ids"]
    kept = client.post("/annotators", json={"name": "kept"}, headers=h).json()
    doomed = client.post("/annotators", json={"name": "doomed"}, headers=h).json()
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [kept["uuid"], doomed["uuid"]], "item_ids": item_ids},
        headers=h,
    ).json()["jobs"]
    job_kept = next(j for j in jobs if j["annotator_id"] == kept["uuid"])
    job_doomed = next(j for j in jobs if j["annotator_id"] == doomed["uuid"])
    _post_answers(client, job_kept, llm_ev["uuid"], {item_ids[0]: True, item_ids[1]: True})
    _post_answers(client, job_doomed, llm_ev["uuid"], {item_ids[0]: True, item_ids[1]: False})

    def task_list_row():
        rows = client.get("/annotation-tasks", headers=h).json()["items"]
        return next(t for t in rows if t["uuid"] == task_uuid)

    def kept_in_annotator_list():
        rows = client.get("/annotators", headers=h).json()
        return next(a for a in rows if a["uuid"] == kept["uuid"])

    task_agreement = client.get(f"/annotation-tasks/{task_uuid}/agreement", headers=h).json()
    assert task_agreement["human_human"]["current"] == 0.5
    workspace_trend = client.get("/annotation-agreement", headers=h).json()
    assert workspace_trend["human_human"]["current"] == 0.5
    assert task_list_row()["has_agreement"] is True
    assert client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()["has_agreement"] is True
    assert kept_in_annotator_list()["current_agreement"] == 0.5

    assert client.delete(f"/annotators/{doomed['uuid']}", headers=h).status_code == 200

    task_agreement = client.get(f"/annotation-tasks/{task_uuid}/agreement", headers=h).json()
    assert task_agreement["human_human"]["current"] is None
    workspace_trend = client.get("/annotation-agreement", headers=h).json()
    assert workspace_trend["human_human"]["current"] is None
    assert task_list_row()["has_agreement"] is False
    assert client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()["has_agreement"] is False
    assert kept_in_annotator_list()["current_agreement"] is None
    item_annotations = client.get(
        f"/annotation-tasks/{task_uuid}/items/{item_ids[1]}/annotations", headers=h
    ).json()
    assert {a["annotator_id"] for a in item_annotations} == {kept["uuid"]}
    run_detail_annotations = db_mod.get_annotations_for_slots(task_uuid, item_ids, [llm_ev["uuid"]])
    assert {a["annotator_id"] for a in run_detail_annotations} == {kept["uuid"]}
    kept_detail = client.get(f"/annotators/{kept['uuid']}", headers=h).json()
    assert kept_detail["stats"]["current_agreement"] is None
    assert client.get(f"/annotators/{doomed['uuid']}", headers=h).status_code == 404


def test_workspace_trend_lists_evaluators_that_were_only_labelled(client):
    """Evaluator A has judge scores and labels, B and C only labels. B is
    listed after A with no judge numbers but its annotators' agreement. C is
    left out once deleted."""

    auth = _signup(client)
    h = auth["headers"]
    judged, labelled_only, deleted = (
        _evaluator_with_scale(client, h, "binary", _PASS_FAIL_SCALE) for _ in range(3)
    )
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [judged["uuid"], labelled_only["uuid"], deleted["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload(f"i{index}")} for index in range(2)]},
        headers=h,
    ).json()["item_ids"]
    annotator_ids = [
        client.post("/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h).json()["uuid"]
        for _ in range(2)
    ]
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": annotator_ids, "item_ids": item_ids},
        headers=h,
    ).json()["jobs"]
    job_of = {job["annotator_id"]: job for job in jobs}
    for annotator_id, answers_per_item in zip(annotator_ids, ((True, True), (True, False))):
        for item_id, answer in zip(item_ids, answers_per_item):
            assert client.post(
                f"/public/annotation-jobs/{job_of[annotator_id]['public_token']}/annotations",
                json={
                    "item_id": item_id,
                    "annotations": [
                        {"evaluator_id": evaluator["uuid"], "value": {"value": answer}}
                        for evaluator in (judged, labelled_only, deleted)
                    ],
                },
            ).status_code == 200
    _store_judge_scores(
        auth["user_uuid"],
        task_uuid,
        [(item_id, judged["uuid"], judged["version_uuid"], {"value": True}) for item_id in item_ids],
    )
    assert client.delete(f"/evaluators/{deleted['uuid']}", headers=h).status_code == 200

    for params in ({}, {"task_id": task_uuid}):
        trend = client.get("/annotation-agreement", params=params, headers=h).json()
        assert [row["evaluator_id"] for row in trend["evaluators"]] == [
            judged["uuid"], labelled_only["uuid"]
        ]
        labelled_only_row = trend["evaluators"][1]
        assert {
            key: labelled_only_row[key]
            for key in ("current", "pair_count", "kappa", "kappa_type", "kappa_blank_reason", "chance_agreement")
        } == {
            "current": None, "pair_count": 0, "kappa": None, "kappa_type": None,
            "kappa_blank_reason": None, "chance_agreement": None,
        }
        # Annotators agree on the first item only. One said true twice and the
        # other true then false: chance 1 * 0.5, so kappa 0.
        assert labelled_only_row["inter_annotator"] == {
            "current": 0.5, "pair_count": 2, "kappa": 0.0, "kappa_type": "cohen",
            "kappa_blank_reason": None, "chance_agreement": 0.5,
        }
        # Only the judged evaluator adds pairs: true against true, true on the
        # first item, and true against true, false on the second.
        assert trend["evaluators_with_humans"] == {"current": 0.75, "pair_count": 4}


def test_summary_comment_cleared_in_newer_job_wipes_older(client):
    """When the same annotator has multiple jobs on the same task (e.g. admin
    re-assigns items in a fresh batch), the (job_id, item_id, evaluator=NULL)
    unique key keeps each job's row separate. A cleared/invalid comment in
    the *newer* job must erase the older job's valid comment from
    item_comments — otherwise the UI would show stale text after a clear.

    Uses two items so both reader branches are exercised:
      - `item_solo`: only the clearing annotator commented → item drops
        from the response when their last cell is wiped.
      - `item_pair`: a second annotator also has a comment that survives
        → item stays in the response with the survivor's cell intact."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": llm_item_payload("solo")},
                {"payload": llm_item_payload("pair")},
            ]
        },
        headers=h,
    ).json()["item_ids"]
    item_solo, item_pair = items
    clearer = client.post("/annotators", json={"name": "clearer"}, headers=h).json()
    survivor = client.post("/annotators", json={"name": "survivor"}, headers=h).json()

    # Two jobs for the clearing annotator (multi-job-per-annotator-per-task).
    clearer_job_old = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [clearer["uuid"]], "item_ids": items},
        headers=h,
    ).json()["jobs"][0]
    clearer_job_new = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [clearer["uuid"]], "item_ids": items},
        headers=h,
    ).json()["jobs"][0]
    # Survivor sits on a single job, comments on item_pair only.
    survivor_job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [survivor["uuid"]], "item_ids": [item_pair]},
        headers=h,
    ).json()["jobs"][0]
    assert clearer_job_old["uuid"] != clearer_job_new["uuid"]

    # Older job: valid comments on both items.
    for it in items:
        assert (
            client.post(
                f"/public/annotation-jobs/{clearer_job_old['public_token']}/annotations",
                json={
                    "item_id": it,
                    "annotations": [{"evaluator_id": None, "value": {"comment": "old comment"}}],
                },
            ).status_code
            == 200
        )
    # Newer job: clearer wipes their comment on both items.
    for it in items:
        assert (
            client.post(
                f"/public/annotation-jobs/{clearer_job_new['public_token']}/annotations",
                json={
                    "item_id": it,
                    "annotations": [{"evaluator_id": None, "value": {"comment": ""}}],
                },
            ).status_code
            == 200
        )
    # Survivor leaves a real comment on item_pair.
    assert (
        client.post(
            f"/public/annotation-jobs/{survivor_job['public_token']}/annotations",
            json={
                "item_id": item_pair,
                "annotations": [{"evaluator_id": None, "value": {"comment": "survivor here"}}],
            },
        ).status_code
        == 200
    )

    body = client.get(f"/annotation-tasks/{task_uuid}/summary", headers=h).json()
    # item_solo had only the clearer's comment, now wiped — item drops.
    assert item_solo not in body["item_comments"]
    # item_pair: clearer's cell wiped, survivor's cell intact.
    assert body["item_comments"][item_pair] == {survivor["uuid"]: "survivor here"}
    # Clearer should not appear under item_pair even though they had an
    # older entry there — exercises the "pop one cell, keep the rest" path.
    assert clearer["uuid"] not in body["item_comments"][item_pair]


def test_evaluator_runs_endpoints(client, monkeypatch):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    # No items → 400
    no_items = client.post(
        f"/annotation-tasks/{task_uuid}/evaluator-runs",
        json={"evaluators": [{"evaluator_id": llm_ev["uuid"]}]},
        headers=h,
    )
    assert no_items.status_code == 400

    # Add items
    client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    )

    # Empty evaluators
    empty = client.post(
        f"/annotation-tasks/{task_uuid}/evaluator-runs",
        json={"evaluators": []},
        headers=h,
    )
    assert empty.status_code == 400

    # Empty item_ids (but provided)
    empty_items = client.post(
        f"/annotation-tasks/{task_uuid}/evaluator-runs",
        json={
            "evaluators": [{"evaluator_id": llm_ev["uuid"]}],
            "item_ids": [],
        },
        headers=h,
    )
    assert empty_items.status_code == 400

    # Invalid item id
    bad_items = client.post(
        f"/annotation-tasks/{task_uuid}/evaluator-runs",
        json={
            "evaluators": [{"evaluator_id": llm_ev["uuid"]}],
            "item_ids": ["00000000-0000-4000-8000-000000000001"],
        },
        headers=h,
    )
    assert bad_items.status_code == 400

    # List evaluator runs (empty)
    listing = client.get(f"/annotation-tasks/{task_uuid}/evaluator-runs", headers=h)
    assert listing.status_code == 200
    # Missing task
    assert (
        client.get("/annotation-tasks/missing/evaluator-runs", headers=h).status_code
        == 404
    )

    # Get unknown evaluator-run job
    missing = client.get(
        f"/annotation-tasks/{task_uuid}/evaluator-runs/missing", headers=h
    )
    assert missing.status_code == 404

    # Delete unknown evaluator-run job
    assert (
        client.delete(
            f"/annotation-tasks/{task_uuid}/evaluator-runs/missing", headers=h
        ).status_code
        == 404
    )

    # Visibility on missing
    assert (
        client.patch(
            f"/annotation-tasks/{task_uuid}/evaluator-runs/missing/visibility",
            json={"is_public": True},
            headers=h,
        ).status_code
        == 404
    )


def test_annotation_eval_llm_general_run_launches(client):
    """An `llm-general` task reaches the `calibrate general` dataset builder and queues a run."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm-general",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    assert _add_items(
        client, h, task_uuid, [{"payload": {"name": "i1", "input": "sum this", "output": "a sum"}}]
    ).status_code == 200
    with patch("routers.annotation_tasks.can_start_job", return_value=False):
        resp = client.post(
            f"/annotation-tasks/{task_uuid}/evaluator-runs",
            json={"evaluators": [{"evaluator_id": llm_ev["uuid"]}], "select_all": True},
            headers=h,
        )
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "queued"


def test_annotation_eval_supported_task_types_match_creatable():
    """Every creatable annotation task type has a wired evaluator-run path.
    (A tool-call row is paired with its evaluators per row — see the runner's
    `evaluators_fitting_row` — but that is not a task type.)"""
    import db as db_mod
    from annotation_eval_runner import SUPPORTED_EVAL_TASK_TYPES

    assert set(db_mod.ANNOTATION_TASK_TYPES) == set(SUPPORTED_EVAL_TASK_TYPES)


def test_annotation_task_summary_pagination(client):
    """Pagination at item level: rows page, evaluators/annotators block + total stay
    task-wide so column headers don't shift between pages."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    # Seed 5 items
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload(f"item-{i}")} for i in range(5)]},
        headers=h,
    ).json()["item_ids"]
    assert len(item_ids) == 5

    # Page 1 of 2
    p1 = client.get(
        f"/annotation-tasks/{task_uuid}/summary?limit=2&offset=0", headers=h
    )
    assert p1.status_code == 200
    body1 = p1.json()
    assert body1["pagination"] == {"total": 5, "limit": 2, "offset": 0}
    # 1 evaluator × 2 items × 1 version slot = 2 rows
    assert len(body1["rows"]) == 2
    p1_items = {r["item_id"] for r in body1["rows"]}
    assert len(p1_items) == 2

    # Page 2
    p2 = client.get(
        f"/annotation-tasks/{task_uuid}/summary?limit=2&offset=2", headers=h
    ).json()
    assert p2["pagination"]["offset"] == 2
    p2_items = {r["item_id"] for r in p2["rows"]}
    assert p1_items.isdisjoint(p2_items)

    # Top-level evaluators[] block stable across pages (column headers don't shift)
    assert [e["uuid"] for e in body1["evaluators"]] == [
        e["uuid"] for e in p2["evaluators"]
    ]

    # Out-of-range offset → empty rows but total still correct
    empty = client.get(
        f"/annotation-tasks/{task_uuid}/summary?limit=2&offset=10", headers=h
    ).json()
    assert empty["pagination"]["total"] == 5
    assert empty["rows"] == []

    # item_id filter narrows total to 1; pagination semantics preserved
    one = client.get(
        f"/annotation-tasks/{task_uuid}/summary?item_id={item_ids[0]}", headers=h
    ).json()
    assert one["pagination"]["total"] == 1

    # Bad pagination params → 422
    assert (
        client.get(
            f"/annotation-tasks/{task_uuid}/summary?limit=0", headers=h
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"/annotation-tasks/{task_uuid}/summary?offset=-1", headers=h
        ).status_code
        == 422
    )


def test_annotation_task_summary_search(client):
    """`?q=` does case-insensitive substring search on payload.name, narrows
    scope (total + run_count + annotators), and composes with pagination."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    payloads = [
        llm_item_payload("alpha-one"),
        llm_item_payload("alpha-two"),
        llm_item_payload("beta-one"),
        llm_item_payload("Gamma-Three"),
    ]
    client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": p} for p in payloads]},
        headers=h,
    )

    # Substring match — 2 alphas
    r = client.get(
        f"/annotation-tasks/{task_uuid}/summary?q=alpha", headers=h
    ).json()
    assert r["pagination"]["total"] == 2
    names = {row["payload"]["name"] for row in r["rows"]}
    assert names == {"alpha-one", "alpha-two"}

    # Case-insensitive
    r_upper = client.get(
        f"/annotation-tasks/{task_uuid}/summary?q=GAMMA", headers=h
    ).json()
    assert r_upper["pagination"]["total"] == 1
    assert r_upper["rows"][0]["payload"]["name"] == "Gamma-Three"

    # Composes with pagination — page through search results
    page1 = client.get(
        f"/annotation-tasks/{task_uuid}/summary?q=alpha&limit=1&offset=0",
        headers=h,
    ).json()
    page2 = client.get(
        f"/annotation-tasks/{task_uuid}/summary?q=alpha&limit=1&offset=1",
        headers=h,
    ).json()
    assert page1["pagination"]["total"] == 2 and page2["pagination"]["total"] == 2
    assert len(page1["rows"]) == 1 and len(page2["rows"]) == 1
    assert page1["rows"][0]["item_id"] != page2["rows"][0]["item_id"]

    # No matches → empty rows, total 0, but evaluators block still present
    none = client.get(
        f"/annotation-tasks/{task_uuid}/summary?q=zzzzz", headers=h
    ).json()
    assert none["pagination"]["total"] == 0
    assert none["rows"] == []
    assert len(none["evaluators"]) == 1  # column headers stable

    # Empty / whitespace-only q is a no-op (returns full task)
    blank = client.get(
        f"/annotation-tasks/{task_uuid}/summary?q=%20%20", headers=h
    ).json()
    assert blank["pagination"]["total"] == 4


def test_annotation_task_summary_sort(client):
    """`?sort_by=updated_at&order=asc|desc` orders items, applied before pagination
    so paging through a sorted list is stable. Tiebreaker is the autoincrement
    `id`, which preserves insertion order even when a whole batch lands in
    the same second."""
    import time

    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    # Bulk-add three items in ONE request. This is the realistic shape — the
    # FE uploads a batch via the items POST and all rows share a
    # second-resolution `created_at`. The sort must fall back to `id` (NOT
    # `uuid`) so insertion order is preserved.
    names = ["first", "second", "third"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload(n)} for n in names]},
        headers=h,
    ).json()["item_ids"]

    # Default sort (created_at desc, id desc tiebreak) — newest-inserted of
    # the batch comes first, in reverse insertion order across the whole
    # batch. This pins the bulk-add behavior that the previous `uuid`
    # tiebreaker silently broke.
    default = client.get(
        f"/annotation-tasks/{task_uuid}/summary", headers=h
    ).json()
    assert [r["payload"]["name"] for r in default["rows"]] == [
        "third",
        "second",
        "first",
    ]

    # Touch one item so its `updated_at` jumps past the others'. Sleep before
    # the PUT so the new timestamp is in a strictly later second than the
    # bulk-insert second — that lets us assert updated_at sort works
    # independently of the id-tiebreaker that protects bulk-insert order.
    time.sleep(1.05)
    client.put(
        f"/annotation-tasks/{task_uuid}/items",
        json={"updates": [{"uuid": item_ids[1], "payload": llm_item_payload("second-edited")}]},
        headers=h,
    )

    # updated_at desc — the edited row floats to the top.
    upd_desc = client.get(
        f"/annotation-tasks/{task_uuid}/summary?sort_by=updated_at&order=desc",
        headers=h,
    ).json()
    assert upd_desc["rows"][0]["payload"]["name"] == "second-edited"

    # updated_at asc — edited row sinks to the bottom.
    upd_asc = client.get(
        f"/annotation-tasks/{task_uuid}/summary?sort_by=updated_at&order=asc",
        headers=h,
    ).json()
    assert upd_asc["rows"][-1]["payload"]["name"] == "second-edited"

    # Sort composes with pagination — paging through sorted results yields the
    # same total order with no overlap and no gaps.
    p1 = client.get(
        f"/annotation-tasks/{task_uuid}/summary?sort_by=updated_at&order=asc&limit=2&offset=0",
        headers=h,
    ).json()
    p2 = client.get(
        f"/annotation-tasks/{task_uuid}/summary?sort_by=updated_at&order=asc&limit=2&offset=2",
        headers=h,
    ).json()
    paged_names = [r["payload"]["name"] for r in p1["rows"]] + [
        r["payload"]["name"] for r in p2["rows"]
    ]
    full_names = [r["payload"]["name"] for r in upd_asc["rows"]]
    assert paged_names == full_names

    # Bad sort_by → 422 (allowlist enforced by Literal)
    assert (
        client.get(
            f"/annotation-tasks/{task_uuid}/summary?sort_by=password", headers=h
        ).status_code
        == 422
    )
    # Bad order → 422
    assert (
        client.get(
            f"/annotation-tasks/{task_uuid}/summary?order=sideways", headers=h
        ).status_code
        == 422
    )


def test_summary_item_comments_scoped_to_page(client):
    """`item_comments` ships only entries for items on the current page (same
    set as `rows`). Off-page items' comments are not included, so the FE
    doesn't over-fetch. For CSV export, pass `?limit=<total>` to collect
    every page's comments in one request."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    # 4 items; we'll comment on every one so we can verify which ones the
    # page includes vs excludes.
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload(f"i{i}")} for i in range(4)]},
        headers=h,
    ).json()["item_ids"]

    ann = client.post("/annotators", json={"name": "a"}, headers=h).json()
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [ann["uuid"]], "item_ids": item_ids},
        headers=h,
    ).json()["jobs"]
    job_id = jobs[0]["uuid"]
    for it_id in item_ids:
        client.post(
            f"/public/annotation-jobs/{jobs[0]['public_token']}/annotations",
            json={
                "item_id": it_id,
                "annotations": [{"evaluator_id": None, "value": {"comment": f"note for {it_id}"}}],
            },
        )

    # Page 1: 2 items, 2 comments (only for paged items).
    p1 = client.get(
        f"/annotation-tasks/{task_uuid}/summary?limit=2&offset=0", headers=h
    ).json()
    assert p1["pagination"]["total"] == 4
    p1_row_items = {r["item_id"] for r in p1["rows"]}
    assert len(p1_row_items) == 2
    assert set(p1["item_comments"].keys()) == p1_row_items

    # Page 2: the other 2 items, disjoint from page 1's comments.
    p2 = client.get(
        f"/annotation-tasks/{task_uuid}/summary?limit=2&offset=2", headers=h
    ).json()
    p2_row_items = {r["item_id"] for r in p2["rows"]}
    assert set(p2["item_comments"].keys()) == p2_row_items
    assert p1_row_items.isdisjoint(p2_row_items)

    # Export path: one request with limit=total gets every comment.
    full = client.get(
        f"/annotation-tasks/{task_uuid}/summary?limit=1000", headers=h
    ).json()
    assert set(full["item_comments"].keys()) == set(item_ids)


# ---------------------------------------------------------------------------
# Summary: disagreement filter + compact projection
# ---------------------------------------------------------------------------


def _seed_summary_with_agreement(client, h, user_uuid, n_extra_agree=0):
    """Seed a task with a binary LLM evaluator, two items, one annotator with a
    comment + per-evaluator annotations, and evaluator runs so that one item's
    evaluator value AGREES with the human (agreement 1.0) and the other
    DISAGREES (agreement 0.0). `n_extra_agree` adds that many further AGREEING
    items (used to push the disagreeing item onto a later page). Returns
    (task_uuid, item_agree, item_disagree, extra_agree_ids)."""

    llm_ev = _llm_evaluator(client, h)
    live_version_id = llm_ev["live_version_id"]
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    created = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": llm_item_payload("agree"), "metadata": [{"key": "source", "value": "prod"}]},
                {"payload": llm_item_payload("disagree")},
                *[
                    {"payload": llm_item_payload(f"agree-extra-{i}")}
                    for i in range(n_extra_agree)
                ],
            ]
        },
        headers=h,
    ).json()["item_ids"]
    item_agree, item_disagree = created[0], created[1]
    extra_agree_ids = created[2:]
    agree_ids = [item_agree, *extra_agree_ids]

    annotator = client.post("/annotators", json={"name": "rater"}, headers=h).json()
    job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator["uuid"]],
            "item_ids": created,
        },
        headers=h,
    ).json()["jobs"][0]

    # Human labels True on every item, each with reasoning text.
    for it in created:
        assert (
            client.post(
                f"/public/annotation-jobs/{job['public_token']}/annotations",
                json={
                    "item_id": it,
                    "annotations": [{"evaluator_id": llm_ev["uuid"], "value": {"value": True, "reasoning": "human take"}}],
                },
            ).status_code
            == 200
        )
    # A free-text comment so `item_comments` is populated (compact nulls it).
    assert (
        client.post(
            f"/public/annotation-jobs/{job['public_token']}/annotations",
            json={
                "item_id": item_agree,
                "annotations": [{"evaluator_id": None, "value": {"comment": "looks good"}}],
            },
        ).status_code
        == 200
    )

    # Evaluator runs: match the human (True==True → 1.0) on every agreeing item,
    # disagree (False!=True → 0.0) on item_disagree. Seeded directly to avoid
    # spawning calibrate.
    _store_judge_scores(
        user_uuid,
        task_uuid,
        [
            *[
                (item_id, llm_ev["uuid"], live_version_id, {"value": True, "reasoning": "eval agree"})
                for item_id in agree_ids
            ],
            (item_disagree, llm_ev["uuid"], live_version_id, {"value": False, "reasoning": "eval disagree"}),
        ],
    )
    return task_uuid, item_agree, item_disagree, extra_agree_ids


def test_summary_default_unchanged_by_new_params(client):
    """Omitting `compact`/`disagreement_only` yields the full, unfiltered shape:
    both agreeing and disagreeing rows, with payloads, reasoning, rubric bodies
    and item_comments all present (not nulled)."""
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_agree, item_disagree, _ = _seed_summary_with_agreement(client, h, auth["user_uuid"])

    body = client.get(
        f"/annotation-tasks/{task_uuid}/summary?live_only=true", headers=h
    ).json()
    rows_by_item = {r["item_id"]: r for r in body["rows"]}
    assert set(rows_by_item) == {item_agree, item_disagree}
    assert rows_by_item[item_agree]["evaluator_agreement"] == 1.0
    assert rows_by_item[item_disagree]["evaluator_agreement"] == 0.0
    # Heavy fields are present (the contrast with compact below).
    assert rows_by_item[item_agree]["payload"]["name"] == "agree"
    assert rows_by_item[item_agree]["metadata"] == [{"key": "source", "value": "prod"}]
    assert rows_by_item[item_disagree]["metadata"] == []
    assert rows_by_item[item_disagree]["evaluator_reasoning"] == "eval disagree"
    ann_cell = next(iter(rows_by_item[item_agree]["annotations"].values()))
    assert ann_cell["reasoning"] == "human take"
    assert body["evaluators"][0]["versions"][0]["output_config"] is not None
    assert body["item_comments"] != {} and body["item_comments"] is not None
    assert body["pagination"]["total"] == 2


def test_summary_compact_nulls_heavy_fields(client):
    """`?compact=true` nulls the payload-dominating fields (item payloads,
    evaluator/annotation reasoning, per-version rubric bodies, item_comments)
    while keeping the lightweight decision fields (values, agreement, ids)."""
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_agree, item_disagree, _ = _seed_summary_with_agreement(client, h, auth["user_uuid"])

    body = client.get(
        f"/annotation-tasks/{task_uuid}/summary?live_only=true&compact=true",
        headers=h,
    ).json()
    rows_by_item = {r["item_id"]: r for r in body["rows"]}
    assert set(rows_by_item) == {item_agree, item_disagree}
    for item_id, row in rows_by_item.items():
        # Heavy fields nulled but keys retained.
        assert row["payload"] is None
        assert row["evaluator_reasoning"] is None
        for cell in row["annotations"].values():
            if cell is not None:
                assert cell["reasoning"] is None
                assert "value" in cell  # value kept
        # Lightweight decision fields survive.
        assert row["item_id"] == item_id
        assert "evaluator_value" in row
    assert rows_by_item[item_agree]["evaluator_agreement"] == 1.0
    assert rows_by_item[item_disagree]["evaluator_agreement"] == 0.0
    # Evaluator version rubric body nulled; item_comments nulled entirely.
    assert body["evaluators"][0]["versions"][0]["output_config"] is None
    assert body["item_comments"] is None


def test_summary_disagreement_only_filters_rows(client):
    """`?disagreement_only=true` keeps only rows where the evaluator disagreed
    with at least one annotator (agreement present and < 1.0). The filter runs
    at the ITEM level, so `pagination.total` reflects the disagreeing items."""
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_agree, item_disagree, _ = _seed_summary_with_agreement(client, h, auth["user_uuid"])

    body = client.get(
        f"/annotation-tasks/{task_uuid}/summary?live_only=true&disagreement_only=true",
        headers=h,
    ).json()
    assert len(body["rows"]) == 1
    only = body["rows"][0]
    assert only["item_id"] == item_disagree
    assert only["evaluator_agreement"] is not None
    assert only["evaluator_agreement"] < 1.0
    # Total now counts the disagreeing ITEMS (1), not all in-scope items (2),
    # so a caller can page the full disagreeing set.
    assert body["pagination"]["total"] == 1

    # Sanity: without the flag both rows come back.
    full = client.get(
        f"/annotation-tasks/{task_uuid}/summary?live_only=true", headers=h
    ).json()
    assert len(full["rows"]) == 2


def test_summary_disagreement_only_survives_pagination(client):
    """Regression: the disagreement filter must run BEFORE pagination, so a
    disagreement sitting on a later page is not silently dropped. Here 4
    agreeing items sort ahead of the single disagreeing one; with `limit=1` the
    old row-level filter would have returned an empty first page and hidden the
    disagreement."""
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_agree, item_disagree, extra = _seed_summary_with_agreement(
        client, h, auth["user_uuid"], n_extra_agree=4
    )

    body = client.get(
        f"/annotation-tasks/{task_uuid}/summary"
        "?live_only=true&disagreement_only=true&limit=1&offset=0",
        headers=h,
    ).json()
    # Only one disagreeing item exists, and it lands on the first page despite
    # the four agreeing items that sort ahead of it without the filter.
    assert body["pagination"]["total"] == 1
    assert len(body["rows"]) == 1
    assert body["rows"][0]["item_id"] == item_disagree
    # The next page is empty — the disagreeing set is exhausted.
    page2 = client.get(
        f"/annotation-tasks/{task_uuid}/summary"
        "?live_only=true&disagreement_only=true&limit=1&offset=1",
        headers=h,
    ).json()
    assert page2["rows"] == []


def test_annotation_task_set_evaluators(client):
    """PUT /annotation-tasks/{uuid}/evaluators reconciles membership AND order
    in one call — linking, unlinking, and reordering."""
    auth = _signup(client)
    h = auth["headers"]
    llm_evs = [
        e
        for e in client.get("/evaluators", headers=h).json()["items"]
        if e.get("evaluator_type") == "llm"
    ]
    assert len(llm_evs) >= 3, "expected ≥3 seeded LLM evaluators"
    a, b, c = (llm_evs[0]["uuid"], llm_evs[1]["uuid"], llm_evs[2]["uuid"])

    task_uuid = client.post(
        "/annotation-tasks",
        json={"name": f"set-{uuid.uuid4().hex[:6]}", "type": "llm", "evaluator_ids": [a, b]},
        headers=h,
    ).json()["uuid"]

    # Reconcile to [c, b]: adds c, removes a, and c sorts first (order = list).
    r = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [c, b]},
        headers=h,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["evaluator_ids"] == [c, b]
    assert body["linked"] == [c]
    assert body["unlinked"] == [a]
    listed = client.get(f"/annotation-tasks/{task_uuid}/evaluators", headers=h).json()
    assert [e["uuid"] for e in listed] == [c, b]

    # Idempotent: same set again changes nothing.
    r2 = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [c, b]},
        headers=h,
    ).json()
    assert r2["linked"] == [] and r2["unlinked"] == []

    # Empty list unlinks all.
    r3 = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": []},
        headers=h,
    ).json()
    assert sorted(r3["unlinked"]) == sorted([c, b])
    assert client.get(f"/annotation-tasks/{task_uuid}/evaluators", headers=h).json() == []

    # Duplicates → 400.
    assert (
        client.put(
            f"/annotation-tasks/{task_uuid}/evaluators",
            json={"evaluator_ids": [a, a]},
            headers=h,
        ).status_code
        == 400
    )

    # Unknown evaluator id → 404, and nothing changes.
    assert (
        client.put(
            f"/annotation-tasks/{task_uuid}/evaluators",
            json={"evaluator_ids": [str(uuid.uuid4())]},
            headers=h,
        ).status_code
        == 404
    )

    # Other org → 403 (task uuid is in the path).
    other = _signup(client)
    assert (
        client.put(
            f"/annotation-tasks/{task_uuid}/evaluators",
            json={"evaluator_ids": [a]},
            headers=other["headers"],
        ).status_code
        == 403
    )


def test_annotation_task_set_evaluators_public_surface(client):
    """PUT (set) is Public API and accepts an API key. One-at-a-time POST is gone."""
    auth = _signup(client)
    h = auth["headers"]
    raw = client.post("/api-keys", json={"name": "ci"}, headers=h).json()["key"]
    ev = next(
        e
        for e in client.get("/evaluators", headers=h).json()["items"]
        if e.get("evaluator_type") == "llm"
    )["uuid"]
    task_uuid = client.post(
        "/annotation-tasks",
        json={"name": f"key-{uuid.uuid4().hex[:6]}", "type": "llm"},
        headers=h,
    ).json()["uuid"]

    r = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [ev]},
        headers={"X-API-Key": raw},
    )
    assert r.status_code == 200, r.text
    assert r.json()["evaluator_ids"] == [ev]

    gone = client.post(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_id": ev},
        headers=h,
    )
    assert gone.status_code == 405, gone.text


def _two_llm_evaluators(client, h):
    llm_evs = [
        e
        for e in client.get("/evaluators", headers=h).json()["items"]
        if e.get("evaluator_type") == "llm"
    ]
    assert len(llm_evs) >= 2, "expected >=2 seeded LLM evaluators"
    return llm_evs[0], llm_evs[1]


def test_optional_evaluator_flag_round_trips(client):
    """`optional_evaluator_ids` on PUT sets the flag, every read surface carries
    it, and the whole-set semantics reset an omitted ID back to required."""
    h = _signup(client)["headers"]
    ev_a, ev_b = _two_llm_evaluators(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"opt-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [ev_a["uuid"], ev_b["uuid"]],
        },
        headers=h,
    ).json()["uuid"]

    # Linking on create leaves everything required.
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert [e["is_optional"] for e in detail["evaluators"]] == [False, False]

    r = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={
            "evaluator_ids": [ev_a["uuid"], ev_b["uuid"]],
            "optional_evaluator_ids": [ev_b["uuid"]],
        },
        headers=h,
    )
    assert r.status_code == 200, r.text
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert {e["uuid"]: e["is_optional"] for e in detail["evaluators"]} == {
        ev_a["uuid"]: False,
        ev_b["uuid"]: True,
    }
    # The list endpoint reads through the batched query — same flag.
    listed = client.get("/annotation-tasks", headers=h).json()["items"]
    task_row = next(t for t in listed if t["uuid"] == task_uuid)
    assert {e["uuid"]: e["is_optional"] for e in task_row["evaluators"]} == {
        ev_a["uuid"]: False,
        ev_b["uuid"]: True,
    }

    # Omitting the field entirely leaves the flags alone.
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [ev_a["uuid"], ev_b["uuid"]]},
        headers=h,
    )
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert [e["is_optional"] for e in detail["evaluators"]] == [False, True]

    # An empty list means "none optional" — ev_b goes back to required.
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={
            "evaluator_ids": [ev_a["uuid"], ev_b["uuid"]],
            "optional_evaluator_ids": [],
        },
        headers=h,
    )
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert [e["is_optional"] for e in detail["evaluators"]] == [False, False]

    # An ID outside `evaluator_ids` is rejected before anything is written.
    bad = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={
            "evaluator_ids": [ev_a["uuid"]],
            "optional_evaluator_ids": [ev_b["uuid"]],
        },
        headers=h,
    )
    assert bad.status_code == 400
    assert [e["uuid"] for e in
            client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()["evaluators"]
            ] == [ev_a["uuid"], ev_b["uuid"]]


def test_relink_via_set_resets_optional_flag(client):
    """Unlinking then relinking via PUT resets `is_optional` rather than restoring it."""
    h = _signup(client)["headers"]
    ev_a, _ = _two_llm_evaluators(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={"name": f"link-{uuid.uuid4().hex[:6]}", "type": "llm"},
        headers=h,
    ).json()["uuid"]

    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={
            "evaluator_ids": [ev_a["uuid"]],
            "optional_evaluator_ids": [ev_a["uuid"]],
        },
        headers=h,
    )
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert detail["evaluators"][0]["is_optional"] is True

    client.delete(
        f"/annotation-tasks/{task_uuid}/evaluators/{ev_a['uuid']}", headers=h
    )
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [ev_a["uuid"]]},
        headers=h,
    )
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert detail["evaluators"][0]["is_optional"] is False


def test_labelling_job_completes_with_optional_evaluator_left_blank(client):
    """A job completes once every REQUIRED slot is filled; the optional
    evaluator may be left blank. The flag is frozen into the job snapshot."""
    h = _signup(client)["headers"]
    ev_a, ev_b = _two_llm_evaluators(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"job-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [ev_a["uuid"], ev_b["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={
            "evaluator_ids": [ev_a["uuid"], ev_b["uuid"]],
            "optional_evaluator_ids": [ev_b["uuid"]],
        },
        headers=h,
    )
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}, {"payload": llm_item_payload("i2")}]},
        headers=h,
    ).json()["item_ids"]
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers=h,
    ).json()["jobs"][0]
    token = job["public_token"]

    # The labelling form carries the snapshotted flag.
    form = client.get(f"/public/annotation-jobs/{token}").json()
    assert {e["uuid"]: e["is_optional"] for e in form["evaluators"]} == {
        ev_a["uuid"]: False,
        ev_b["uuid"]: True,
    }

    # Marking ev_b required again on the task must NOT reach the live job.
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={
            "evaluator_ids": [ev_a["uuid"], ev_b["uuid"]],
            "optional_evaluator_ids": [],
        },
        headers=h,
    )
    form = client.get(f"/public/annotation-jobs/{token}").json()
    assert {e["uuid"]: e["is_optional"] for e in form["evaluators"]} == {
        ev_a["uuid"]: False,
        ev_b["uuid"]: True,
    }

    # First item: only the required evaluator. One item still untouched.
    first = client.post(
        f"/public/annotation-jobs/{token}/annotations",
        json={
            "item_id": items[0],
            "annotations": [{"evaluator_id": ev_a["uuid"], "value": {"value": True}}],
        },
    )
    assert first.status_code == 200, first.text
    assert first.json()["status"] == "in_progress"

    # Second item: required slot filled, optional left blank → job completes.
    second = client.post(
        f"/public/annotation-jobs/{token}/annotations",
        json={
            "item_id": items[1],
            "annotations": [{"evaluator_id": ev_a["uuid"], "value": {"value": False}}],
        },
    )
    assert second.status_code == 200, second.text
    assert second.json()["status"] == "completed"


def test_all_optional_job_still_needs_every_item_touched(client):
    """With every evaluator optional, completion falls back to 'the annotator
    visited each item' rather than completing on the first save."""
    h = _signup(client)["headers"]
    ev_a, _ = _two_llm_evaluators(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"allopt-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [ev_a["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={
            "evaluator_ids": [ev_a["uuid"]],
            "optional_evaluator_ids": [ev_a["uuid"]],
        },
        headers=h,
    )
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}, {"payload": llm_item_payload("i2")}]},
        headers=h,
    ).json()["item_ids"]
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    token = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator["uuid"]], "item_ids": items},
        headers=h,
    ).json()["jobs"][0]["public_token"]

    first = client.post(
        f"/public/annotation-jobs/{token}/annotations",
        json={
            "item_id": items[0],
            "annotations": [{"evaluator_id": ev_a["uuid"], "value": {"value": True}}],
        },
    )
    assert first.json()["status"] == "in_progress"

    # A null judgement stores nothing, so the item is still unvisited.
    blank = client.post(
        f"/public/annotation-jobs/{token}/annotations",
        json={
            "item_id": items[1],
            "annotations": [{"evaluator_id": ev_a["uuid"], "value": None}],
        },
    )
    assert blank.json()["status"] == "in_progress"

    second = client.post(
        f"/public/annotation-jobs/{token}/annotations",
        json={
            "item_id": items[1],
            "annotations": [{"evaluator_id": ev_a["uuid"], "value": {"value": False}}],
        },
    )
    assert second.json()["status"] == "completed"


def _one_item_job_pair(client):
    h = _signup(client)["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"rm-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]
    ann_ids = [
        client.post(
            "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
        ).json()["uuid"]
        for _ in range(2)
    ]
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": ann_ids, "item_ids": items},
        headers=h,
    ).json()["jobs"]
    return h, llm_ev["uuid"], task_uuid, items[0], jobs


def test_public_null_value_removes_answer_and_reopens_job(client):
    import db as db_mod
    from annotation_metrics import agreement_and_kappa_between_annotators

    _, ev_id, task_uuid, item_id, (job_a, job_b) = _one_item_job_pair(client)
    url_a = f"/public/annotation-jobs/{job_a['public_token']}/annotations"

    def save(url, entries):
        r = client.post(url, json={"item_id": item_id, "annotations": entries})
        assert r.status_code == 200, r.text
        return r.json()

    first = save(
        url_a,
        [
            {"evaluator_id": ev_id, "value": {"value": True}},
            {"evaluator_id": None, "value": {"comment": "looks fine"}},
        ],
    )
    save(
        f"/public/annotation-jobs/{job_b['public_token']}/annotations",
        [{"evaluator_id": ev_id, "value": {"value": True}}],
    )
    assert first["status"] == "completed"
    assert db_mod.get_annotation_job(job_a["uuid"])["completed_at"] is not None
    assert agreement_and_kappa_between_annotators(db_mod.get_annotations_for_task(task_uuid))[0] == 1.0

    removed = save(
        url_a,
        [
            {"evaluator_id": ev_id, "value": None},
            {"evaluator_id": None, "value": None},
        ],
    )
    assert removed == {"saved": [], "count": 0, "status": "in_progress"}
    form = client.get(f"/public/annotation-jobs/{job_a['public_token']}").json()
    assert form["annotations"] == []
    stored = db_mod.get_annotation_job(job_a["uuid"])
    assert stored["status"] == "in_progress"
    assert stored["completed_at"] is None
    assert agreement_and_kappa_between_annotators(db_mod.get_annotations_for_task(task_uuid))[0] is None

    again = save(url_a, [{"evaluator_id": ev_id, "value": {"value": False}}])
    assert again["status"] == "completed"
    assert again["saved"] == [first["saved"][0]]
    form = client.get(f"/public/annotation-jobs/{job_a['public_token']}").json()
    assert [a["value"] for a in form["annotations"]] == [{"value": False}]
    stored = db_mod.get_annotation_job(job_a["uuid"])
    assert stored["status"] == "completed"
    assert stored["completed_at"] is not None
    assert agreement_and_kappa_between_annotators(db_mod.get_annotations_for_task(task_uuid))[0] == 0.0


def test_null_value_on_empty_slot_is_a_no_op(client):
    import db as db_mod

    h, ev_id, task_uuid, item_id, (job_a, _) = _one_item_job_pair(client)
    r = client.post(
        f"/public/annotation-jobs/{job_a['public_token']}/annotations",
        json={
            "item_id": item_id,
            "annotations": [
                {"evaluator_id": ev_id, "value": None},
                {"evaluator_id": None, "value": None},
            ],
        },
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"saved": [], "count": 0, "status": "pending"}
    assert db_mod.get_annotations_for_job(job_a["uuid"]) == []
    assert db_mod.get_annotation_job(job_a["uuid"])["status"] == "pending"


def test_job_form_settings_round_trip(client):
    """The form settings are stored per job and returned on the
    annotator's public labelling payload; defaults apply when omitted."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()

    def _create(extra):
        r = client.post(
            f"/annotation-tasks/{task_uuid}/jobs",
            json={
                "annotator_ids": [annotator["uuid"]],
                "item_ids": items,
                **extra,
            },
            headers=h,
        )
        assert r.status_code == 200, r.text
        return r.json()["jobs"][0]["public_token"]

    default_job = client.get(
        f"/public/annotation-jobs/{_create({})}"
    ).json()["job"]
    assert default_job["comments_enabled"] is True
    assert default_job["show_rating_scores"] is True
    assert default_job["reasoning_mode"] == "optional"

    token = _create({
            "comments_enabled": False,
            "show_rating_scores": False,
            "reasoning_mode": "required",
        })
    custom_job = client.get(f"/public/annotation-jobs/{token}").json()["job"]
    assert custom_job["comments_enabled"] is False
    assert custom_job["show_rating_scores"] is False
    assert custom_job["reasoning_mode"] == "required"

    # Unknown reasoning_mode is rejected at the schema layer.
    bad = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            "annotator_ids": [annotator["uuid"]],
            "item_ids": items,
            "reasoning_mode": "mandatory",
        },
        headers=h,
    )
    assert bad.status_code == 422


def _reasoning_task(client, h):
    """A task with two LLM evaluators, one item and one annotator."""
    ev_a, ev_b = [
        e["uuid"]
        for e in client.get("/evaluators", headers=h).json()["items"]
        if e.get("evaluator_type") == "llm"
    ][:2]
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [ev_a, ev_b],
        },
        headers=h,
    ).json()["uuid"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    body = {"annotator_ids": [annotator["uuid"]], "item_ids": item_ids}
    return task_uuid, ev_a, ev_b, body


def _reasoning_modes_on_job(client, token, route="/public/annotation-jobs/"):
    payload = client.get(f"{route}{token}").json()
    return {ev["uuid"]: ev["reasoning_mode"] for ev in payload["evaluators"]}


def test_evaluator_reasoning_modes_round_trip_with_job_fallback(client):
    """An evaluator named in the map reads back its own mode on both public
    routes, and one left out reads back the job's mode."""
    import db as db_mod

    h = _signup(client)["headers"]
    task_uuid, ev_a, ev_b, body = _reasoning_task(client, h)

    r = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            **body,
            "reasoning_mode": "required",
            "evaluator_reasoning_modes": {ev_a: "hidden"},
        },
        headers=h,
    )
    assert r.status_code == 200, r.text
    job = r.json()["jobs"][0]

    assert _reasoning_modes_on_job(client, job["public_token"]) == {
        ev_a: "hidden",
        ev_b: "required",
    }
    assert (
        client.get(f"/public/annotation-jobs/{job['public_token']}").json()["job"][
            "reasoning_mode"
        ]
        == "required"
    )

    # The pivot keeps NULL for the evaluator left out, so the fallback is a
    # read-time rule rather than a copied value.
    assert {
        ev["uuid"]: ev["reasoning_mode"]
        for ev in db_mod.get_evaluators_for_job(job["uuid"])
    } == {ev_a: "hidden", ev_b: None}

    view_token = uuid.uuid4().hex
    db_mod.update_annotation_job_visibility(job["uuid"], True, view_token)
    assert _reasoning_modes_on_job(
        client, view_token, route="/public/annotation-jobs/view/"
    ) == {ev_a: "hidden", ev_b: "required"}


def test_job_without_reasoning_map_uses_job_mode_for_every_evaluator(client):
    """An older job has NULL on every evaluator, so each reads the job's mode."""
    import db as db_mod

    h = _signup(client)["headers"]
    task_uuid, ev_a, ev_b, body = _reasoning_task(client, h)

    r = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={**body, "reasoning_mode": "hidden"},
        headers=h,
    )
    assert r.status_code == 200, r.text
    job = r.json()["jobs"][0]

    assert _reasoning_modes_on_job(client, job["public_token"]) == {
        ev_a: "hidden",
        ev_b: "hidden",
    }
    assert {
        ev["reasoning_mode"] for ev in db_mod.get_evaluators_for_job(job["uuid"])
    } == {None}


def test_evaluator_reasoning_modes_rejects_id_not_on_the_job(client):
    """An unlinked id, and a linked id outside `evaluator_ids`, both give a 400
    naming the id, and no job is created."""
    h = _signup(client)["headers"]
    task_uuid, ev_a, ev_b, body = _reasoning_task(client, h)
    unknown = str(uuid.uuid4())

    for extra, bad_id in (
        ({"evaluator_reasoning_modes": {unknown: "hidden"}}, unknown),
        (
            {
                "evaluator_ids": [ev_a],
                "evaluator_reasoning_modes": {ev_b: "hidden"},
            },
            ev_b,
        ),
    ):
        r = client.post(
            f"/annotation-tasks/{task_uuid}/jobs",
            json={**body, **extra},
            headers=h,
        )
        assert r.status_code == 400, r.text
        assert bad_id in r.json()["detail"]
        assert "evaluator_reasoning_modes" in r.json()["detail"]

    assert client.get(f"/annotation-tasks/{task_uuid}/jobs", headers=h).json() == []


def test_evaluator_reasoning_modes_rejects_unknown_mode(client):
    h = _signup(client)["headers"]
    task_uuid, ev_a, _, body = _reasoning_task(client, h)

    r = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={**body, "evaluator_reasoning_modes": {ev_a: "mandatory"}},
        headers=h,
    )
    assert r.status_code == 422
    assert client.get(f"/annotation-tasks/{task_uuid}/jobs", headers=h).json() == []


def test_evaluator_reasoning_modes_and_tool_call_evaluator(client):
    """The tool-call evaluator is on the job, and accepted in the map, when every
    linked evaluator is snapshotted. An `evaluator_ids` that leaves it out keeps
    it off the job, so naming it then is a 400."""
    h = _signup(client)["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = _llm_task(client, h, llm_ev)
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": _tool_call_payload("tc1")}]},
        headers=h,
    ).json()["item_ids"]
    tool_call_id = _tool_call_links(client, h, task_uuid)[0]["uuid"]
    annotator = client.post(
        "/annotators", json={"name": f"ann-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    body = {"annotator_ids": [annotator["uuid"]], "item_ids": item_ids}

    r = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={**body, "evaluator_reasoning_modes": {tool_call_id: "hidden"}},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert _reasoning_modes_on_job(client, r.json()["jobs"][0]["public_token"]) == {
        llm_ev["uuid"]: "optional",
        tool_call_id: "hidden",
    }

    r = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={
            **body,
            "evaluator_ids": [llm_ev["uuid"]],
            "evaluator_reasoning_modes": {tool_call_id: "hidden"},
        },
        headers=h,
    )
    assert r.status_code == 400, r.text
    assert tool_call_id in r.json()["detail"]


# ---------------------------------------------------------------------------
# Tool-call rows: automatic evaluator attach + completion rule
# ---------------------------------------------------------------------------


def _tool_call_payload(name):
    return llm_item_payload(
        name,
        chat_history=[{"role": "user", "content": "book it"}],
        agent_response="",
        tool_calls=[{"tool": "book", "arguments": {"id": 1}}],
    )


def _task_evaluators(client, h, task_uuid):
    return client.get(
        f"/annotation-tasks/{task_uuid}/evaluators", headers=h
    ).json()


def _tool_call_links(client, h, task_uuid):
    return [
        e
        for e in _task_evaluators(client, h, task_uuid)
        if e.get("evaluator_type") == "tool-call"
    ]


def _llm_task(client, h, llm_ev):
    return client.post(
        "/annotation-tasks",
        json={
            "name": f"tc-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [llm_ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]


def test_tool_call_row_links_tool_call_evaluator_once(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = _llm_task(client, h, llm_ev)

    first = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": _tool_call_payload("tc1")}]},
        headers=h,
    )
    assert first.status_code == 200
    links = _tool_call_links(client, h, task_uuid)
    assert len(links) == 1
    detail = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()
    assert [
        e["source_default_slug"]
        for e in detail["evaluators"]
        if e["evaluator_type"] == "tool-call"
    ] == ["default-tool-call-correctness"]
    order_after_first = [e["uuid"] for e in _task_evaluators(client, h, task_uuid)]

    # A later batch with another tool-call row neither duplicates the link
    # nor moves it to the end of the display order.
    second = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": _tool_call_payload("tc2")}]},
        headers=h,
    )
    assert second.status_code == 200
    assert len(_tool_call_links(client, h, task_uuid)) == 1
    assert [
        e["uuid"] for e in _task_evaluators(client, h, task_uuid)
    ] == order_after_first


def test_normal_rows_do_not_link_tool_call_evaluator(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = _llm_task(client, h, llm_ev)

    resp = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {"payload": llm_item_payload("n1")},
                {"payload": llm_item_payload("n2")},
            ]
        },
        headers=h,
    )
    assert resp.status_code == 200
    assert _tool_call_links(client, h, task_uuid) == []


def _custom_tool_call_evaluator(client, h):
    resp = client.post(
        "/evaluators",
        json={
            "name": f"tc-{uuid.uuid4().hex[:6]}",
            "evaluator_type": "tool-call",
            "version": {"judge_model": "openai/gpt-4.1", "system_prompt": "Right call?"},
        },
        headers=h,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["uuid"]


def _tool_call_link_slugs(client, h, task_uuid):
    return [
        e.get("source_default_slug") or e["uuid"]
        for e in _tool_call_links(client, h, task_uuid)
    ]


def _task_with_a_tool_call_item_and_custom_evaluator(client, h):
    llm_ev = _llm_evaluator(client, h)
    task_uuid = _llm_task(client, h, llm_ev)
    client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": _tool_call_payload("tc1")}]},
        headers=h,
    )
    custom = _custom_tool_call_evaluator(client, h)
    resp = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [llm_ev["uuid"], custom]},
        headers=h,
    )
    assert resp.status_code == 200
    assert _tool_call_link_slugs(client, h, task_uuid) == [custom]
    return task_uuid, llm_ev, custom


def test_deleting_the_last_tool_call_evaluator_puts_tool_call_correctness_back(client):
    h = _signup(client)["headers"]
    task_uuid, _llm_ev, custom = _task_with_a_tool_call_item_and_custom_evaluator(client, h)
    plain_task = _llm_task(client, h, _llm_ev)

    assert client.delete(f"/evaluators/{custom}", headers=h).status_code == 200

    assert _tool_call_link_slugs(client, h, task_uuid) == ["default-tool-call-correctness"]
    assert _tool_call_links(client, h, plain_task) == []


def test_retyping_the_last_tool_call_evaluator_puts_tool_call_correctness_back(client):
    h = _signup(client)["headers"]
    task_uuid, _llm_ev, custom = _task_with_a_tool_call_item_and_custom_evaluator(client, h)

    resp = client.put(f"/evaluators/{custom}", json={"evaluator_type": "llm"}, headers=h)
    assert resp.status_code == 200, resp.text

    assert _tool_call_link_slugs(client, h, task_uuid) == ["default-tool-call-correctness"]


def test_removing_every_tool_call_evaluator_from_a_task_keeps_one(client):
    h = _signup(client)["headers"]
    task_uuid, llm_ev, _custom = _task_with_a_tool_call_item_and_custom_evaluator(client, h)

    resp = client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [llm_ev["uuid"]]},
        headers=h,
    )
    assert resp.status_code == 200
    assert _tool_call_link_slugs(client, h, task_uuid) == ["default-tool-call-correctness"]
    body = resp.json()
    put_back = _tool_call_links(client, h, task_uuid)[0]["uuid"]
    assert put_back in body["evaluator_ids"]
    assert put_back in body["linked"]
    assert put_back not in body["unlinked"]
    assert _custom in body["unlinked"]


def test_unlinking_the_last_tool_call_evaluator_is_refused(client):
    h = _signup(client)["headers"]
    task_uuid, llm_ev, custom = _task_with_a_tool_call_item_and_custom_evaluator(client, h)

    resp = client.delete(f"/annotation-tasks/{task_uuid}/evaluators/{custom}", headers=h)
    assert resp.status_code == 400
    assert "need a tool call evaluator" in resp.json()["detail"]
    assert _tool_call_link_slugs(client, h, task_uuid) == [custom]

    # A reply evaluator can still be unlinked.
    resp = client.delete(
        f"/annotation-tasks/{task_uuid}/evaluators/{llm_ev['uuid']}", headers=h
    )
    assert resp.status_code == 200, resp.text


def _task_without_evaluators(client, h):
    return client.post(
        "/annotation-tasks",
        json={"name": f"tc-{uuid.uuid4().hex[:6]}", "type": "llm"},
        headers=h,
    ).json()["uuid"]


def test_tool_call_items_go_into_a_task_with_no_evaluator(client):
    h = _signup(client)["headers"]
    task_uuid = _task_without_evaluators(client, h)

    resp = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": _tool_call_payload("n1")}]},
        headers=h,
    )
    assert resp.status_code == 200, resp.text
    assert _tool_call_link_slugs(client, h, task_uuid) == ["default-tool-call-correctness"]


def test_reply_items_still_need_an_evaluator_on_the_task(client):
    h = _signup(client)["headers"]
    task_uuid = _task_without_evaluators(client, h)

    resp = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("n1")}]},
        headers=h,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Link at least one evaluator to this task before adding items"
    assert _tool_call_links(client, h, task_uuid) == []


def test_editing_an_item_into_a_tool_call_item_links_tool_call_correctness(client):
    h = _signup(client)["headers"]
    task_uuid = _llm_task(client, h, _llm_evaluator(client, h))
    item_uuid = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("n1")}]},
        headers=h,
    ).json()["item_ids"][0]
    assert _tool_call_links(client, h, task_uuid) == []

    resp = client.put(
        f"/annotation-tasks/{task_uuid}/items",
        json={"updates": [{"uuid": item_uuid, "payload": _tool_call_payload("n1")}]},
        headers=h,
    )
    assert resp.status_code == 200, resp.text
    assert _tool_call_link_slugs(client, h, task_uuid) == ["default-tool-call-correctness"]


def _job_status(client, h, task_uuid, job_uuid):
    detail = client.get(
        f"/annotation-tasks/{task_uuid}/jobs/{job_uuid}", headers=h
    ).json()
    return detail["status"]


def test_initial_annotations_complete_mixed_rows(client):
    """A mixed batch completes when each row carries the answer it shows: the
    tool-call row only the tool-call evaluator, the normal row only the LLM one."""
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _binary_llm_ev(client, h)
    task_uuid = _llm_task(client, h, llm_ev)
    annotator = client.post(
        "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()

    # First batch links the tool-call evaluator so its uuid is known.
    client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": _tool_call_payload("seed")}]},
        headers=h,
    )
    tool_call_ev = _tool_call_links(client, h, task_uuid)[0]

    resp = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("n1"),
                    "annotations": {llm_ev["uuid"]: {"value": True}},
                },
                {
                    "payload": _tool_call_payload("tc1"),
                    "annotations": {tool_call_ev["uuid"]: {"value": True}},
                },
            ],
            "annotator_id": annotator["uuid"],
        },
        headers=h,
    )
    assert resp.status_code == 200
    job_uuid = resp.json()["annotation_job_id"]
    assert _job_status(client, h, task_uuid, job_uuid) == "completed"


def test_initial_annotations_incomplete_without_tool_call_answer(client):
    auth = _signup(client)
    h = auth["headers"]
    llm_ev = _binary_llm_ev(client, h)
    task_uuid = _llm_task(client, h, llm_ev)
    annotator = client.post(
        "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()

    resp = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "items": [
                {
                    "payload": llm_item_payload("n1"),
                    "annotations": {llm_ev["uuid"]: {"value": True}},
                },
                {
                    "payload": _tool_call_payload("tc1"),
                    "annotations": {llm_ev["uuid"]: {"value": True}},
                },
            ],
            "annotator_id": annotator["uuid"],
        },
        headers=h,
    )
    assert resp.status_code == 200
    job_uuid = resp.json()["annotation_job_id"]
    assert _job_status(client, h, task_uuid, job_uuid) == "in_progress"


# ---------------------------------------------------------------------------
# Rating agreement uses the evaluator's rubric width
# ---------------------------------------------------------------------------


def test_rating_agreement_divides_by_the_rubric_width(client):
    """Two annotators one point apart on a 1-to-5 rubric agree 0.75, and an
    evaluator that said 5 agrees 0.625 with them. On the observed range of the
    values alone both numbers would be 0."""
    import db as db_mod

    auth = _signup(client)
    h = auth["headers"]
    ev = _evaluator_with_scale(client, h, "rating", _ONE_TO_FIVE_SCALE)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [ev["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    item_id = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"][0]

    for name, value in (("rater-a", 3), ("rater-b", 4)):
        annotator = client.post(
            "/annotators",
            json={"name": f"{name}-{uuid.uuid4().hex[:6]}"},
            headers=h,
        ).json()
        job = client.post(
            f"/annotation-tasks/{task_uuid}/jobs",
            json={"annotator_ids": [annotator["uuid"]], "item_ids": [item_id]},
            headers=h,
        ).json()["jobs"][0]
        assert (
            client.post(
                f"/public/annotation-jobs/{job['public_token']}/annotations",
                json={
                    "item_id": item_id,
                    "annotations": [
                        {"evaluator_id": ev["uuid"], "value": {"value": value}}
                    ],
                },
            ).status_code
            == 200
        )

    eval_job = _store_judge_scores(
        auth["user_uuid"], task_uuid, [(item_id, ev["uuid"], ev["version_uuid"], {"value": 5})]
    )

    # Summary rows: humans 3 vs 4 → 1 - 1/4; evaluator 5 vs 3 and 4 → mean of
    # 1 - 2/4 and 1 - 1/4.
    row = client.get(
        f"/annotation-tasks/{task_uuid}/summary?live_only=true", headers=h
    ).json()["rows"][0]
    assert row["human_agreement"] == 0.75
    assert row["evaluator_agreement"] == 0.625

    # Task-level rollup reads the same rubric through the live version.
    agreement = client.get(
        f"/annotation-tasks/{task_uuid}/agreement", headers=h
    ).json()
    assert agreement["human_human"]["current"] == 0.75
    assert agreement["evaluators"][0]["current"] == 0.625

    # Task detail's per-item block, and the annotator list and detail.
    item = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()["items"][0]
    assert item["agreement"]["human_human"]["agreement"] == 0.75
    assert item["agreement"]["evaluators"][0]["agreement"] == 0.625
    listed = client.get("/annotators", headers=h).json()
    assert {a["current_agreement"] for a in listed} == {0.75}
    detail = client.get(f"/annotators/{listed[0]['uuid']}", headers=h).json()
    assert detail["stats"]["current_agreement"] == 0.75

    # Workspace trend and the per-evaluator trend read it too.
    trend = client.get("/annotation-agreement", headers=h).json()
    assert trend["human_human"]["current"] == 0.75
    assert trend["evaluators"][0]["current"] == 0.625
    task_trend = client.get(
        "/annotation-agreement", params={"task_id": task_uuid}, headers=h
    ).json()
    assert task_trend["human_human"]["current"] == 0.75
    assert task_trend["evaluators"][0]["current"] == 0.625
    ev_trend = client.get(
        f"/annotation-agreement/evaluator/{ev['uuid']}/trend", headers=h
    ).json()
    assert ev_trend["overall"]["current"] == 0.625

    # The evaluator-run detail's human-agreement block, owner and shared view.
    run_detail = client.get(
        f"/annotation-tasks/{task_uuid}/evaluator-runs/{eval_job}", headers=h
    ).json()
    assert run_detail["human_agreement"]["evaluators"][0]["agreement"] == 0.625
    token = uuid.uuid4().hex
    db_mod.update_job_visibility(eval_job, True, token)
    public = client.get(f"/public/annotation-eval/{token}").json()
    assert public["human_agreement"]["evaluators"][0]["agreement"] == 0.625


def test_kappa_sits_beside_every_agreement_over_many_items(client):
    """Two annotators and a judge answer four items on a pass/fail evaluator
    and on a 1-to-5 rating evaluator. Items 0 and 3 were answered 40 days ago,
    so the evaluator trend's earlier points carry their own kappa."""
    import db as db_mod

    auth = _signup(client)
    h = auth["headers"]

    binary_evaluator = _evaluator_with_scale(client, h, "binary", _PASS_FAIL_SCALE)
    rating_evaluator = _evaluator_with_scale(client, h, "rating", _ONE_TO_FIVE_SCALE)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [binary_evaluator["uuid"], rating_evaluator["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload(f"i{index}")} for index in range(4)]},
        headers=h,
    ).json()["item_ids"]

    annotator_answers = {
        "rater-a": {binary_evaluator["uuid"]: (True, True, True, False), rating_evaluator["uuid"]: (3, 4, 2, 5)},
        "rater-b": {binary_evaluator["uuid"]: (True, True, False, False), rating_evaluator["uuid"]: (3, 5, 2, 4)},
    }
    judge_answers = {
        binary_evaluator["uuid"]: (True, True, False, False),
        rating_evaluator["uuid"]: (3, 4, 1, 5),
    }
    for name, evaluator_id_to_answers in annotator_answers.items():
        annotator = client.post(
            "/annotators", json={"name": f"{name}-{uuid.uuid4().hex[:6]}"}, headers=h
        ).json()
        job = client.post(
            f"/annotation-tasks/{task_uuid}/jobs",
            json={"annotator_ids": [annotator["uuid"]], "item_ids": item_ids},
            headers=h,
        ).json()["jobs"][0]
        for item_index, item_id in enumerate(item_ids):
            assert client.post(
                f"/public/annotation-jobs/{job['public_token']}/annotations",
                json={
                    "item_id": item_id,
                    "annotations": [
                        {"evaluator_id": evaluator_id, "value": {"value": answers[item_index]}}
                        for evaluator_id, answers in evaluator_id_to_answers.items()
                    ],
                },
            ).status_code == 200

    eval_job = _store_judge_scores(
        auth["user_uuid"],
        task_uuid,
        [
            (item_id, evaluator["uuid"], evaluator["version_uuid"], {"value": judge_answers[evaluator["uuid"]][item_index]})
            for evaluator in (binary_evaluator, rating_evaluator)
            for item_index, item_id in enumerate(item_ids)
        ],
    )
    earlier_item_ids = (item_ids[0], item_ids[3])
    with db_mod.get_db_connection() as conn:
        conn.execute(
            "UPDATE annotations SET created_at = datetime('now', '-40 days'), "
            "updated_at = datetime('now', '-40 days') WHERE item_id IN (?, ?)",
            earlier_item_ids,
        )
        conn.execute(
            "UPDATE evaluator_runs SET created_at = datetime('now', '-40 days'), "
            "completed_at = datetime('now', '-40 days') WHERE item_id IN (?, ?)",
            earlier_item_ids,
        )
        conn.commit()

    def kappa(kappa_value, kappa_type, chance_agreement):
        return {
            "kappa": kappa_value,
            "kappa_type": kappa_type,
            "kappa_blank_reason": None,
            "chance_agreement": chance_agreement,
        }

    # Now, over all 4 items, and earlier, over items 0 and 3. Every kappa is
    # (agreement - chance) / (1 - chance).
    binary_judge_now = kappa(0.75, "cohen", 0.5)
    # Rating judge 3, 4, 1, 5 against 3, 4, 2, 5 and 3, 5, 2, 4: agreement
    # 7/8, chance 10/16.
    rating_judge_now = kappa(0.6667, "linear_weighted_cohen", 0.625)
    rating_judge_earlier = kappa(0.75, "linear_weighted_cohen", 0.75)
    # Annotators on the binary evaluator: true 3 of 4 and 2 of 4, chance 0.5.
    binary_annotators_now = kappa(0.5, "cohen", 0.5)
    # Annotators on the rating evaluator: 2, 3, 4, 5 a quarter each, chance
    # 11/16.
    rating_annotators_now = kappa(0.6, "linear_weighted_cohen", 0.6875)
    # One annotator against the other: 4 binary pairs agreeing on 3, and 4
    # rating pairs agreeing 1, 0.75, 1 and 0.75.
    one_annotator_now = [
        {"answer_kind": "binary", "agreement": 0.75, "pair_count": 4, **kappa(0.5, "cohen", 0.5)},
        {"answer_kind": "rating", "agreement": 0.875, "pair_count": 4, **kappa(0.6, "linear_weighted_cohen", 0.6875)},
    ]
    kappa_keys = ("kappa", "kappa_type", "kappa_blank_reason", "chance_agreement")

    def kappa_of(block):
        return {key: block[key] for key in kappa_keys}

    def earliest_point_with_pairs(series):
        point = next(point for point in series if point["pair_count"])
        assert point["pair_count"] < series[-1]["pair_count"]
        return point

    def assert_kappa_now_and_earlier(block, expected_now, expected_earlier):
        assert kappa_of(block) == expected_now
        assert kappa_of(block["series"][-1]) == expected_now
        assert kappa_of(earliest_point_with_pairs(block["series"])) == expected_earlier
        assert all(
            kappa_of(point) == dict.fromkeys(kappa_keys)
            for point in block["series"]
            if not point["pair_count"]
        )

    def assert_current_only(block, kappa_now=None):
        assert "series" not in block
        if kappa_now is not None:
            assert kappa_of(block) == kappa_now

    def by_evaluator_id(entries):
        return {entry["evaluator_id"]: entry for entry in entries}

    def assert_agreement_blocks(response):
        assert {"bucket", "days"}.isdisjoint(response)
        assert response["human_human"] == {"current": 0.8125, "pair_count": 8}
        # Each judge compared 8 pairs at 7/8.
        assert response["evaluators_with_humans"] == {"current": 0.875, "pair_count": 16}
        evaluator_agreement = by_evaluator_id(response["evaluators"])
        binary = evaluator_agreement[binary_evaluator["uuid"]]
        rating = evaluator_agreement[rating_evaluator["uuid"]]
        assert rating["current"] == 0.875
        assert_current_only(binary, binary_judge_now)
        assert_current_only(rating, rating_judge_now)
        assert binary["inter_annotator"]["current"] == 0.75
        assert_current_only(binary["inter_annotator"], binary_annotators_now)
        assert rating["inter_annotator"]["current"] == 0.875
        assert_current_only(rating["inter_annotator"], rating_annotators_now)

    agreement = client.get(f"/annotation-tasks/{task_uuid}/agreement", headers=h).json()
    assert_agreement_blocks(agreement)
    for params in ({}, {"task_id": task_uuid}):
        assert_agreement_blocks(
            client.get("/annotation-agreement", params=params, headers=h).json()
        )

    evaluator_trend = client.get(
        f"/annotation-agreement/evaluator/{rating_evaluator['uuid']}/trend", headers=h
    ).json()
    for block in (evaluator_trend["overall"], evaluator_trend["versions"][0], evaluator_trend["tasks"][0]):
        assert_kappa_now_and_earlier(block, rating_judge_now, rating_judge_earlier)

    run_detail = client.get(
        f"/annotation-tasks/{task_uuid}/evaluator-runs/{eval_job}", headers=h
    ).json()
    run_agreement = by_evaluator_id(run_detail["human_agreement"]["evaluators"])
    assert kappa_of(run_agreement[binary_evaluator["uuid"]]) == binary_judge_now
    assert kappa_of(run_agreement[rating_evaluator["uuid"]]) == rating_judge_now
    assert len(run_detail["human_agreement"]["items"]) == 4
    assert all(
        key not in item
        for item in run_detail["human_agreement"]["items"]
        for key in kappa_keys
    )
    assert all(
        key not in item_evaluator_agreement
        for key in kappa_keys
        for item in run_detail["human_agreement"]["items"]
        for item_evaluator_agreement in item["evaluators"]
    )
    token = uuid.uuid4().hex
    db_mod.update_job_visibility(eval_job, True, token)
    public = client.get(f"/public/annotation-eval/{token}").json()
    public_agreement = by_evaluator_id(public["human_agreement"]["evaluators"])
    assert kappa_of(public_agreement[rating_evaluator["uuid"]]) == rating_judge_now

    listed = client.get("/annotators", headers=h).json()
    assert [annotator["current_agreement"] for annotator in listed] == [0.8125, 0.8125]
    assert [annotator["kappa_by_kind"] for annotator in listed] == [one_annotator_now] * 2
    assert all(key not in annotator for annotator in listed for key in kappa_keys)
    detail = client.get(f"/annotators/{listed[0]['uuid']}", headers=h).json()
    assert detail["stats"]["current_agreement"] == 0.8125
    assert detail["stats"]["kappa_by_kind"] == one_annotator_now
    assert all(key not in detail["stats"] for key in kappa_keys)
    assert set(detail) == {"annotator", "stats", "jobs"}

    # One item cannot show chance, so per-item numbers carry no kappa.
    task_items = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()["items"]
    assert len(task_items) == 4
    assert all(
        key not in item["agreement"]["human_human"]
        for item in task_items
        for key in kappa_keys
    )
    assert all(
        key not in item_evaluator_agreement
        for key in kappa_keys
        for item in task_items
        for item_evaluator_agreement in item["agreement"]["evaluators"]
    )
    summary_rows = client.get(f"/annotation-tasks/{task_uuid}/summary", headers=h).json()["rows"]
    assert summary_rows and all(key not in row for row in summary_rows for key in kappa_keys)


def test_kappa_blank_reason_follows_the_answers_compared(client):
    """Two annotators agree on one item, then on a second: kappa is blank
    first for too few items, then because everyone agreed."""
    h = _signup(client)["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={"name": f"t-{uuid.uuid4().hex[:6]}", "type": "llm", "evaluator_ids": [llm_ev["uuid"]]},
        headers=h,
    ).json()["uuid"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("one")}, {"payload": llm_item_payload("two")}]},
        headers=h,
    ).json()["item_ids"]
    annotator_ids = [
        client.post("/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h).json()["uuid"]
        for _ in range(2)
    ]
    jobs = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": annotator_ids, "item_ids": item_ids},
        headers=h,
    ).json()["jobs"]

    def blank_reasons_and_chance_agreements():
        task_agreement = client.get(f"/annotation-tasks/{task_uuid}/agreement", headers=h).json()
        workspace_trend = client.get("/annotation-agreement", headers=h).json()
        listed = client.get("/annotators", headers=h).json()
        detail = client.get(f"/annotators/{annotator_ids[0]}", headers=h).json()
        inter_annotator_blocks = [
            response["evaluators"][0]["inter_annotator"] for response in (task_agreement, workspace_trend)
        ]
        kappa_by_kind_entries = [
            *(entry for annotator in listed for entry in annotator["kappa_by_kind"]),
            *detail["stats"]["kappa_by_kind"],
        ]
        assert len(kappa_by_kind_entries) == 3
        return {
            (block["kappa_blank_reason"], block["chance_agreement"])
            for block in inter_annotator_blocks + kappa_by_kind_entries
        }

    for job in jobs:
        _post_answers(client, job, llm_ev["uuid"], {item_ids[0]: True})
    assert blank_reasons_and_chance_agreements() == {("too_few_items", None)}
    # A linked evaluator with no judge scores adds nothing to the overall.
    task_agreement = client.get(f"/annotation-tasks/{task_uuid}/agreement", headers=h).json()
    assert task_agreement["evaluators_with_humans"] == {"current": None, "pair_count": 0}
    assert task_agreement["evaluators"][0]["current"] is None
    for job in jobs:
        _post_answers(client, job, llm_ev["uuid"], {item_ids[1]: True})
    assert blank_reasons_and_chance_agreements() == {("everyone_agreed", 1.0)}


# ---------------------------------------------------------------------------
# Typed item payloads
# ---------------------------------------------------------------------------


def _task_of_type(client, h, task_type):
    evaluator_id = client.get("/evaluators", headers=h).json()["items"][0]["uuid"]
    return client.post(
        "/annotation-tasks",
        json={
            "name": f"{task_type}-{uuid.uuid4().hex[:6]}",
            "type": task_type,
            "evaluator_ids": [evaluator_id],
        },
        headers=h,
    ).json()["uuid"]


def test_adding_items_needs_a_linked_evaluator(client):
    h = _signup(client)["headers"]
    task_uuid = client.post(
        "/annotation-tasks",
        json={"name": f"bare-{uuid.uuid4().hex[:6]}", "type": "llm-general"},
        headers=h,
    ).json()["uuid"]
    item = {"payload": {"name": "one", "input": "hi", "output": "hello"}}

    resp = _add_items(client, h, task_uuid, [item])
    assert resp.status_code == 400
    assert "evaluator" in resp.json()["detail"]
    assert client.get(f"/annotation-tasks/{task_uuid}/items", headers=h).json() == []

    evaluator_id = client.get("/evaluators", headers=h).json()["items"][0]["uuid"]
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [evaluator_id]},
        headers=h,
    )
    assert _add_items(client, h, task_uuid, [item]).status_code == 200


def _add_items(client, h, task_uuid, items):
    return client.post(
        f"/annotation-tasks/{task_uuid}/items", json={"items": items}, headers=h
    )


def test_item_payload_rejects_unknown_keys(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")
    resp = _add_items(client, h, task_uuid, [{"payload": llm_item_payload("i1", notes="x")}])
    assert resp.status_code == 422


def test_item_payload_missing_required_field_names_every_bad_item(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")
    resp = _add_items(
        client,
        h,
        task_uuid,
        [
            {"payload": {"name": "no-reply-1", "chat_history": []}},
            {"payload": llm_item_payload("fine")},
            {"payload": {"name": "no-reply-2", "chat_history": []}},
        ],
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "need" in detail
    assert "no-reply-1" in detail and "no-reply-2" in detail
    assert "fine" not in detail
    assert client.get(f"/annotation-tasks/{task_uuid}/items", headers=h).json() == []

    item_id = _add_items(client, h, task_uuid, [{"payload": llm_item_payload("fine")}]).json()["item_ids"][0]
    bad_update = client.put(
        f"/annotation-tasks/{task_uuid}/items",
        json={"updates": [{"uuid": item_id, "payload": {"name": "fine", "chat_history": []}}]},
        headers=h,
    )
    assert bad_update.status_code == 400
    assert "need" in bad_update.json()["detail"] and "fine" in bad_update.json()["detail"]


def test_item_payload_rejects_field_of_another_type(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")
    resp = _add_items(
        client,
        h,
        task_uuid,
        [{"payload": llm_item_payload("wrong-shape", transcript=[{"role": "user", "content": "hi"}])}],
    )
    assert resp.status_code == 400
    assert "do not take" in resp.json()["detail"]
    assert "`transcript`" in resp.json()["detail"]
    assert "wrong-shape" in resp.json()["detail"]


def test_item_payload_tool_call_entries_are_closed_and_chat_turns_are_open(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")
    resp = _add_items(
        client,
        h,
        task_uuid,
        [{"payload": llm_item_payload("bad-call", tool_calls=[{"tool": "lookup", "foo": 1}])}],
    )
    assert resp.status_code == 422

    history = [
        {"role": "user", "content": "find it"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function"}]},
        {"role": "tool", "content": "found", "tool_call_id": "c1"},
    ]
    resp = _add_items(client, h, task_uuid, [{"payload": llm_item_payload("open-turns", chat_history=history)}])
    assert resp.status_code == 200, resp.text
    item_id = resp.json()["item_ids"][0]
    stored = client.get(f"/annotation-tasks/{task_uuid}/items/{item_id}", headers=h).json()["payload"]
    assert stored["chat_history"][1]["tool_calls"] == [{"id": "c1", "type": "function"}]
    assert stored["chat_history"][2]["tool_call_id"] == "c1"


_FULL_PAYLOAD_BY_TYPE = {
    "stt": {
        "name": "clip",
        "description": "d",
        "reference_transcript": "hello world",
        "predicted_transcript": "hello word",
    },
    "tts": {"name": "clip", "description": "d", "text": "hello", "audio_path": "tts/media/abc.wav"},
    "llm": {
        "name": "turn",
        "description": "d",
        "chat_history": [{"role": "user", "content": "hi"}],
        "agent_response": "hello",
        "tool_calls": [{"tool": "lookup", "arguments": {"id": 1}, "output": {"ok": True}}],
        "evaluator_variables": {NONEXISTENT_UUID: {"criteria": "be nice"}},
    },
    "llm-general": {
        "name": "pair",
        "description": "d",
        "input": "summarise this",
        "output": "a summary",
        "evaluator_variables": {NONEXISTENT_UUID: {"criteria": "be brief"}},
        "expected_tool_calls": [{"tool": "search", "accept_any_arguments": True}],
        "actual_tool_calls": [{"tool": "search", "arguments": {"q": "x"}}],
    },
    "conversation": {
        "name": "chat",
        "description": "d",
        "transcript": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        "evaluator_variables": {},
    },
}


@pytest.mark.parametrize("task_type", sorted(_FULL_PAYLOAD_BY_TYPE))
def test_item_payload_round_trips_per_task_type(client, task_type):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, task_type)
    sent = _FULL_PAYLOAD_BY_TYPE[task_type]
    resp = _add_items(client, h, task_uuid, [{"payload": sent}])
    assert resp.status_code == 200, resp.text
    item_id = resp.json()["item_ids"][0]

    got = client.get(f"/annotation-tasks/{task_uuid}/items/{item_id}", headers=h).json()["payload"]
    if task_type == "tts":
        # The clip's key is signed into a playback URL on every read.
        assert got.pop("audio_path")
        sent = {k: v for k, v in sent.items() if k != "audio_path"}
    assert got == sent


def test_item_metadata_round_trips_on_add_and_update(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")
    meta = [{"key": "source", "value": "prod"}, {"key": "lang", "value": "hi"}]
    created = _add_items(
        client,
        h,
        task_uuid,
        [
            {"payload": llm_item_payload("with-meta"), "metadata": meta},
            {"payload": llm_item_payload("without-meta")},
        ],
    )
    assert created.status_code == 200, created.text
    with_meta, without_meta = created.json()["item_ids"]

    def _read(item_id):
        listed = {i["uuid"]: i for i in client.get(f"/annotation-tasks/{task_uuid}/items", headers=h).json()}
        one = client.get(f"/annotation-tasks/{task_uuid}/items/{item_id}", headers=h).json()
        task_items = {
            i["uuid"]: i for i in client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()["items"]
        }
        views = (listed[item_id]["metadata"], one["metadata"], task_items[item_id]["metadata"])
        assert views[0] == views[1] == views[2]
        return views[0]

    assert _read(with_meta) == meta
    assert _read(without_meta) == []

    def _update(item_id, **extra):
        resp = client.put(
            f"/annotation-tasks/{task_uuid}/items",
            json={"updates": [{"uuid": item_id, "payload": llm_item_payload("with-meta"), **extra}]},
            headers=h,
        )
        assert resp.status_code == 200, resp.text

    _update(with_meta)
    assert _read(with_meta) == meta

    replaced = [{"key": "source", "value": "staging"}]
    _update(with_meta, metadata=replaced)
    assert _read(with_meta) == replaced

    _update(with_meta, metadata=[])
    assert _read(with_meta) == []


def test_item_metadata_rejects_too_many_entries_and_extra_keys(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")

    too_many = [{"key": f"k{i}", "value": "v"} for i in range(101)]
    resp = _add_items(client, h, task_uuid, [{"payload": llm_item_payload("i1"), "metadata": too_many}])
    assert resp.status_code == 422

    resp = _add_items(
        client,
        h,
        task_uuid,
        [{"payload": llm_item_payload("i1"), "metadata": [{"key": "k", "value": "v", "note": "x"}]}],
    )
    assert resp.status_code == 422

    item_id = _add_items(client, h, task_uuid, [{"payload": llm_item_payload("i1")}]).json()["item_ids"][0]
    resp = client.put(
        f"/annotation-tasks/{task_uuid}/items",
        json={"updates": [{"uuid": item_id, "payload": llm_item_payload("i1"), "metadata": too_many}]},
        headers=h,
    )
    assert resp.status_code == 422


def test_item_payload_accepts_labelled_versions_and_stores_them_verbatim(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")
    turn = {
        "role": "user",
        "content": "hi",
        "label": "Caller",
        "versions": {"Caller (Translated)": "नमस्ते"},
    }
    reply = {
        "content": "hello",
        "label": "AI draft",
        "versions": {"Nurse": "hello there"},
    }
    resp = _add_items(
        client,
        h,
        task_uuid,
        [{"payload": llm_item_payload("v1", chat_history=[turn], agent_response=reply)}],
    )
    assert resp.status_code == 200, resp.text
    stored = client.get(f"/annotation-tasks/{task_uuid}/items", headers=h).json()[0]["payload"]
    assert stored["chat_history"] == [turn]
    assert stored["agent_response"] == reply

    no_content = _add_items(
        client,
        h,
        task_uuid,
        [{"payload": llm_item_payload("v2", agent_response={"label": "AI draft"})}],
    )
    assert no_content.status_code == 422

    general = _task_of_type(client, h, "llm-general")
    resp = _add_items(
        client,
        h,
        general,
        [{"payload": {"name": "g1", "input": {"content": "in", "label": "Prompt"}, "output": "out"}}],
    )
    assert resp.status_code == 200, resp.text
    assert client.get(f"/annotation-tasks/{general}/items", headers=h).json()[0]["payload"]["input"] == {
        "content": "in",
        "label": "Prompt",
    }


def test_item_payload_refuses_versions_without_default_text(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")
    reply = _add_items(
        client,
        h,
        task_uuid,
        [{"payload": llm_item_payload("r1", agent_response={"content": "  ", "versions": {"Nurse": "hi"}})}],
    )
    assert reply.status_code == 422
    assert "needs text in `content`" in reply.text

    turn = _add_items(
        client,
        h,
        task_uuid,
        [{"payload": llm_item_payload("t1", chat_history=[{"role": "user", "versions": {"Hindi": "namaste"}}])}],
    )
    assert turn.status_code == 422

    general = _task_of_type(client, h, "llm-general")
    resp = _add_items(
        client,
        h,
        general,
        [{"payload": {"name": "g1", "input": "in", "output": {"content": "", "versions": {"Hindi": "x"}}}}],
    )
    assert resp.status_code == 422

    assert client.get(f"/annotation-tasks/{task_uuid}/items", headers=h).json() == []


def test_item_payload_allows_empty_text_without_versions(client):
    h = _signup(client)["headers"]
    task_uuid = _task_of_type(client, h, "llm")
    resp = _add_items(
        client,
        h,
        task_uuid,
        [{"payload": llm_item_payload("e1", agent_response={"content": "", "label": "AI draft"}, tool_calls=[{"tool": "lookup", "arguments": {}}])}],
    )
    assert resp.status_code == 200, resp.text


WEEK_1 = {"start": "2026-09-07T00:00:00Z", "end": "2026-09-14T00:00:00Z"}
WEEK_2 = {"start": "2026-09-14T00:00:00Z", "end": "2026-09-21T00:00:00Z"}


def _run_sql(sql, *params):
    import db as db_mod

    with db_mod.get_db_connection() as conn:
        conn.execute(sql, params)
        conn.commit()


def _seed_two_week_task(client, h, user_uuid):
    """Rows 1 and 2 are added in week 1, row 3 in week 2. Annotator A answers
    row 1 in week 1. Annotator B answers rows 1 and 2 in week 2. The judge
    scored rows 1, 2 and 3."""
    evaluator = _llm_evaluator(client, h)
    task_uuid = client.post(
        "/annotation-tasks",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "llm",
            "evaluator_ids": [evaluator["uuid"]],
        },
        headers=h,
    ).json()["uuid"]
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload(f"row-{i}")} for i in (1, 2, 3)]},
        headers=h,
    ).json()["item_ids"]
    for item_id, stamp in zip(item_ids, ("2026-09-08 10:00:00", "2026-09-08 10:00:00", "2026-09-15 10:00:00")):
        _run_sql("UPDATE annotation_items SET created_at = ? WHERE uuid = ?", stamp, item_id)

    annotator_a = client.post("/annotators", json={"name": "A"}, headers=h).json()["uuid"]
    annotator_b = client.post("/annotators", json={"name": "B"}, headers=h).json()["uuid"]
    job_a, job_b = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator_a, annotator_b], "select_all": True},
        headers=h,
    ).json()["jobs"]

    def answer(job, item_id, value, stamp):
        assert (
            client.post(
                f"/public/annotation-jobs/{job['public_token']}/annotations",
                json={
                    "item_id": item_id,
                    "annotations": [{"evaluator_id": evaluator["uuid"], "value": {"value": value}}],
                },
            ).status_code
            == 200
        )
        _run_sql(
            "UPDATE annotations SET created_at = ?, updated_at = ? WHERE job_id = ? AND item_id = ?",
            stamp, stamp, job["uuid"], item_id,
        )

    answer(job_a, item_ids[0], True, "2026-09-09 10:00:00")
    answer(job_b, item_ids[0], True, "2026-09-16 10:00:00")
    answer(job_b, item_ids[1], True, "2026-09-16 11:00:00")
    _store_judge_scores(
        user_uuid,
        task_uuid,
        [(item_id, evaluator["uuid"], evaluator["live_version_id"], {"value": True}) for item_id in item_ids],
    )
    return task_uuid, item_ids, annotator_a, annotator_b, evaluator, answer


def _summary(client, h, task_uuid, **params):
    response = client.get(f"/annotation-tasks/{task_uuid}/summary", params=params, headers=h)
    assert response.status_code == 200, response.text
    return response.json()


def _agreement(client, h, task_uuid, **params):
    response = client.get(f"/annotation-tasks/{task_uuid}/agreement", params=params, headers=h)
    assert response.status_code == 200, response.text
    return response.json()


def test_date_filter_by_row_added(client):
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_ids, annotator_a, annotator_b, _, _ = _seed_two_week_task(client, h, auth["user_uuid"])

    week_1 = _summary(client, h, task_uuid, **WEEK_1)
    assert {r["item_id"] for r in week_1["rows"]} == {item_ids[0], item_ids[1]}
    assert week_1["pagination"]["total"] == 2
    row_1 = next(r for r in week_1["rows"] if r["item_id"] == item_ids[0])
    # B answered a week later, and the answer still counts in the row's week.
    assert row_1["annotations"][annotator_a]["answered_at"] == "2026-09-09T10:00:00Z"
    assert row_1["annotations"][annotator_b]["answered_at"] == "2026-09-16T10:00:00Z"
    assert row_1["item_added_at"] == "2026-09-08T10:00:00Z"
    agreement = _agreement(client, h, task_uuid, **WEEK_1)
    assert agreement["human_human"]["pair_count"] == 1
    assert agreement["evaluators"][0]["result"]["count"] == 2

    # A row nobody answered is still listed, so pending work is visible.
    week_2 = _summary(client, h, task_uuid, **WEEK_2)
    assert [r["item_id"] for r in week_2["rows"]] == [item_ids[2]]
    assert all(cell is None for cell in week_2["rows"][0]["annotations"].values())
    assert _agreement(client, h, task_uuid, **WEEK_2)["human_human"]["pair_count"] == 0


def test_date_filter_by_annotator_answered(client):
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_ids, annotator_a, annotator_b, _, _ = _seed_two_week_task(client, h, auth["user_uuid"])
    params = {"date_field": "annotator_answered"}

    # A comment on row 3 is not an answer, so it does not place the row in a week.
    job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator_a], "item_ids": [item_ids[2]]},
        headers=h,
    ).json()["jobs"][0]
    client.post(
        f"/public/annotation-jobs/{job['public_token']}/annotations",
        json={"item_id": item_ids[2], "annotations": [{"evaluator_id": None, "value": {"comment": "note"}}]},
    )
    _run_sql(
        "UPDATE annotations SET created_at = '2026-09-09 12:00:00', updated_at = '2026-09-09 12:00:00' WHERE item_id = ?",
        item_ids[2],
    )

    week_1 = _summary(client, h, task_uuid, **params, **WEEK_1)
    assert [r["item_id"] for r in week_1["rows"]] == [item_ids[0]]
    assert week_1["rows"][0]["annotations"][annotator_a]["value"] is True
    assert week_1["rows"][0]["annotations"][annotator_b] is None
    assert {a["uuid"] for a in week_1["annotators"]} == {annotator_a, annotator_b}

    week_2 = _summary(client, h, task_uuid, **params, **WEEK_2)
    assert {r["item_id"] for r in week_2["rows"]} == {item_ids[0], item_ids[1]}
    # Annotators who answered in different weeks are not compared.
    assert all(r["annotations"][annotator_a] is None for r in week_2["rows"])
    for week in (WEEK_1, WEEK_2):
        assert _agreement(client, h, task_uuid, **params, **week)["human_human"]["pair_count"] == 0
    # Row 3 has a judge score but no answer, so it is in neither week.
    assert _agreement(client, h, task_uuid, **params, **WEEK_1)["evaluators"][0]["result"]["count"] == 1
    assert _agreement(client, h, task_uuid, **params, **WEEK_2)["evaluators"][0]["result"]["count"] == 2


def test_date_filter_answer_replaced_or_edited(client):
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_ids, annotator_a, _, evaluator, answer = _seed_two_week_task(client, h, auth["user_uuid"])
    params = {"date_field": "annotator_answered"}

    # An edit in a later week leaves the answer in the week it was first given.
    _run_sql(
        "UPDATE annotations SET updated_at = '2026-09-16 12:00:00' WHERE item_id = ? AND created_at = '2026-09-09 10:00:00'",
        item_ids[0],
    )
    assert [r["item_id"] for r in _summary(client, h, task_uuid, **params, **WEEK_1)["rows"]] == [item_ids[0]]

    # A newer job saving only reasoning replaces nothing and places no row.
    reasoning_job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator_a], "item_ids": [item_ids[2]]},
        headers=h,
    ).json()["jobs"][0]
    second_job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator_a], "item_ids": [item_ids[0]]},
        headers=h,
    ).json()["jobs"][0]
    for job, item_id in ((reasoning_job, item_ids[2]), (second_job, item_ids[0])):
        assert (
            client.post(
                f"/public/annotation-jobs/{job['public_token']}/annotations",
                json={
                    "item_id": item_id,
                    "annotations": [{"evaluator_id": evaluator["uuid"], "value": {"reasoning": "unsure"}}],
                },
            ).status_code
            == 200
        )
    week_1 = _summary(client, h, task_uuid, **params, **WEEK_1)
    assert [r["item_id"] for r in week_1["rows"]] == [item_ids[0]]
    assert week_1["rows"][0]["annotations"][annotator_a]["value"] is True
    assert _agreement(client, h, task_uuid, **params, **WEEK_1)["evaluators"][0]["result"]["count"] == 1

    # A newer job replacing the answer moves it to the newer job's week.
    new_job = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator_a], "item_ids": [item_ids[0]]},
        headers=h,
    ).json()["jobs"][0]
    answer(new_job, item_ids[0], False, "2026-09-17 10:00:00")
    assert _summary(client, h, task_uuid, **params, **WEEK_1)["rows"] == []
    week_2_row = next(
        r for r in _summary(client, h, task_uuid, **params, **WEEK_2)["rows"] if r["item_id"] == item_ids[0]
    )
    assert week_2_row["annotations"][annotator_a]["value"] is False


def test_date_filter_bounds_and_errors(client):
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_ids, *_ = _seed_two_week_task(client, h, auth["user_uuid"])

    def row_ids(**params):
        return {r["item_id"] for r in _summary(client, h, task_uuid, **params)["rows"]}

    assert row_ids() == set(item_ids)
    assert row_ids(date_field="annotator_answered") == set(item_ids)
    # `start` is included and `end` is not.
    assert row_ids(start="2026-09-08T10:00:00Z") == set(item_ids)
    assert row_ids(start="2026-09-08T10:00:01Z") == {item_ids[2]}
    assert row_ids(end="2026-09-08T10:00:00Z") == set()
    assert row_ids(end="2026-09-08T10:00:01Z") == {item_ids[0], item_ids[1]}
    # 15:30 in India is 10:00 UTC, and a time with no timezone is UTC.
    assert row_ids(start="2026-09-08T15:30:01+05:30") == {item_ids[2]}
    assert row_ids(start="2026-09-08T10:00:01") == {item_ids[2]}

    for path in ("summary", "agreement"):
        url = f"/annotation-tasks/{task_uuid}/{path}"
        assert client.get(url, params={"start": "2026-09-14", "end": "2026-09-14"}, headers=h).status_code == 422
        assert client.get(url, params={"start": "2026-09-14T00:00:00Z", "end": "2026-09-13"}, headers=h).status_code == 422
        assert client.get(url, params={"start": "last week"}, headers=h).status_code == 422
        assert client.get(url, params={"date_field": "scored"}, headers=h).status_code == 422


def test_summary_failed_rerun_keeps_previous_score(client):
    auth = _signup(client)
    h = auth["headers"]
    task_uuid, item_ids, _, _, evaluator, _ = _seed_two_week_task(client, h, auth["user_uuid"])
    _run_sql(
        "UPDATE evaluator_runs SET created_at = '2026-09-10 10:00:00', completed_at = '2026-09-10 10:00:00' WHERE item_id = ?",
        item_ids[0],
    )
    _store_judge_scores(
        auth["user_uuid"],
        task_uuid,
        [(item_ids[0], evaluator["uuid"], evaluator["live_version_id"], None)],
    )

    row = next(
        r for r in _summary(client, h, task_uuid, live_only=True)["rows"] if r["item_id"] == item_ids[0]
    )
    assert row["evaluator_value"] is True
    assert _agreement(client, h, task_uuid)["evaluators"][0]["result"]["true_count"] == 3


def test_evaluator_runs_lookup_by_item_uses_index():
    import db as db_mod

    with db_mod.get_db_connection() as conn:
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT er.* FROM evaluator_runs er "
            "JOIN annotation_items ai ON ai.uuid = er.item_id "
            "WHERE ai.task_id = 'x' AND er.deleted_at IS NULL AND ai.deleted_at IS NULL "
            "ORDER BY er.id ASC"
        ).fetchall()
    assert "idx_evaluator_runs_item" in " ".join(row[3] for row in plan)


# ---------------------------------------------------------------------------
# Items from traces
# ---------------------------------------------------------------------------

from test_routers_traces import (  # noqa: E402
    _create_agent,
    _create_evaluator,
    _general_payload,
    _map_variables,
    _mid,
    _payload,
    _post_trace,
    _unmapped_evaluator,
)


def _task_with(client, h, task_type, evaluator_ids):
    return client.post(
        "/annotation-tasks",
        json={
            "name": f"tr-{uuid.uuid4().hex[:6]}",
            "type": task_type,
            "evaluator_ids": evaluator_ids,
        },
        headers=h,
    ).json()["uuid"]


def _add_traces(client, h, task_uuid, trace_ids, **extra):
    return client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"trace_ids": trace_ids, **extra},
        headers=h,
    )


def _items_by_name(client, h, task_uuid):
    items = client.get(f"/annotation-tasks/{task_uuid}/items", headers=h).json()
    return {it["payload"]["name"]: it for it in items}


def test_trace_ids_build_conversation_items(client):
    h = _signup(client)["headers"]
    agent_id = _create_agent(client, h)["uuid"]
    filled = _unmapped_evaluator(client, h, agent_id, ["criteria"])
    _map_variables(client, h, agent_id, filled, {"criteria": "output.response"})
    not_held = _unmapped_evaluator(client, h, agent_id, ["note"])
    _map_variables(client, h, agent_id, not_held, {"note": "metadata.missing_key"})
    not_chosen = _unmapped_evaluator(client, h, agent_id, ["why"])
    task_uuid = _task_with(client, h, "llm", [filled, not_held, not_chosen])

    reply_trace = _payload(agent_id, _mid(), labels=["prod", "vip"])
    assert reply_trace["input"][0]["role"] == "system"
    reply = _post_trace(client, h, reply_trace)
    tool_only = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            output={"tool_calls": [{"tool": "book", "arguments": {"id": 1}, "output": {"ok": True}}]},
        ),
    )
    reply_only = _post_trace(client, h, _payload(agent_id, _mid(), output={"response": "At 14 weeks."}))
    res = _add_traces(
        client, h, task_uuid,
        [reply["uuid"], tool_only["uuid"], reply["uuid"], reply_only["uuid"]],
    )
    assert res.status_code == 200, res.text
    assert res.json()["count"] == 3
    assert res.json()["skipped_trace_ids"] == []

    items = _items_by_name(client, h, task_uuid)
    reply_item = items[reply["uuid"]]
    assert reply_item["payload"] == {
        "name": reply["uuid"],
        "chat_history": [
            {"role": "user", "content": "When is my daughter's next vaccination?"},
        ],
        "agent_response": "Aapki beti ka agla vaccination 14 weeks pe hai.",
        "expected_tool_calls": [],
        "actual_tool_calls": reply_trace["output"]["tool_calls"],
        "evaluator_variables": {
            filled: {"criteria": "Aapki beti ka agla vaccination 14 weeks pe hai."},
            not_held: {"note": ""},
            not_chosen: {"why": ""},
        },
    }
    assert (reply_item["is_tool_call"], reply_item["has_reply"]) == (True, True)
    assert reply_item["metadata"] == [
        {"key": "gen_ai.request.model", "value": "gpt-4"},
        {"key": "conversation_id", "value": "conv-1"},
        {"key": "message_id", "value": reply["message_id"]},
        {"key": "labels", "value": "prod, vip"},
    ]
    assert items[tool_only["uuid"]]["payload"] == {
        "name": tool_only["uuid"],
        "chat_history": [
            {"role": "user", "content": "When is my daughter's next vaccination?"},
        ],
        "agent_response": "",
        "expected_tool_calls": [],
        "actual_tool_calls": [{"tool": "book", "arguments": {"id": 1}, "output": {"ok": True}}],
    }
    reply_only_item = items[reply_only["uuid"]]
    assert "actual_tool_calls" not in reply_only_item["payload"]
    assert (reply_only_item["is_tool_call"], reply_only_item["has_reply"]) == (False, True)
    assert any(e["evaluator_type"] == "tool-call" for e in _task_evaluators(client, h, task_uuid))

    again = _add_traces(client, h, task_uuid, [reply["uuid"]])
    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "ITEM_NAME_CONFLICT"
    assert again.json()["detail"]["conflicting_names"] == [reply["uuid"]]


def test_trace_ids_build_basic_agent_items_and_skip_empty_ones(client):
    h = _signup(client)["headers"]
    agent_id = _create_agent(client, h, interaction_type="general")["uuid"]
    task_uuid = _task_of_type(client, h, "llm-general")
    reply = _post_trace(client, h, _general_payload(agent_id, _mid(), conversation_id=None))
    tool_only = _post_trace(
        client,
        h,
        _general_payload(
            agent_id, _mid(), conversation_id=None, output={"tool_calls": [{"tool": "book"}]}
        ),
    )
    empty = _post_trace(client, h, _general_payload(agent_id, _mid()))
    _run_sql(
        "UPDATE traces SET output = ? WHERE uuid = ?",
        '{"response": "  ", "tool_calls": []}',
        empty["uuid"],
    )

    res = _add_traces(client, h, task_uuid, [reply["uuid"], tool_only["uuid"], empty["uuid"]])
    assert res.status_code == 200, res.text
    assert res.json()["skipped_trace_ids"] == [empty["uuid"]]
    items = _items_by_name(client, h, task_uuid)
    assert set(items) == {reply["uuid"], tool_only["uuid"]}
    prompt = "Summarize the vaccination schedule for a 14-week-old."
    assert items[reply["uuid"]]["payload"] == {
        "name": reply["uuid"],
        "input": prompt,
        "output": "Aapki beti ka agla vaccination 14 weeks pe hai.",
        "expected_tool_calls": [],
        "actual_tool_calls": [{"tool": "get_schedule", "arguments": {"child_age_weeks": 14}}],
        "evaluator_variables": {},
    }
    assert items[tool_only["uuid"]]["payload"] == {
        "name": tool_only["uuid"],
        "input": prompt,
        "output": "",
        "actual_tool_calls": [{"tool": "book"}],
        "expected_tool_calls": [],
    }

    only_empty = _add_traces(client, h, _task_of_type(client, h, "llm-general"), [empty["uuid"]])
    assert only_empty.status_code == 400
    assert only_empty.json()["detail"] == "None of these traces has anything to label"


def test_trace_ids_keep_a_basic_agents_reply_and_tool_calls(client):
    h = _signup(client)["headers"]
    agent_id = _create_agent(client, h, interaction_type="general")["uuid"]
    task_uuid = _task_of_type(client, h, "llm-general")
    output = {"response": "Booked.", "tool_calls": [{"tool": "book", "arguments": {"id": 1}}]}
    trace = _post_trace(client, h, _general_payload(agent_id, _mid(), output=output))

    assert _add_traces(client, h, task_uuid, [trace["uuid"]]).status_code == 200
    item = _items_by_name(client, h, task_uuid)[trace["uuid"]]
    assert item["payload"]["output"] == "Booked."
    assert item["payload"]["actual_tool_calls"] == output["tool_calls"]
    assert (item["is_tool_call"], item["has_reply"]) == (True, True)


def test_trace_ids_refusals(client):
    h = _signup(client)["headers"]
    conversation = _post_trace(client, h, _payload(_create_agent(client, h)["uuid"], _mid()))
    task_uuid = _task_of_type(client, h, "llm-general")

    wrong_kind = _add_traces(client, h, task_uuid, [conversation["uuid"]])
    assert wrong_kind.status_code == 400
    assert conversation["uuid"] in wrong_kind.json()["detail"]

    missing = _add_traces(client, h, task_uuid, [conversation["uuid"], NONEXISTENT_UUID])
    assert missing.status_code == 404
    assert missing.json()["detail"]["trace_ids"] == [NONEXISTENT_UUID]

    both = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"trace_ids": [conversation["uuid"]], "items": []},
        headers=h,
    )
    assert both.status_code == 422
    assert _add_traces(
        client, h, task_uuid, [conversation["uuid"]], annotator_id=NONEXISTENT_UUID
    ).status_code == 422
    assert client.get(f"/annotation-tasks/{task_uuid}/items", headers=h).json() == []


def test_trace_ids_keep_tool_outputs_and_refuse_ones_too_long(client):
    h = _signup(client)["headers"]
    agent_id = _create_agent(client, h)["uuid"]
    task_uuid = _task_of_type(client, h, "llm")

    def with_tool_output(output):
        calls = [{"tool": "get_schedule", "arguments": {}, "output": output}]
        trace = _payload(agent_id, _mid(), output={"response": "At 14 weeks.", "tool_calls": calls})
        return _post_trace(client, h, trace)["uuid"]

    kept = with_tool_output({"weeks": 14})
    assert _add_traces(client, h, task_uuid, [kept]).status_code == 200
    assert _items_by_name(client, h, task_uuid)[kept]["payload"]["actual_tool_calls"] == [
        {"tool": "get_schedule", "arguments": {}, "output": {"weeks": 14}}
    ]

    too_long = with_tool_output({"weeks": 14})
    _run_sql(
        "UPDATE traces SET input = ? WHERE uuid = ?",
        json.dumps([{"role": "user", "content": "x" * 60_000}]),
        too_long,
    )
    res = _add_traces(client, h, task_uuid, [too_long])
    assert res.status_code == 400
    assert res.json()["detail"] == (
        f"These traces cannot be turned into labelling items: {too_long} "
        "(String should have at most 50000 characters)"
    )


def test_trace_ids_fill_basic_agent_variables_and_blank_unlinked_evaluators(client):
    h = _signup(client)["headers"]
    agent_id = _create_agent(client, h, interaction_type="general")["uuid"]
    variables = [{"name": "criteria", "description": "What to judge"}]
    linked = _create_evaluator(client, h, "llm-general", variables)["uuid"]
    client.post(f"/agents/{agent_id}/evaluators", json={"evaluator_ids": [linked]}, headers=h)
    _map_variables(client, h, agent_id, linked, {"criteria": "output.response"})
    unlinked = _create_evaluator(client, h, "llm-general", variables)["uuid"]
    task_uuid = _task_with(client, h, "llm-general", [linked, unlinked])
    trace = _post_trace(client, h, _general_payload(agent_id, _mid()))

    assert _add_traces(client, h, task_uuid, [trace["uuid"]]).status_code == 200
    assert _items_by_name(client, h, task_uuid)[trace["uuid"]]["payload"]["evaluator_variables"] == {
        linked: {"criteria": "Aapki beti ka agla vaccination 14 weeks pe hai."},
        unlinked: {"criteria": ""},
    }


def test_trace_ids_refused_for_speech_tasks(client):
    h = _signup(client)["headers"]
    trace = _post_trace(client, h, _payload(_create_agent(client, h)["uuid"], _mid()))
    task_uuid = _task_with(client, h, "tts", [_tts_evaluator(client, h)["uuid"]])
    res = _add_traces(client, h, task_uuid, [trace["uuid"]])
    assert res.status_code == 400
    assert res.json()["detail"] == "Traces can only be added to llm and llm-general tasks"


def test_new_jobs_start_with_the_workspace_defaults(client):
    """A job uses the workspace's defaults for whatever it was not given, both
    when it is assigned and when an upload of existing labels creates it."""
    auth = _signup(client)
    h = auth["headers"]
    ev = _llm_evaluator(client, h)
    task_uuid = _llm_task(client, h, ev)
    annotator = client.post("/annotators", json={"name": "Meera"}, headers=h).json()
    item_ids = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("d1")}]},
        headers=h,
    ).json()["item_ids"]
    org_uuid = next(
        o["uuid"]
        for o in client.get("/organizations", headers=h).json()
        if o["is_personal"]
    )
    defaults = {
        "comments_enabled": False,
        "show_rating_scores": False,
        "reasoning_mode": "required",
    }
    saved = client.patch(
        f"/organizations/{org_uuid}",
        json={"settings": {"labelling_jobs": defaults}},
        headers=h,
    )
    assert saved.status_code == 200, saved.text

    def settings_of(token):
        job = client.get(f"/public/annotation-jobs/{token}").json()["job"]
        return {key: job[key] for key in defaults}

    def assign(**given):
        created = client.post(
            f"/annotation-tasks/{task_uuid}/jobs",
            json={"annotator_ids": [annotator["uuid"]], "item_ids": item_ids, **given},
            headers=h,
        )
        assert created.status_code == 200, created.text
        return settings_of(created.json()["jobs"][0]["public_token"])

    assert assign() == defaults
    assert assign(comments_enabled=True) == {**defaults, "comments_enabled": True}

    value = True if ev["output_type"] == "binary" else 1
    job_uuid = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={
            "annotator_id": annotator["uuid"],
            "items": [
                {
                    "payload": llm_item_payload("d2"),
                    "annotations": {ev["uuid"]: {"value": value}},
                }
            ],
        },
        headers=h,
    ).json()["annotation_job_id"]
    token = client.get(
        f"/annotation-tasks/{task_uuid}/jobs/{job_uuid}", headers=h
    ).json()["public_token"]
    assert settings_of(token) == defaults


def test_bulk_delete_annotation_tasks(client):
    from db import get_db_connection

    h = _signup(client)["headers"]
    other = _signup(client)["headers"]
    ev = _llm_evaluator(client, h)

    def make_task(headers, evaluator):
        task_uuid = client.post(
            "/annotation-tasks",
            json={"name": f"t-{uuid.uuid4().hex[:6]}", "type": "llm", "evaluator_ids": [evaluator["uuid"]]},
            headers=headers,
        ).json()["uuid"]
        client.post(
            f"/annotation-tasks/{task_uuid}/items",
            json={"items": [{"payload": llm_item_payload("i1")}]},
            headers=headers,
        )
        return task_uuid

    a, b = make_task(h, ev), make_task(h, ev)
    kept = make_task(h, ev)
    foreign = make_task(other, _llm_evaluator(client, other))

    res = client.post(
        "/annotation-tasks/bulk-delete",
        json={"task_uuids": [a, b, foreign, NONEXISTENT_UUID]},
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert res.json() == {"deleted_count": 2}

    listed = {t["uuid"] for t in client.get("/annotation-tasks", headers=h).json()["items"]}
    assert a not in listed and b not in listed and kept in listed
    assert foreign in {
        t["uuid"] for t in client.get("/annotation-tasks", headers=other).json()["items"]
    }
    with get_db_connection() as conn:
        live_items = conn.execute(
            "SELECT task_id FROM annotation_items WHERE task_id IN (?, ?, ?) AND deleted_at IS NULL",
            (a, b, kept),
        ).fetchall()
    assert [row["task_id"] for row in live_items] == [kept]

    again = client.post("/annotation-tasks/bulk-delete", json={"task_uuids": [a]}, headers=h)
    assert again.json() == {"deleted_count": 0}
    assert client.post("/annotation-tasks/bulk-delete", json={"task_uuids": []}, headers=h).status_code == 422


def _cannot_rate(reason="The audio is silent", **extra):
    return {
        "evaluator_id": None,
        "value": {"cannot_rate": True, "cannot_rate_reason": reason, **extra},
    }


def _save(client, job, item_id, entries):
    return client.post(
        f"/public/annotation-jobs/{job['public_token']}/annotations",
        json={"item_id": item_id, "annotations": entries},
    )


def test_cannot_rate_needs_a_reason_on_the_row_level_entry(client):
    _, ev_id, _, item_id, (job, _) = _one_item_job_pair(client)
    on_evaluator = {**_cannot_rate(), "evaluator_id": ev_id}
    no_reason = {"evaluator_id": None, "value": {"cannot_rate": True}}
    with_answer = _cannot_rate(value=True)
    for entry in (on_evaluator, no_reason, with_answer, _cannot_rate("  ")):
        assert _save(client, job, item_id, [entry]).status_code == 422
    assert client.get(f"/public/annotation-jobs/{job['public_token']}").json()["annotations"] == []


def test_cannot_rate_finishes_the_item_and_withdraws_its_answers(client):
    h, ev_id, task_uuid, item_id, (job_a, job_b) = _one_item_job_pair(client)
    answer = {"evaluator_id": ev_id, "value": {"value": True}}
    for job in (job_a, job_b):
        assert _save(client, job, item_id, [answer]).json()["status"] == "completed"

    def human_agreement():
        body = client.get(f"/annotation-tasks/{task_uuid}/agreement", headers=h).json()
        ev = body["evaluators"][0]
        return body["human_human"]["pair_count"], ev["human_result"]["count"]

    assert human_agreement() == (1, 2)

    marked = _save(client, job_a, item_id, [_cannot_rate(comment="see the log")])
    assert marked.json()["status"] == "completed"
    assert human_agreement() == (0, 1)
    account = client.get("/annotation-agreement", headers=h)
    assert account.status_code == 200
    person = client.get(f"/annotators/{job_a['annotator_id']}", headers=h).json()
    assert person["stats"]["pair_count"] == 0
    assert person["jobs"][0]["completed_item_count"] == 1
    listed = client.get(
        f"/annotation-tasks/{task_uuid}/items/{item_id}/annotations", headers=h
    ).json()
    assert {(a["annotator_id"], a["evaluator_id"]) for a in listed} == {
        (job_a["annotator_id"], None),
        (job_b["annotator_id"], ev_id),
    }

    summary = _summary(client, h, task_uuid)
    assert summary["cannot_rate_items"] == {
        item_id: {job_a["annotator_id"]: "The audio is silent"}
    }
    assert summary["item_comments"] == {item_id: {job_a["annotator_id"]: "see the log"}}
    assert summary["rows"][0]["annotations"][job_a["annotator_id"]] is None
    assert {a["uuid"] for a in summary["annotators"]} == {
        job_a["annotator_id"],
        job_b["annotator_id"],
    }
    assert _summary(client, h, task_uuid, compact=True)["cannot_rate_items"] is None

    # The answers were kept, so taking the mark off brings them back.
    unmarked = _save(client, job_a, item_id, [{"evaluator_id": None, "value": None}])
    assert unmarked.json()["status"] == "completed"
    assert human_agreement() == (1, 2)
    assert _summary(client, h, task_uuid)["cannot_rate_items"] == {}


def test_cannot_rate_alone_completes_a_job_and_removing_it_reopens(client):
    h, _, task_uuid, item_id, (job, _) = _one_item_job_pair(client)

    def progress():
        jobs = client.get(f"/annotation-tasks/{task_uuid}", headers=h).json()["jobs"]
        found = next(j for j in jobs if j["uuid"] == job["uuid"])
        return found["status"], found["completed_item_count"]

    assert _save(client, job, item_id, [_cannot_rate()]).json()["status"] == "completed"
    assert progress() == ("completed", 1)
    _save(client, job, item_id, [{"evaluator_id": None, "value": None}])
    assert progress() == ("in_progress", 0)


def _status_and_progress(client, h, task_uuid, job):
    """The job's status and finished-item count, the same on the task and the annotator page."""
    pages = [f"/annotation-tasks/{task_uuid}", f"/annotators/{job['annotator_id']}"]
    seen = []
    for page in pages:
        jobs = client.get(page, headers=h).json()["jobs"]
        found = next(j for j in jobs if j["uuid"] == job["uuid"])
        seen.append((found["status"], found["completed_item_count"], found["item_count"]))
    assert seen[0] == seen[1]
    return seen[0]


def _job_on(client, h, task_uuid, item_ids):
    annotator = client.post(
        "/annotators", json={"name": f"a-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()["uuid"]
    return client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [annotator], "item_ids": item_ids},
        headers=h,
    ).json()["jobs"][0]


def test_progress_ignores_optional_evaluators_like_the_status_does(client):
    h = _signup(client)["headers"]
    required, optional = (ev["uuid"] for ev in _two_llm_evaluators(client, h))
    task_uuid = _llm_task(client, h, {"uuid": required})
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [required, optional], "optional_evaluator_ids": [optional]},
        headers=h,
    )
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload(n)} for n in ("i1", "i2")]},
        headers=h,
    ).json()["item_ids"]
    job = _job_on(client, h, task_uuid, items)
    assert _status_and_progress(client, h, task_uuid, job) == ("pending", 0, 2)

    _save(client, job, items[0], [{"evaluator_id": optional, "value": {"value": True}}])
    assert _status_and_progress(client, h, task_uuid, job) == ("in_progress", 0, 2)
    for done, item_id in enumerate(items, start=1):
        _save(client, job, item_id, [{"evaluator_id": required, "value": {"value": True}}])
        status = "completed" if done == 2 else "in_progress"
        assert _status_and_progress(client, h, task_uuid, job) == (status, done, 2)


def test_progress_asks_each_item_only_for_the_evaluators_that_fit_it(client):
    h = _signup(client)["headers"]
    llm_ev = _llm_evaluator(client, h)
    task_uuid = _llm_task(client, h, llm_ev)
    reply, tool_call = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("r")}, {"payload": _tool_call_payload("tc")}]},
        headers=h,
    ).json()["item_ids"]
    tool_ev = _tool_call_links(client, h, task_uuid)[0]["uuid"]
    job = _job_on(client, h, task_uuid, [reply, tool_call])

    _save(client, job, reply, [{"evaluator_id": tool_ev, "value": {"value": True}}])
    assert _status_and_progress(client, h, task_uuid, job) == ("in_progress", 0, 2)
    _save(client, job, reply, [{"evaluator_id": llm_ev["uuid"], "value": {"value": True}}])
    _save(client, job, tool_call, [{"evaluator_id": tool_ev, "value": {"value": True}}])
    assert _status_and_progress(client, h, task_uuid, job) == ("completed", 2, 2)


@pytest.mark.parametrize("tool_first", [True, False])
def test_progress_asks_a_reply_with_tool_calls_for_both_kinds(client, tool_first):
    h = _signup(client)["headers"]
    llm_ev = _llm_evaluator(client, h)["uuid"]
    task_uuid = _llm_task(client, h, {"uuid": llm_ev})
    payload = {**_tool_call_payload("both"), "agent_response": "Booked."}
    [item_id] = client.post(
        f"/annotation-tasks/{task_uuid}/items", json={"items": [{"payload": payload}]}, headers=h
    ).json()["item_ids"]
    tool_ev = _tool_call_links(client, h, task_uuid)[0]["uuid"]
    job = _job_on(client, h, task_uuid, [item_id])

    first, second = (tool_ev, llm_ev) if tool_first else (llm_ev, tool_ev)
    _save(client, job, item_id, [{"evaluator_id": first, "value": {"value": True}}])
    assert _status_and_progress(client, h, task_uuid, job) == ("in_progress", 0, 1)
    _save(client, job, item_id, [{"evaluator_id": second, "value": {"value": True}}])
    assert _status_and_progress(client, h, task_uuid, job) == ("completed", 1, 1)


def test_progress_with_only_optional_evaluators_counts_items_with_any_entry(client):
    h = _signup(client)["headers"]
    ev = _llm_evaluator(client, h)
    task_uuid = _llm_task(client, h, ev)
    client.put(
        f"/annotation-tasks/{task_uuid}/evaluators",
        json={"evaluator_ids": [ev["uuid"]], "optional_evaluator_ids": [ev["uuid"]]},
        headers=h,
    )
    items = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"]
    job = _job_on(client, h, task_uuid, items)
    assert _status_and_progress(client, h, task_uuid, job) == ("pending", 0, 1)
    _save(client, job, items[0], [{"evaluator_id": None, "value": {"comment": "fine"}}])
    assert _status_and_progress(client, h, task_uuid, job) == ("completed", 1, 1)


def test_progress_counts_answers_left_on_the_shared_default_evaluator(client):
    """Old jobs were moved to the workspace's copy of a default evaluator while
    their answers stayed on the shared default."""
    h = _signup(client)["headers"]
    from db import get_db_connection

    slug = "default-llm-next-reply"
    listed = client.get("/evaluators", headers=h).json()["items"]
    copy = next(e for e in listed if e["source_default_slug"] == slug)
    task_uuid = _llm_task(client, h, copy)
    item_id = client.post(
        f"/annotation-tasks/{task_uuid}/items",
        json={"items": [{"payload": llm_item_payload("i1")}]},
        headers=h,
    ).json()["item_ids"][0]
    job = _job_on(client, h, task_uuid, [item_id])
    _save(client, job, item_id, [{"evaluator_id": copy["uuid"], "value": {"value": True}}])
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE annotations SET evaluator_id = (SELECT uuid FROM evaluators WHERE slug = ?) "
            "WHERE job_id = ?",
            (slug, job["uuid"]),
        )
        conn.commit()
    comment = {"evaluator_id": None, "value": {"comment": "still done"}}
    assert _save(client, job, item_id, [comment]).json()["status"] == "completed"
    assert _status_and_progress(client, h, task_uuid, job) == ("completed", 1, 1)

    # Answering again on the workspace's copy, then removing it, reopens the item.
    for value, expected in (({"value": False}, ("completed", 1, 1)), (None, ("in_progress", 0, 1))):
        _save(client, job, item_id, [{"evaluator_id": copy["uuid"], "value": value}])
        assert _status_and_progress(client, h, task_uuid, job) == expected


def test_cannot_rate_withdraws_an_overall_answer_from_an_earlier_job(client):
    h, _, task_uuid, item_id, (job_a, job_b) = _one_item_job_pair(client)
    later = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [job_a["annotator_id"]], "item_ids": [item_id]},
        headers=h,
    ).json()["jobs"][0]
    overall = {"evaluator_id": None, "value": {"value": True}}
    for job in (job_a, job_b):
        assert _save(client, job, item_id, [overall]).status_code == 200

    def pairs():
        body = client.get(f"/annotation-tasks/{task_uuid}/agreement", headers=h).json()
        return body["human_human"]["pair_count"]

    assert pairs() == 1
    assert _save(client, later, item_id, [_cannot_rate()]).status_code == 200
    assert pairs() == 0


def test_whichever_came_last_counts_across_jobs_of_one_annotator(client):
    h, ev_id, task_uuid, item_id, (first, _) = _one_item_job_pair(client)
    second = client.post(
        f"/annotation-tasks/{task_uuid}/jobs",
        json={"annotator_ids": [first["annotator_id"]], "item_ids": [item_id]},
        headers=h,
    ).json()["jobs"][0]
    answer = {"evaluator_id": ev_id, "value": {"value": True}}
    _save(client, first, item_id, [answer])
    _save(client, second, item_id, [_cannot_rate()])

    def set_time(job, when):
        _run_sql("UPDATE annotations SET updated_at = ? WHERE job_id = ?", when, job["uuid"])

    def outcome():
        body = _summary(client, h, task_uuid)
        cell = body["rows"][0]["annotations"][first["annotator_id"]]
        return bool(body["cannot_rate_items"]), cell and cell["value"]

    set_time(first, "2026-01-01 00:00:00")
    set_time(second, "2026-01-02 00:00:00")
    assert outcome() == (True, None)
    set_time(first, "2026-01-03 00:00:00")
    assert outcome() == (False, True)
