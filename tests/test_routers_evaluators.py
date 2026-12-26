"""Tests for the evaluators router, focused on the list vs. detail payload shapes.

`GET /evaluators` returns a slimmed `live_version` (only `variables` /
`version_number` / `judge_model` / `uuid`) so bulky `system_prompt` and
`output_config` rubrics don't ship on the list. `GET /evaluators/{uuid}` still
returns the full version history with those fields.
"""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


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
            "first_name": "X",
            "last_name": "U",
            "email": f"ev-{suffix}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {"Authorization": f"Bearer {body['access_token']}"}


def _create_rating_evaluator(client, headers):
    name = f"ev-{uuid.uuid4().hex[:6]}"
    resp = client.post(
        "/evaluators",
        json={
            "name": name,
            "description": "d",
            "evaluator_type": "llm",
            "data_type": "text",
            "kind": "single",
            "output_type": "rating",
            "version": {
                "judge_model": "openai/gpt-4",
                "system_prompt": "Judge {{criteria}} carefully",
                "variables": [{"name": "criteria"}],
                "output_config": {
                    "scale": [
                        {"value": 1, "name": "Bad"},
                        {"value": 2, "name": "Good"},
                    ]
                },
            },
        },
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return name, resp.json()["uuid"], resp.json()["version_uuid"]


def test_list_evaluators_live_version_is_slim(client):
    h = _signup(client)
    name, ev_uuid, v_uuid = _create_rating_evaluator(client, h)

    resp = client.get("/evaluators?include_defaults=false", headers=h)
    assert resp.status_code == 200
    items = resp.json()["items"]
    mine = [e for e in items if e["uuid"] == ev_uuid]
    assert len(mine) == 1
    item = mine[0]

    # Top-level fields are unchanged and still present.
    for field in (
        "uuid",
        "name",
        "description",
        "evaluator_type",
        "data_type",
        "kind",
        "output_type",
        "is_default",
        "slug",
        "live_version_id",
        "created_at",
        "updated_at",
    ):
        assert field in item, f"missing top-level field {field}"
    assert item["is_default"] is False

    lv = item["live_version"]
    assert lv is not None
    # The slim summary keeps identity + variables (read by the test dialogs)...
    assert lv["uuid"] == v_uuid
    assert lv["version_number"] == 1
    assert lv["judge_model"] == "openai/gpt-4"
    assert [v["name"] for v in lv["variables"]] == ["criteria"]
    # ...but drops the heavy prompt text and rubric.
    assert "system_prompt" not in lv
    assert "output_config" not in lv


def test_list_evaluators_batched_live_version_matches_detail(client):
    """GET /evaluators resolves every row's live version from one batched query;
    across a multi-evaluator list, each row's live_version must match the id it
    was created with and the value the single-evaluator path resolves — no
    cross-contamination between evaluators."""
    from routers.evaluators import _evaluator_response
    from db import get_all_evaluators

    h = _signup(client)
    created = {}  # ev_uuid -> version_uuid
    for _ in range(3):
        _, ev_uuid, v_uuid = _create_rating_evaluator(client, h)
        created[ev_uuid] = v_uuid

    items = client.get("/evaluators?include_defaults=false", headers=h).json()["items"]
    by_uuid = {e["uuid"]: e for e in items}
    for ev_uuid, v_uuid in created.items():
        assert ev_uuid in by_uuid
        # The batched map picked the right live version for THIS evaluator.
        assert by_uuid[ev_uuid]["live_version"]["uuid"] == v_uuid
        # ...and it equals the un-batched single-evaluator shaping (no map).
        row = next(e for e in get_all_evaluators() if e["uuid"] == ev_uuid)
        assert (
            by_uuid[ev_uuid]["live_version"]
            == _evaluator_response(row).model_dump()["live_version"]
        )


def test_get_evaluator_detail_returns_full_versions(client):
    h = _signup(client)
    name, ev_uuid, v_uuid = _create_rating_evaluator(client, h)

    resp = client.get(f"/evaluators/{ev_uuid}", headers=h)
    assert resp.status_code == 200
    body = resp.json()

    # Detail shape keeps the full version history, not the slim live_version.
    assert "live_version" not in body
    versions = body["versions"]
    assert len(versions) == 1
    ver = versions[0]
    assert ver["uuid"] == v_uuid
    assert ver["system_prompt"] == "Judge {{criteria}} carefully"
    assert ver["output_config"]["scale"][0]["name"] == "Bad"
    assert [v["name"] for v in ver["variables"]] == ["criteria"]
    assert body["live_version_index"] == 0


def test_get_evaluator_detail_default_matches_no_compact(client):
    """Omitting `compact` must be byte-for-byte identical to `?compact=false`."""
    h = _signup(client)
    _, ev_uuid, _ = _create_rating_evaluator(client, h)

    default = client.get(f"/evaluators/{ev_uuid}", headers=h)
    explicit = client.get(f"/evaluators/{ev_uuid}?compact=false", headers=h)
    assert default.status_code == 200
    assert explicit.status_code == 200
    assert default.json() == explicit.json()
    # Heavy per-version fields are populated in the default response.
    ver = default.json()["versions"][0]
    assert ver["system_prompt"] == "Judge {{criteria}} carefully"
    assert ver["output_config"] is not None
    assert ver["variables"] is not None


def test_get_evaluator_detail_compact_nulls_heavy_version_fields(client):
    h = _signup(client)
    _, ev_uuid, v_uuid = _create_rating_evaluator(client, h)

    resp = client.get(f"/evaluators/{ev_uuid}?compact=true", headers=h)
    assert resp.status_code == 200
    body = resp.json()

    # Top-level evaluator identity is untouched.
    assert body["uuid"] == ev_uuid
    assert body["evaluator_type"] == "llm"
    assert body["data_type"] == "text"
    assert body["output_type"] == "rating"
    assert body["live_version_index"] == 0

    versions = body["versions"]
    assert len(versions) == 1
    ver = versions[0]
    # Heavy fields are nulled in place (key kept, value None).
    assert ver["system_prompt"] is None
    assert ver["output_config"] is None
    assert ver["variables"] is None
    # Lightweight version fields survive.
    assert ver["uuid"] == v_uuid
    assert ver["version_number"] == 1
    assert ver["judge_model"] == "openai/gpt-4"


# ---------------------------------------------------------------------------
# Reserved evaluator names (collide with bulk-CSV output columns)
# ---------------------------------------------------------------------------


def _binary_create_body(name):
    return {
        "name": name,
        "evaluator_type": "llm",
        "output_type": "binary",
        "version": {
            "judge_model": "openai/gpt-4",
            "system_prompt": "Judge it",
        },
    }


@pytest.mark.parametrize("reserved", ["name", "conversation_history", "  Name ", "NAME"])
def test_create_evaluator_rejects_reserved_name(client, reserved):
    h = _signup(client)
    resp = client.post("/evaluators", json=_binary_create_body(reserved), headers=h)
    assert resp.status_code == 422, resp.text
    assert "reserved" in resp.text.lower()


def test_update_evaluator_rejects_reserved_name(client):
    h = _signup(client)
    _, ev_uuid, _ = _create_rating_evaluator(client, h)
    resp = client.put(
        f"/evaluators/{ev_uuid}", json={"name": "conversation_history"}, headers=h
    )
    assert resp.status_code == 422, resp.text


def test_duplicate_evaluator_rejects_reserved_name(client):
    h = _signup(client)
    _, ev_uuid, _ = _create_rating_evaluator(client, h)
    resp = client.post(
        f"/evaluators/{ev_uuid}/duplicate", json={"name": "name"}, headers=h
    )
    assert resp.status_code == 422, resp.text


# ---------------------------------------------------------------------------
# Duplicate rubric scale points
# ---------------------------------------------------------------------------


def test_create_evaluator_rejects_duplicate_scale_labels(client):
    h = _signup(client)
    body = _binary_create_body(f"ev-{uuid.uuid4().hex[:6]}")
    body["output_type"] = "rating"
    body["version"]["output_config"] = {
        "scale": [
            {"value": 1, "name": "Good"},
            {"value": 2, "name": "good"},
        ]
    }
    resp = client.post("/evaluators", json=body, headers=h)
    assert resp.status_code == 422, resp.text
    assert "label" in resp.text.lower()


def test_create_evaluator_rejects_duplicate_scale_values(client):
    h = _signup(client)
    body = _binary_create_body(f"ev-{uuid.uuid4().hex[:6]}")
    body["output_type"] = "rating"
    body["version"]["output_config"] = {
        "scale": [
            {"value": 1, "name": "Bad"},
            {"value": 1, "name": "Good"},
        ]
    }
    resp = client.post("/evaluators", json=body, headers=h)
    assert resp.status_code == 422, resp.text
    assert "value" in resp.text.lower()


def test_add_version_rejects_duplicate_scale_labels(client):
    h = _signup(client)
    _, ev_uuid, _ = _create_rating_evaluator(client, h)
    resp = client.post(
        f"/evaluators/{ev_uuid}/versions",
        json={
            "judge_model": "openai/gpt-4",
            "system_prompt": "Judge {{criteria}} carefully",
            "variables": [{"name": "criteria"}],
            "output_config": {
                "scale": [
                    {"value": 1, "name": "Dup"},
                    {"value": 2, "name": "Dup"},
                ]
            },
        },
        headers=h,
    )
    assert resp.status_code == 422, resp.text


def _add_version(client, headers, ev_uuid, make_live=False):
    resp = client.post(
        f"/evaluators/{ev_uuid}/versions",
        json={
            "judge_model": "openai/gpt-4",
            "system_prompt": "Judge {{criteria}} again",
            "variables": [{"name": "criteria"}],
            "output_config": {
                "scale": [
                    {"value": 1, "name": "Bad"},
                    {"value": 2, "name": "Good"},
                ]
            },
            "make_live": make_live,
        },
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["version_uuid"]


def test_delete_version_hides_it_from_reads(client):
    h = _signup(client)
    _, ev_uuid, _ = _create_rating_evaluator(client, h)
    v2 = _add_version(client, h, ev_uuid, make_live=True)
    v1 = client.get(f"/evaluators/{ev_uuid}/versions", headers=h).json()
    v1_uuid = next(v["uuid"] for v in v1 if v["uuid"] != v2)

    resp = client.delete(f"/evaluators/{ev_uuid}/versions/{v1_uuid}", headers=h)
    assert resp.status_code == 200, resp.text

    listed = client.get(f"/evaluators/{ev_uuid}/versions", headers=h).json()
    assert [v["uuid"] for v in listed] == [v2]
    detail = client.get(f"/evaluators/{ev_uuid}", headers=h).json()
    assert [v["uuid"] for v in detail["versions"]] == [v2]
    assert detail["live_version_index"] == 0


def test_delete_version_rejects_the_live_version(client):
    h = _signup(client)
    _, ev_uuid, v1_uuid = _create_rating_evaluator(client, h)

    resp = client.delete(f"/evaluators/{ev_uuid}/versions/{v1_uuid}", headers=h)
    assert resp.status_code == 400, resp.text
    assert "live version" in resp.json()["detail"]

    _add_version(client, h, ev_uuid, make_live=True)
    assert client.delete(f"/evaluators/{ev_uuid}/versions/{v1_uuid}", headers=h).status_code == 200

    from db import set_evaluator_live_version

    assert set_evaluator_live_version(ev_uuid, v1_uuid) is False


def test_deleted_version_still_resolves_for_historical_reads(client):
    """A finished run stores an `evaluator_version_id`; deleting the version must
    not stop that id resolving to its number and prompt."""
    from db import get_evaluator_version, get_evaluator_versions, get_evaluator_versions_by_uuids

    h = _signup(client)
    _, ev_uuid, v1_uuid = _create_rating_evaluator(client, h)
    _add_version(client, h, ev_uuid, make_live=True)
    assert client.delete(f"/evaluators/{ev_uuid}/versions/{v1_uuid}", headers=h).status_code == 200

    stored = get_evaluator_version(v1_uuid)
    assert stored is not None and stored["version_number"] == 1
    assert stored["system_prompt"]
    assert v1_uuid in get_evaluator_versions_by_uuids([v1_uuid])
    assert v1_uuid not in [v["uuid"] for v in get_evaluator_versions(ev_uuid)]
    assert v1_uuid in [
        v["uuid"] for v in get_evaluator_versions(ev_uuid, include_deleted=True)
    ]


def test_delete_version_404s_on_unknown_repeat_and_other_org(client):
    h = _signup(client)
    _, ev_uuid, v1_uuid = _create_rating_evaluator(client, h)
    v2 = _add_version(client, h, ev_uuid, make_live=True)

    assert client.delete(
        f"/evaluators/{ev_uuid}/versions/{uuid.uuid4()}", headers=h
    ).status_code == 404
    assert client.delete(f"/evaluators/{ev_uuid}/versions/{v1_uuid}", headers=h).status_code == 200
    assert client.delete(f"/evaluators/{ev_uuid}/versions/{v1_uuid}", headers=h).status_code == 404

    # Cross-workspace answers 403 with the switch-workspace hint, same as
    # deleting the whole evaluator does.
    other = _signup(client)
    assert client.delete(f"/evaluators/{ev_uuid}/versions/{v2}", headers=other).status_code == 403


_BLANK_JUDGE_VERSIONS = [
    {"judge_model": "", "system_prompt": "Judge it"},
    {"judge_model": "openai/gpt-4.1", "system_prompt": ""},
    {"judge_model": "openai/gpt-4.1", "system_prompt": "   \n\t"},
    {"judge_model": "  ", "system_prompt": "Judge it"},
]


@pytest.mark.parametrize("evaluator_type", ["tool-call", "llm"])
@pytest.mark.parametrize("version", _BLANK_JUDGE_VERSIONS)
def test_blank_judge_prompt_or_model_is_rejected(client, evaluator_type, version):
    h = _signup(client)
    body = {
        "name": f"ev-{uuid.uuid4().hex[:6]}",
        "evaluator_type": evaluator_type,
        "data_type": "text",
        "kind": "single",
        "output_type": "binary",
    }
    rejected = client.post("/evaluators", json={**body, "version": version}, headers=h)
    assert rejected.status_code == 422, rejected.text

    created = client.post(
        "/evaluators",
        json={
            **body,
            "version": {"judge_model": "openai/gpt-4.1", "system_prompt": "Judge it"},
        },
        headers=h,
    )
    assert created.status_code == 200, created.text
    ev_uuid = created.json()["uuid"]

    new_version = client.post(
        f"/evaluators/{ev_uuid}/versions",
        json={**version, "make_live": True},
        headers=h,
    )
    assert new_version.status_code == 422, new_version.text
    detail = client.get(f"/evaluators/{ev_uuid}", headers=h).json()
    assert len(detail["versions"]) == 1


def test_judge_prompt_and_model_are_stored_as_sent(client):
    h = _signup(client)
    created = client.post(
        "/evaluators",
        json={
            "name": f"ev-{uuid.uuid4().hex[:6]}",
            "evaluator_type": "tool-call",
            "output_type": "binary",
            "version": {"judge_model": " openai/gpt-4.1 ", "system_prompt": "\nJudge it  "},
        },
        headers=h,
    )
    assert created.status_code == 200, created.text
    version = client.get(f"/evaluators/{created.json()['uuid']}", headers=h).json()["versions"][0]
    assert version["judge_model"] == " openai/gpt-4.1 "
    assert version["system_prompt"] == "\nJudge it  "


def test_every_evaluator_type_has_a_default_prompt():
    from typing import get_args

    from db import DEFAULT_PROMPTS_BY_PURPOSE
    from shared_enums import EvaluatorType

    assert set(get_args(EvaluatorType)) == set(DEFAULT_PROMPTS_BY_PURPOSE)


def test_default_prompt_for_tool_call(client):
    from db import DEFAULT_PROMPTS_BY_PURPOSE, DEFAULT_TEXT_JUDGE_MODEL

    h = _signup(client)
    r = client.get("/evaluators/default-prompt?purpose=tool-call", headers=h)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["purpose"] == "tool-call"
    assert body["name"] == "Tool call correctness"
    assert body["system_prompt"] == DEFAULT_PROMPTS_BY_PURPOSE["tool-call"]["system_prompt"]
    assert body["judge_model"] == DEFAULT_TEXT_JUDGE_MODEL
    assert body["evaluator_type"] == "tool-call"
    assert body["output_type"] == "binary"
    assert [s["name"] for s in body["output_config"]["scale"]] == ["Correct", "Wrong"]
    assert body["variables"] == []


def test_list_evaluators_filtered_by_tool_call_type(client):
    """The type filter returns the workspace's tool-call evaluators, including
    its copy of the shipped `Tool call correctness` default."""
    h = _signup(client)
    items = client.get("/evaluators?evaluator_type=tool-call", headers=h).json()["items"]
    assert items, "expected the seeded tool-call default fork"
    assert {e["evaluator_type"] for e in items} == {"tool-call"}
    from db import TOOL_CALL_EVALUATOR_SLUG

    forks = [e for e in items if e["source_default_slug"] == TOOL_CALL_EVALUATOR_SLUG]
    assert len(forks) == 1
    assert forks[0]["is_default"] is True
    from db import DEFAULT_TEXT_JUDGE_MODEL

    assert forks[0]["live_version"]["judge_model"] == DEFAULT_TEXT_JUDGE_MODEL


def test_tool_call_default_fork_is_protected(client):
    """The workspace's copy of `Tool call correctness` reports `is_protected`,
    refuses the delete, refuses a change to what it judges, and still takes a
    new name, description and rubric. An ordinary evaluator stays open."""
    h = _signup(client)
    from db import TOOL_CALL_EVALUATOR_SLUG

    items = client.get("/evaluators", headers=h).json()["items"]
    fork = next(
        e for e in items if e["source_default_slug"] == TOOL_CALL_EVALUATOR_SLUG
    )
    assert fork["is_protected"] is True
    assert client.delete(f"/evaluators/{fork['uuid']}", headers=h).status_code == 403

    for field, value in (
        ("evaluator_type", "llm"),
        ("data_type", "audio"),
        ("kind", "side_by_side"),
        ("output_type", "rating"),
    ):
        locked = client.put(
            f"/evaluators/{fork['uuid']}", json={field: value}, headers=h
        )
        assert locked.status_code == 403, f"{field}: {locked.text}"

    renamed = client.put(
        f"/evaluators/{fork['uuid']}",
        json={"name": "Tool calls, checked by hand", "description": "d"},
        headers=h,
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["is_protected"] is True
    new_rubric = client.post(
        f"/evaluators/{fork['uuid']}/versions",
        json={
            "judge_model": "openai/gpt-4.1",
            "system_prompt": "Check the tool call",
            "make_live": True,
            "output_config": {
                "scale": [
                    {"value": True, "name": "Right call"},
                    {"value": False, "name": "Wrong call"},
                ]
            },
        },
        headers=h,
    )
    assert new_rubric.status_code == 200, new_rubric.text

    other = next(
        e for e in items if e["source_default_slug"] != TOOL_CALL_EVALUATOR_SLUG
    )
    assert other["is_protected"] is False
    assert (
        client.put(
            f"/evaluators/{other['uuid']}", json={"output_type": "rating"}, headers=h
        ).status_code
        == 200
    )
    assert client.delete(f"/evaluators/{other['uuid']}", headers=h).status_code == 200


def _set_display(client, headers, ev_uuid, version_uuid, scale):
    return client.put(
        f"/evaluators/{ev_uuid}/versions/{version_uuid}/scale-display",
        json={"scale": scale},
        headers=headers,
    )


def test_scale_display_changes_order_and_colors_on_the_same_version(client):
    headers = _signup(client)
    _, ev_uuid, version_uuid = _create_rating_evaluator(client, headers)

    resp = _set_display(
        client, headers, ev_uuid, version_uuid, [{"value": 2, "color": "blue"}, {"value": 1}]
    )
    assert resp.status_code == 200, resp.text

    versions = client.get(f"/evaluators/{ev_uuid}/versions", headers=headers).json()
    assert [v["uuid"] for v in versions] == [version_uuid]
    assert versions[0]["output_config"]["scale"] == [
        {"value": 2, "name": "Good", "description": None, "color": "blue"},
        {"value": 1, "name": "Bad", "description": None, "color": None},
    ]

    # Leaving the color out goes back to the default.
    resp = _set_display(client, headers, ev_uuid, version_uuid, [{"value": 2}, {"value": 1}])
    assert [r["color"] for r in resp.json()["output_config"]["scale"]] == [None, None]


def test_scale_display_needs_every_row_exactly_once(client):
    headers = _signup(client)
    _, ev_uuid, version_uuid = _create_rating_evaluator(client, headers)
    for values in ([], [1], [1, 1], [1, 2, 3]):
        resp = _set_display(
            client, headers, ev_uuid, version_uuid, [{"value": v} for v in values]
        )
        assert resp.status_code == 400, values


def test_scale_display_on_a_binary_version_without_labels(client):
    headers = _signup(client)
    created = client.post(
        "/evaluators",
        json={
            "name": f"ev-{uuid.uuid4().hex[:6]}",
            "version": {"judge_model": "openai/gpt-4", "system_prompt": "Judge"},
        },
        headers=headers,
    ).json()
    resp = _set_display(
        client,
        headers,
        created["uuid"],
        created["version_uuid"],
        [{"value": False, "color": "grey"}, {"value": True}],
    )
    assert resp.status_code == 200, resp.text
    assert [(r["value"], r["name"], r["color"]) for r in resp.json()["output_config"]["scale"]] == [
        (False, "Wrong", "grey"),
        (True, "Correct", None),
    ]


def test_scale_display_unknown_version_and_other_workspace(client):
    headers = _signup(client)
    _, ev_uuid, version_uuid = _create_rating_evaluator(client, headers)
    rows = [{"value": 1}, {"value": 2}]
    assert _set_display(client, headers, ev_uuid, str(uuid.uuid4()), rows).status_code == 404
    assert _set_display(client, _signup(client), ev_uuid, version_uuid, rows).status_code == 403


def _bulk_delete(client, headers, ids):
    return client.post(
        "/evaluators/bulk-delete", json={"evaluator_ids": ids}, headers=headers
    )


def _exists(client, headers, ev_uuid):
    return client.get(f"/evaluators/{ev_uuid}", headers=headers).status_code == 200


def test_bulk_delete_removes_only_the_named_evaluators(client):
    h = _signup(client)
    a, b, kept = (_create_rating_evaluator(client, h)[1] for _ in range(3))

    resp = _bulk_delete(client, h, [a, b, a])
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"deleted_count": 2, "message": "Deleted 2 evaluator(s)"}
    assert [_exists(client, h, e) for e in (a, b, kept)] == [False, False, True]


@pytest.mark.parametrize(
    "blocker,status,detail",
    [
        ("protected", 403, "This evaluator cannot be deleted"),
        ("template", 403, "Default evaluators cannot be modified"),
        ("other_workspace", 404, "Evaluator not found"),
        ("unknown", 404, "Evaluator not found"),
    ],
)
def test_bulk_delete_is_all_or_none(client, blocker, status, detail):
    from db import TOOL_CALL_EVALUATOR_SLUG, get_evaluator_by_slug

    h = _signup(client)
    mine = _create_rating_evaluator(client, h)[1]
    if blocker == "protected":
        items = client.get("/evaluators", headers=h).json()["items"]
        bad = next(e["uuid"] for e in items if e["is_protected"])
    elif blocker == "template":
        bad = get_evaluator_by_slug(TOOL_CALL_EVALUATOR_SLUG)["uuid"]
    elif blocker == "other_workspace":
        bad = _create_rating_evaluator(client, _signup(client))[1]
    else:
        bad = str(uuid.uuid4())

    resp = _bulk_delete(client, h, [mine, bad])
    assert resp.status_code == status, resp.text
    assert resp.json()["detail"] == detail
    assert _exists(client, h, mine)


def test_bulk_delete_rejects_an_empty_list_and_needs_sign_in(client):
    resp = _bulk_delete(client, _signup(client), [])
    assert resp.status_code == 400
    assert resp.json()["detail"] == "evaluator_ids must not be empty"
    assert _bulk_delete(client, {}, [str(uuid.uuid4())]).status_code in (401, 403)


def test_bulk_delete_relinks_tasks_only_after_a_tool_call_evaluator(client):
    h = _signup(client)
    plain = _create_rating_evaluator(client, h)[1]
    tool_call = []
    for _ in range(2):
        body = _binary_create_body(f"tc-{uuid.uuid4().hex[:6]}")
        body["evaluator_type"] = "tool-call"
        created = client.post("/evaluators", json=body, headers=h)
        assert created.status_code == 200, created.text
        tool_call.append(created.json()["uuid"])

    with patch("routers.evaluators.ensure_tool_call_evaluator_on_tasks") as relink:
        assert _bulk_delete(client, h, [plain]).status_code == 200
        relink.assert_not_called()
        assert _bulk_delete(client, h, tool_call).status_code == 200
        relink.assert_called_once()
