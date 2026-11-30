"""Integration tests for the /traces router."""

from __future__ import annotations

import json
import uuid
from unittest.mock import patch

import pytest

import db
import trace_scoring as ts
from routers.traces import (
    MAX_DELETE_IDS,
    MAX_LABELS,
    MAX_LIST_LIMIT,
    MAX_SCORE_FILTERS,
)
from utils import TRACE_SCORING_CONFIG_KEY, TRACES_CONFIG_KEY, trace_scoring_enabled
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
            "first_name": "Tr",
            "last_name": "U",
            "email": f"tr-{suffix}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {"Authorization": f"Bearer {body['access_token']}"}


def _api_key_headers(client, h):
    created = client.post("/api-keys", json={"name": "ingest"}, headers=h)
    assert created.status_code == 201, created.text
    return {"X-API-Key": created.json()["key"]}


def _create_agent(client, h, interaction_type=None):
    body = {"name": f"a-{uuid.uuid4().hex[:6]}", "type": "agent"}
    if interaction_type:
        body["interaction_type"] = interaction_type
    return client.post("/agents", json=body, headers=h).json()


def _signup_with_agent(client):
    """Sign up a fresh workspace and return its headers plus one agent's uuid."""
    h = _signup(client)
    return h, _create_agent(client, h)["uuid"]


def _payload(
    agent_id: str, message_id: str, conversation_id: str = "conv-1", **overrides
):
    payload = {
        "agent_id": agent_id,
        "message_id": message_id,
        "conversation_id": conversation_id,
        "input": [
            {"role": "system", "content": "You are a vaccination assistant."},
            {"role": "user", "content": "When is my daughter's next vaccination?"},
        ],
        "output": {
            "response": "Aapki beti ka agla vaccination 14 weeks pe hai.",
            "tool_calls": [
                {"tool": "get_schedule", "arguments": {"child_age_weeks": 14}}
            ],
        },
        "metadata": [{"key": "gen_ai.request.model", "value": "gpt-4"}],
    }
    payload.update(overrides)
    return payload


def _general_payload(agent_id: str, message_id: str, **overrides):
    """Trace shaped for a `general` agent: a standalone prompt, not a conversation."""
    overrides.setdefault(
        "input", "Summarize the vaccination schedule for a 14-week-old."
    )
    return _payload(agent_id, message_id, **overrides)


def _signup_with_general_agent(client):
    h = _signup(client)
    return h, _create_agent(client, h, interaction_type="general")["uuid"]


def _mid() -> str:
    return f"m-{uuid.uuid4().hex[:10]}"


def _post_trace(client, h, payload):
    res = client.post("/traces", json=payload, headers=h)
    assert res.status_code == 200, res.text
    return res.json()


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def test_ingest_requires_auth(client):
    agent_id = "00000000-0000-4000-8000-000000000001"
    assert client.post("/traces", json=_payload(agent_id, _mid())).status_code in (
        401,
        403,
    )
    assert (
        client.post(
            "/traces",
            json=_payload(agent_id, _mid()),
            headers={"X-API-Key": "sk_bogus"},
        ).status_code
        == 401
    )


def test_ingest_with_jwt_always_inserts(client):
    """Reusing a message_id must keep both turns: matching on it once threw one
    of them away."""
    h, agent_id = _signup_with_agent(client)
    mid = _mid()

    first = _post_trace(
        client, h, _payload(agent_id, mid, output={"response": "first answer"})
    )
    assert len(first["uuid"]) == 36
    assert first["message_id"] == mid
    assert first["conversation_id"] == "conv-1"
    assert first["created_at"].endswith("Z") and "T" in first["created_at"]

    retry = _post_trace(
        client, h, _payload(agent_id, mid, output={"response": "second answer"})
    )
    assert retry["uuid"] != first["uuid"]

    listed = client.get("/traces", headers=h).json()
    assert listed["total"] == 2
    assert {item["response_preview"] for item in listed["items"]} == {
        "first answer",
        "second answer",
    }
    for created, expected in ((first, "first answer"), (retry, "second answer")):
        full = client.get(f"/traces/{created['uuid']}", headers=h).json()
        assert full["output"]["response"] == expected


def test_ingest_with_api_key(client):
    h, agent_id = _signup_with_agent(client)
    key_headers = _api_key_headers(client, h)

    body = _post_trace(client, key_headers, _payload(agent_id, _mid()))
    assert len(body["uuid"]) == 36


def test_ingest_validation(client):
    h, agent_id = _signup_with_agent(client)

    # output is required.
    bad = _payload(agent_id, _mid())
    del bad["output"]
    assert client.post("/traces", json=bad, headers=h).status_code == 422

    # output needs a response or at least one tool call.
    empty_output = _payload(
        agent_id, _mid(), output={"response": "  ", "tool_calls": None}
    )
    assert client.post("/traces", json=empty_output, headers=h).status_code == 422

    # Tool-call-only turns are legal.
    tool_only = _payload(
        agent_id,
        _mid(),
        output={"tool_calls": [{"tool": "get_schedule", "arguments": {}}]},
    )
    ok = _post_trace(client, h, tool_only)
    tool_only_row = next(
        item
        for item in client.get("/traces", headers=h).json()["items"]
        if item["uuid"] == ok["uuid"]
    )
    assert tool_only_row["response_preview"] is None
    assert tool_only_row["tool_names"] == ["get_schedule"]
    assert tool_only_row["tool_calls"] == [
        {"tool": "get_schedule", "arguments": {}, "output": None}
    ]

    # input must be non-empty.
    assert (
        client.post(
            "/traces", json=_payload(agent_id, _mid(), input=[]), headers=h
        ).status_code
        == 422
    )

    # Unknown top-level keys are rejected; new needs belong in metadata.
    extra_top = _payload(agent_id, _mid())
    extra_top["custom_fields"] = []
    assert client.post("/traces", json=extra_top, headers=h).status_code == 422

    # Metadata entries are strict {key, value} pairs.
    bad_meta = _payload(
        agent_id, _mid(), metadata=[{"key": "k", "value": "v", "extra": 1}]
    )
    assert client.post("/traces", json=bad_meta, headers=h).status_code == 422

    # OpenAI-format extras on input turns pass through (tool_calls, tool_call_id).
    openai_history = _payload(
        agent_id,
        _mid(),
        input=[
            {"role": "user", "content": "check the schedule"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_schedule", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": "{\"weeks\": 14}", "tool_call_id": "call_1"},
        ],
    )
    ok = _post_trace(client, h, openai_history)


def test_ingest_rejects_oversized_payloads(client):
    h, agent_id = _signup_with_agent(client)

    too_many_turns = _payload(
        agent_id, _mid(), input=[{"role": "user", "content": "hi"}] * 501
    )
    assert client.post("/traces", json=too_many_turns, headers=h).status_code == 422

    long_turn = _payload(
        agent_id, _mid(), input=[{"role": "user", "content": "x" * 50_001}]
    )
    assert client.post("/traces", json=long_turn, headers=h).status_code == 422

    long_response = _payload(agent_id, _mid(), output={"response": "x" * 50_001})
    assert client.post("/traces", json=long_response, headers=h).status_code == 422

    too_many_calls = _payload(
        agent_id,
        _mid(),
        output={"response": "ok", "tool_calls": [{"tool": "get_schedule"}] * 51},
    )
    assert client.post("/traces", json=too_many_calls, headers=h).status_code == 422

    too_much_metadata = _payload(
        agent_id, _mid(), metadata=[{"key": "k", "value": "v"}] * 101
    )
    assert client.post("/traces", json=too_much_metadata, headers=h).status_code == 422

    longest_value = _payload(
        agent_id, _mid(), metadata=[{"key": "expert_answer", "value": "x" * 50_000}]
    )
    assert client.post("/traces", json=longest_value, headers=h).status_code == 200
    too_long_value = _payload(
        agent_id, _mid(), metadata=[{"key": "expert_answer", "value": "x" * 50_001}]
    )
    assert client.post("/traces", json=too_long_value, headers=h).status_code == 422


def test_ingest_cap_returns_429(client, monkeypatch):
    from routers import traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    _cap(monkeypatch, max_traces=1)

    _post_trace(client, h, _payload(agent_id, _mid()))

    capped = client.post("/traces", json=_payload(agent_id, _mid()), headers=h)
    assert capped.status_code == 429
    detail = capped.json()["detail"]
    assert detail["current"] == 1
    assert detail["max_traces"] == 1
    assert "hint" in detail
    with db.get_db_connection() as conn:
        rows = conn.execute(
            "SELECT limit_name, kind, requested, cap FROM limit_hits WHERE org_uuid = "
            "(SELECT org_uuid FROM agents WHERE uuid = ?)",
            (agent_id,),
        ).fetchall()
    assert [tuple(r) for r in rows] == [("max_traces", "trace", 2, 1)]


def test_ingest_without_ids_stores_null_labels(client):
    h, agent_id = _signup_with_agent(client)
    body = _payload(agent_id, _mid())
    del body["message_id"]
    del body["conversation_id"]

    first = _post_trace(client, h, body)
    assert first["message_id"] is None
    assert first["conversation_id"] is None

    summary = client.get("/traces", headers=h).json()["items"][0]
    assert summary["message_id"] is None and summary["conversation_id"] is None
    full = client.get(f"/traces/{first['uuid']}", headers=h).json()
    assert full["message_id"] is None and full["conversation_id"] is None

    second = _post_trace(client, h, body)
    assert second["uuid"] != first["uuid"]
    assert client.get("/traces", headers=h).json()["total"] == 2


def test_ingest_accepts_a_message_id_without_a_conversation_id(client):
    h, agent_id = _signup_with_agent(client)
    mid = _mid()
    body = _payload(agent_id, mid)
    del body["conversation_id"]

    created = _post_trace(client, h, body)
    assert created["message_id"] == mid
    assert created["conversation_id"] is None


def test_ingest_requires_a_known_agent(client):
    h, agent_id = _signup_with_agent(client)

    missing_agent = _payload(agent_id, _mid())
    del missing_agent["agent_id"]
    assert client.post("/traces", json=missing_agent, headers=h).status_code == 422

    for bad_agent_id in ("", "x" * 37):
        bad = client.post(
            "/traces", json=_payload(bad_agent_id, _mid()), headers=h
        )
        assert bad.status_code == 422, bad.text

    unknown = client.post(
        "/traces",
        json=_payload("00000000-0000-4000-8000-000000000002", _mid()),
        headers=h,
    )
    assert unknown.status_code == 404, unknown.text
    assert unknown.json()["detail"] == "Agent not found"


def test_ingest_rejects_agent_from_another_workspace(client):
    h, _ = _signup_with_agent(client)
    _, other_agent_id = _signup_with_agent(client)

    res = client.post("/traces", json=_payload(other_agent_id, _mid()), headers=h)
    assert res.status_code == 404, res.text
    assert res.json()["detail"] == "Agent not found"


def test_ingest_checks_agent_before_writing(client):
    h, agent_id = _signup_with_agent(client)
    mid = _mid()
    _post_trace(client, h, _payload(agent_id, mid))

    retry = client.post(
        "/traces",
        json=_payload("00000000-0000-4000-8000-000000000003", mid),
        headers=h,
    )
    assert retry.status_code == 404, retry.text


def test_same_message_id_on_two_agents_is_two_traces(client):
    h, agent_id = _signup_with_agent(client)
    other_agent_id = _create_agent(client, h)["uuid"]
    mid = _mid()

    first = _post_trace(client, h, _payload(agent_id, mid))
    second = _post_trace(client, h, _payload(other_agent_id, mid))
    assert second["uuid"] != first["uuid"]

    full = client.get(f"/traces/{first['uuid']}", headers=h).json()
    assert full["agent_id"] == agent_id
    other = client.get(f"/traces/{second['uuid']}", headers=h).json()
    assert other["agent_id"] == other_agent_id


# ---------------------------------------------------------------------------
# List / detail / bulk delete
# ---------------------------------------------------------------------------


def test_list_accepts_an_api_key_and_stays_in_its_workspace(client):
    h, agent_id = _signup_with_agent(client)
    key_headers = _api_key_headers(client, h)
    trace = _post_trace(client, h, _payload(agent_id, _mid(), labels=["prod"]))

    res = client.get("/traces", params={"labels": "prod"}, headers=key_headers)
    assert res.status_code == 200, res.text
    assert [t["uuid"] for t in res.json()["items"]] == [trace["uuid"]]

    other_h, other_agent = _signup_with_agent(client)
    _post_trace(client, other_h, _payload(other_agent, _mid()))
    assert client.get("/traces", headers=key_headers).json()["total"] == 1
    assert (
        client.get("/traces", headers={"X-API-Key": "sk_bogus"}).status_code == 401
    )


def test_list_returns_full_content_only_when_asked_and_pages_through_it(client):
    h, agent_id = _signup_with_agent(client)
    key_headers = _api_key_headers(client, h)
    long_reply = "x" * 2000
    sent = [
        _post_trace(
            client,
            h,
            _payload(
                agent_id,
                _mid(),
                output={"response": f"{i}{long_reply}"},
                metadata=[{"key": "n", "value": str(i)}],
            ),
        )
        for i in range(3)
    ]

    plain = client.get("/traces", headers=key_headers).json()["items"][0]
    assert plain["input"] is None and plain["output"] is None and plain["metadata"] is None
    assert len(plain["response_preview"]) < len(long_reply)

    pages = [
        client.get(
            "/traces",
            params={"include_content": True, "limit": 2, "offset": offset},
            headers=key_headers,
        ).json()
        for offset in (0, 2)
    ]
    assert [len(p["items"]) for p in pages] == [2, 1]
    assert all(p["total"] == 3 for p in pages)
    rows = [row for p in pages for row in p["items"]]
    assert {row["uuid"] for row in rows} == {t["uuid"] for t in sent}
    for row in rows:
        detail = client.get(f"/traces/{row['uuid']}", headers=h).json()
        assert row["input"] == detail["input"]
        assert row["output"] == detail["output"]
        assert row["metadata"] == detail["metadata"]
    assert sorted(row["output"]["response"][0] for row in rows) == ["0", "1", "2"]


def _set_created_at(trace_uuid, stored):
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE traces SET created_at = ? WHERE uuid = ?", (stored, trace_uuid)
        )
        conn.commit()


def test_list_filters_by_creation_time(client):
    h, agent_id = _signup_with_agent(client)
    old = _post_trace(client, h, _payload(agent_id, _mid()))
    edge = _post_trace(client, h, _payload(agent_id, _mid()))
    new = _post_trace(client, h, _payload(agent_id, _mid()))
    _set_created_at(old["uuid"], "2026-01-01 09:59:59")
    _set_created_at(edge["uuid"], "2026-01-01 10:00:00")
    _set_created_at(new["uuid"], "2026-01-02 00:00:00")

    def listed(**params):
        res = client.get("/traces", params=params, headers=h)
        assert res.status_code == 200, res.text
        return {t["uuid"] for t in res.json()["items"]}

    assert listed(created_after="2026-01-01T10:00:00Z") == {edge["uuid"], new["uuid"]}
    assert listed(created_before="2026-01-01T10:00:00Z") == {old["uuid"]}
    assert listed(
        created_after="2026-01-01T10:00:00", created_before="2026-01-02T00:00:00"
    ) == {edge["uuid"]}
    # 15:30 in India is 10:00 UTC.
    assert listed(created_after="2026-01-01T15:30:00+05:30") == {
        edge["uuid"],
        new["uuid"],
    }
    # The value a row reports for itself works as the next cursor.
    edge_row = client.get(f"/traces/{edge['uuid']}", headers=h).json()
    assert listed(created_after=edge_row["created_at"]) == {edge["uuid"], new["uuid"]}

    assert (
        client.get("/traces", params={"created_after": "yesterday"}, headers=h).status_code
        == 422
    )
    assert (
        client.get(
            "/traces", params={"created_after": "0001-01-01T00:00:00+01:00"}, headers=h
        ).status_code
        == 422
    )


def test_bulk_endpoints_select_all_honour_the_creation_time(client):
    h, agent_id = _signup_with_agent(client)
    old = _post_trace(client, h, _payload(agent_id, _mid()))
    new = _post_trace(client, h, _payload(agent_id, _mid()))
    _set_created_at(old["uuid"], "2026-01-01 00:00:00")
    _set_created_at(new["uuid"], "2026-02-01 00:00:00")

    converted = _convert(
        client,
        h,
        select_all=True,
        created_after="2026-01-15T00:00:00Z",
        type="tool_call",
    )
    assert converted.status_code == 200, converted.text
    assert converted.json()["created"] == 1

    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "created_before": "2026-01-15T00:00:00Z"},
        headers=h,
    )
    assert res.status_code == 200 and res.json() == {"deleted": 1}
    assert client.get(f"/traces/{old['uuid']}", headers=h).status_code == 404
    assert client.get(f"/traces/{new['uuid']}", headers=h).status_code == 200


def test_curation_endpoints_are_jwt_only(client):
    h = _signup(client)
    key_headers = _api_key_headers(client, h)

    trace_uuid = "00000000-0000-4000-8000-000000000001"
    assert client.get("/traces").status_code in (401, 403)
    assert (
        client.get(f"/traces/{trace_uuid}", headers=key_headers).status_code
        in (401, 403)
    )
    assert (
        client.post(
            "/traces/bulk-delete",
            json={"trace_ids": [trace_uuid]},
            headers=key_headers,
        ).status_code
        in (401, 403)
    )


def test_list_and_detail_roundtrip(client):
    h, agent_id = _signup_with_agent(client)

    mid_a = _mid()
    client.post(
        "/traces", json=_payload(agent_id, mid_a, conversation_id="conv-a"), headers=h
    )
    mid_b = _mid()
    openai_extras = [
        {"role": "user", "content": "check the POLIO schedule"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_schedule", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "content": "{\"weeks\": 14}", "tool_call_id": "call_1"},
        {"role": "user", "content": "and in months?"},
    ]
    created_b = _post_trace(
        client,
        h,
        _payload(agent_id, mid_b, conversation_id="conv-b", input=openai_extras),
    )

    listed = client.get("/traces", headers=h)
    assert listed.status_code == 200
    body = listed.json()
    assert set(body) == {"items", "total", "limit", "offset", "score_averages"}
    assert body["score_averages"] is None
    assert body["total"] == 2 and body["limit"] == 50 and body["offset"] == 0
    # Newest first.
    assert [item["message_id"] for item in body["items"]] == [mid_b, mid_a]
    summary_b = body["items"][0]
    assert summary_b["turn_count"] == 4
    assert summary_b["tool_call_count"] == 1
    assert summary_b["tool_names"] == ["get_schedule"]
    assert summary_b["tool_calls"] == [
        {"tool": "get_schedule", "arguments": {"child_age_weeks": 14}, "output": None}
    ]
    assert summary_b["metadata_count"] == 1
    assert summary_b["input_preview"] == "and in months?"
    assert summary_b["response_preview"].startswith("Aapki beti")

    detail = client.get(f"/traces/{created_b['uuid']}", headers=h)
    assert detail.status_code == 200
    full = detail.json()
    assert full["conversation_id"] == "conv-b"
    # OpenAI-format extras on history turns survive storage verbatim.
    assert full["input"][1]["tool_calls"][0]["function"]["name"] == "get_schedule"
    assert full["input"][2]["tool_call_id"] == "call_1"
    assert full["output"]["tool_calls"][0] == {
        "tool": "get_schedule",
        "arguments": {"child_age_weeks": 14},
        "output": None,
    }
    assert full["metadata"] == [{"key": "gen_ai.request.model", "value": "gpt-4"}]

    assert (
        client.get(
            "/traces/00000000-0000-4000-8000-000000000001", headers=h
        ).status_code
        == 404
    )
    # Another workspace can't read this trace: it exists, so 403 not 404.
    other = _signup(client)
    denied = client.get(f"/traces/{created_b['uuid']}", headers=other)
    assert denied.status_code == 403
    assert denied.json()["detail"] == "This resource belongs to a different workspace"


def test_output_with_multiple_tool_calls_roundtrips(client):
    # A Responses turn can emit several tool calls (parallel, or accumulated
    # across round-trips) alongside its reply, so output.tool_calls is a list:
    # every entry, in order, must survive the count and the detail body.
    h, agent_id = _signup_with_agent(client)
    mid = _mid()
    output = {
        "response": "You're booked for Thursday at 4:30 PM.",
        "tool_calls": [
            {"tool": "check_availability", "arguments": {"date": "Thursday"}},
            {
                "tool": "book_appointment",
                "arguments": {
                    "patient_name": "Sam",
                    "date": "Thursday",
                    "time_slot": "4:30 PM",
                },
            },
        ],
    }
    created = _post_trace(
        client, h, _payload(agent_id, mid, output=output)
    )

    summary = client.get("/traces", headers=h).json()["items"][0]
    assert summary["tool_call_count"] == 2
    assert summary["tool_names"] == ["check_availability", "book_appointment"]
    assert summary["tool_calls"] == [
        {**call, "output": None} for call in output["tool_calls"]
    ]
    assert summary["response_preview"].startswith("You're booked")

    full = client.get(f"/traces/{created['uuid']}", headers=h).json()
    assert full["output"]["tool_calls"] == [
        {**call, "output": None} for call in output["tool_calls"]
    ]
    assert full["output"]["response"] == output["response"]


def test_previews_are_truncated_but_the_full_text_is_kept(client):
    h, agent_id = _signup_with_agent(client)
    question = "When is the next vaccination? " * 20
    answer = "Aapki beti ka agla vaccination 14 weeks pe hai. " * 20
    created = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            input=[{"role": "user", "content": question}],
            output={"response": answer},
        ),
    )

    summary = client.get("/traces", headers=h).json()["items"][0]
    for preview, full_text in (
        (summary["input_preview"], question),
        (summary["response_preview"], answer),
    ):
        assert len(preview) == 160
        assert preview.endswith("…")
        assert preview[:-1] == full_text.strip()[:159]

    full = client.get(f"/traces/{created['uuid']}", headers=h).json()
    assert full["input"][0]["content"] == question
    assert full["output"]["response"] == answer


def test_list_pagination(client):
    h, agent_id = _signup_with_agent(client)
    mids = [_mid() for _ in range(3)]
    for mid in mids:
        _post_trace(client, h, _payload(agent_id, mid))

    for offset, expected_mid in enumerate(reversed(mids)):
        page = client.get(
            "/traces", params={"limit": 1, "offset": offset}, headers=h
        ).json()
        assert page["total"] == 3
        assert page["limit"] == 1 and page["offset"] == offset
        assert [item["message_id"] for item in page["items"]] == [expected_mid]


def test_bulk_delete_router_contract(client):
    h, agent_id = _signup_with_agent(client)
    mid_keep = _mid()
    kept = _post_trace(client, h, _payload(agent_id, mid_keep))
    gone_a = _post_trace(client, h, _payload(agent_id, _mid()))
    gone_b = _post_trace(client, h, _payload(agent_id, _mid()))

    # trace_ids is required and must be non-empty.
    assert client.post("/traces/bulk-delete", json={}, headers=h).status_code == 422
    assert (
        client.post(
            "/traces/bulk-delete", json={"trace_ids": []}, headers=h
        ).status_code
        == 422
    )

    filtered = client.post(
        "/traces/bulk-delete",
        json={"trace_ids": [gone_a["uuid"], gone_b["uuid"]]},
        headers=h,
    )
    assert filtered.status_code == 200
    assert filtered.json() == {"deleted": 2}
    assert client.get("/traces", headers=h).json()["total"] == 1

    by_ids = client.post(
        "/traces/bulk-delete", json={"trace_ids": [kept["uuid"]]}, headers=h
    )
    assert by_ids.status_code == 200 and by_ids.json() == {"deleted": 1}
    assert client.get(f"/traces/{kept['uuid']}", headers=h).status_code == 404

    reingested = _post_trace(client, h, _payload(agent_id, mid_keep))
    assert reingested["uuid"] != kept["uuid"]


def test_agent_id_is_returned_on_list_and_detail(client):
    h, agent_id = _signup_with_agent(client)
    created = _post_trace(client, h, _payload(agent_id, _mid()))

    assert client.get("/traces", headers=h).json()["items"][0]["agent_id"] == agent_id

    detail = client.get(f"/traces/{created['uuid']}", headers=h)
    assert detail.status_code == 200, detail.text
    assert detail.json()["agent_id"] == agent_id


def test_list_filters_by_agent_id(client):
    h, agent_a = _signup_with_agent(client)
    agent_b = _create_agent(client, h)["uuid"]
    mid_a = _mid()
    client.post(
        "/traces",
        json=_payload(
            agent_a,
            mid_a,
            conversation_id="conv-a",
            input=[{"role": "user", "content": "POLIO booster for agent a"}],
        ),
        headers=h,
    )
    client.post(
        "/traces",
        json=_payload(agent_a, _mid(), conversation_id="conv-other"),
        headers=h,
    )
    client.post(
        "/traces",
        json=_payload(
            agent_b,
            _mid(),
            conversation_id="conv-a",
            input=[{"role": "user", "content": "POLIO booster for agent b"}],
        ),
        headers=h,
    )

    # `total` counts the filtered set, not every trace in the workspace.
    only_a = client.get("/traces", params={"agent_id": agent_a}, headers=h).json()
    assert only_a["total"] == 2
    assert {item["agent_id"] for item in only_a["items"]} == {agent_a}
    assert mid_a in {item["message_id"] for item in only_a["items"]}

    only_b = client.get("/traces", params={"agent_id": agent_b}, headers=h).json()
    assert only_b["total"] == 1
    assert only_b["items"][0]["agent_id"] == agent_b


def test_list_filters_by_output_type(client):
    h, agent_id = _signup_with_agent(client)
    reply_only = _post_trace(
        client, h, _payload(agent_id, _mid(), output={"response": "just a reply"})
    )
    tools_only = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            output={"tool_calls": [{"tool": "get_schedule", "arguments": {}}]},
        ),
    )
    # A trace carrying both counts as a reply, matching what the row shows.
    both = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            output={
                "response": "here you go",
                "tool_calls": [{"tool": "get_schedule", "arguments": {}}],
            },
        ),
    )

    assert client.get("/traces", headers=h).json()["total"] == 3

    replies = client.get(
        "/traces", params={"output_type": "response"}, headers=h
    ).json()
    assert replies["total"] == 2
    assert {item["uuid"] for item in replies["items"]} == {
        reply_only["uuid"],
        both["uuid"],
    }
    assert all(item["response_preview"] for item in replies["items"])

    calls = client.get(
        "/traces", params={"output_type": "tool_call"}, headers=h
    ).json()
    assert calls["total"] == 1
    assert calls["items"][0]["uuid"] == tools_only["uuid"]
    assert calls["items"][0]["tool_call_count"] == 1
    assert calls["items"][0]["response_preview"] is None

    # Combines with the other filters.
    other_agent = _create_agent(client, h)["uuid"]
    _post_trace(
        client, h, _payload(other_agent, _mid(), output={"response": "elsewhere"})
    )
    scoped = client.get(
        "/traces",
        params={"output_type": "response", "agent_id": other_agent},
        headers=h,
    ).json()
    assert scoped["total"] == 1

    assert (
        client.get("/traces", params={"output_type": "reply"}, headers=h).status_code
        == 422
    )


def test_list_searches_every_stored_text_field(client):
    h, agent_id = _signup_with_agent(client)
    target = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            "m-needle-id",
            conversation_id="conv-needle",
            input=[{"role": "user", "content": "Where is the NEEDLE?"}],
            output={"response": "needle in the reply"},
            metadata=[{"key": "region", "value": "needle-district"}],
        ),
    )
    _post_trace(client, h, _payload(agent_id, _mid()))

    for term in [
        "needle-id",
        "conv-NEEDLE",
        "where is the needle",
        "in the reply",
        "needle-district",
    ]:
        found = client.get("/traces", params={"q": term}, headers=h).json()
        assert found["total"] == 1, term
        assert found["items"][0]["uuid"] == target["uuid"], term

    assert client.get("/traces", params={"q": "nothing here"}, headers=h).json()[
        "total"
    ] == 0
    # A blank query is a no-op, and `%`/`_` are literal, not wildcards.
    assert client.get("/traces", params={"q": "  "}, headers=h).json()["total"] == 2
    assert client.get("/traces", params={"q": "%"}, headers=h).json()["total"] == 0
    # Search narrows within the agent filter, not across it.
    other_agent = _create_agent(client, h)["uuid"]
    _post_trace(
        client,
        h,
        _payload(
            other_agent,
            _mid(),
            input=[{"role": "user", "content": "another NEEDLE"}],
        ),
    )
    assert (
        client.get(
            "/traces", params={"q": "needle", "agent_id": other_agent}, headers=h
        ).json()["total"]
        == 1
    )


def test_list_searches_non_english_and_accented_text(client):
    """Non-ASCII text is stored escaped inside the JSON columns, and SQLite's own
    LOWER folds only ASCII."""
    h, agent_id = _signup_with_agent(client)
    hindi = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            input=[{"role": "user", "content": "टीका कब है"}],
        ),
    )
    accented = _post_trace(client, h, _payload(agent_id, "CAFÉ-12"))

    hits = client.get("/traces", params={"q": "टीका"}, headers=h).json()
    assert hits["total"] == 1
    assert hits["items"][0]["uuid"] == hindi["uuid"]

    hits = client.get("/traces", params={"q": "café"}, headers=h).json()
    assert hits["total"] == 1
    assert hits["items"][0]["uuid"] == accented["uuid"]


def test_bulk_delete_ignores_another_workspaces_traces(client):
    h, agent_id = _signup_with_agent(client)
    mine = _post_trace(client, h, _payload(agent_id, _mid()))
    other = _signup(client)

    res = client.post(
        "/traces/bulk-delete", json={"trace_ids": [mine["uuid"]]}, headers=other
    )
    assert res.status_code == 200, res.text
    assert res.json() == {"deleted": 0}
    assert client.get(f"/traces/{mine['uuid']}", headers=h).status_code == 200


def test_list_rejects_an_oversized_page(client):
    """A list row parses each trace's whole conversation, so a huge page would
    load the workspace into memory."""
    h, _ = _signup_with_agent(client)
    over = client.get(
        "/traces", params={"limit": MAX_LIST_LIMIT + 1}, headers=h
    )
    assert over.status_code == 422, over.text
    assert client.get(
        "/traces", params={"limit": MAX_LIST_LIMIT}, headers=h
    ).status_code == 200


def test_bulk_delete_rejects_malformed_trace_ids(client):
    h, _ = _signup_with_agent(client)
    for bad in ("", "x" * 100_000, "too-short"):
        res = client.post("/traces/bulk-delete", json={"trace_ids": [bad]}, headers=h)
        assert res.status_code == 422, f"{bad[:20]!r} -> {res.text}"


def test_bulk_delete_rejects_an_unknown_key(client):
    """A misspelled key must 422 rather than look like it filtered something."""
    h, agent_id = _signup_with_agent(client)
    kept = _post_trace(client, h, _payload(agent_id, _mid()))
    _post_trace(client, h, _payload(agent_id, _mid()))

    res = client.post(
        "/traces/bulk-delete",
        json={"trace_ids": [kept["uuid"]], "selectall": True},
        headers=h,
    )
    assert res.status_code == 422, res.text
    assert client.get("/traces", headers=h).json()["total"] == 2


# ---------------------------------------------------------------------------
# Convert to tests (JWT-only)
# ---------------------------------------------------------------------------


def _create_evaluator(client, h, evaluator_type="llm", variables=None):
    name = f"ev-{uuid.uuid4().hex[:6]}"
    version = {
        "judge_model": "openai/gpt-4.1",
        "system_prompt": "Judge the reply.",
    }
    if variables:
        version["system_prompt"] = "Judge the reply against {{criteria}}."
        version["variables"] = variables
    res = client.post(
        "/evaluators",
        json={
            "name": name,
            "evaluator_type": evaluator_type,
            "output_type": "binary",
            "version": version,
        },
        headers=h,
    )
    assert res.status_code == 200, res.text
    return {**res.json(), "name": name}


def _test_names(client, h):
    return [t["name"] for t in client.get("/tests", headers=h).json()["items"]]


def _convert(client, h, **body):
    return client.post("/traces/convert-to-tests", json=body, headers=h)


def test_convert_is_jwt_only(client):
    h, agent_id = _signup_with_agent(client)
    key_headers = _api_key_headers(client, h)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    assert (
        client.post(
            "/traces/convert-to-tests",
            json={"trace_ids": [trace["uuid"]], "type": "tool_call"},
        ).status_code
        in (401, 403)
    )
    assert (
        client.post(
            "/traces/convert-to-tests",
            json={"trace_ids": [trace["uuid"]], "type": "tool_call"},
            headers=key_headers,
        ).status_code
        in (401, 403)
    )
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_response_creates_and_links_tests(client):
    from db import get_evaluators_for_test, get_tests_for_agent

    h, agent_id = _signup_with_agent(client)
    evaluator = _create_evaluator(client, h)
    mid_a, mid_b = _mid(), _mid()
    trace_a = _post_trace(client, h, _payload(agent_id, mid_a))
    trace_b = _post_trace(client, h, _payload(agent_id, mid_b))

    res = _convert(
        client,
        h,
        trace_ids=[trace_b["uuid"], trace_a["uuid"]],
        type="response",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["created"] == 2
    assert len(body["test_uuids"]) == 2

    # Order follows the requested trace order.
    names = [
        client.get(f"/tests/{test_uuid}", headers=h).json()["name"]
        for test_uuid in body["test_uuids"]
    ]
    assert names == [mid_b, mid_a]

    first = client.get(f"/tests/{body['test_uuids'][0]}", headers=h).json()
    assert first["type"] == "response"
    assert first["config"]["evaluation"] == {"type": "response"}
    # config.history is the trace's `input` verbatim.
    assert first["config"]["history"] == _payload(agent_id, mid_b)["input"]

    # Every created test carries the evaluator, not just the first.
    for test_uuid in body["test_uuids"]:
        linked = get_evaluators_for_test(test_uuid)
        assert [e["uuid"] for e in linked] == [evaluator["uuid"]], test_uuid

    # Each test is linked to the agent that produced its trace.
    agent_test_uuids = {t["uuid"] for t in get_tests_for_agent(agent_id)}
    assert agent_test_uuids == set(body["test_uuids"])

    # Everything wired up, so there is nothing to warn about.
    assert body.get("warnings") is None


def test_convert_tool_call_captures_recorded_calls(client):
    h, agent_id = _signup_with_agent(client)
    payload = _payload(agent_id, _mid())
    trace = _post_trace(client, h, payload)

    res = _convert(client, h, trace_ids=[trace["uuid"]], type="tool_call")
    assert res.status_code == 200, res.text
    created = client.get(f"/tests/{res.json()['test_uuids'][0]}", headers=h).json()
    assert created["type"] == "tool_call"
    # config.history is the trace's `input` verbatim.
    assert created["config"]["history"] == payload["input"]
    assert created["config"]["evaluation"] == {
        "type": "tool_call",
        "tool_calls": [
            {
                "tool": "get_schedule",
                "arguments": {"child_age_weeks": 14},
                "accept_any_arguments": False,
            }
        ],
    }
    # No evaluators are needed or linked for a tool_call conversion.
    assert created["evaluators"] == []


def test_convert_tool_call_with_accept_any_arguments(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="tool_call",
        accept_any_arguments=True,
    )
    assert res.status_code == 200, res.text
    created = client.get(f"/tests/{res.json()['test_uuids'][0]}", headers=h).json()
    call = created["config"]["evaluation"]["tool_calls"][0]
    assert call["accept_any_arguments"] is True
    assert call["arguments"] == {"child_age_weeks": 14}


def test_convert_names_a_trace_without_a_message_id_by_its_last_user_message(client):
    h, agent_id = _signup_with_agent(client)
    long_text = "word " * 20

    def trace_with(user_text):
        turns = [{"role": "system", "content": "You are a vaccination assistant."}]
        if user_text is not None:
            turns.append({"role": "user", "content": user_text})
        body = _payload(agent_id, _mid(), input=turns)
        del body["message_id"]
        return _post_trace(client, h, body)

    traces = [
        trace_with("  When is the next dose?  "),
        trace_with("When is the next dose?"),
        trace_with(long_text),
        trace_with(None),
    ]
    res = _convert(client, h, trace_ids=[t["uuid"] for t in traces], type="tool_call")
    assert res.status_code == 200, res.text
    names = [
        client.get(f"/tests/{test_uuid}", headers=h).json()["name"]
        for test_uuid in res.json()["test_uuids"]
    ]
    assert names == [
        "When is the next dose?",
        "When is the next dose? (2)",
        long_text[:60].rstrip() + "…",
        traces[3]["uuid"],
    ]


def test_convert_uses_the_name_given_for_one_trace(client):
    h, agent_id = _signup_with_agent(client)
    traces = [_post_trace(client, h, _payload(agent_id, _mid())) for _ in range(2)]
    one = [traces[0]["uuid"]]

    # The same trace listed twice is still one trace.
    res = _convert(client, h, trace_ids=one * 2, type="tool_call", name="  Skipped rotavirus  ")
    assert res.status_code == 200, res.text
    test_uuid = res.json()["test_uuids"][0]
    assert client.get(f"/tests/{test_uuid}", headers=h).json()["name"] == "Skipped rotavirus"

    # Converting it again keeps the given name, made unique like any other.
    res = _convert(client, h, trace_ids=one, type="tool_call", name="Skipped rotavirus")
    test_uuid = res.json()["test_uuids"][0]
    assert client.get(f"/tests/{test_uuid}", headers=h).json()["name"] == "Skipped rotavirus (2)"

    evaluator = _create_evaluator(client, h, "llm")
    res = _convert(
        client, h, trace_ids=one, type="response", evaluators=[evaluator["uuid"]], name="A reply"
    )
    assert res.status_code == 200, res.text
    test_uuid = res.json()["test_uuids"][0]
    assert client.get(f"/tests/{test_uuid}", headers=h).json()["name"] == "A reply"

    for body in (
        {"trace_ids": [t["uuid"] for t in traces], "name": "x"},
        {"trace_ids": one, "name": "   "},
        {"select_all": True, "agent_id": agent_id, "name": "x"},
    ):
        res = _convert(client, h, type="tool_call", **body)
        assert res.status_code == 400, res.text
        assert "exactly one trace" in res.json()["detail"]


def test_test_name_for_a_general_trace_is_its_prompt():
    from routers.traces import _test_name_for_trace

    trace = {"message_id": None, "uuid": "u-1", "input": " Summarize it. "}
    assert _test_name_for_trace(trace) == "Summarize it."
    assert _test_name_for_trace({**trace, "input": "  "}) == "u-1"


def test_convert_suffixes_colliding_test_names(client):
    h, agent_id = _signup_with_agent(client)
    mid = _mid()
    trace = _post_trace(client, h, _payload(agent_id, mid))
    existing = client.post(
        "/tests", json={"name": mid, "type": "response", "config": {}}, headers=h
    )
    assert existing.status_code == 200, existing.text

    for expected in (f"{mid} (2)", f"{mid} (3)"):
        res = _convert(client, h, trace_ids=[trace["uuid"]], type="tool_call")
        assert res.status_code == 200, res.text
        created = client.get(f"/tests/{res.json()['test_uuids'][0]}", headers=h).json()
        assert created["name"] == expected

    assert sorted(_test_names(client, h)) == sorted(
        [mid, f"{mid} (2)", f"{mid} (3)"]
    )


def test_convert_suffixes_collisions_within_one_batch(client):
    h, agent_id = _signup_with_agent(client)
    mid = _mid()
    first = _post_trace(client, h, _payload(agent_id, mid))
    second = _post_trace(client, h, _payload(agent_id, mid))

    res = _convert(
        client, h, trace_ids=[first["uuid"], second["uuid"]], type="tool_call"
    )
    assert res.status_code == 200, res.text
    assert sorted(_test_names(client, h)) == sorted([mid, f"{mid} (2)"])


def test_convert_response_requires_evaluators(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    for body in (
        {"trace_ids": [trace["uuid"]], "type": "response"},
        {"trace_ids": [trace["uuid"]], "type": "response", "evaluators": []},
    ):
        res = client.post("/traces/convert-to-tests", json=body, headers=h)
        assert res.status_code == 400, res.text
        assert "evaluator" in res.json()["detail"]
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_rejects_an_evaluator_whose_variables_are_not_chosen_on_the_agent(client):
    h, agent_id = _signup_with_agent(client)
    unmapped = _unmapped_evaluator(client, h, agent_id, ["criteria"])
    unlinked = _create_evaluator(
        client, h, variables=[{"name": "criteria", "description": "What to judge"}]
    )
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="response",
        evaluators=[unmapped, unlinked["uuid"]],
    )
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert set(detail) == {"error", "evaluators"}
    not_chosen, not_linked = detail["evaluators"]
    assert _ev_name(client, h, unmapped) in not_chosen
    assert not_chosen.endswith("for: criteria.")
    assert unlinked["name"] in not_linked and "is not linked" in not_linked
    assert client.get("/tests", headers=h).json()["total"] == 0


def _variable_values_by_test(test_uuids):
    from db import get_evaluators_for_test

    return [
        {ev["uuid"]: ev.get("variable_values") for ev in get_evaluators_for_test(t)}
        for t in test_uuids
    ]


def _two_traces_with_mapped_evaluator(client, h, agent_id, second_metadata):
    mapped = _mapped_evaluator(
        client, h, agent_id, {"nurse": "metadata.expert", "why": "feedback.comment"}
    )
    plain = _create_evaluator(client, h)["uuid"]
    first = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            metadata=[{"key": "expert", "value": "Week 14"}],
            feedback=_INCORRECT,
        ),
    )
    second = _post_trace(
        client,
        h,
        _payload(agent_id, _mid(), metadata=second_metadata, feedback=_INCORRECT),
    )
    return mapped, plain, first["uuid"], second["uuid"]


def test_convert_stores_the_values_each_trace_holds(client):
    h, agent_id = _signup_with_agent(client)
    mapped, plain, first, second = _two_traces_with_mapped_evaluator(
        client, h, agent_id, [{"key": "expert", "value": "Week 10"}]
    )

    res = _convert(
        client, h, trace_ids=[first, second], type="response", evaluators=[mapped, plain]
    )
    assert res.status_code == 200, res.text
    assert res.json()["warnings"] is None
    assert _variable_values_by_test(res.json()["test_uuids"]) == [
        {mapped: {"nurse": "Week 14", "why": "Wrong date"}, plain: None},
        {mapped: {"nurse": "Week 10", "why": "Wrong date"}, plain: None},
    ]


def test_convert_pins_a_fixed_value_on_every_test(client):
    h, agent_id = _signup_with_agent(client)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "fixed:Week 14"})
    traces = [_post_trace(client, h, _payload(agent_id, _mid()))["uuid"] for _ in range(2)]

    res = _convert(client, h, trace_ids=traces, type="response", evaluators=[mapped])
    assert res.status_code == 200, res.text
    assert _variable_values_by_test(res.json()["test_uuids"]) == [
        {mapped: {"nurse": "Week 14"}}
    ] * 2


def test_convert_with_select_all_stores_the_values(client):
    h, agent_id = _signup_with_agent(client)
    mapped, _, first, second = _two_traces_with_mapped_evaluator(
        client, h, agent_id, [{"key": "expert", "value": "Week 10"}]
    )

    res = _convert(
        client, h, select_all=True, agent_id=agent_id, type="response", evaluators=[mapped]
    )
    assert res.status_code == 200, res.text
    values = sorted(
        v[mapped]["nurse"] for v in _variable_values_by_test(res.json()["test_uuids"])
    )
    assert values == ["Week 10", "Week 14"]


def test_convert_refuses_a_trace_missing_a_value_and_names_it(client):
    h, agent_id = _signup_with_agent(client)
    mapped, plain, first, second = _two_traces_with_mapped_evaluator(
        client, h, agent_id, []
    )

    res = _convert(
        client, h, trace_ids=[first, second], type="response", evaluators=[mapped, plain]
    )
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert set(detail) == {"error", "missing"}
    assert detail["missing"] == [
        {
            "trace_id": second,
            "evaluator_id": mapped,
            "evaluator_name": _ev_name(client, h, mapped),
            "variable": "nurse",
            "source": "metadata.expert",
        }
    ]
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_skip_missing_values_leaves_the_evaluator_off_only_those_tests(client):
    h, agent_id = _signup_with_agent(client)
    mapped, plain, first, second = _two_traces_with_mapped_evaluator(
        client, h, agent_id, []
    )

    res = _convert(
        client,
        h,
        trace_ids=[first, second],
        type="response",
        evaluators=[mapped, plain],
        skip_missing_values=True,
    )
    assert res.status_code == 200, res.text
    assert _variable_values_by_test(res.json()["test_uuids"]) == [
        {mapped: {"nurse": "Week 14", "why": "Wrong date"}, plain: None},
        {plain: None},
    ]
    body = res.json()
    # The caller asked to leave it off, so it is reported apart from warnings.
    assert body["warnings"] is None
    assert body["evaluators_left_off"] == [
        {
            "evaluator_id": mapped,
            "evaluator_name": _ev_name(client, h, mapped),
            "test_uuids": [body["test_uuids"][1]],
        }
    ]


def test_convert_skip_missing_values_leaves_out_a_trace_left_with_no_evaluator(client):
    h, agent_id = _signup_with_agent(client)
    mapped, _, first, second = _two_traces_with_mapped_evaluator(
        client, h, agent_id, []
    )
    second_name = client.get(f"/traces/{second}", headers=h).json()["message_id"]

    res = _convert(
        client,
        h,
        trace_ids=[first, second],
        type="response",
        evaluators=[mapped],
        skip_missing_values=True,
    )
    assert res.status_code == 200, res.text
    assert res.json()["created"] == 1
    assert _variable_values_by_test(res.json()["test_uuids"]) == [
        {mapped: {"nurse": "Week 14", "why": "Wrong date"}},
    ]
    (warning,) = res.json()["warnings"]
    assert warning.startswith("1 of the 2 traces was left out, because it holds") and second_name in warning
    assert client.get("/tests", headers=h).json()["total"] == 1


def test_convert_skip_missing_values_refuses_when_every_trace_is_left_out(client):
    h, agent_id = _signup_with_agent(client)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="response",
        evaluators=[mapped],
        skip_missing_values=True,
    )
    assert res.status_code == 400, res.text
    assert res.json()["detail"] == ("No test was added, because no trace holds a value for the variables of any chosen evaluator.")
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_with_variables_skips_a_trace_whose_agent_is_gone(client):
    h, agent_id = _signup_with_agent(client)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    expert = [{"key": "expert", "value": "Week 14"}]
    kept = _post_trace(client, h, _payload(agent_id, _mid(), metadata=expert))
    gone_agent = _create_agent(client, h)["uuid"]
    gone = _post_trace(client, h, _payload(gone_agent, _mid(), metadata=expert))
    assert client.delete(f"/agents/{gone_agent}", headers=h).status_code == 200

    res = _convert(
        client,
        h,
        trace_ids=[kept["uuid"], gone["uuid"]],
        type="response",
        evaluators=[mapped],
    )
    assert res.status_code == 200, res.text
    assert _variable_values_by_test(res.json()["test_uuids"]) == [
        {mapped: {"nurse": "Week 14"}},
    ]
    (warning,) = res.json()["warnings"]
    assert "1 of the 2 traces could not be added" in warning
    assert client.get("/tests", headers=h).json()["total"] == 1


def test_convert_rejects_an_evaluator_the_workspace_cannot_see(client):
    h, agent_id = _signup_with_agent(client)
    other = _signup(client)
    theirs = _create_evaluator(client, other)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="response",
        evaluators=[theirs["uuid"]],
    )
    assert res.status_code == 404, res.text
    # The 404 names the evaluator, so a trace-not-found 404 cannot pass instead.
    assert res.json()["detail"] == f"Evaluator {theirs['uuid']} not found"
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_rejects_a_non_llm_evaluator(client):
    h, agent_id = _signup_with_agent(client)
    evaluator = _create_evaluator(client, h, evaluator_type="conversation")
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="response",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 400, res.text
    assert res.json()["detail"] == (
        f"Evaluator {evaluator['uuid']} has evaluator_type='conversation'. "
        "Tests of type 'response' only accept 'llm' evaluators."
    )
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_reports_traces_it_could_not_find(client):
    h, agent_id = _signup_with_agent(client)
    live = _post_trace(client, h, _payload(agent_id, _mid()))
    deleted = _post_trace(client, h, _payload(agent_id, _mid()))
    client.post(
        "/traces/bulk-delete", json={"trace_ids": [deleted["uuid"]]}, headers=h
    )
    unknown = "00000000-0000-4000-8000-000000000009"
    other_h, other_agent_id = _signup_with_agent(client)
    theirs = _post_trace(client, other_h, _payload(other_agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[live["uuid"], deleted["uuid"], unknown, theirs["uuid"]],
        type="tool_call",
    )
    assert res.status_code == 404, res.text
    detail = res.json()["detail"]
    assert set(detail) == {"error", "trace_ids"}
    assert detail["trace_ids"] == [deleted["uuid"], unknown, theirs["uuid"]]
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_rejects_another_workspaces_traces(client):
    h, agent_id = _signup_with_agent(client)
    mine = _post_trace(client, h, _payload(agent_id, _mid()))
    other = _signup(client)

    res = _convert(client, other, trace_ids=[mine["uuid"]], type="tool_call")
    assert res.status_code == 404, res.text
    assert res.json()["detail"]["trace_ids"] == [mine["uuid"]]
    assert client.get("/tests", headers=other).json()["total"] == 0
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_tool_call_requires_recorded_tool_calls(client):
    h, agent_id = _signup_with_agent(client)
    with_calls = _post_trace(client, h, _payload(agent_id, _mid()))
    without = _post_trace(
        client, h, _payload(agent_id, _mid(), output={"response": "just text"})
    )

    res = _convert(
        client, h, trace_ids=[with_calls["uuid"], without["uuid"]], type="tool_call"
    )
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert set(detail) == {"error", "trace_ids"}
    assert detail["trace_ids"] == [without["uuid"]]
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_dedupes_repeated_trace_ids(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client, h, trace_ids=[trace["uuid"], trace["uuid"]], type="tool_call"
    )
    assert res.status_code == 200, res.text
    assert res.json()["created"] == 1
    assert client.get("/tests", headers=h).json()["total"] == 1


def test_convert_rejects_too_many_traces(client):
    from routers.traces import MAX_CONVERT_TRACES

    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    over = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]] * (MAX_CONVERT_TRACES + 1),
        type="tool_call",
    )
    assert over.status_code == 422, over.text
    assert client.post(
        "/traces/convert-to-tests", json={"trace_ids": [], "type": "tool_call"},
        headers=h,
    ).status_code == 422
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_rejects_an_unknown_key(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = client.post(
        "/traces/convert-to-tests",
        json={"trace_ids": [trace["uuid"]], "type": "tool_call", "evaluator": []},
        headers=h,
    )
    assert res.status_code == 422, res.text
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_refuses_and_keeps_no_test_when_the_agent_is_gone(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    assert client.delete(f"/agents/{agent_id}", headers=h).status_code == 200

    res = _convert(client, h, trace_ids=[trace["uuid"]], type="tool_call")
    assert res.status_code == 400, res.text
    assert res.json()["detail"] == (
        "None of these traces could be added to their agent's tests. Try again."
    )
    # A test no screen lists is not left behind.
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_rejects_a_malformed_evaluator_id(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client, h, trace_ids=[trace["uuid"]], type="response", evaluators=["nope"]
    )
    assert res.status_code == 422, res.text
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_tool_call_rejects_evaluators(client):
    """A tool_call run only diffs the recorded calls, so a linked evaluator would
    never judge anything. Refuse it instead of storing a judge that never runs."""
    h, agent_id = _signup_with_agent(client)
    evaluator = _create_evaluator(client, h)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="tool_call",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 400, res.text
    assert res.json()["detail"] == (
        "tool_call tests compare the recorded tool calls and cannot take evaluators"
    )
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_rejects_an_evaluator_with_no_live_version(client):
    from db import get_db_connection

    h, agent_id = _signup_with_agent(client)
    evaluator = _create_evaluator(client, h)
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE evaluators SET live_version_id = NULL WHERE uuid = ?",
            (evaluator["uuid"],),
        )
        conn.commit()
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="response",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 400, res.text
    problems = res.json()["detail"]["evaluators"]
    assert problems == [f'Evaluator "{evaluator["name"]}" has no live version to run.']
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_dedupes_repeated_evaluator_ids(client):
    from db import get_evaluators_for_test

    h, agent_id = _signup_with_agent(client)
    evaluator = _create_evaluator(client, h)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="response",
        evaluators=[evaluator["uuid"], evaluator["uuid"]],
    )
    assert res.status_code == 200, res.text
    linked = get_evaluators_for_test(res.json()["test_uuids"][0])
    assert [e["uuid"] for e in linked] == [evaluator["uuid"]]


def test_convert_links_each_test_to_its_own_traces_agent(client):
    from db import get_tests_for_agent

    h, agent_a = _signup_with_agent(client)
    agent_b = _create_agent(client, h)["uuid"]
    mid_a, mid_b = _mid(), _mid()
    trace_a = _post_trace(client, h, _payload(agent_a, mid_a))
    trace_b = _post_trace(client, h, _payload(agent_b, mid_b))

    res = _convert(
        client, h, trace_ids=[trace_a["uuid"], trace_b["uuid"]], type="tool_call"
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["created"] == 2
    assert body.get("warnings") is None

    names = {
        client.get(f"/tests/{test_uuid}", headers=h).json()["name"]: test_uuid
        for test_uuid in body["test_uuids"]
    }
    assert set(names) == {mid_a, mid_b}
    assert [t["uuid"] for t in get_tests_for_agent(agent_a)] == [names[mid_a]]
    assert [t["uuid"] for t in get_tests_for_agent(agent_b)] == [names[mid_b]]


def test_convert_tool_call_captures_every_recorded_call(client):
    """A turn can record several calls, and one may have carried no arguments."""
    h, agent_id = _signup_with_agent(client)
    tool_calls = [
        {"tool": "check_availability", "arguments": {"date": "Thursday"}},
        {"tool": "list_clinics"},
        {"tool": "book_appointment", "arguments": {"time_slot": "4:30 PM"}},
    ]
    trace = _post_trace(
        client,
        h,
        _payload(agent_id, _mid(), output={"response": "Booked.", "tool_calls": tool_calls}),
    )

    res = _convert(client, h, trace_ids=[trace["uuid"]], type="tool_call")
    assert res.status_code == 200, res.text
    created = client.get(f"/tests/{res.json()['test_uuids'][0]}", headers=h).json()
    assert created["config"]["evaluation"] == {
        "type": "tool_call",
        "tool_calls": [
            {
                "tool": "check_availability",
                "arguments": {"date": "Thursday"},
                "accept_any_arguments": False,
            },
            {
                "tool": "list_clinics",
                "arguments": None,
                "accept_any_arguments": False,
            },
            {
                "tool": "book_appointment",
                "arguments": {"time_slot": "4:30 PM"},
                "accept_any_arguments": False,
            },
        ],
    }


def test_convert_warns_when_evaluators_could_not_be_linked(client, monkeypatch):
    """The tests are committed and on the agent, so a failed evaluator link must
    warn rather than 500 and lose them."""
    from db import get_evaluators_for_test, get_tests_for_agent
    from routers import traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    evaluator = _create_evaluator(client, h)
    mid_a, mid_b = _mid(), _mid()
    trace_a = _post_trace(client, h, _payload(agent_id, mid_a))
    trace_b = _post_trace(client, h, _payload(agent_id, mid_b))

    def _boom(*args, **kwargs):
        raise RuntimeError("link failed")

    monkeypatch.setattr(traces_mod, "set_test_evaluators", _boom)

    res = _convert(
        client,
        h,
        trace_ids=[trace_a["uuid"], trace_b["uuid"]],
        type="response",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["created"] == 2
    for test_uuid in body["test_uuids"]:
        assert get_evaluators_for_test(test_uuid) == []
    assert {t["uuid"] for t in get_tests_for_agent(agent_id)} == set(body["test_uuids"])
    assert body["warnings"] == [
        f"The evaluators could not be added to 2 of the 2 new tests: "
        f"{mid_a}, {mid_b}. "
        "Open each one on the agent's Tests tab and add the evaluators again.",
    ]


def test_convert_deletes_and_names_a_test_it_could_not_add_to_the_agent(
    client, monkeypatch
):
    from db import get_tests_for_agent
    from routers import traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    mid_a, mid_b = _mid(), _mid()
    trace_a = _post_trace(client, h, _payload(agent_id, mid_a))
    trace_b = _post_trace(client, h, _payload(agent_id, mid_b))

    real_link = traces_mod.add_test_to_agent
    calls = []

    def _fail_first(agent, test):
        calls.append(test)
        if len(calls) == 1:
            raise RuntimeError("link failed")
        return real_link(agent, test)

    monkeypatch.setattr(traces_mod, "add_test_to_agent", _fail_first)

    res = _convert(
        client, h, trace_ids=[trace_a["uuid"], trace_b["uuid"]], type="tool_call"
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["created"] == 1
    assert body["test_uuids"] == [calls[1]]
    assert [t["uuid"] for t in get_tests_for_agent(agent_id)] == [calls[1]]
    # The test that could not be added is gone, not left where nothing lists it.
    assert client.get(f"/tests/{calls[0]}", headers=h).status_code == 404
    assert client.get("/tests", headers=h).json()["total"] == 1
    assert body["warnings"] == [
        f"1 of the 2 traces could not be added to tests: {mid_a}. "
        "Add those traces to tests again."
    ]


def test_convert_response_accepts_a_trace_with_no_tool_calls(client):
    h, agent_id = _signup_with_agent(client)
    evaluator = _create_evaluator(client, h)
    payload = _payload(agent_id, _mid(), output={"response": "just text"})
    trace = _post_trace(client, h, payload)

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="response",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 200, res.text
    created = client.get(f"/tests/{res.json()['test_uuids'][0]}", headers=h).json()
    assert created["type"] == "response"
    assert created["config"]["evaluation"] == {"type": "response"}
    assert created["config"]["history"] == payload["input"]


# ---------------------------------------------------------------------------
# Standalone-prompt traces (general agents)
# ---------------------------------------------------------------------------


def test_ingest_stores_a_standalone_prompt_for_a_general_agent(client):
    h, agent_id = _signup_with_general_agent(client)
    payload = _general_payload(agent_id, _mid())

    created = _post_trace(client, h, payload)

    detail = client.get(f"/traces/{created['uuid']}", headers=h).json()
    assert detail["input"] == payload["input"]
    assert detail["output"]["response"] == payload["output"]["response"]
    assert detail["output"]["tool_calls"] == [
        {**call, "output": None} for call in payload["output"]["tool_calls"]
    ]


def test_ingest_rejects_a_standalone_prompt_for_a_conversational_agent(client):
    h, agent_id = _signup_with_agent(client)

    res = client.post(
        "/traces", json=_general_payload(agent_id, _mid()), headers=h
    )
    assert res.status_code == 400, res.text
    assert "list of turns" in res.json()["detail"]


def test_ingest_rejects_a_conversation_for_a_general_agent(client):
    h, agent_id = _signup_with_general_agent(client)

    res = client.post("/traces", json=_payload(agent_id, _mid()), headers=h)
    assert res.status_code == 400, res.text
    assert "must be a string" in res.json()["detail"]


def test_ingest_rejects_a_blank_standalone_prompt(client):
    h, agent_id = _signup_with_general_agent(client)

    res = client.post(
        "/traces", json=_general_payload(agent_id, _mid(), input="   "), headers=h
    )
    assert res.status_code == 400, res.text
    assert res.json()["detail"] == "input must not be blank"


def test_ingest_rejects_an_empty_or_oversized_standalone_prompt(client):
    h, agent_id = _signup_with_general_agent(client)

    empty = client.post(
        "/traces", json=_general_payload(agent_id, _mid(), input=""), headers=h
    )
    assert empty.status_code == 422, empty.text

    oversized = client.post(
        "/traces",
        json=_general_payload(agent_id, _mid(), input="x" * 50_001),
        headers=h,
    )
    assert oversized.status_code == 422, oversized.text


def test_ingest_checks_the_agent_shape_before_writing(client):
    h, agent_id = _signup_with_general_agent(client)

    client.post("/traces", json=_payload(agent_id, _mid()), headers=h)

    assert client.get("/traces", headers=h).json()["total"] == 0


def test_a_standalone_prompt_trace_lists_and_searches(client):
    h, agent_id = _signup_with_general_agent(client)
    payload = _general_payload(agent_id, _mid())
    _post_trace(client, h, payload)

    row = client.get("/traces", headers=h).json()["items"][0]
    assert row["input_preview"] == payload["input"]
    assert row["turn_count"] == 1

    found = client.get("/traces?q=14-week-old", headers=h).json()
    assert found["total"] == 1


def test_a_long_standalone_prompt_preview_is_truncated(client):
    h, agent_id = _signup_with_general_agent(client)
    prompt = "s" * 400
    _post_trace(client, h, _general_payload(agent_id, _mid(), input=prompt))

    row = client.get("/traces", headers=h).json()["items"][0]
    assert row["input_preview"] == "s" * 159 + "…"
    assert client.get(f"/traces/{row['uuid']}", headers=h).json()["input"] == prompt


# ---------------------------------------------------------------------------
# Converting standalone-prompt traces
# ---------------------------------------------------------------------------


def test_convert_general_creates_and_links_tests(client):
    from db import get_evaluators_for_test, get_tests_for_agent

    h, agent_id = _signup_with_general_agent(client)
    evaluator = _create_evaluator(client, h, evaluator_type="llm-general")
    payload = _general_payload(agent_id, _mid())
    trace = _post_trace(client, h, payload)

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="general",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["created"] == 1
    assert body.get("warnings") is None

    created = client.get(f"/tests/{body['test_uuids'][0]}", headers=h).json()
    assert created["type"] == "general"
    assert created["config"]["input"] == payload["input"]
    assert "history" not in created["config"]
    assert created["config"]["evaluation"] == {"type": "general"}

    linked = get_evaluators_for_test(body["test_uuids"][0])
    assert [e["uuid"] for e in linked] == [evaluator["uuid"]]
    assert {t["uuid"] for t in get_tests_for_agent(agent_id)} == set(body["test_uuids"])


def test_convert_general_rejects_a_conversation_trace(client):
    h, agent_id = _signup_with_agent(client)
    evaluator = _create_evaluator(client, h, evaluator_type="llm-general")
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="general",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert detail["trace_ids"] == [trace["uuid"]]
    assert "standalone prompt" in detail["error"]


def test_convert_response_rejects_a_standalone_prompt_trace(client):
    h, agent_id = _signup_with_general_agent(client)
    evaluator = _create_evaluator(client, h)
    trace = _post_trace(client, h, _general_payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="response",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert detail["trace_ids"] == [trace["uuid"]]
    assert "conversation" in detail["error"]


def test_convert_general_requires_evaluators(client):
    h, agent_id = _signup_with_general_agent(client)
    trace = _post_trace(client, h, _general_payload(agent_id, _mid()))

    res = _convert(client, h, trace_ids=[trace["uuid"]], type="general")
    assert res.status_code == 400, res.text
    assert res.json()["detail"] == "general tests require at least one evaluator"


def test_convert_general_rejects_an_llm_evaluator(client):
    h, agent_id = _signup_with_general_agent(client)
    evaluator = _create_evaluator(client, h, evaluator_type="llm")
    trace = _post_trace(client, h, _general_payload(agent_id, _mid()))

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="general",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 400, res.text
    assert "only accept 'llm-general' evaluators" in res.json()["detail"]


def test_convert_tool_call_keeps_a_standalone_prompt(client):
    from db import get_tests_for_agent

    h, agent_id = _signup_with_general_agent(client)
    payload = _general_payload(agent_id, _mid())
    trace = _post_trace(client, h, payload)

    res = _convert(client, h, trace_ids=[trace["uuid"]], type="tool_call")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body.get("warnings") is None

    created = client.get(f"/tests/{body['test_uuids'][0]}", headers=h).json()
    assert created["type"] == "tool_call"
    assert created["config"]["input"] == payload["input"]
    assert "history" not in created["config"]
    assert created["config"]["evaluation"]["tool_calls"] == [
        {
            "tool": "get_schedule",
            "arguments": {"child_age_weeks": 14},
            "accept_any_arguments": False,
        }
    ]
    assert {t["uuid"] for t in get_tests_for_agent(agent_id)} == set(body["test_uuids"])


def test_convert_skips_the_link_when_the_agent_switched_interaction_type(client):
    from db import get_tests_for_agent

    h, agent_id = _signup_with_general_agent(client)
    evaluator = _create_evaluator(client, h, evaluator_type="llm-general")
    trace = _post_trace(client, h, _general_payload(agent_id, _mid()))

    # The API no longer allows this flip, so drive the column directly: the
    # link guard exists because `db.update_agent` still accepts the change.
    import db

    assert db.update_agent(agent_id, interaction_type="conversation")

    res = _convert(
        client,
        h,
        trace_ids=[trace["uuid"]],
        type="general",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 400, res.text
    assert get_tests_for_agent(agent_id) == []
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_test_names_line_shows_five_names_then_a_count():
    from routers.traces import _test_names_line

    assert _test_names_line(["a", "b"]) == "a, b"
    assert _test_names_line([str(i) for i in range(8)]) == "0, 1, 2, 3, 4 and 3 more"


def test_last_user_content_handles_both_input_shapes():
    from routers.traces import _last_user_content

    assert _last_user_content("just the prompt") == "just the prompt"
    assert _last_user_content([{"role": "user", "content": "hi"}]) == "hi"
    assert _last_user_content([{"role": "assistant", "content": "hi"}]) is None


def test_tool_call_output_is_stored_and_ignored_by_conversion(client):
    h, agent_id = _signup_with_agent(client)
    output = {
        "response": "Next visit is at 14 weeks.",
        "tool_calls": [
            {
                "tool": "get_schedule",
                "arguments": {"child_age_weeks": 14},
                "output": {"next_visit": "2026-09-01", "vaccines": ["OPV"]},
            }
        ],
    }
    created = _post_trace(client, h, _payload(agent_id, _mid(), output=output))

    summary = next(
        item
        for item in client.get("/traces", headers=h).json()["items"]
        if item["uuid"] == created["uuid"]
    )
    assert summary["tool_calls"] == output["tool_calls"]
    full = client.get(f"/traces/{created['uuid']}", headers=h).json()
    assert full["output"]["tool_calls"] == output["tool_calls"]

    # A tool result is not always an object: a list or a bare string is stored too.
    for value in ([{"date": "2026-09-01"}], "2026-09-01", 14, True):
        other = _post_trace(
            client,
            h,
            _payload(
                agent_id,
                _mid(),
                output={"tool_calls": [{"tool": "get_schedule", "output": value}]},
            ),
        )
        stored = client.get(f"/traces/{other['uuid']}", headers=h).json()
        assert stored["output"]["tool_calls"][0]["output"] == value

    res = _convert(client, h, trace_ids=[created["uuid"]], type="tool_call")
    assert res.status_code == 200, res.text
    test_uuid = res.json()["test_uuids"][0]
    assertion = client.get(f"/tests/{test_uuid}", headers=h).json()["config"][
        "evaluation"
    ]["tool_calls"][0]
    assert "output" not in assertion


# ---------------------------------------------------------------------------
# select_all
# ---------------------------------------------------------------------------


def test_bulk_delete_select_all_honours_the_list_filters(client):
    h, agent_id = _signup_with_agent(client)
    other_agent = _create_agent(client, h)["uuid"]
    text_only = _post_trace(
        client, h, _payload(agent_id, _mid(), output={"response": "plain reply"})
    )
    tool_only = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            output={"tool_calls": [{"tool": "get_schedule", "arguments": {}}]},
        ),
    )
    elsewhere = _post_trace(client, h, _payload(other_agent, _mid()))

    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "agent_id": agent_id, "output_type": "tool_call"},
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert res.json() == {"deleted": 1}
    remaining = {
        item["uuid"] for item in client.get("/traces", headers=h).json()["items"]
    }
    assert remaining == {text_only["uuid"], elsewhere["uuid"]}
    assert tool_only["uuid"] not in remaining

    # q narrows the same way the list does.
    marked = _post_trace(
        client,
        h,
        _payload(agent_id, _mid(), output={"response": "needle in here"}),
    )
    by_q = client.post(
        "/traces/bulk-delete", json={"select_all": True, "q": "needle"}, headers=h
    )
    assert by_q.status_code == 200 and by_q.json() == {"deleted": 1}
    assert client.get(f"/traces/{marked['uuid']}", headers=h).status_code == 404


def test_bulk_delete_select_all_ignores_trace_ids_and_stays_in_the_workspace(client):
    h, agent_id = _signup_with_agent(client)
    mine = _post_trace(client, h, _payload(agent_id, _mid()))
    other_h, other_agent = _signup_with_agent(client)
    theirs = _post_trace(client, other_h, _payload(other_agent, _mid()))

    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "trace_ids": [theirs["uuid"]]},
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert res.json() == {"deleted": 1}
    assert client.get(f"/traces/{mine['uuid']}", headers=h).status_code == 404
    assert client.get(f"/traces/{theirs['uuid']}", headers=other_h).status_code == 200


def test_bulk_delete_select_all_with_no_matches_deletes_nothing(client):
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid()))

    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "q": "no-such-text-anywhere"},
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert res.json() == {"deleted": 0}
    assert client.get("/traces", headers=h).json()["total"] == 1


def test_convert_select_all_honours_the_list_filters(client):
    h, agent_id = _signup_with_agent(client)
    other_agent = _create_agent(client, h)["uuid"]
    wanted = _post_trace(client, h, _payload(agent_id, _mid()))
    _post_trace(client, h, _payload(other_agent, _mid()))

    res = _convert(
        client, h, select_all=True, agent_id=agent_id, type="tool_call"
    )
    assert res.status_code == 200, res.text
    assert res.json()["created"] == 1
    tests = client.get("/tests", headers=h).json()
    assert tests["total"] == 1
    assert tests["items"][0]["name"] == wanted["message_id"]


def test_convert_select_all_ignores_trace_ids(client):
    h, agent_id = _signup_with_agent(client)
    a = _post_trace(client, h, _payload(agent_id, _mid()))
    _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client, h, select_all=True, trace_ids=[a["uuid"]], type="tool_call"
    )
    assert res.status_code == 200, res.text
    assert res.json()["created"] == 2


def test_convert_select_all_rejects_an_empty_match(client):
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid()))

    res = _convert(
        client, h, select_all=True, q="no-such-text-anywhere", type="tool_call"
    )
    assert res.status_code == 400, res.text
    assert "No traces matched" in res.json()["detail"]
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_convert_select_all_rejects_more_than_the_cap(client, monkeypatch):
    import routers.traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid()))
    _post_trace(client, h, _payload(agent_id, _mid()))
    monkeypatch.setattr(traces_mod, "MAX_CONVERT_TRACES", 1)

    res = _convert(client, h, select_all=True, type="tool_call")
    assert res.status_code == 400, res.text
    assert "2 traces match" in res.json()["detail"]
    assert client.get("/tests", headers=h).json()["total"] == 0


def test_select_all_off_still_requires_trace_ids(client):
    h, _ = _signup_with_agent(client)

    assert (
        client.post(
            "/traces/bulk-delete", json={"select_all": False}, headers=h
        ).status_code
        == 422
    )
    assert _convert(client, h, select_all=False, type="tool_call").status_code == 422


def test_select_all_ignores_an_over_cap_trace_ids_list(client):
    """The cap belongs to the list the handler reads, not to one it ignores."""
    from routers.traces import MAX_CONVERT_TRACES

    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    stale = ["0" * 36] * (MAX_CONVERT_TRACES + 1)

    converted = _convert(
        client, h, select_all=True, trace_ids=stale, type="tool_call"
    )
    assert converted.status_code == 200, converted.text
    assert converted.json()["created"] == 1

    deleted = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "trace_ids": ["0" * 36] * (MAX_DELETE_IDS + 1)},
        headers=h,
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json() == {"deleted": 1}
    assert client.get(f"/traces/{trace['uuid']}", headers=h).status_code == 404


def test_convert_select_all_explains_a_shape_conflict(client):
    h, agent_id = _signup_with_agent(client)
    general_agent = _create_agent(client, h, interaction_type="general")["uuid"]
    _post_trace(client, h, _payload(agent_id, _mid()))
    odd = _post_trace(client, h, _general_payload(general_agent, _mid()))
    evaluator = _create_evaluator(client, h)

    res = _convert(
        client,
        h,
        select_all=True,
        type="response",
        evaluators=[evaluator["uuid"]],
    )
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert detail["trace_ids"] == [odd["uuid"]]
    assert "1 of the 2 matching traces" in detail["error"]
    assert "nothing was created" in detail["error"]
    assert "agent_id" in detail["hint"]
    assert "trace_ids_truncated" not in detail
    assert client.get("/tests", headers=h).json()["total"] == 0

    # Narrowing to one agent is what the hint tells you to do, and it works.
    ok = _convert(client, h, select_all=True, agent_id=agent_id, type="tool_call")
    assert ok.status_code == 200, ok.text
    assert ok.json()["created"] == 1


def test_convert_select_all_truncates_a_long_conflict_list(client, monkeypatch):
    import routers.traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    monkeypatch.setattr(traces_mod, "_MAX_REPORTED_CONFLICTS", 1)
    for _ in range(2):
        _post_trace(
            client, h, _payload(agent_id, _mid(), output={"response": "text only"})
        )

    res = _convert(client, h, select_all=True, type="tool_call")
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert len(detail["trace_ids"]) == 1
    assert detail["trace_ids_truncated"] is True
    assert "output_type=tool_call" in detail["hint"]


def test_convert_by_ids_keeps_the_plain_conflict_error(client):
    h, agent_id = _signup_with_agent(client)
    odd = _post_trace(
        client, h, _payload(agent_id, _mid(), output={"response": "text only"})
    )

    res = _convert(client, h, trace_ids=[odd["uuid"]], type="tool_call")
    assert res.status_code == 400, res.text
    detail = res.json()["detail"]
    assert set(detail) == {"error", "trace_ids"}
    assert detail["error"] == "Some traces recorded no tool calls to assert"


# ---------------------------------------------------------------------------
# Auto-score ingest (run creation, public contract unchanged)
# ---------------------------------------------------------------------------


def _create_clean_evaluator(client, h, evaluator_type="llm"):
    resp = client.post(
        "/evaluators",
        json={
            "name": f"ev-{uuid.uuid4().hex[:6]}",
            "evaluator_type": evaluator_type,
            "output_type": "binary",
            "version": {
                "judge_model": "openai/gpt-4.1",
                "system_prompt": "Judge the reply.",
            },
        },
        headers=h,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    return body["uuid"], body["version_uuid"]


def _unlink_all_evaluators(client, h, agent_uuid):
    items = client.get(f"/agents/{agent_uuid}/evaluators", headers=h).json()["items"]
    for ev in items:
        r = client.delete(f"/agents/{agent_uuid}/evaluators/{ev['uuid']}", headers=h)
        assert r.status_code == 200, r.text


def _enable_auto_score(client, h, agent_uuid, evaluator_type="llm"):
    ev_uuid, version_id = _create_clean_evaluator(client, h, evaluator_type)
    _unlink_all_evaluators(client, h, agent_uuid)
    r = client.post(
        f"/agents/{agent_uuid}/evaluators",
        json={"evaluator_ids": [ev_uuid]},
        headers=h,
    )
    assert r.status_code == 200, r.text
    _set_trace_scoring(client, h, agent_uuid, True)
    return ev_uuid, version_id


def _runs_for_trace(trace_uuid: str):
    with db.get_db_connection() as conn:
        return conn.execute(
            "SELECT * FROM trace_eval_runs WHERE trace_uuid = ?",
            (trace_uuid,),
        ).fetchall()


def test_ingest_opted_out_creates_no_run_and_keeps_response_contract(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    mid = _mid()
    body = _post_trace(client, h, _payload(agent_id, mid))

    assert set(body) == {"uuid", "message_id", "conversation_id", "created_at"}
    assert body["message_id"] == mid
    assert body["conversation_id"] == "conv-1"
    assert len(body["uuid"]) == 36
    assert _runs_for_trace(body["uuid"]) == []


def test_new_agent_scores_by_default_and_ingest_leaves_the_run_pending(client):
    """Scoring is on for a new agent whose only evaluator is the built-in
    correctness default with `{{criteria}}`. Ingest cannot tell that nothing
    will score it, so the run waits for the worker to decide."""
    h, agent_id = _signup_with_agent(client)
    assert trace_scoring_enabled(client.get(f"/agents/{agent_id}", headers=h).json())

    body = _post_trace(client, h, _payload(agent_id, _mid()))
    rows = _runs_for_trace(body["uuid"])
    assert len(rows) == 1
    assert rows[0]["status"] == "pending"
    assert rows[0]["error"] is None
    assert rows[0]["completed_at"] is None
    run = client.get(f"/traces/{body['uuid']}/scores", headers=h).json()["runs"][0]
    assert run["status"] == "pending"
    assert run["error"] is None
    assert run["created_at"] == db._trace_iso(rows[0]["created_at"])


def test_ingest_past_workspace_scored_traces_limit_writes_over_limit_run(client, monkeypatch):
    from routers import traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _cap(monkeypatch, max_scored_traces=1)

    first = _post_trace(client, h, _payload(agent_id, _mid()))
    assert _runs_for_trace(first["uuid"])[0]["status"] == "pending"

    second = _post_trace(client, h, _payload(agent_id, _mid()))
    assert set(second) == {"uuid", "message_id", "conversation_id", "created_at"}
    rows = _runs_for_trace(second["uuid"])
    assert len(rows) == 1
    assert rows[0]["status"] == "skipped"
    assert rows[0]["error"] == "over_limit"
    assert rows[0]["completed_at"] == rows[0]["created_at"]

    scores = client.get(f"/traces/{second['uuid']}/scores", headers=h).json()
    assert len(scores["runs"]) == 1
    assert scores["runs"][0]["status"] == "skipped"
    assert scores["runs"][0]["error"] == "over_limit"
    assert scores["runs"][0]["completed_at"] == db._trace_iso(rows[0]["completed_at"])
    assert _list_item(client, h, second["uuid"])["latest_run_status"] == "skipped"

    # A skipped run does not count against the limit, so the cap is on scored traces.
    third = _post_trace(client, h, _payload(agent_id, _mid()))
    assert _runs_for_trace(third["uuid"])[0]["error"] == "over_limit"
    _cap(monkeypatch, max_scored_traces=2)
    fourth = _post_trace(client, h, _payload(agent_id, _mid()))
    assert _runs_for_trace(fourth["uuid"])[0]["status"] == "pending"


def test_ingest_opted_in_conversation_creates_a_pending_run(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)

    body = _post_trace(client, h, _payload(agent_id, _mid()))
    assert set(body) == {"uuid", "message_id", "conversation_id", "created_at"}

    rows = _runs_for_trace(body["uuid"])
    assert len(rows) == 1
    assert rows[0]["status"] == "pending"
    assert rows[0]["error"] is None
    assert rows[0]["completed_at"] is None


def test_ingest_opted_in_general_creates_a_pending_run(client):
    h, agent_id = _signup_with_general_agent(client)
    _enable_auto_score(client, h, agent_id, evaluator_type="llm-general")

    body = _post_trace(client, h, _general_payload(agent_id, _mid()))
    assert set(body) == {"uuid", "message_id", "conversation_id", "created_at"}

    rows = _runs_for_trace(body["uuid"])
    assert len(rows) == 1
    assert rows[0]["status"] == "pending"
    assert rows[0]["error"] is None


def test_ingest_opted_in_still_scopes_to_the_caller_org(client):
    h_a, agent_a = _signup_with_agent(client)
    h_b, _agent_b = _signup_with_agent(client)
    _enable_auto_score(client, h_a, agent_a)

    body = _post_trace(client, h_a, _payload(agent_a, _mid()))
    denied = client.get(f"/traces/{body['uuid']}", headers=h_b)
    assert denied.status_code == 403
    assert denied.json()["detail"] == "This resource belongs to a different workspace"
    assert client.get(f"/traces/{body['uuid']}", headers=h_a).status_code == 200
    assert client.get("/traces", headers=h_b).json()["total"] == 0

    agent = db.get_agent(agent_a)
    rows = _runs_for_trace(body["uuid"])
    assert len(rows) == 1
    assert rows[0]["org_uuid"] == agent["org_uuid"]


def test_ingest_opted_in_cap_still_returns_429(client, monkeypatch):
    from routers import traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _cap(monkeypatch, max_traces=1)

    first = _post_trace(client, h, _payload(agent_id, _mid()))
    assert _runs_for_trace(first["uuid"])

    capped = client.post("/traces", json=_payload(agent_id, _mid()), headers=h)
    assert capped.status_code == 429
    detail = capped.json()["detail"]
    assert detail["current"] == 1
    assert detail["max_traces"] == 1

    with db.get_db_connection() as conn:
        run_count = conn.execute(
            "SELECT COUNT(*) c FROM trace_eval_runs WHERE agent_id = ?",
            (agent_id,),
        ).fetchone()["c"]
    assert run_count == 1


def test_ingest_opted_in_with_api_key_creates_a_run(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    key_headers = _api_key_headers(client, h)

    body = _post_trace(client, key_headers, _payload(agent_id, _mid()))
    assert set(body) == {"uuid", "message_id", "conversation_id", "created_at"}
    assert len(_runs_for_trace(body["uuid"])) == 1


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def test_labels_are_stored_trimmed_and_deduped(client):
    h, agent_id = _signup_with_agent(client)
    created = _post_trace(
        client,
        h,
        _payload(agent_id, _mid(), labels=["  prod ", "prod", "escalated"]),
    )

    detail = client.get(f"/traces/{created['uuid']}", headers=h).json()
    assert detail["labels"] == ["prod", "escalated"]

    summary = client.get("/traces", headers=h).json()["items"][0]
    assert summary["labels"] == ["prod", "escalated"]


def test_trace_without_labels_reads_as_empty_list(client):
    h, agent_id = _signup_with_agent(client)
    created = _post_trace(client, h, _payload(agent_id, _mid()))

    assert client.get(f"/traces/{created['uuid']}", headers=h).json()["labels"] == []
    assert client.get("/traces", headers=h).json()["items"][0]["labels"] == []


def test_blank_label_is_rejected(client):
    h, agent_id = _signup_with_agent(client)
    res = client.post(
        "/traces", json=_payload(agent_id, _mid(), labels=["   "]), headers=h
    )
    assert res.status_code == 422, res.text


def test_list_filters_by_label(client):
    h, agent_id = _signup_with_agent(client)
    prod = _post_trace(client, h, _payload(agent_id, _mid(), labels=["prod"]))
    staging = _post_trace(client, h, _payload(agent_id, _mid(), labels=["staging"]))
    _post_trace(client, h, _payload(agent_id, _mid()))

    one = client.get("/traces?labels=prod", headers=h).json()
    assert one["total"] == 1
    assert [t["uuid"] for t in one["items"]] == [prod["uuid"]]

    both = client.get("/traces?labels=prod&labels=staging", headers=h).json()
    assert both["total"] == 2
    assert {t["uuid"] for t in both["items"]} == {prod["uuid"], staging["uuid"]}

    assert client.get("/traces?labels=missing", headers=h).json()["total"] == 0


def test_bulk_delete_by_label_leaves_other_traces(client):
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid(), labels=["prod"]))
    kept = _post_trace(client, h, _payload(agent_id, _mid(), labels=["staging"]))

    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "labels": ["prod"]},
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert res.json()["deleted"] == 1

    remaining = client.get("/traces", headers=h).json()
    assert [t["uuid"] for t in remaining["items"]] == [kept["uuid"]]


def test_labels_endpoint_lists_every_label_in_use(client):
    h, agent_id = _signup_with_agent(client)
    other_agent = _create_agent(client, h)["uuid"]
    _post_trace(client, h, _payload(agent_id, _mid(), labels=["prod", "escalated"]))
    _post_trace(client, h, _payload(agent_id, _mid(), labels=["prod"]))
    _post_trace(client, h, _payload(other_agent, _mid(), labels=["staging"]))
    _post_trace(client, h, _payload(agent_id, _mid()))

    assert client.get("/traces/labels", headers=h).json()["labels"] == [
        "escalated",
        "prod",
        "staging",
    ]
    assert client.get(
        f"/traces/labels?agent_id={agent_id}", headers=h
    ).json()["labels"] == ["escalated", "prod"]


def test_labels_endpoint_is_empty_for_a_fresh_workspace(client):
    h = _signup(client)
    assert client.get("/traces/labels", headers=h).json()["labels"] == []


def test_deleted_traces_drop_out_of_the_labels_list(client):
    h, agent_id = _signup_with_agent(client)
    gone = _post_trace(client, h, _payload(agent_id, _mid(), labels=["prod"]))
    _post_trace(client, h, _payload(agent_id, _mid(), labels=["staging"]))

    client.post(
        "/traces/bulk-delete", json={"trace_ids": [gone["uuid"]]}, headers=h
    )
    assert client.get("/traces/labels", headers=h).json()["labels"] == ["staging"]


def test_every_filter_accepts_the_same_number_of_labels(client):
    """One cap across listing, deleting and converting: a set that lists must not
    be refused by the delete that follows it."""
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid(), labels=["l7"]))
    at_cap = [f"l{i}" for i in range(MAX_LABELS)]
    over_cap = at_cap + ["one-too-many"]

    listed = client.get("/traces", params=[("labels", x) for x in at_cap], headers=h)
    assert listed.status_code == 200, listed.text
    assert listed.json()["total"] == 1
    assert (
        client.get(
            "/traces", params=[("labels", x) for x in over_cap], headers=h
        ).status_code
        == 422
    )

    def delete(chosen):
        return client.post(
            "/traces/bulk-delete",
            json={"select_all": True, "labels": chosen},
            headers=h,
        )

    assert delete(over_cap).status_code == 422
    assert delete(at_cap).status_code == 200
    assert delete(at_cap).json()["deleted"] == 0


def test_label_list_sorts_regardless_of_case(client):
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid(), labels=["Prod", "apple"]))
    _post_trace(client, h, _payload(agent_id, _mid(), labels=["escalated"]))

    assert client.get("/traces/labels", headers=h).json()["labels"] == [
        "apple",
        "escalated",
        "Prod",
    ]


# ---------------------------------------------------------------------------
# Score / status read API (JWT-only)
# ---------------------------------------------------------------------------


def _org_of(agent_id: str) -> str:
    return db.get_agent(agent_id)["org_uuid"]


# Every clock in the hand-inserted runs below is seconds after this instant.
T0 = "2000-01-01 00:00:00"


def _at(seconds: int) -> str:
    return ts.add_seconds(T0, seconds)


def _set_trace_scoring(client, h, agent_uuid, enabled: bool):
    r = client.put(
        f"/agents/{agent_uuid}",
        json={"config": {TRACES_CONFIG_KEY: {TRACE_SCORING_CONFIG_KEY: {"enabled": enabled}}}},
        headers=h,
    )
    assert r.status_code == 200, r.text
    stored = client.get(f"/agents/{agent_uuid}", headers=h).json()
    assert trace_scoring_enabled(stored) is enabled


def _disable_auto_score(client, h, agent_uuid):
    _set_trace_scoring(client, h, agent_uuid, False)


def _insert_run(org: str, trace_uuid: str, **overrides) -> str:
    row = {
        "uuid": str(uuid.uuid4()),
        "trace_uuid": trace_uuid,
        "org_uuid": org,
        "agent_id": "agent-1",
        "status": "pending",
        "available_at": T0,
        "attempts": 0,
        "error": None,
        "created_at": _at(1),
        "updated_at": _at(1),
        "completed_at": None,
    }
    row.update(overrides)
    with db.get_db_connection() as conn:
        conn.execute(
            "INSERT INTO trace_eval_runs "
            "(uuid, trace_uuid, org_uuid, agent_id, status, "
            "available_at, attempts, error, created_at, updated_at, completed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row["uuid"],
                row["trace_uuid"],
                row["org_uuid"],
                row["agent_id"],
                row["status"],
                row["available_at"],
                row["attempts"],
                row["error"],
                row["created_at"],
                row["updated_at"],
                row["completed_at"],
            ),
        )
        conn.commit()
    return row["uuid"]


def _insert_score(run_uuid: str, **overrides) -> None:
    row = {
        "run_uuid": run_uuid,
        "evaluator_uuid": "eval-1",
        "evaluator_version_id": "version-1",
        "value": 1,
        "output_type": "binary",
        "reasoning": "ok",
        "completed_at": _at(10),
    }
    row.update(overrides)
    with db.get_db_connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO agent_evaluators (agent_id, evaluator_id) "
            "SELECT agent_id, ? FROM trace_eval_runs WHERE uuid = ?",
            (row["evaluator_uuid"], run_uuid),
        )
        conn.execute(
            "INSERT INTO trace_eval_scores "
            "(run_uuid, evaluator_uuid, evaluator_version_id, "
            "value, output_type, reasoning, completed_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                row["run_uuid"],
                row["evaluator_uuid"],
                row["evaluator_version_id"],
                row["value"],
                row["output_type"],
                row["reasoning"],
                row["completed_at"],
            ),
        )
        conn.commit()


def _create_rating_evaluator(client, h, scale_max=5):
    name = f"ev-{uuid.uuid4().hex[:6]}"
    res = client.post(
        "/evaluators",
        json={
            "name": name,
            "evaluator_type": "llm",
            "output_type": "rating",
            "version": {
                "judge_model": "openai/gpt-4.1",
                "system_prompt": "Judge the reply.",
                "output_config": {
                    "scale": [
                        {"value": 1, "name": "Low"},
                        {"value": scale_max, "name": "High"},
                    ]
                },
            },
        },
        headers=h,
    )
    assert res.status_code == 200, res.text
    body = res.json()
    return body["uuid"], body["version_uuid"], name


def _list_item(client, h, trace_uuid):
    items = client.get("/traces", headers=h).json()["items"]
    return next(item for item in items if item["uuid"] == trace_uuid)


def test_scores_endpoint_is_jwt_only(client):
    h, agent_id = _signup_with_agent(client)
    key_headers = _api_key_headers(client, h)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    path = f"/traces/{trace['uuid']}/scores"
    assert client.get(path).status_code in (401, 403)
    assert client.get(path, headers=key_headers).status_code in (401, 403)


def test_scores_no_run_is_empty_and_list_fields_are_null(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    scores = client.get(f"/traces/{trace['uuid']}/scores", headers=h)
    assert scores.status_code == 200, scores.text
    assert scores.json() == {"runs": []}
    item = _list_item(client, h, trace["uuid"])
    assert item["latest_run_status"] is None
    assert item["latest_run_error"] is None
    assert item["results"] == []


@pytest.mark.parametrize(
    "status,error,completed_at",
    [
        ("processing", None, None),
        ("skipped", "no_usable_evaluators", _at(9)),
    ],
)
def test_scores_and_list_for_non_completed_status(client, status, error, completed_at):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(
        org,
        trace["uuid"],
        status=status,
        error=error,
        created_at=_at(1),
        completed_at=completed_at,
        agent_id=agent_id,
    )
    scores = client.get(f"/traces/{trace['uuid']}/scores", headers=h).json()
    assert len(scores["runs"]) == 1
    run_body = scores["runs"][0]
    assert run_body["run_uuid"] == run
    assert run_body["status"] == status
    assert run_body["error"] == error
    assert run_body["results"] == []
    assert run_body["created_at"] == "2000-01-01T00:00:01Z"
    if completed_at is None:
        assert run_body["completed_at"] is None
    else:
        assert run_body["completed_at"] == "2000-01-01T00:00:09Z"
    item = _list_item(client, h, trace["uuid"])
    assert item["latest_run_status"] == status
    assert item["latest_run_error"] == run_body["error"]
    assert item["results"] == []


def test_scores_completed_mixed_types_and_list_conjunction(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    binary_id, binary_ver = _create_clean_evaluator(client, h)
    rating_id, rating_ver, rating_name = _create_rating_evaluator(client, h, scale_max=5)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(
        org,
        trace["uuid"],
        status="completed",
        created_at=_at(2),
        completed_at=_at(3),
        agent_id=agent_id,
    )
    _insert_score(
        run,
        evaluator_uuid=binary_id,
        evaluator_version_id=binary_ver,
        value=1,
        output_type="binary",
        reasoning="binary pass",
    )
    _insert_score(
        run,
        evaluator_uuid=rating_id,
        evaluator_version_id=rating_ver,
        value=4,
        output_type="rating",
        reasoning="rating mid",
    )
    scores = client.get(f"/traces/{trace['uuid']}/scores", headers=h)
    assert scores.status_code == 200, scores.text
    results = {r["evaluator_uuid"]: r for r in scores.json()["runs"][0]["results"]}
    assert results[binary_id]["output_type"] == "binary"
    assert results[binary_id]["value"] == 1
    assert results[binary_id]["passed"] is True
    assert results[binary_id]["evaluator_type"] == "llm"
    assert results[binary_id]["scale_min"] is None
    assert results[binary_id]["scale_max"] is None
    assert results[rating_id]["output_type"] == "rating"
    assert results[rating_id]["value"] == 4
    assert results[rating_id]["scale_min"] == 1
    assert results[rating_id]["scale_max"] == 5
    assert results[rating_id]["passed"] is False
    assert results[rating_id]["name"] == rating_name
    item = _list_item(client, h, trace["uuid"])
    assert item["latest_run_status"] == "completed"
    assert {r["evaluator_uuid"]: r for r in item["results"]} == results


def test_list_uses_latest_run_scores_show_full_history(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    older = _insert_run(
        org,
        trace["uuid"],
        status="completed",
        created_at=_at(10),
        completed_at=_at(11),
        agent_id=agent_id,
    )
    newer = _insert_run(
        org,
        trace["uuid"],
        status="completed",
        created_at=_at(20),
        completed_at=_at(21),
        agent_id=agent_id,
    )
    _insert_score(older, evaluator_uuid=ev, evaluator_version_id=ver, value=1)
    _insert_score(newer, evaluator_uuid=ev, evaluator_version_id=ver, value=0)
    runs = client.get(f"/traces/{trace['uuid']}/scores", headers=h).json()["runs"]
    assert [r["run_uuid"] for r in runs] == [newer, older]
    assert runs[0]["results"][0]["passed"] is False
    assert runs[1]["results"][0]["passed"] is True
    item = _list_item(client, h, trace["uuid"])
    assert item["latest_run_status"] == "completed"
    assert item["results"] == runs[0]["results"]


def test_scores_renamed_and_deleted_evaluator_keeps_history(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    new_name = f"renamed-{uuid.uuid4().hex[:6]}"
    renamed = client.put(f"/evaluators/{ev}", json={"name": new_name}, headers=h)
    assert renamed.status_code == 200, renamed.text
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(
        org,
        trace["uuid"],
        status="completed",
        created_at=_at(1),
        completed_at=_at(2),
        agent_id=agent_id,
    )
    _insert_score(run, evaluator_uuid=ev, evaluator_version_id=ver, value=1)
    before_delete = client.get(f"/traces/{trace['uuid']}/scores", headers=h).json()
    assert before_delete["runs"][0]["results"][0]["name"] == new_name

    deleted = client.delete(f"/evaluators/{ev}", headers=h)
    assert deleted.status_code == 200, deleted.text
    after_delete = client.get(f"/traces/{trace['uuid']}/scores", headers=h)
    assert after_delete.status_code == 200, after_delete.text
    result = after_delete.json()["runs"][0]["results"][0]
    assert result["name"] == new_name
    assert result["passed"] is True
    assert _list_item(client, h, trace["uuid"])["results"] == [result]


def test_scores_pinned_soft_deleted_version_keeps_scale(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    ev, v1, _name = _create_rating_evaluator(client, h, scale_max=5)
    v2 = client.post(
        f"/evaluators/{ev}/versions",
        json={
            "judge_model": "openai/gpt-4.1",
            "system_prompt": "Judge the reply.",
            "make_live": True,
            "output_config": {
                "scale": [
                    {"value": 1, "name": "Low"},
                    {"value": 10, "name": "High"},
                ]
            },
        },
        headers=h,
    )
    assert v2.status_code == 200, v2.text
    deleted = client.delete(f"/evaluators/{ev}/versions/{v1}", headers=h)
    assert deleted.status_code == 200, deleted.text
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(
        org,
        trace["uuid"],
        status="completed",
        created_at=_at(1),
        completed_at=_at(2),
        agent_id=agent_id,
    )
    _insert_score(
        run,
        evaluator_uuid=ev,
        evaluator_version_id=v1,
        value=5,
        output_type="rating",
    )
    result = client.get(f"/traces/{trace['uuid']}/scores", headers=h).json()["runs"][0][
        "results"
    ][0]
    assert result["scale_max"] == 5
    assert result["passed"] is True
    assert _list_item(client, h, trace["uuid"])["results"] == [result]


def test_scores_cross_org_is_403(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(
        org,
        trace["uuid"],
        status="completed",
        created_at=_at(1),
        completed_at=_at(2),
        agent_id=agent_id,
    )
    _insert_score(run, evaluator_uuid=ev, evaluator_version_id=ver, value=1)
    other = _signup(client)
    denied = client.get(f"/traces/{trace['uuid']}/scores", headers=other)
    assert denied.status_code == 403
    assert denied.json()["detail"] == "This resource belongs to a different workspace"
    assert client.get("/traces", headers=other).json()["total"] == 0
    unknown = client.get(
        "/traces/00000000-0000-4000-8000-000000000001/scores", headers=h
    )
    assert unknown.status_code == 404


def test_usage_reports_both_counts_and_both_limits(client, monkeypatch):
    from routers import traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    _cap(monkeypatch, max_scored_traces=2, max_traces=5)

    empty = client.get("/traces/usage", headers=h)
    assert empty.status_code == 200, empty.text
    assert empty.json() == {
        "traces_stored": 0,
        "max_traces": 5,
        "traces_scored": 0,
        "max_scored_traces": 2,
    }

    first = _post_trace(client, h, _payload(agent_id, _mid()))
    _post_trace(client, h, _payload(agent_id, _mid()))

    assert client.get("/traces/usage", headers=h).json() == {
        "traces_stored": 2,
        "max_traces": 5,
        "traces_scored": 2,
        "max_scored_traces": 2,
    }

    # Past the scoring limit the trace is still stored, so only one count moves.
    _post_trace(client, h, _payload(agent_id, _mid()))
    after = client.get("/traces/usage", headers=h).json()
    assert after["traces_stored"] == 3
    assert after["traces_scored"] == 2

    # A failed run frees its slot, matching what the limit counts.
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE trace_eval_runs SET status = 'failed' WHERE trace_uuid = ?",
            (first["uuid"],),
        )
        conn.commit()
    assert client.get("/traces/usage", headers=h).json()["traces_scored"] == 1


def test_own_provider_keys_lift_the_scoring_limit(client, monkeypatch):
    import provider_keys
    from routers import org_limits
    from routers import traces as traces_mod

    h, agent_id = _signup_with_agent(client)
    monkeypatch.setattr(provider_keys, "org_uses_own_keys", lambda org: True)
    seen = {}
    real = traces_mod.create_trace_with_eval_run

    def spy(**kwargs):
        seen["max_scored_traces"] = kwargs["max_scored_traces"]
        return real(**kwargs)

    monkeypatch.setattr(traces_mod, "create_trace_with_eval_run", spy)
    _post_trace(client, h, _payload(agent_id, _mid()))
    assert seen == {"max_scored_traces": None}

    usage = client.get("/traces/usage", headers=h).json()
    assert usage["max_scored_traces"] is None
    assert usage["max_traces"] == org_limits.DEFAULT_MAX_TRACES


def test_usage_is_scoped_to_the_callers_workspace(client):
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid()))
    other_h, _ = _signup_with_agent(client)

    assert client.get("/traces/usage", headers=other_h).json()["traces_stored"] == 0
    assert client.get("/traces/usage", headers=h).json()["traces_stored"] == 1


def _set_trace_columns(trace_uuid, **columns):
    with db.get_db_connection() as conn:
        for column, value in columns.items():
            conn.execute(
                f"UPDATE traces SET {column} = ? WHERE uuid = ?", (value, trace_uuid)
            )
        conn.commit()


def test_a_trace_sent_to_the_api_reads_as_api_with_no_feedback(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    row = client.get("/traces", headers=h).json()["items"][0]
    detail = client.get(f"/traces/{trace['uuid']}", headers=h).json()
    assert (row["source"], row["feedback"]) == ("api", None)
    assert (detail["source"], detail["feedback"]) == ("api", None)


def test_ingest_refuses_a_source(client):
    h, agent_id = _signup_with_agent(client)
    res = client.post(
        "/traces", json=_payload(agent_id, _mid(), source="chat"), headers=h
    )
    assert res.status_code == 422


def test_feedback_sent_with_a_trace_shows_on_the_list_and_the_detail(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid(), feedback=_INCORRECT))

    row = client.get("/traces", headers=h).json()["items"][0]
    detail = client.get(f"/traces/{trace['uuid']}", headers=h).json()
    for got in (row, detail):
        assert got["feedback"]["is_correct"] is False
        assert got["feedback"]["comment"] == "Wrong date"
        assert got["feedback"]["at"].endswith("Z")


def test_ingest_refuses_a_feedback_comment_over_2000_characters(client):
    h, agent_id = _signup_with_agent(client)
    feedback = {"is_correct": True, "comment": "x" * 2001}
    res = client.post(
        "/traces", json=_payload(agent_id, _mid(), feedback=feedback), headers=h
    )
    assert res.status_code == 422


def test_feedback_is_set_replaced_and_cleared_through_the_api(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    url = f"/traces/{trace['uuid']}/feedback"

    first = client.put(url, json={"is_correct": False, "comment": "Wrong dose"}, headers=h)
    assert first.status_code == 200, first.text
    assert first.json()["feedback"]["is_correct"] is False
    assert first.json()["feedback"]["comment"] == "Wrong dose"

    replaced = client.put(url, json={"is_correct": True}, headers=h).json()["feedback"]
    assert (replaced["is_correct"], replaced["comment"]) == (True, None)
    assert client.get(f"/traces/{trace['uuid']}", headers=h).json()["feedback"]["is_correct"] is True

    cleared = client.put(url, json={"is_correct": None, "comment": "dropped"}, headers=h)
    assert cleared.json() == {"feedback": None}
    assert client.get(f"/traces/{trace['uuid']}", headers=h).json()["feedback"] is None

    assert client.put(url, json={}, headers=h).status_code == 422


def test_feedback_through_the_api_takes_a_workspace_key(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    res = client.put(
        f"/traces/{trace['uuid']}/feedback",
        json={"is_correct": True},
        headers=_api_key_headers(client, h),
    )
    assert res.status_code == 200, res.text
    assert res.json()["feedback"]["is_correct"] is True


def test_feedback_through_the_api_is_refused_outside_the_workspace(client):
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    other_h, _ = _signup_with_agent(client)

    res = client.put(
        f"/traces/{trace['uuid']}/feedback", json={"is_correct": True}, headers=other_h
    )
    assert res.status_code == 403
    assert client.get(f"/traces/{trace['uuid']}", headers=h).json()["feedback"] is None
    unknown = client.put(
        f"/traces/{uuid.uuid4()}/feedback", json={"is_correct": True}, headers=h
    )
    assert unknown.status_code == 404


_EVAL_A = str(uuid.uuid4())
_VER_A = str(uuid.uuid4())
_EVAL_B = str(uuid.uuid4())



def _cap(monkeypatch, **overrides):
    """Override one workspace limit, leaving the rest at their defaults."""
    from routers import org_limits as limits_mod
    from routers import traces as traces_mod

    real = limits_mod.effective_limits
    monkeypatch.setattr(
        traces_mod, "effective_limits", lambda org: {**real(org), **overrides}
    )

def _averages(client, h, **params):
    r = client.get(
        "/traces", headers=h, params={**params, "include_score_averages": True}
    )
    assert r.status_code == 200, r.text
    return {e["evaluator_uuid"]: e for e in r.json()["score_averages"]}


def test_score_averages_mean_each_evaluator_over_the_matching_traces(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    for value in (1, 0, 1):
        trace = _post_trace(client, h, _payload(agent_id, _mid()))
        run = _insert_run(_org_of(agent_id), trace["uuid"], status="completed",
                          completed_at=_at(9), agent_id=agent_id)
        _insert_score(run, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=value)
        _insert_score(run, evaluator_uuid=_EVAL_B, evaluator_version_id=str(uuid.uuid4()),
                      value=4, output_type="rating")

    got = _averages(client, h)

    assert got[_EVAL_A]["traces_scored"] == 3
    assert got[_EVAL_A]["average"] == pytest.approx(2 / 3)
    assert got[_EVAL_A]["output_type"] == "binary"
    assert got[_EVAL_B]["average"] == 4
    assert got[_EVAL_B]["traces_scored"] == 3


def test_score_averages_honour_the_creation_time(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    for value, created in ((0, "2026-01-01 00:00:00"), (1, "2026-02-01 00:00:00")):
        trace = _post_trace(client, h, _payload(agent_id, _mid()))
        _set_created_at(trace["uuid"], created)
        run = _insert_run(_org_of(agent_id), trace["uuid"], status="completed",
                          completed_at=_at(9), agent_id=agent_id)
        _insert_score(run, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=value)

    got = _averages(client, h, created_after="2026-01-15T00:00:00Z")

    assert got[_EVAL_A]["traces_scored"] == 1
    assert got[_EVAL_A]["average"] == 1


def test_score_averages_count_a_trace_once_through_its_latest_run(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    older = _insert_run(org, trace["uuid"], status="completed", created_at=_at(1),
                        completed_at=_at(2), agent_id=agent_id)
    newer = _insert_run(org, trace["uuid"], status="completed", created_at=_at(5),
                        completed_at=_at(6), agent_id=agent_id)
    _insert_score(older, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=0)
    _insert_score(newer, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=1)

    got = _averages(client, h)

    assert got[_EVAL_A]["traces_scored"] == 1
    assert got[_EVAL_A]["average"] == 1


def test_score_averages_honour_the_list_filters_and_skip_deleted_traces(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    kept = _post_trace(client, h, _payload(agent_id, _mid()))
    gone = _post_trace(client, h, _payload(agent_id, _mid()))
    for trace, value in ((kept, 1), (gone, 0)):
        run = _insert_run(org, trace["uuid"], status="completed",
                          completed_at=_at(9), agent_id=agent_id)
        _insert_score(run, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=value)
    assert _averages(client, h)[_EVAL_A]["average"] == pytest.approx(0.5)

    client.post("/traces/bulk-delete", json={"trace_ids": [gone["uuid"]]}, headers=h)

    got = _averages(client, h)
    assert got[_EVAL_A]["traces_scored"] == 1
    assert got[_EVAL_A]["average"] == 1
    assert _averages(client, h, agent_id=str(uuid.uuid4())) == {}


def test_score_averages_cover_the_same_scores_the_rows_show(client):
    """A row shows whatever scores have landed, whatever the run's status, so
    averaging finished runs only would disagree with the rows on screen."""
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(org, trace["uuid"], status="processing", agent_id=agent_id)
    _insert_score(run, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=1)

    body = client.get(
        "/traces", headers=h, params={"include_score_averages": True}
    ).json()

    assert [r["value"] for r in body["items"][0]["results"]] == [1]
    assert {e["evaluator_uuid"]: e for e in body["score_averages"]}[_EVAL_A][
        "average"
    ] == 1


def test_score_averages_are_scoped_to_the_callers_workspace(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(_org_of(agent_id), trace["uuid"], status="completed",
                      completed_at=_at(9), agent_id=agent_id)
    _insert_score(run, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=1)
    other_h, _ = _signup_with_agent(client)

    assert _averages(client, other_h) == {}
    assert _averages(client, h)[_EVAL_A]["traces_scored"] == 1


def test_score_averages_refuse_more_labels_than_a_trace_can_carry(client):
    """The existing list guard still applies when the averages are asked for."""
    h, _ = _signup_with_agent(client)

    r = client.get(
        "/traces",
        headers=h,
        params={
            "labels": [f"l{i}" for i in range(MAX_LABELS + 1)],
            "include_score_averages": True,
        },
    )

    assert r.status_code == 422, r.text


def test_the_list_omits_score_averages_unless_they_are_asked_for(client):
    """Averaging passes over every matching trace, not just the page, so paging
    must not pay for it."""
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(_org_of(agent_id), trace["uuid"], status="completed",
                      completed_at=_at(9), agent_id=agent_id)
    _insert_score(run, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=1)

    plain = client.get("/traces", headers=h)

    assert plain.status_code == 200, plain.text
    assert plain.json()["score_averages"] is None
    assert len(plain.json()["items"]) == 1
    assert _averages(client, h)[_EVAL_A]["average"] == 1


# ---------------------------------------------------------------------------
# Filtering and sorting the list by one evaluator's score


def _scored_trace(client, h, agent_id, *, evaluator, version, value, output_type):
    """A trace whose latest run scored `evaluator` at `value`."""
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(
        _org_of(agent_id),
        trace["uuid"],
        status="completed",
        created_at=_at(20),
        completed_at=_at(21),
        agent_id=agent_id,
    )
    _insert_score(
        run,
        evaluator_uuid=evaluator,
        evaluator_version_id=version,
        value=value,
        output_type=output_type,
    )
    return trace["uuid"]


def _listed(client, h, **params):
    res = client.get("/traces", headers=h, params=params)
    assert res.status_code == 200, res.text
    return res.json()


@pytest.mark.parametrize(
    "condition,expected_values",
    [
        ("passed", [1]),
        ("failed", [0]),
        ("=1", [1]),
        ("!=1", [0]),
        (">0", [1]),
        (">=1", [1]),
        ("<1", [0]),
        ("<=0", [0]),
    ],
)
def test_list_filters_by_binary_score(client, condition, expected_values):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    by_value = {
        value: _scored_trace(
            client, h, agent_id, evaluator=ev, version=ver, value=value,
            output_type="binary",
        )
        for value in (0, 1)
    }
    body = _listed(client, h, score=f"{ev}:{condition}")
    assert body["total"] == len(expected_values)
    assert [item["uuid"] for item in body["items"]] == [
        by_value[value] for value in expected_values
    ]


@pytest.mark.parametrize(
    "condition,expected_values",
    [
        ("passed", [5]),
        ("failed", [4, 2]),
        (">=4", [5, 4]),
        (">4", [5]),
        ("=4", [4]),
        ("!=4", [5, 2]),
        ("<4", [2]),
        ("<=2", [2]),
    ],
)
def test_list_filters_by_rating_score(client, condition, expected_values):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver, _name = _create_rating_evaluator(client, h, scale_max=5)
    by_value = {
        value: _scored_trace(
            client, h, agent_id, evaluator=ev, version=ver, value=value,
            output_type="rating",
        )
        for value in (2, 4, 5)
    }
    body = _listed(client, h, score=f"{ev}:{condition}")
    assert body["total"] == len(expected_values)
    assert [item["uuid"] for item in body["items"]] == [
        by_value[value] for value in expected_values
    ]


def test_list_score_filter_matches_the_flag_the_row_shows(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver, _name = _create_rating_evaluator(client, h, scale_max=5)
    top = _scored_trace(
        client, h, agent_id, evaluator=ev, version=ver, value=5, output_type="rating"
    )
    assert _list_item(client, h, top)["results"][0]["passed"] is True
    assert [i["uuid"] for i in _listed(client, h, score=f"{ev}:passed")["items"]] == [top]


def test_list_score_filter_reads_only_the_latest_run(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    older = _insert_run(
        org, trace["uuid"], status="completed", created_at=_at(10),
        completed_at=_at(11), agent_id=agent_id,
    )
    newer = _insert_run(
        org, trace["uuid"], status="completed", created_at=_at(20),
        completed_at=_at(21), agent_id=agent_id,
    )
    _insert_score(older, evaluator_uuid=ev, evaluator_version_id=ver, value=1)
    _insert_score(newer, evaluator_uuid=ev, evaluator_version_id=ver, value=0)
    assert _listed(client, h, score=f"{ev}:passed")["total"] == 0
    assert [i["uuid"] for i in _listed(client, h, score=f"{ev}:failed")["items"]] == [
        trace["uuid"]
    ]


def test_list_score_filters_combine(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    org = _org_of(agent_id)
    binary_id, binary_ver = _create_clean_evaluator(client, h)
    rating_id, rating_ver, _name = _create_rating_evaluator(client, h, scale_max=5)
    wanted = None
    for binary_value, rating_value in ((1, 5), (1, 2), (0, 5)):
        trace = _post_trace(client, h, _payload(agent_id, _mid()))
        run = _insert_run(
            org, trace["uuid"], status="completed", created_at=_at(20),
            completed_at=_at(21), agent_id=agent_id,
        )
        _insert_score(
            run, evaluator_uuid=binary_id, evaluator_version_id=binary_ver,
            value=binary_value, output_type="binary",
        )
        _insert_score(
            run, evaluator_uuid=rating_id, evaluator_version_id=rating_ver,
            value=rating_value, output_type="rating",
        )
        if (binary_value, rating_value) == (1, 5):
            wanted = trace["uuid"]
    body = _listed(
        client, h, score=[f"{binary_id}:passed", f"{rating_id}:>=5"]
    )
    assert [item["uuid"] for item in body["items"]] == [wanted]
    assert body["total"] == 1


def test_list_unscored_trace_never_matches_a_score_filter(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, _ver = _create_clean_evaluator(client, h)
    _post_trace(client, h, _payload(agent_id, _mid()))
    assert _listed(client, h, score=f"{ev}:failed")["total"] == 0
    assert _listed(client, h, score=f"{ev}:<99")["total"] == 0


def test_list_score_filter_narrows_the_averages(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver, _name = _create_rating_evaluator(client, h, scale_max=5)
    for value in (2, 4):
        _scored_trace(
            client, h, agent_id, evaluator=ev, version=ver, value=value,
            output_type="rating",
        )
    body = _listed(client, h, score=f"{ev}:>=4", include_score_averages=True)
    averages = {a["evaluator_uuid"]: a for a in body["score_averages"]}
    assert averages[ev]["average"] == 4
    assert averages[ev]["traces_scored"] == 1


@pytest.mark.parametrize(
    "order,expected_values", [("asc", [2, 4, 5]), ("desc", [5, 4, 2])]
)
def test_list_sorts_by_one_evaluators_score(client, order, expected_values):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver, _name = _create_rating_evaluator(client, h, scale_max=5)
    by_value = {
        value: _scored_trace(
            client, h, agent_id, evaluator=ev, version=ver, value=value,
            output_type="rating",
        )
        for value in (4, 2, 5)
    }
    body = _listed(client, h, sort_by_evaluator=ev, sort_order=order)
    assert [item["uuid"] for item in body["items"]] == [
        by_value[value] for value in expected_values
    ]


@pytest.mark.parametrize("order", ["asc", "desc"])
def test_list_sort_puts_unscored_traces_last(client, order):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver, _name = _create_rating_evaluator(client, h, scale_max=5)
    scored = _scored_trace(
        client, h, agent_id, evaluator=ev, version=ver, value=3, output_type="rating"
    )
    unscored = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    body = _listed(client, h, sort_by_evaluator=ev, sort_order=order)
    assert [item["uuid"] for item in body["items"]] == [scored, unscored]


def test_list_sort_order_alone_leaves_the_order_newest_first(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    first = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    second = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    body = _listed(client, h, sort_order="asc")
    assert [item["uuid"] for item in body["items"]] == [second, first]


@pytest.mark.parametrize(
    "value",
    [
        "nocolon",
        "onlyid:",
        ":passed",
        "ev:maybe",
        "ev:>abc",
        "ev:>",
        "ev:==",
        # SQLite has no NaN, so these would bind as NULL and quietly match
        # nothing instead of reporting the typo.
        "ev:>=nan",
        "ev:<inf",
    ],
)
def test_list_rejects_a_malformed_score_filter(client, value):
    h, agent_id = _signup_with_agent(client)
    res = client.get("/traces", headers=h, params={"score": value})
    assert res.status_code == 422, res.text


def test_list_rejects_too_many_score_filters(client):
    h, agent_id = _signup_with_agent(client)
    res = client.get(
        "/traces",
        headers=h,
        params={"score": [f"ev-{i}:passed" for i in range(MAX_SCORE_FILTERS + 1)]},
    )
    assert res.status_code == 422, res.text
    assert "at most" in str(res.json()["detail"])


def test_list_rejects_an_unknown_sort_order(client):
    h, _agent_id = _signup_with_agent(client)
    res = client.get("/traces", headers=h, params={"sort_order": "sideways"})
    assert res.status_code == 422, res.text


def test_bulk_delete_select_all_honours_the_score_filter(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    failed = _scored_trace(
        client, h, agent_id, evaluator=ev, version=ver, value=0, output_type="binary"
    )
    passed = _scored_trace(
        client, h, agent_id, evaluator=ev, version=ver, value=1, output_type="binary"
    )
    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "score": [f"{ev}:failed"]},
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert res.json() == {"deleted": 1}
    assert [i["uuid"] for i in _listed(client, h)["items"]] == [passed]
    assert client.get(f"/traces/{failed}", headers=h).status_code == 404


def test_bulk_delete_rejects_a_malformed_score_filter(client):
    h, _agent_id = _signup_with_agent(client)
    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "score": ["nocolon"]},
        headers=h,
    )
    assert res.status_code == 422, res.text


def test_convert_select_all_honours_the_score_filter(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    judge, _judge_ver = _create_clean_evaluator(client, h)
    _scored_trace(
        client, h, agent_id, evaluator=ev, version=ver, value=1, output_type="binary"
    )
    _scored_trace(
        client, h, agent_id, evaluator=ev, version=ver, value=0, output_type="binary"
    )
    res = client.post(
        "/traces/convert-to-tests",
        json={
            "select_all": True,
            "score": [f"{ev}:failed"],
            "type": "response",
            "evaluators": [judge],
        },
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert res.json()["created"] == 1


def test_convert_select_all_score_filter_matching_nothing_is_rejected(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    judge, _judge_ver = _create_clean_evaluator(client, h)
    _scored_trace(
        client, h, agent_id, evaluator=ev, version=ver, value=1, output_type="binary"
    )
    res = client.post(
        "/traces/convert-to-tests",
        json={
            "select_all": True,
            "score": [f"{ev}:failed"],
            "type": "response",
            "evaluators": [judge],
        },
        headers=h,
    )
    assert res.status_code == 400, res.text
    assert res.json()["detail"] == "No traces matched the filters"


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------


def _set_created_at(trace_uuid: str, ts: str) -> None:
    with db.get_db_connection() as conn:
        conn.execute("UPDATE traces SET created_at = ? WHERE uuid = ?", (ts, trace_uuid))
        conn.commit()


def test_conversations_are_jwt_only(client):
    h = _signup(client)
    key_headers = _api_key_headers(client, h)
    assert client.get("/traces/conversations").status_code in (401, 403)
    assert (
        client.get("/traces/conversations", headers=key_headers).status_code
        in (401, 403)
    )


def test_conversations_group_turns_and_leave_out_traces_without_an_id(client):
    h, agent_a = _signup_with_agent(client)
    agent_b = _create_agent(client, h)["uuid"]
    first = _post_trace(client, h, _payload(agent_a, _mid(), "conv-x"))
    last = _post_trace(client, h, _payload(agent_a, _mid(), "conv-x"))
    other_agent = _post_trace(client, h, _payload(agent_b, _mid(), "conv-x"))
    _post_trace(client, h, _payload(agent_a, _mid(), conversation_id=None))
    _set_created_at(first["uuid"], "2026-01-01 10:00:00")
    _set_created_at(last["uuid"], "2026-01-01 10:05:00")
    _set_created_at(other_agent["uuid"], "2026-01-01 09:00:00")

    res = client.get("/traces/conversations", headers=h)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["total"] == 2
    newest, older = body["items"]
    assert newest["agent_id"] == agent_a
    assert newest["conversation_id"] == "conv-x"
    assert newest["first_turn_at"] == "2026-01-01T10:00:00Z"
    assert newest["last_turn_at"] == "2026-01-01T10:05:00Z"
    assert newest["last_turn"]["uuid"] == last["uuid"]
    assert newest["first_message_preview"] == "When is my daughter's next vaccination?"
    assert "results" in newest["last_turn"]
    assert older["agent_id"] == agent_b

    only_b = client.get(
        "/traces/conversations", params={"agent_id": agent_b}, headers=h
    ).json()
    assert [c["agent_id"] for c in only_b["items"]] == [agent_b]


def test_conversation_filters_pick_conversations_but_show_the_newest_trace(client):
    h, agent_id = _signup_with_agent(client)
    matched = _post_trace(client, h, _payload(agent_id, _mid(), "conv-a", labels=["vip"]))
    newest = _post_trace(client, h, _payload(agent_id, _mid(), "conv-a"))
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-b"))
    _set_created_at(matched["uuid"], "2026-01-01 10:00:00")
    _set_created_at(newest["uuid"], "2026-01-01 10:05:00")

    body = client.get(
        "/traces/conversations", params={"labels": "vip"}, headers=h
    ).json()
    assert body["total"] == 1
    assert body["items"][0]["conversation_id"] == "conv-a"
    assert body["items"][0]["last_turn"]["uuid"] == newest["uuid"]


def test_conversations_paginate(client):
    h, agent_id = _signup_with_agent(client)
    for i in range(3):
        trace = _post_trace(client, h, _payload(agent_id, _mid(), f"conv-{i}"))
        _set_created_at(trace["uuid"], f"2026-01-01 10:0{i}:00")

    page = client.get(
        "/traces/conversations", params={"limit": 2, "offset": 1}, headers=h
    ).json()
    assert page["total"] == 3
    assert [c["conversation_id"] for c in page["items"]] == ["conv-1", "conv-0"]
    empty = client.get(
        "/traces/conversations", params={"offset": 5}, headers=h
    ).json()
    assert empty["items"] == [] and empty["total"] == 3


def test_conversations_reject_bad_limits(client):
    h = _signup(client)
    assert (
        client.get(
            "/traces/conversations", params={"limit": MAX_LIST_LIMIT + 1}, headers=h
        ).status_code
        == 422
    )
    too_many = [("labels", f"l{i}") for i in range(MAX_LABELS + 1)]
    assert (
        client.get("/traces/conversations", params=too_many, headers=h).status_code
        == 422
    )


def test_list_and_select_all_delete_filter_by_conversation(client):
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-a"))
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-a"))
    kept = _post_trace(client, h, _payload(agent_id, _mid(), "conv-b"))

    turns = client.get(
        "/traces",
        params={
            "agent_id": agent_id,
            "conversation_id": "conv-a",
            "include_score_averages": "true",
        },
        headers=h,
    ).json()
    assert turns["total"] == 2
    assert {t["conversation_id"] for t in turns["items"]} == {"conv-a"}

    deleted = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "agent_id": agent_id, "conversation_id": "conv-a"},
        headers=h,
    )
    assert deleted.json() == {"deleted": 2}
    remaining = client.get("/traces", headers=h).json()["items"]
    assert [t["uuid"] for t in remaining] == [kept["uuid"]]


def test_an_empty_conversation_id_is_rejected_not_ignored(client):
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-a"))
    assert (
        client.get("/traces", params={"conversation_id": ""}, headers=h).status_code
        == 422
    )
    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "agent_id": agent_id, "conversation_id": ""},
        headers=h,
    )
    assert res.status_code == 422
    assert client.get("/traces", headers=h).json()["total"] == 1


def test_conversation_first_message_comes_from_its_oldest_trace(client):
    h, agent_id = _signup_with_agent(client)
    # A caller that sends only the new message with each turn.
    first = _post_trace(
        client, h,
        _payload(agent_id, _mid(), "conv-a", input=[{"role": "user", "content": "first question"}]),
    )
    later = _post_trace(
        client, h,
        _payload(agent_id, _mid(), "conv-a", input=[{"role": "user", "content": "later question"}]),
    )
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-b"))
    _set_created_at(first["uuid"], "2026-01-01 10:00:00")
    _set_created_at(later["uuid"], "2026-01-01 10:05:00")

    body = client.get(
        "/traces/conversations",
        params={"agent_id": agent_id, "conversation_id": "conv-a"},
        headers=h,
    ).json()
    assert body["total"] == 1
    row = body["items"][0]
    assert row["first_message_preview"] == "first question"
    assert row["last_turn"]["input_preview"] == "later question"
    assert "first_input" not in row


def test_conversation_ids_list_every_id_newest_first(client):
    h, agent_id = _signup_with_agent(client)
    other_agent = _create_agent(client, h)["uuid"]
    old = _post_trace(client, h, _payload(agent_id, _mid(), "conv-old"))
    new = _post_trace(client, h, _payload(agent_id, _mid(), "conv-new"))
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-old"))
    _post_trace(client, h, _payload(agent_id, _mid(), conversation_id=None))
    _post_trace(client, h, _payload(other_agent, _mid(), "conv-elsewhere"))
    with db.get_db_connection() as conn:
        conn.execute("UPDATE traces SET created_at = '2026-01-01 10:00:00' WHERE conversation_id = 'conv-old'")
        conn.execute("UPDATE traces SET created_at = '2026-01-02 10:00:00' WHERE uuid = ?", (new["uuid"],))
        conn.commit()

    res = client.get("/traces/conversation-ids", params={"agent_id": agent_id}, headers=h)
    assert res.status_code == 200, res.text
    assert res.json() == {"conversation_ids": ["conv-new", "conv-old"]}
    assert old["uuid"] != new["uuid"]
    key_headers = _api_key_headers(client, h)
    assert client.get("/traces/conversation-ids", headers=key_headers).status_code in (401, 403)



def test_a_conversation_filter_needs_its_agent(client):
    h, agent_id = _signup_with_agent(client)
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-a"))
    for path in ("/traces", "/traces/conversations"):
        res = client.get(path, params={"conversation_id": "conv-a"}, headers=h)
        assert res.status_code == 422, path
        assert res.json()["detail"] == "conversation_id needs agent_id"
    for path in ("/traces/bulk-delete", "/traces/convert-to-tests"):
        res = client.post(
            path,
            json={"select_all": True, "conversation_id": "conv-a", "type": "response"},
            headers=h,
        )
        assert res.status_code == 422, path
    assert client.get("/traces", params={"agent_id": agent_id}, headers=h).json()["total"] == 1


def test_scores_stay_after_their_evaluator_is_unlinked(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    kept, kept_ver = _create_clean_evaluator(client, h)
    removed, removed_ver = _create_clean_evaluator(client, h)
    client.post(
        f"/agents/{agent_id}/evaluators",
        json={"evaluator_ids": [kept, removed]},
        headers=h,
    )
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    run = _insert_run(
        _org_of(agent_id),
        trace["uuid"],
        status="completed",
        created_at=_at(20),
        completed_at=_at(21),
        agent_id=agent_id,
    )
    _insert_score(run, evaluator_uuid=kept, evaluator_version_id=kept_ver, value=1)
    _insert_score(run, evaluator_uuid=removed, evaluator_version_id=removed_ver, value=0)

    def listed(**params):
        return client.get(
            "/traces",
            headers=h,
            params={"agent_id": agent_id, "include_score_averages": True, **params},
        ).json()

    def shown():
        body = listed()
        return (
            {a["evaluator_uuid"] for a in body["score_averages"]},
            {
                r["evaluator_uuid"]
                for r in next(i for i in body["items"] if i["uuid"] == trace["uuid"])[
                    "results"
                ]
            },
            {
                r["evaluator_uuid"]
                for r in client.get(f"/traces/{trace['uuid']}/scores", headers=h).json()[
                    "runs"
                ][0]["results"]
            },
        )

    assert shown() == ({kept, removed},) * 3
    assert listed(score=f"{removed}:failed")["total"] == 1

    other = _post_trace(client, h, _payload(agent_id, _mid()))
    other_run = _insert_run(
        _org_of(agent_id),
        other["uuid"],
        status="completed",
        created_at=_at(20),
        completed_at=_at(21),
        agent_id=agent_id,
    )
    _insert_score(other_run, evaluator_uuid=removed, evaluator_version_id=removed_ver, value=1)
    sorted_ids = [
        i["uuid"]
        for i in listed(sort_by_evaluator=removed, sort_order="asc")["items"]
    ]
    assert sorted_ids == [trace["uuid"], other["uuid"]]

    r = client.delete(f"/agents/{agent_id}/evaluators/{removed}", headers=h)
    assert r.status_code == 200, r.text

    # A trace keeps the scores it was given, whatever happens to the evaluator
    # afterwards: every read still shows them, filters and sorts on them.
    assert shown() == ({kept, removed},) * 3
    assert listed(score=f"{removed}:failed")["total"] == 1
    assert [
        i["uuid"]
        for i in listed(sort_by_evaluator=removed, sort_order="asc")["items"]
    ] == [trace["uuid"], other["uuid"]]


def test_deleting_an_agent_keeps_the_scores_on_its_traces(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    ev, ver = _create_clean_evaluator(client, h)
    trace = _scored_trace(
        client, h, agent_id, evaluator=ev, version=ver, value=1, output_type="binary"
    )

    assert client.delete(f"/agents/{agent_id}", headers=h).status_code == 200

    body = client.get(
        "/traces", headers=h, params={"include_score_averages": True}
    ).json()
    row = next(i for i in body["items"] if i["uuid"] == trace)
    assert [r["evaluator_uuid"] for r in row["results"]] == [ev]
    assert ev in {a["evaluator_uuid"] for a in body["score_averages"]}


def test_trace_routes_do_not_hold_up_other_requests():
    """A route written `async def` runs on the one worker that serves every
    request, so its database calls make every other request wait."""
    import inspect

    from routers.traces import router

    assert [
        route.path
        for route in router.routes
        if inspect.iscoroutinefunction(route.endpoint)
    ] == []


@pytest.mark.parametrize(
    "path, extra",
    [
        ("/traces/bulk-delete", {}),
        ("/traces/convert-to-tests", {"type": "tool_call"}),
    ],
)
def test_select_all_refuses_an_empty_agent_id(client, path, extra):
    """An empty id used to mean no agent filter, so it acted on the whole workspace."""
    h, agent_id = _signup_with_agent(client)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = client.post(
        path, json={"select_all": True, "agent_id": "", **extra}, headers=h
    )

    assert res.status_code == 422
    assert client.get(f"/traces/{trace['uuid']}", headers=h).status_code == 200


def test_the_published_list_parameters_keep_their_order():
    from main import _build_public_openapi

    parameters = _build_public_openapi()["paths"]["/traces"]["get"]["parameters"]
    assert [p["name"] for p in parameters if p["in"] == "query"] == [
        "agent_id",
        "conversation_id",
        "q",
        "output_type",
        "labels",
        "score",
        "created_after",
        "created_before",
        "source",
        "feedback",
        "sort_by_evaluator",
        "sort_order",
        "include_content",
        "include_score_averages",
        "limit",
        "offset",
    ]


# For each filter: what the matching trace carries, what the other one carries,
# and the filter that tells them apart.
_CORRECT = {"is_correct": True}
_INCORRECT = {"is_correct": False, "comment": "Wrong date"}

_ONE_FILTER_CASES = {
    "q": ({"metadata": [{"key": "tag", "value": "needle"}]}, {}, {"q": "needle"}),
    "output_type": (
        {"output": {"tool_calls": [{"tool": "get_schedule", "arguments": {}}]}},
        {},
        {"output_type": "tool_call"},
    ),
    "labels": ({"labels": ["vip"]}, {"labels": ["other"]}, {"labels": ["vip"]}),
    "conversation_id": (
        {"conversation_id": "conv-a"},
        {"conversation_id": "conv-b"},
        {"conversation_id": "conv-a"},
    ),
    "created_after": (
        {"created_at": "2026-02-01 00:00:00"},
        {"created_at": "2026-01-01 00:00:00"},
        {"created_after": "2026-01-15T00:00:00Z"},
    ),
    "created_before": (
        {"created_at": "2026-01-01 00:00:00"},
        {"created_at": "2026-02-01 00:00:00"},
        {"created_before": "2026-01-15T00:00:00Z"},
    ),
    "source=chat": ({"source": "chat"}, {}, {"source": "chat"}),
    "source=api": ({}, {"source": "chat"}, {"source": "api"}),
    "source=api reads null as api": ({"source": None}, {"source": "chat"}, {"source": "api"}),
    "feedback=correct": ({"feedback": _CORRECT}, {"feedback": _INCORRECT}, {"feedback": "correct"}),
    "feedback=wrong": ({"feedback": _INCORRECT}, {"feedback": _CORRECT}, {"feedback": "wrong"}),
    "feedback=any": ({"feedback": _INCORRECT}, {}, {"feedback": "any"}),
}

# Columns no request can set, written straight to the row.
_ROW_ONLY_FIELDS = ("created_at", "source")


def _matching_and_other_trace(client, h, agent_id, filter_name):
    """Post a trace the filter keeps and one it leaves out."""
    matching, other, query = _ONE_FILTER_CASES[filter_name]
    traces = []
    for conversation_id, fields in (("conv-a", matching), ("conv-b", other)):
        fields = dict(fields)
        columns = {k: fields.pop(k) for k in _ROW_ONLY_FIELDS if k in fields}
        message_id = _mid()
        if filter_name != "conversation_id":
            fields.setdefault("conversation_id", conversation_id)
        trace = _post_trace(client, h, _payload(agent_id, message_id, **fields))
        _set_trace_columns(trace["uuid"], **columns)
        traces.append({**trace, "message_id": message_id})
    return traces[0], traces[1], query


@pytest.mark.parametrize("filter_name", _ONE_FILTER_CASES)
def test_bulk_delete_select_all_spares_a_trace_outside_one_filter(client, filter_name):
    h, agent_id = _signup_with_agent(client)
    matching, other, query = _matching_and_other_trace(client, h, agent_id, filter_name)

    res = client.post(
        "/traces/bulk-delete",
        json={"select_all": True, "agent_id": agent_id, **query},
        headers=h,
    )

    assert res.status_code == 200, res.text
    assert res.json() == {"deleted": 1}
    assert client.get(f"/traces/{matching['uuid']}", headers=h).status_code == 404
    assert client.get(f"/traces/{other['uuid']}", headers=h).status_code == 200


@pytest.mark.parametrize("filter_name", _ONE_FILTER_CASES)
def test_convert_select_all_skips_a_trace_outside_one_filter(client, filter_name):
    h, agent_id = _signup_with_agent(client)
    matching, _other, query = _matching_and_other_trace(
        client, h, agent_id, filter_name
    )

    res = _convert(
        client, h, select_all=True, agent_id=agent_id, type="tool_call", **query
    )

    assert res.status_code == 200, res.text
    assert _test_names(client, h) == [matching["message_id"]]


@pytest.mark.parametrize(
    "filter_name",
    ["q", "output_type", "labels", "source=chat", "feedback=wrong"],
)
def test_score_averages_leave_out_a_trace_outside_one_filter(client, filter_name):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    matching, other, query = _matching_and_other_trace(client, h, agent_id, filter_name)
    for trace, value in ((matching, 1), (other, 0)):
        run = _insert_run(_org_of(agent_id), trace["uuid"], status="completed",
                          completed_at=_at(9), agent_id=agent_id)
        _insert_score(run, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=value)

    got = _averages(client, h, **query)[_EVAL_A]

    assert got["traces_scored"] == 1
    assert got["average"] == 1


def _conversation_ids(client, h, **params):
    res = client.get("/traces/conversations", params=params, headers=h)
    assert res.status_code == 200, res.text
    return [c["conversation_id"] for c in res.json()["items"]]


@pytest.mark.parametrize("filter_name", ["q", "output_type"])
def test_conversations_leave_out_one_outside_one_filter(client, filter_name):
    h, agent_id = _signup_with_agent(client)
    matching, other, query = _ONE_FILTER_CASES[filter_name]
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-a", **matching))
    _post_trace(client, h, _payload(agent_id, _mid(), "conv-b", **other))

    assert _conversation_ids(client, h, **query) == ["conv-a"]


@pytest.mark.parametrize(
    "filter_name", ["source=chat", "source=api", "feedback=wrong", "feedback=any"]
)
def test_conversations_leave_out_one_outside_a_chat_filter(client, filter_name):
    h, agent_id = _signup_with_agent(client)
    _, _, query = _matching_and_other_trace(client, h, agent_id, filter_name)

    assert _conversation_ids(client, h, **query) == ["conv-a"]


@pytest.mark.parametrize("filter_name", ["source=chat", "feedback=correct"])
def test_list_leaves_out_a_trace_outside_a_chat_filter(client, filter_name):
    h, agent_id = _signup_with_agent(client)
    matching, _, query = _matching_and_other_trace(client, h, agent_id, filter_name)

    body = client.get("/traces", params=query, headers=h).json()
    assert body["total"] == 1
    assert [t["uuid"] for t in body["items"]] == [matching["uuid"]]


def test_conversations_leave_out_one_outside_the_score_filter(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    for conversation_id, value in (("conv-a", 1), ("conv-b", 0)):
        trace = _post_trace(client, h, _payload(agent_id, _mid(), conversation_id))
        run = _insert_run(_org_of(agent_id), trace["uuid"], status="completed",
                          completed_at=_at(9), agent_id=agent_id)
        _insert_score(run, evaluator_uuid=_EVAL_A, evaluator_version_id=_VER_A, value=value)

    assert _conversation_ids(client, h, score=f"{_EVAL_A}:passed") == ["conv-a"]


_ALL_FILTERS = {
    "agent_id": "agent-1",
    "conversation_id": "conv-a",
    "q": "needle",
    "output_type": "tool_call",
    "labels": ["vip", "prod"],
    "score": ["ev-a:passed", "ev-b:>=4"],
    "created_after": "2026-01-15T05:30:00+05:30",
    "created_before": "2026-02-01T00:00:00Z",
    "source": "chat",
    "feedback": "any",
}


@pytest.mark.parametrize(
    "db_function, path, extra",
    [
        ("soft_delete_traces_matching", "/traces/bulk-delete", {}),
        ("list_traces", "/traces/convert-to-tests", {"type": "tool_call"}),
    ],
)
def test_a_body_with_every_filter_reaches_trace_filters_intact(
    client, monkeypatch, db_function, path, extra
):
    from routers import traces as traces_mod

    h = _signup(client)
    seen = {}

    def capture(org_uuid, **kwargs):
        seen.update(kwargs)
        return ([], 0) if db_function == "list_traces" else 0

    monkeypatch.setattr(traces_mod, db_function, capture)
    client.post(
        path, json={"select_all": True, **_ALL_FILTERS, **extra}, headers=h
    )

    assert seen["filters"] == db.TraceFilters(
        agent_id="agent-1",
        conversation_id="conv-a",
        q="needle",
        output_type="tool_call",
        labels=["vip", "prod"],
        scores=[("ev-a", "passed", None), ("ev-b", ">=", 4.0)],
        source="chat",
        feedback="any",
        created_after="2026-01-15 00:00:00",
        created_before="2026-02-01 00:00:00",
    )


@pytest.mark.parametrize("value", ["none", "incorrect"])
def test_feedback_filter_refuses_values_it_does_not_take(client, value):
    h, agent_id = _signup_with_agent(client)
    res = client.get("/traces", params={"agent_id": agent_id, "feedback": value}, headers=h)
    assert res.status_code == 422


# ---------------------------------------------------------------------------
# Score one trace again
# ---------------------------------------------------------------------------


def _skip_open_runs(trace_uuid: str, error: str = "no_tool_call_evaluator"):
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE trace_eval_runs SET status = 'skipped', error = ?, "
            "completed_at = updated_at WHERE trace_uuid = ? "
            "AND status IN ('pending', 'processing')",
            (error, trace_uuid),
        )
        conn.commit()


def test_score_trace_queues_a_claimable_run_and_wakes_the_worker(client, monkeypatch):
    import trace_scoring_nudge

    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    _skip_open_runs(trace["uuid"])
    woken = []
    monkeypatch.setattr(trace_scoring_nudge, "set", lambda: woken.append(True))

    res = client.post(f"/traces/{trace['uuid']}/score", headers=h)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "pending"
    new = [r for r in _runs_for_trace(trace["uuid"]) if r["uuid"] == body["run_uuid"]]
    assert len(new) == 1
    assert new[0]["status"] == "pending"
    assert new[0]["agent_id"] == agent_id
    assert new[0]["available_at"] <= ts.utc_now()
    assert woken == [True]
    runs = client.get(f"/traces/{trace['uuid']}/scores", headers=h).json()["runs"]
    assert [r["status"] for r in runs] == ["pending", "skipped"]


def test_score_trace_refuses_while_a_run_is_open(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = client.post(f"/traces/{trace['uuid']}/score", headers=h)
    assert res.status_code == 409
    assert res.json()["detail"] == "This trace is already being scored"
    assert len(_runs_for_trace(trace["uuid"])) == 1


def test_score_trace_retries_a_trace_whose_scoring_failed(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    _skip_open_runs(trace["uuid"])
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE trace_eval_runs SET status = 'failed' WHERE trace_uuid = ?",
            (trace["uuid"],),
        )
        conn.commit()

    res = client.post(f"/traces/{trace['uuid']}/score", headers=h)
    assert res.status_code == 200, res.text
    assert [r["status"] for r in _runs_for_trace(trace["uuid"])].count("pending") == 1

    # The worker takes the new run and leaves the old failed one alone. Open
    # runs left by earlier tests would otherwise be claimed first.
    with db.get_db_connection() as conn:
        conn.execute(
            "DELETE FROM trace_eval_runs WHERE trace_uuid != ? "
            "AND status IN ('pending', 'processing')",
            (trace["uuid"],),
        )
        conn.commit()
    claimed = db.claim_trace_eval_runs(
        now=ts.utc_now(),
        lease_seconds=ts.CLAIM_LEASE_SECONDS,
        default_batch_size=20,
        default_max_batches_per_org=1,
    )
    assert [run["uuid"] for run in claimed] == [res.json()["run_uuid"]]
    assert sorted(r["status"] for r in _runs_for_trace(trace["uuid"])) == ["failed", "processing"]


def test_score_trace_refuses_a_trace_that_was_scored(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE trace_eval_runs SET status = 'completed' WHERE trace_uuid = ?",
            (trace["uuid"],),
        )
        conn.commit()

    res = client.post(f"/traces/{trace['uuid']}/score", headers=h)
    assert res.status_code == 409
    assert res.json()["detail"] == (
        "Only a trace that was skipped or failed, or that has an evaluator set up "
        "since it was scored, can be scored again"
    )
    assert len(_runs_for_trace(trace["uuid"])) == 1

    _disable_auto_score(client, h, agent_id)
    never_scored = _post_trace(client, h, _payload(agent_id, _mid()))
    _set_trace_scoring(client, h, agent_id, True)
    assert client.post(f"/traces/{never_scored['uuid']}/score", headers=h).status_code == 409
    assert _runs_for_trace(never_scored["uuid"]) == []


def test_score_trace_refuses_when_scoring_is_off(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))

    res = client.post(f"/traces/{trace['uuid']}/score", headers=h)
    assert res.status_code == 400
    assert res.json()["detail"] == "Trace scoring is turned off for this agent"
    assert _runs_for_trace(trace["uuid"]) == []


def test_score_trace_refuses_past_the_scored_traces_limit(client, monkeypatch):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _post_trace(client, h, _payload(agent_id, _mid()))
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    _skip_open_runs(trace["uuid"])
    _cap(monkeypatch, max_scored_traces=1)

    res = client.post(f"/traces/{trace['uuid']}/score", headers=h)
    assert res.status_code == 429
    assert res.json()["detail"] == "This workspace has reached its limit of scored traces"
    assert len(_runs_for_trace(trace["uuid"])) == 1

    _cap(monkeypatch, max_scored_traces=None)
    assert client.post(f"/traces/{trace['uuid']}/score", headers=h).status_code == 200


def test_score_trace_unknown_or_other_workspace_writes_nothing(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    _skip_open_runs(trace["uuid"])

    assert client.post(f"/traces/{uuid.uuid4()}/score", headers=h).status_code == 404
    other = _signup(client)
    assert client.post(f"/traces/{trace['uuid']}/score", headers=other).status_code in (403, 404)
    assert len(_runs_for_trace(trace["uuid"])) == 1


def test_score_trace_is_jwt_only(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))
    _skip_open_runs(trace["uuid"])
    res = client.post(f"/traces/{trace['uuid']}/score", headers=_api_key_headers(client, h))
    assert res.status_code in (401, 403)
    assert len(_runs_for_trace(trace["uuid"])) == 1




def _mapped_evaluator(client, h, agent_uuid, mapping):
    """An evaluator linked to the agent with each of `mapping`'s variables chosen."""
    ev_uuid = _unmapped_evaluator(client, h, agent_uuid, list(mapping))
    _map_variables(client, h, agent_uuid, ev_uuid, mapping)
    return ev_uuid


def _unmapped_evaluator(client, h, agent_uuid, variables):
    """An evaluator linked to the agent with no trace part chosen for its variables."""
    prompt = " ".join(f"{{{{{name}}}}}" for name in variables)
    resp = client.post(
        "/evaluators",
        json={
            "name": f"ev-{uuid.uuid4().hex[:6]}",
            "evaluator_type": "llm",
            "output_type": "binary",
            "version": {
                "judge_model": "openai/gpt-4.1",
                "system_prompt": prompt,
                "variables": [{"name": name} for name in variables],
            },
        },
        headers=h,
    )
    assert resp.status_code == 200, resp.text
    ev_uuid = resp.json()["uuid"]
    r = client.post(
        f"/agents/{agent_uuid}/evaluators",
        json={"evaluator_ids": [ev_uuid]},
        headers=h,
    )
    assert r.status_code == 200, r.text
    return ev_uuid


def _map_variables(client, h, agent_uuid, ev_uuid, mapping):
    r = client.put(
        f"/agents/{agent_uuid}/evaluators/{ev_uuid}/trace-variables",
        json={"trace_variables": mapping},
        headers=h,
    )
    assert r.status_code == 200, r.text


def _judge_passing(*evaluator_uuids):
    """A judge call that answers for exactly these evaluators, on every run sent."""

    def invoke(config, dataset, **kwargs):
        return ts.EvalOnlyCliResult(
            returncode=0,
            timed_out=False,
            results=[
                {
                    "test_case_id": item["test_case"]["id"],
                    "metrics": {
                        "judge_results": {
                            ev: {"evaluator_id": ev, "match": True, "reasoning": "ok"}
                            for ev in evaluator_uuids
                        }
                    },
                }
                for item in dataset
            ]
        )

    return invoke


def _judge_down(config, dataset, **kwargs):
    return ts.EvalOnlyCliResult(returncode=1, timed_out=False, results=[], error="judge down")


def _score_trace(trace_uuid, invoke, attempts=1):
    """Hand the trace's open run to the scoring engine as attempt `attempts`,
    the way the claim does."""
    run = dict(_runs_for_trace(trace_uuid)[0])
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE trace_eval_runs SET status = 'processing', attempts = ?, "
            "missing_values = NULL, unconfigured_evaluators = NULL WHERE uuid = ?",
            (attempts, run["uuid"]),
        )
        conn.commit()
    ts.process_claimed_runs([{**run, "attempts": attempts}], invoke=invoke)
    return db.get_trace_eval_run(run["uuid"])


def _scores_run(client, h, trace_uuid):
    r = client.get(f"/traces/{trace_uuid}/scores", headers=h)
    assert r.status_code == 200, r.text
    return r.json()["runs"][0]


def _ev_name(client, h, ev_uuid):
    return client.get(f"/evaluators/{ev_uuid}", headers=h).json()["name"]


def test_run_completing_with_an_evaluator_left_out_records_it(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]

    assert _score_trace(trace, _judge_passing(clean))["status"] == "completed"

    run = _scores_run(client, h, trace)
    assert [result["evaluator_uuid"] for result in run["results"]] == [clean]
    assert run["missing_values"] == [
        {
            "evaluator_uuid": mapped,
            "name": _ev_name(client, h, mapped),
            "variable": "nurse",
            "source": "metadata.expert",
        }
    ]


def test_run_skipped_for_missing_values_records_every_evaluator(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _unlink_all_evaluators(client, h, agent_id)
    first = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    second = _mapped_evaluator(client, h, agent_id, {"doctor": "metadata.doctor"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]

    settled = _score_trace(trace, _judge_passing())

    assert (settled["status"], settled["error"]) == ("skipped", "missing_trace_values")
    assert {
        (entry["evaluator_uuid"], entry["variable"], entry["source"])
        for entry in _scores_run(client, h, trace)["missing_values"]
    } == {(first, "nurse", "metadata.expert"), (second, "doctor", "metadata.doctor")}


def test_an_evaluator_with_two_missing_variables_gets_two_entries(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(
        client,
        h,
        agent_id,
        {"nurse": "metadata.expert", "doctor": "metadata.doctor", "reply": "output.response"},
    )
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]

    _score_trace(trace, _judge_passing(clean))

    assert [
        (entry["evaluator_uuid"], entry["variable"], entry["source"])
        for entry in _scores_run(client, h, trace)["missing_values"]
    ] == [
        (mapped, "nurse", "metadata.expert"),
        (mapped, "doctor", "metadata.doctor"),
    ]


def test_a_retried_run_replaces_what_it_recorded(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]

    assert _score_trace(trace, _judge_down)["status"] == "pending"
    assert len(_scores_run(client, h, trace)["missing_values"]) == 1

    assert _score_trace(trace, _judge_down, attempts=2)["status"] == "pending"
    assert len(_scores_run(client, h, trace)["missing_values"]) == 1

    _map_variables(client, h, agent_id, mapped, {"nurse": "metadata.doctor"})
    _score_trace(trace, _judge_down, attempts=3)
    assert [
        entry["source"] for entry in _scores_run(client, h, trace)["missing_values"]
    ] == ["metadata.doctor"]

    _map_variables(client, h, agent_id, mapped, {"nurse": "output.response"})
    settled = _score_trace(trace, _judge_passing(clean, mapped), attempts=4)
    assert settled["status"] == "completed"
    assert _scores_run(client, h, trace)["missing_values"] == []


def _values_by_evaluator(run):
    return {r["evaluator_uuid"]: r["variable_values"] for r in run["results"]}


def test_a_score_keeps_the_values_its_evaluator_was_given(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "output.response"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    assert _score_trace(trace, _judge_passing(clean, mapped))["status"] == "completed"
    expected = {
        clean: None,
        mapped: {"nurse": "Aapki beti ka agla vaccination 14 weeks pe hai."},
    }

    assert _values_by_evaluator(_scores_run(client, h, trace)) == expected
    [row] = client.get(f"/traces?agent_id={agent_id}", headers=h).json()["items"]
    assert _values_by_evaluator(row) == expected

    _map_variables(client, h, agent_id, mapped, {"nurse": "conversation_id"})
    assert _values_by_evaluator(_scores_run(client, h, trace)) == expected


def test_a_score_uses_a_fixed_value(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "fixed:Week 14"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    assert _score_trace(trace, _judge_passing(clean, mapped))["status"] == "completed"
    assert _values_by_evaluator(_scores_run(client, h, trace)) == {
        clean: None,
        mapped: {"nurse": "Week 14"},
    }


def test_a_rescore_copies_the_values_of_the_scores_it_keeps(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _unlink_all_evaluators(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "conversation_id"})
    unmapped = _unmapped_evaluator(client, h, agent_id, ["doctor"])
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    assert _score_trace(trace, _judge_passing(mapped))["status"] == "completed"
    _map_variables(client, h, agent_id, unmapped, {"doctor": "message_id"})
    _map_variables(client, h, agent_id, mapped, {"nurse": "output.response"})

    assert client.post(f"/traces/{trace}/score", headers=h).status_code == 200
    _score_open_run(trace, _judge_passing(unmapped))

    values = _values_by_evaluator(_scores_run(client, h, trace))
    assert values[mapped] == {"nurse": "conv-1"}
    assert set(values[unmapped]) == {"doctor"}


def test_a_run_that_has_moved_on_is_not_written_by_a_stale_worker(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    run_uuid = _runs_for_trace(trace)[0]["uuid"]
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE trace_eval_runs SET status = 'processing', attempts = 2 WHERE uuid = ?",
            (run_uuid,),
        )
        conn.commit()

    entry = {"evaluator_uuid": "x", "variable": "y", "source": "input"}
    db.set_trace_eval_run_missing_values(run_uuid, [entry], ["x"], attempts=1)
    stale = db.get_trace_eval_run(run_uuid)
    assert (stale["missing_values"], stale["unconfigured_evaluators"]) == (None, None)


def test_a_failed_record_does_not_stop_the_run_settling(client, monkeypatch):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]

    def boom(*args, **kwargs):
        raise RuntimeError("busy")

    monkeypatch.setattr(db, "set_trace_eval_run_missing_values", boom)
    assert _score_trace(trace, _judge_passing(clean))["status"] == "completed"
    assert _scores_run(client, h, trace)["missing_values"] == []


def test_a_fully_filled_run_records_nothing(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"model": "metadata.gen_ai.request.model"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]

    assert _score_trace(trace, _judge_passing(clean, mapped))["status"] == "completed"
    assert _scores_run(client, h, trace)["missing_values"] == []


def test_a_tool_call_turn_with_no_tool_call_evaluator_records_nothing(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            output={"tool_calls": [{"tool": "get_schedule", "arguments": {}}]},
        ),
    )["uuid"]

    settled = _score_trace(trace, _judge_passing())

    assert (settled["status"], settled["error"]) == ("skipped", "no_tool_call_evaluator")
    assert settled["missing_values"] is None
    assert _scores_run(client, h, trace)["missing_values"] == []


def test_an_unlinked_evaluators_missing_value_stays_on_the_trace(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _score_trace(trace, _judge_passing(clean))

    r = client.delete(f"/agents/{agent_id}/evaluators/{mapped}", headers=h)
    assert r.status_code == 200, r.text
    assert [
        entry["evaluator_uuid"] for entry in _scores_run(client, h, trace)["missing_values"]
    ] == [mapped]


def test_a_missing_value_shows_the_evaluators_current_name(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _score_trace(trace, _judge_passing(clean))

    new_name = f"renamed-{uuid.uuid4().hex[:6]}"
    r = client.put(f"/evaluators/{mapped}", json={"name": new_name}, headers=h)
    assert r.status_code == 200, r.text
    assert _scores_run(client, h, trace)["missing_values"][0]["name"] == new_name


def test_a_missing_value_keeps_a_deleted_evaluators_name(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    mapped = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    name = _ev_name(client, h, mapped)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _score_trace(trace, _judge_passing(clean))

    r = client.delete(f"/evaluators/{mapped}", headers=h)
    assert r.status_code == 200, r.text
    assert _scores_run(client, h, trace)["missing_values"][0]["name"] == name


def test_run_completing_with_an_unconfigured_evaluator_records_it(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    unmapped = _unmapped_evaluator(client, h, agent_id, ["nurse"])
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]

    assert _score_trace(trace, _judge_passing(clean))["status"] == "completed"

    run = _scores_run(client, h, trace)
    assert [result["evaluator_uuid"] for result in run["results"]] == [clean]
    assert run["unconfigured_evaluators"] == [
        {"evaluator_uuid": unmapped, "name": _ev_name(client, h, unmapped)}
    ]
    assert run["missing_values"] == []


def test_run_with_every_evaluator_unconfigured_is_skipped_and_records_them(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _unlink_all_evaluators(client, h, agent_id)
    unmapped = _unmapped_evaluator(client, h, agent_id, ["nurse"])
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]

    settled = _score_trace(trace, _judge_passing())

    assert (settled["status"], settled["error"]) == ("skipped", "no_usable_evaluators")
    assert [
        entry["evaluator_uuid"]
        for entry in _scores_run(client, h, trace)["unconfigured_evaluators"]
    ] == [unmapped]


def test_an_unconfigured_evaluator_is_recorded_only_on_the_traces_it_would_score(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _unmapped_evaluator(client, h, agent_id, ["nurse"])
    trace = _post_trace(
        client,
        h,
        _payload(
            agent_id,
            _mid(),
            output={"tool_calls": [{"tool": "get_schedule", "arguments": {}}]},
        ),
    )["uuid"]

    settled = _score_trace(trace, _judge_passing())

    assert settled["error"] == "no_tool_call_evaluator"
    assert _scores_run(client, h, trace)["unconfigured_evaluators"] == []


def test_configuring_an_evaluator_later_leaves_an_earlier_run_as_it_was(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    unmapped = _unmapped_evaluator(client, h, agent_id, ["nurse"])
    old_trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _score_trace(old_trace, _judge_passing(clean))

    _map_variables(client, h, agent_id, unmapped, {"nurse": "output.response"})
    new_trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _score_trace(new_trace, _judge_passing(clean, unmapped))

    assert [
        entry["evaluator_uuid"]
        for entry in _scores_run(client, h, old_trace)["unconfigured_evaluators"]
    ] == [unmapped]
    assert _scores_run(client, h, new_trace)["unconfigured_evaluators"] == []


def test_an_unconfigured_evaluator_shows_its_current_name_and_stays_once_unlinked(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    unmapped = _unmapped_evaluator(client, h, agent_id, ["nurse"])
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _score_trace(trace, _judge_passing(clean))

    new_name = f"renamed-{uuid.uuid4().hex[:6]}"
    r = client.put(f"/evaluators/{unmapped}", json={"name": new_name}, headers=h)
    assert r.status_code == 200, r.text
    assert _scores_run(client, h, trace)["unconfigured_evaluators"][0]["name"] == new_name

    r = client.delete(f"/agents/{agent_id}/evaluators/{unmapped}", headers=h)
    assert r.status_code == 200, r.text
    assert [
        entry["evaluator_uuid"]
        for entry in _scores_run(client, h, trace)["unconfigured_evaluators"]
    ] == [unmapped]


def test_missing_values_stay_off_the_trace_list(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _score_trace(trace, _judge_passing(clean))

    assert "missing_values" not in _list_item(client, h, trace)


# Scoring again with only the evaluators set up since the last run


def _scored_with_one_unconfigured(client, h, agent_id):
    """A trace whose completed run scored `clean` and recorded `unmapped` as unconfigured."""
    clean, _ = _enable_auto_score(client, h, agent_id)
    unmapped = _unmapped_evaluator(client, h, agent_id, ["nurse"])
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    assert _score_trace(trace, _judge_passing(clean))["status"] == "completed"
    return trace, clean, unmapped


def _score_open_run(trace_uuid, invoke):
    run = next(
        dict(r) for r in _runs_for_trace(trace_uuid) if r["status"] == "pending"
    )
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE trace_eval_runs SET status = 'processing', attempts = 1 WHERE uuid = ?",
            (run["uuid"],),
        )
        conn.commit()
    ts.process_claimed_runs([{**run, "attempts": 1}], invoke=invoke)
    return db.get_trace_eval_run(run["uuid"])


def _recording(invoke, calls):
    def wrapped(config, dataset, **kwargs):
        calls.append((config, dataset))
        return invoke(config, dataset, **kwargs)

    return wrapped


def test_score_trace_refuses_a_completed_trace_with_nothing_newly_set_up(client):
    h, agent_id = _signup_with_agent(client)
    trace, _, _ = _scored_with_one_unconfigured(client, h, agent_id)

    res = client.post(f"/traces/{trace}/score", headers=h)
    assert res.status_code == 409
    assert len(_runs_for_trace(trace)) == 1


def test_score_trace_limits_a_completed_trace_to_the_evaluators_set_up_since(client):
    h, agent_id = _signup_with_agent(client)
    trace, clean, unmapped = _scored_with_one_unconfigured(client, h, agent_id)
    _map_variables(client, h, agent_id, unmapped, {"nurse": "output.response"})

    res = client.post(f"/traces/{trace}/score", headers=h)
    assert res.status_code == 200, res.text
    new_uuid = res.json()["run_uuid"]
    new = db.get_trace_eval_run(new_uuid)
    assert new["status"] == "pending"
    assert json.loads(new["only_evaluators"]) == [unmapped]
    with db.get_db_connection() as conn:
        copied = conn.execute(
            "SELECT evaluator_uuid, value, reasoning FROM trace_eval_scores WHERE run_uuid = ?",
            (new_uuid,),
        ).fetchall()
    assert [tuple(row) for row in copied] == [(clean, 1, "ok")]

    runs = client.get(f"/traces/{trace}/scores", headers=h).json()["runs"]
    assert runs[0]["newly_scored_evaluators"] == [
        {"evaluator_uuid": unmapped, "name": _ev_name(client, h, unmapped)}
    ]
    assert runs[1]["newly_scored_evaluators"] == []

    calls = []
    settled = _score_open_run(trace, _recording(_judge_passing(unmapped), calls))
    assert settled["status"] == "completed"
    [(config, _)] = calls
    assert [ev["id"] for ev in config["evaluators"]] == [unmapped]
    run = _scores_run(client, h, trace)
    assert sorted(r["evaluator_uuid"] for r in run["results"]) == sorted([clean, unmapped])
    assert run["unconfigured_evaluators"] == []
    assert sorted(
        r["evaluator_uuid"] for r in _list_item(client, h, trace)["results"]
    ) == sorted([clean, unmapped])


def test_scoring_only_newly_configured_evaluators_with_no_value_completes_on_the_copied_scores(client):
    h, agent_id = _signup_with_agent(client)
    trace, clean, unmapped = _scored_with_one_unconfigured(client, h, agent_id)
    _map_variables(client, h, agent_id, unmapped, {"nurse": "metadata.expert"})
    assert client.post(f"/traces/{trace}/score", headers=h).status_code == 200

    calls = []
    settled = _score_open_run(trace, _recording(_judge_passing(unmapped), calls))

    assert (settled["status"], settled["error"]) == ("completed", None)
    assert calls == []
    run = _scores_run(client, h, trace)
    assert [r["evaluator_uuid"] for r in run["results"]] == [clean]
    assert run["missing_values"] == [
        {
            "evaluator_uuid": unmapped,
            "name": _ev_name(client, h, unmapped),
            "variable": "nurse",
            "source": "metadata.expert",
        }
    ]
    assert run["unconfigured_evaluators"] == []


def test_scoring_only_newly_configured_evaluators_keeps_the_evaluators_still_not_set_up(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    first = _unmapped_evaluator(client, h, agent_id, ["nurse"])
    second = _unmapped_evaluator(client, h, agent_id, ["doctor"])
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _score_trace(trace, _judge_passing(clean))
    _map_variables(client, h, agent_id, first, {"nurse": "output.response"})
    assert client.post(f"/traces/{trace}/score", headers=h).status_code == 200

    settled = _score_open_run(trace, _judge_passing(first))

    assert settled["status"] == "completed"
    run = _scores_run(client, h, trace)
    assert [e["evaluator_uuid"] for e in run["newly_scored_evaluators"]] == [first]
    assert [e["evaluator_uuid"] for e in run["unconfigured_evaluators"]] == [second]


def test_newly_eligible_evaluators_is_empty_for_an_unknown_agent():
    assert db._newly_eligible_evaluators(str(uuid.uuid4()), ["x"]) == []


def test_scoring_only_newly_configured_evaluators_that_cannot_settle_is_handed_back(client, monkeypatch):
    h, agent_id = _signup_with_agent(client)
    trace, _, unmapped = _scored_with_one_unconfigured(client, h, agent_id)
    _map_variables(client, h, agent_id, unmapped, {"nurse": "metadata.expert"})
    assert client.post(f"/traces/{trace}/score", headers=h).status_code == 200

    def boom(*args, **kwargs):
        raise RuntimeError("busy")

    monkeypatch.setattr(db, "settle_trace_eval_run_completed", boom)
    settled = _score_open_run(trace, _judge_passing(unmapped))

    assert (settled["status"], settled["error"]) == ("pending", "busy")


# ---------------------------------------------------------------------------
# A new feedback comment scores the trace again with the evaluators reading it
# ---------------------------------------------------------------------------


def _scored_trace_with_comment_evaluator(client, h, agent_id):
    """A trace whose completed run scored `clean`, with `why` reading the comment."""
    clean, _ = _enable_auto_score(client, h, agent_id)
    why = _mapped_evaluator(client, h, agent_id, {"why": "feedback.comment"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    assert _score_trace(trace, _judge_passing(clean))["status"] == "completed"
    return trace, clean, why


def _put_feedback(client, h, trace, **body):
    r = client.put(f"/traces/{trace}/feedback", json=body, headers=h)
    assert r.status_code == 200, r.text


def test_new_feedback_comment_scores_again_with_only_the_evaluators_reading_it(client):
    h, agent_id = _signup_with_agent(client)
    trace, _, why = _scored_trace_with_comment_evaluator(client, h, agent_id)

    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")

    pending = [r for r in _runs_for_trace(trace) if r["status"] == "pending"]
    assert len(pending) == 1
    assert json.loads(pending[0]["only_evaluators"]) == [why]


def test_scoring_again_for_a_comment_keeps_the_other_missing_values(client):
    h, agent_id = _signup_with_agent(client)
    clean, _ = _enable_auto_score(client, h, agent_id)
    why = _mapped_evaluator(client, h, agent_id, {"why": "feedback.comment"})
    nurse = _mapped_evaluator(client, h, agent_id, {"nurse": "metadata.expert"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    assert _score_trace(trace, _judge_passing(clean))["status"] == "completed"

    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")
    assert _score_open_run(trace, _judge_passing(why))["status"] == "completed"

    assert [
        (entry["evaluator_uuid"], entry["variable"])
        for entry in _scores_run(client, h, trace)["missing_values"]
    ] == [(nurse, "nurse")]


def test_feedback_comment_with_no_evaluator_reading_it_scores_nothing(client):
    h, agent_id = _signup_with_agent(client)
    trace, _, _ = _scored_with_one_unconfigured(client, h, agent_id)

    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")

    assert len(_runs_for_trace(trace)) == 1


def test_feedback_comment_read_by_an_evaluator_that_cannot_score_scores_nothing(client):
    h, agent_id = _signup_with_agent(client)
    trace, _, _ = _scored_with_one_unconfigured(client, h, agent_id)
    # It reads the comment, but judges a basic agent, not this one.
    r = client.post(
        "/evaluators",
        json={
            "name": f"ev-{uuid.uuid4().hex[:6]}",
            "evaluator_type": "llm-general",
            "output_type": "binary",
            "version": {
                "judge_model": "openai/gpt-4.1",
                "system_prompt": "{{why}}",
                "variables": [{"name": "why"}],
            },
        },
        headers=h,
    )
    assert r.status_code == 200, r.text
    other = r.json()["uuid"]
    r = client.post(
        f"/agents/{agent_id}/evaluators",
        json={"evaluator_ids": [other]},
        headers=h,
    )
    assert r.status_code == 200, r.text
    _map_variables(client, h, agent_id, other, {"why": "feedback.comment"})

    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")

    assert len(_runs_for_trace(trace)) == 1


def test_changed_or_cleared_feedback_comment_scores_nothing(client):
    h, agent_id = _signup_with_agent(client)
    trace, _, why = _scored_trace_with_comment_evaluator(client, h, agent_id)
    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")
    assert _score_open_run(trace, _judge_passing(why))["status"] == "completed"
    runs = len(_runs_for_trace(trace))

    _put_feedback(client, h, trace, is_correct=True, comment=" It should say 5 mg ")
    _put_feedback(client, h, trace, is_correct=False, comment="It should say 10 mg")
    _put_feedback(client, h, trace, is_correct=True, comment="")
    _put_feedback(client, h, trace, is_correct=None)

    assert len(_runs_for_trace(trace)) == runs


def test_feedback_comment_adds_no_run_while_one_is_open(client):
    h, agent_id = _signup_with_agent(client)
    trace, _, _ = _scored_trace_with_comment_evaluator(client, h, agent_id)
    _put_feedback(client, h, trace, is_correct=False, comment="first")

    _put_feedback(client, h, trace, is_correct=False, comment="second")

    assert [r["status"] for r in _runs_for_trace(trace)].count("pending") == 1


def test_feedback_is_saved_when_scoring_again_fails(client, monkeypatch):
    import routers.traces as traces_router

    h, agent_id = _signup_with_agent(client)
    trace, _, _ = _scored_trace_with_comment_evaluator(client, h, agent_id)

    def _boom(**kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(traces_router, "create_trace_rescore_run", _boom)
    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")

    feedback = client.get(f"/traces/{trace}", headers=h).json()["feedback"]
    assert feedback["comment"] == "It should say 5 mg"


def _pending_runs(trace_uuid):
    return [r for r in _runs_for_trace(trace_uuid) if r["status"] == "pending"]


def test_new_feedback_comment_scores_a_skipped_trace_again_in_full(client):
    h, agent_id = _signup_with_agent(client)
    _set_trace_scoring(client, h, agent_id, True)
    _unlink_all_evaluators(client, h, agent_id)
    why = _mapped_evaluator(client, h, agent_id, {"why": "feedback.comment"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    assert _score_trace(trace, _judge_passing(why))["status"] == "skipped"

    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")

    [run] = _pending_runs(trace)
    assert run["only_evaluators"] is None


def test_new_feedback_comment_scores_a_failed_trace_again_in_full(client):
    h, agent_id = _signup_with_agent(client)
    _enable_auto_score(client, h, agent_id)
    _mapped_evaluator(client, h, agent_id, {"why": "feedback.comment"})
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE trace_eval_runs SET status = 'failed', completed_at = updated_at "
            "WHERE trace_uuid = ?",
            (trace,),
        )
        conn.commit()

    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")

    [run] = _pending_runs(trace)
    assert run["only_evaluators"] is None


def test_new_feedback_comment_scores_nothing_on_a_trace_never_scored(client):
    h, agent_id = _signup_with_agent(client)
    _disable_auto_score(client, h, agent_id)
    trace = _post_trace(client, h, _payload(agent_id, _mid()))["uuid"]
    _enable_auto_score(client, h, agent_id)
    _mapped_evaluator(client, h, agent_id, {"why": "feedback.comment"})

    _put_feedback(client, h, trace, is_correct=False, comment="It should say 5 mg")

    assert _runs_for_trace(trace) == []
