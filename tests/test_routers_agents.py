"""Integration tests for /agents, focused on the name→UUID resolve endpoint."""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import db
from trace_scoring import IneligibleReason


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
            "first_name": "Res",
            "last_name": "Olve",
            "email": f"res-{suffix}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {"Authorization": f"Bearer {body['access_token']}"}


def _create_agent(client, h, name):
    return client.post(
        "/agents", json={"name": name, "type": "agent"}, headers=h
    ).json()


def _raw_key(client, h, name="ci"):
    return client.post("/api-keys", json={"name": name}, headers=h).json()["key"]


def test_resolve_agent_names_with_jwt(client):
    h = _signup(client)
    n1 = f"alpha-{uuid.uuid4().hex[:6]}"
    n2 = f"beta-{uuid.uuid4().hex[:6]}"
    a1 = _create_agent(client, h, n1)
    a2 = _create_agent(client, h, n2)
    missing = f"ghost-{uuid.uuid4().hex[:6]}"

    r = client.post(
        "/agents/resolve", json={"names": [n1, n2, missing]}, headers=h
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["resolved"] == {n1: a1["uuid"], n2: a2["uuid"]}
    assert body["not_found"] == [missing]


def test_resolve_agent_names_with_api_key(client):
    h = _signup(client)
    name = f"keyed-{uuid.uuid4().hex[:6]}"
    agent = _create_agent(client, h, name)
    raw = _raw_key(client, h)

    # X-API-Key header
    r1 = client.post(
        "/agents/resolve", json={"names": [name]}, headers={"X-API-Key": raw}
    )
    assert r1.status_code == 200, r1.text
    assert r1.json()["resolved"] == {name: agent["uuid"]}

    # Authorization: Bearer sk_…
    r2 = client.post(
        "/agents/resolve",
        json={"names": [name]},
        headers={"Authorization": f"Bearer {raw}"},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["resolved"] == {name: agent["uuid"]}


def test_resolve_dedupes_not_found(client):
    h = _signup(client)
    missing = f"none-{uuid.uuid4().hex[:6]}"
    r = client.post(
        "/agents/resolve", json={"names": [missing, missing]}, headers=h
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["resolved"] == {}
    assert body["not_found"] == [missing]


def test_resolve_is_org_scoped(client):
    """An agent in org A must not resolve for a caller in org B."""
    ha = _signup(client)
    name = f"private-{uuid.uuid4().hex[:6]}"
    _create_agent(client, ha, name)

    hb = _signup(client)
    r = client.post("/agents/resolve", json={"names": [name]}, headers=hb)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["resolved"] == {}
    assert body["not_found"] == [name]


def test_resolve_requires_auth(client):
    r = client.post("/agents/resolve", json={"names": ["whatever"]})
    assert r.status_code in (401, 403)

    bad = client.post(
        "/agents/resolve",
        json={"names": ["whatever"]},
        headers={"X-API-Key": "sk_not-a-real-key"},
    )
    assert bad.status_code == 401


def test_list_agents_with_api_key(client):
    """GET /agents accepts an sk_ API key and lists the caller's org agents."""
    h = _signup(client)
    n1 = f"list-a-{uuid.uuid4().hex[:6]}"
    n2 = f"list-b-{uuid.uuid4().hex[:6]}"
    a1 = _create_agent(client, h, n1)
    a2 = _create_agent(client, h, n2)
    raw = _raw_key(client, h)

    # X-API-Key header. Response is the paginated envelope: {items, total, ...}.
    r1 = client.get("/agents", headers={"X-API-Key": raw})
    assert r1.status_code == 200, r1.text
    uuids = {a["uuid"] for a in r1.json()["items"]}
    assert {a1["uuid"], a2["uuid"]} <= uuids

    # Authorization: Bearer sk_…
    r2 = client.get("/agents", headers={"Authorization": f"Bearer {raw}"})
    assert r2.status_code == 200, r2.text
    assert {a1["uuid"], a2["uuid"]} <= {a["uuid"] for a in r2.json()["items"]}


def test_list_agents_search_and_pagination(client):
    """GET /agents supports optional `?q=` name search and `?limit=&offset=`
    paging, returning the `{items, total, limit, offset}` envelope; `total` is
    the pre-slice count of the filtered set."""
    h = _signup(client)
    tag = uuid.uuid4().hex[:6]
    names = [f"zeta-{tag}", f"zebra-{tag}", f"other-{tag}"]
    created = {n: _create_agent(client, h, n)["uuid"] for n in names}

    # No params → all three present, echoed window is unbounded.
    r = client.get("/agents", headers=h)
    assert r.status_code == 200
    body = r.json()
    assert set(created.values()) <= {a["uuid"] for a in body["items"]}
    assert body["limit"] is None and body["offset"] == 0

    # q= narrows by case-insensitive substring; only the two "ze…" names match.
    r = client.get("/agents", params={"q": "ZE"}, headers=h)
    assert r.status_code == 200
    body = r.json()
    assert {a["name"] for a in body["items"]} == {f"zeta-{tag}", f"zebra-{tag}"}
    assert body["total"] == 2

    # limit slices the (searched) set; total is the pre-slice count.
    r = client.get("/agents", params={"q": "ze", "limit": 1, "offset": 0}, headers=h)
    b1 = r.json()
    assert len(b1["items"]) == 1 and b1["total"] == 2
    r2 = client.get("/agents", params={"q": "ze", "limit": 1, "offset": 1}, headers=h)
    b2 = r2.json()
    assert len(b2["items"]) == 1
    assert b1["items"][0]["uuid"] != b2["items"][0]["uuid"]


def test_list_agents_returns_trimmed_summary(client):
    """GET /agents returns a trimmed summary per agent, never the full config
    (which carries agent auth credentials in `agent_headers`)."""
    h = _signup(client)
    name = f"summary-{uuid.uuid4().hex[:6]}"
    agent = _create_agent(client, h, name)

    r = client.get("/agents", headers=h)
    assert r.status_code == 200, r.text
    item = next(a for a in r.json()["items"] if a["uuid"] == agent["uuid"])

    # Summary fields present.
    assert set(item.keys()) == {
        "uuid",
        "name",
        "type",
        "interaction_type",
        "created_at",
        "updated_at",
        "connection_verified",
        "has_default_inputs",
    }
    assert item["name"] == name
    assert item["type"] == "agent"
    assert _scoring_on(item) is True
    assert item["created_at"]
    assert item["updated_at"]

    # Full config / credentials are NOT shipped in the list.
    assert "config" not in item
    assert "system_prompt" not in item
    assert "agent_headers" not in item


def test_list_agents_derives_connection_verified(client):
    """connection_verified in the summary is derived from config.connection_verified:
    None when absent, and the stored bool once set."""
    h = _signup(client)

    # Agent with no verification flag → connection_verified is None.
    plain = _create_agent(client, h, f"cv-none-{uuid.uuid4().hex[:6]}")

    # Connection agent, then flip verification true / false via JWT PUT.
    conn = client.post(
        "/agents",
        json={
            "name": f"cv-conn-{uuid.uuid4().hex[:6]}",
            "type": "connection",
            "config": {"agent_url": "https://example.com/agent"},
        },
        headers=h,
    ).json()

    def _cv(agent_uuid):
        r = client.get("/agents", headers=h)
        assert r.status_code == 200, r.text
        return next(a for a in r.json()["items"] if a["uuid"] == agent_uuid)["connection_verified"]

    assert _cv(plain["uuid"]) is None

    client.put(
        f"/agents/{conn['uuid']}", json={"connection_verified": True}, headers=h
    )
    assert _cv(conn["uuid"]) is True

    client.put(
        f"/agents/{conn['uuid']}", json={"connection_verified": False}, headers=h
    )
    assert _cv(conn["uuid"]) is False


def test_list_agents_derives_has_default_inputs(client):
    """has_default_inputs is True only when config.default_inputs is a non-empty
    dict; absent or empty maps to False."""
    h = _signup(client)

    plain = _create_agent(client, h, f"di-none-{uuid.uuid4().hex[:6]}")

    empty = client.post(
        "/agents",
        json={
            "name": f"di-empty-{uuid.uuid4().hex[:6]}",
            "type": "connection",
            "config": {"agent_url": "https://example.com/a", "default_inputs": {}},
        },
        headers=h,
    ).json()

    withfields = client.post(
        "/agents",
        json={
            "name": f"di-set-{uuid.uuid4().hex[:6]}",
            "type": "connection",
            "config": {
                "agent_url": "https://example.com/a",
                "default_inputs": {"trimester": 2},
            },
        },
        headers=h,
    ).json()

    def _hdi(agent_uuid):
        r = client.get("/agents", headers=h)
        assert r.status_code == 200, r.text
        return next(
            a for a in r.json()["items"] if a["uuid"] == agent_uuid
        )["has_default_inputs"]

    assert _hdi(plain["uuid"]) is False
    assert _hdi(empty["uuid"]) is False
    assert _hdi(withfields["uuid"]) is True


def test_list_agents_is_org_scoped(client):
    """An API key for org A must not list agents from org B."""
    ha = _signup(client)
    name = f"scoped-{uuid.uuid4().hex[:6]}"
    a = _create_agent(client, ha, name)

    hb = _signup(client)
    raw_b = _raw_key(client, hb)
    r = client.get("/agents", headers={"X-API-Key": raw_b})
    assert r.status_code == 200, r.text
    assert a["uuid"] not in {x["uuid"] for x in r.json()["items"]}


def test_list_agents_requires_auth(client):
    r = client.get("/agents")
    assert r.status_code in (401, 403)

    bad = client.get("/agents", headers={"X-API-Key": "sk_not-a-real-key"})
    assert bad.status_code == 401


def test_create_agent_with_api_key(client):
    """POST /agents accepts an sk_ API key."""
    h = _signup(client)
    raw = _raw_key(client, h)
    name = f"key-create-{uuid.uuid4().hex[:6]}"
    r = client.post(
        "/agents", json={"name": name, "type": "agent"}, headers={"X-API-Key": raw}
    )
    assert r.status_code == 200, r.text
    assert r.json()["uuid"]


def test_get_agent_with_api_key(client):
    """GET /agents/{uuid} accepts an sk_ API key."""
    h = _signup(client)
    agent = _create_agent(client, h, f"key-get-{uuid.uuid4().hex[:6]}")
    raw = _raw_key(client, h)
    r = client.get(f"/agents/{agent['uuid']}", headers={"X-API-Key": raw})
    assert r.status_code == 200, r.text
    assert r.json()["uuid"] == agent["uuid"]


def test_update_agent_with_api_key(client):
    """PUT /agents/{uuid} accepts an sk_ API key."""
    h = _signup(client)
    agent = _create_agent(client, h, f"key-upd-{uuid.uuid4().hex[:6]}")
    raw = _raw_key(client, h)
    new_name = f"key-upd-new-{uuid.uuid4().hex[:6]}"
    r = client.put(
        f"/agents/{agent['uuid']}",
        json={"name": new_name},
        headers={"X-API-Key": raw},
    )
    assert r.status_code == 200, r.text
    assert r.json()["name"] == new_name


def test_create_agent_invalid_api_key(client):
    """POST /agents with a bogus key must 401."""
    r = client.post(
        "/agents",
        json={"name": f"bad-{uuid.uuid4().hex[:6]}", "type": "agent"},
        headers={"X-API-Key": "bad"},
    )
    assert r.status_code == 401


def test_get_agent_wrong_org_api_key(client):
    """A key from another org must not read an agent — 403, with no owning org named.

    A key is bound to one org, so there is no workspace for its holder to switch
    to; the response must not carry organization_uuid.
    """
    ha = _signup(client)
    agent = _create_agent(client, ha, f"other-org-{uuid.uuid4().hex[:6]}")

    hb = _signup(client)
    raw_b = _raw_key(client, hb)
    r = client.get(f"/agents/{agent['uuid']}", headers={"X-API-Key": raw_b})
    assert r.status_code == 403
    assert "organization_uuid" not in r.json()


def test_create_agent_with_api_key_cannot_self_attest_verification(client):
    """An API key must not be able to flip connection_verified=true on create.

    Only POST /agents/{uuid}/verify-connection (JWT-only) may set this, since
    it's the sole path that runs the SSRF guard (_validate_agent_url) before
    ever contacting agent_url. Letting an API key smuggle
    connection_verified=true through config would let it point Calibrate's
    job runner at an unvalidated, arbitrary URL.
    """
    h = _signup(client)
    raw = _raw_key(client, h)
    r = client.post(
        "/agents",
        json={
            "name": f"key-ssrf-create-{uuid.uuid4().hex[:6]}",
            "type": "connection",
            "config": {
                "agent_url": "https://example.com/x",
                "connection_verified": True,
            },
        },
        headers={"X-API-Key": raw},
    )
    assert r.status_code == 200, r.text
    agent = client.get(f"/agents/{r.json()['uuid']}", headers={"X-API-Key": raw}).json()
    assert agent["config"].get("connection_verified") is not True


def test_update_agent_with_api_key_cannot_self_attest_verification(client):
    """An API key must not be able to flip connection_verified=true via PUT,
    whether through the dedicated field or smuggled inside `config`."""
    h = _signup(client)
    raw = _raw_key(client, h)
    agent = client.post(
        "/agents",
        json={
            "name": f"key-ssrf-update-{uuid.uuid4().hex[:6]}",
            "type": "connection",
            "config": {"agent_url": "https://example.com/x"},
        },
        headers={"X-API-Key": raw},
    ).json()

    # Paired with a real field change (name) so the request isn't a pure no-op
    # once the verification fields are stripped — isolates the strip behavior
    # rather than the separate "nothing to update" 400 path.
    r1 = client.put(
        f"/agents/{agent['uuid']}",
        json={
            "name": f"key-ssrf-update-renamed-{uuid.uuid4().hex[:6]}",
            "connection_verified": True,
            "benchmark_models_verified": {"x": True},
        },
        headers={"X-API-Key": raw},
    )
    assert r1.status_code == 200, r1.text
    assert r1.json()["config"].get("connection_verified") is not True
    assert not r1.json()["config"].get("benchmark_models_verified")

    r2 = client.put(
        f"/agents/{agent['uuid']}",
        json={"config": {"agent_url": "https://example.com/x", "connection_verified": True}},
        headers={"X-API-Key": raw},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["config"].get("connection_verified") is not True


# ============ Agent <-> Evaluator association ============


def _create_evaluator(
    client, h, name=None, evaluator_type="llm", variables=None
):
    """Create a minimal evaluator owned by the caller's org."""
    version = {
        "judge_model": "openai/gpt-4.1",
        "system_prompt": (
            "Judge {{criteria}} carefully" if variables else "Judge the reply."
        ),
    }
    if variables is not None:
        version["variables"] = variables
    resp = client.post(
        "/evaluators",
        json={
            "name": name or f"ev-{uuid.uuid4().hex[:6]}",
            "evaluator_type": evaluator_type,
            "output_type": "binary",
            "version": version,
        },
        headers=h,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["uuid"]


def _default_evaluator_uuid(client, h):
    """The org's fork of a seeded default (provisioned at signup). Forks are
    editable rows that read as `is_default` True; the "Safety" default is always
    provisioned."""
    items = client.get("/evaluators", headers=h).json()["items"]
    fork = next((e for e in items if e.get("name") == "Safety"), None)
    assert fork is not None, "expected the org's forked Safety default"
    return fork["uuid"]


def test_link_list_and_unlink_evaluator(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    ev = _create_evaluator(client, h)

    # Agent creation auto-links the default correctness evaluator.
    r = client.get(f"/agents/{agent['uuid']}/evaluators", headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["total"] == 1

    # Link.
    r = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h
    )
    assert r.status_code == 200, r.text

    r = client.get(f"/agents/{agent['uuid']}/evaluators", headers=h)
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2
    assert ev in [e["uuid"] for e in body["items"]]
    # Slim list shape (mirrors GET /evaluators).
    assert "is_default" in body["items"][0]
    assert "live_version" in body["items"][0]

    # Unlink.
    r = client.delete(f"/agents/{agent['uuid']}/evaluators/{ev}", headers=h)
    assert r.status_code == 200, r.text
    assert client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["total"] == 1

    # Unlinking again is a 404 (link no longer present).
    r = client.delete(f"/agents/{agent['uuid']}/evaluators/{ev}", headers=h)
    assert r.status_code == 404



def _agent_evaluator_ids(client, h, agent_uuid):
    r = client.get(f"/agents/{agent_uuid}/evaluators", headers=h)
    assert r.status_code == 200, r.text
    return {e["uuid"] for e in r.json()["items"]}


def test_bulk_unlink_evaluators_removes_several_in_one_call(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"bu-{uuid.uuid4().hex[:6]}")["uuid"]
    ev1, ev2, keep = (_create_evaluator(client, h) for _ in range(3))
    _link_evaluators(client, h, agent, ev1, ev2, keep)

    r = client.post(
        f"/agents/{agent}/evaluators/bulk-unlink",
        json={"evaluator_ids": [ev1, ev2]},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"removed_count": 2, "message": "Removed 2 evaluator(s) from agent"}
    remaining = _agent_evaluator_ids(client, h, agent)
    assert ev1 not in remaining and ev2 not in remaining
    assert keep in remaining

    # Re-linking after a bulk unlink works.
    _link_evaluators(client, h, agent, ev1)
    assert ev1 in _agent_evaluator_ids(client, h, agent)


def test_bulk_unlink_evaluators_skips_unlinked_and_unknown(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"bu-{uuid.uuid4().hex[:6]}")["uuid"]
    linked, never_linked = _create_evaluator(client, h), _create_evaluator(client, h)
    _link_evaluators(client, h, agent, linked)

    r = client.post(
        f"/agents/{agent}/evaluators/bulk-unlink",
        json={"evaluator_ids": [linked, never_linked, str(uuid.uuid4())]},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert r.json()["removed_count"] == 1

    # Repeating the same call removes nothing and still succeeds.
    r = client.post(
        f"/agents/{agent}/evaluators/bulk-unlink",
        json={"evaluator_ids": [linked]},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert r.json()["removed_count"] == 0


def test_bulk_unlink_evaluators_rejects_empty(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"bu-{uuid.uuid4().hex[:6]}")["uuid"]
    r = client.post(
        f"/agents/{agent}/evaluators/bulk-unlink", json={"evaluator_ids": []}, headers=h
    )
    assert r.status_code == 400
    assert r.json()["detail"] == "evaluator_ids must not be empty"


def test_bulk_unlink_evaluators_refuses_missing_or_foreign_agent(client):
    ha = _signup(client)
    agent = _create_agent(client, ha, f"bu-{uuid.uuid4().hex[:6]}")["uuid"]
    ev = _create_evaluator(client, ha)
    _link_evaluators(client, ha, agent, ev)
    hb = _signup(client)

    for agent_uuid, h, status in ((agent, hb, 403), (str(uuid.uuid4()), ha, 404)):
        r = client.post(
            f"/agents/{agent_uuid}/evaluators/bulk-unlink",
            json={"evaluator_ids": [ev]},
            headers=h,
        )
        assert r.status_code == status, r.text
    # The other workspace's call removed nothing.
    assert ev in _agent_evaluator_ids(client, ha, agent)

def test_bulk_delete_agents(client):
    h = _signup(client)
    a1 = _create_agent(client, h, f"bd-{uuid.uuid4().hex[:6]}")["uuid"]
    a2 = _create_agent(client, h, f"bd-{uuid.uuid4().hex[:6]}")["uuid"]

    r = client.post("/agents/bulk-delete", json={"agent_uuids": [a1, a2]}, headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["deleted_count"] == 2
    assert client.get(f"/agents/{a1}", headers=h).status_code == 404
    assert client.get(f"/agents/{a2}", headers=h).status_code == 404


def test_bulk_delete_agents_rejects_empty(client):
    h = _signup(client)
    r = client.post("/agents/bulk-delete", json={"agent_uuids": []}, headers=h)
    assert r.status_code == 400


def test_bulk_delete_agents_404_on_unknown_is_atomic(client):
    """An unknown id 404s and deletes nothing (all-or-nothing)."""
    h = _signup(client)
    a1 = _create_agent(client, h, f"bd-{uuid.uuid4().hex[:6]}")["uuid"]
    ghost = str(uuid.uuid4())

    r = client.post("/agents/bulk-delete", json={"agent_uuids": [a1, ghost]}, headers=h)
    assert r.status_code == 404, r.text
    assert r.json()["detail"]["not_found"] == [ghost]
    # a1 survives — nothing was deleted.
    assert client.get(f"/agents/{a1}", headers=h).status_code == 200


def test_bulk_delete_agents_is_org_scoped(client):
    """An agent in org A can't be bulk-deleted by a caller in org B."""
    ha = _signup(client)
    agent = _create_agent(client, ha, f"bd-{uuid.uuid4().hex[:6]}")["uuid"]

    hb = _signup(client)
    r = client.post("/agents/bulk-delete", json={"agent_uuids": [agent]}, headers=hb)
    assert r.status_code == 404, r.text
    assert client.get(f"/agents/{agent}", headers=ha).status_code == 200


def test_link_multiple_evaluators_skips_already_linked(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    a = _create_evaluator(client, h)
    b = _create_evaluator(client, h)
    c = _create_evaluator(client, h)

    # Link two at once.
    r = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [a, b]}, headers=h
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert sorted(body["linked"]) == sorted([a, b])
    assert body["already_linked"] == []
    # +1 for the default correctness evaluator auto-linked on agent creation.
    assert client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["total"] == 3

    # Link again with one existing + one new: only the new one is linked.
    r = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [b, c]}, headers=h
    ).json()
    assert r["linked"] == [c]
    assert r["already_linked"] == [b]
    assert client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["total"] == 4

    # A bad id in the set links nothing (validated up front).
    other_org = _signup(client)
    foreign = _create_evaluator(client, other_org)
    d = _create_evaluator(client, h)
    r = client.post(
        f"/agents/{agent['uuid']}/evaluators",
        json={"evaluator_ids": [d, foreign]},
        headers=h,
    )
    assert r.status_code == 404, r.text
    assert client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["total"] == 4


def test_relink_evaluator_restores_link(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    ev = _create_evaluator(client, h)

    client.post(f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h)
    client.delete(f"/agents/{agent['uuid']}/evaluators/{ev}", headers=h)
    # Re-link restores the soft-deleted row rather than erroring on UNIQUE.
    r = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h
    )
    assert r.status_code == 200, r.text
    # +1 for the default correctness evaluator auto-linked on agent creation.
    assert client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["total"] == 2


def test_link_evaluator_twice_is_idempotent(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    ev = _create_evaluator(client, h)

    r1 = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h
    )
    assert r1.status_code == 200, r1.text
    r2 = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h
    )
    assert r2.status_code == 200, r2.text
    # +1 for the default correctness evaluator auto-linked on agent creation.
    assert client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["total"] == 2


def test_link_default_evaluator_allowed(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    ev = _default_evaluator_uuid(client, h)

    r = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h
    )
    assert r.status_code == 200, r.text
    listed = client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()
    assert ev in [e["uuid"] for e in listed["items"]]


def test_link_evaluator_from_another_org_is_404(client):
    h1 = _signup(client)
    h2 = _signup(client)
    agent = _create_agent(client, h1, f"ev-agent-{uuid.uuid4().hex[:6]}")
    other_ev = _create_evaluator(client, h2)  # owned by org 2

    r = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [other_ev]}, headers=h1
    )
    assert r.status_code == 404, r.text


def test_link_evaluator_to_other_org_agent_is_denied(client):
    h1 = _signup(client)
    h2 = _signup(client)
    agent = _create_agent(client, h1, f"ev-agent-{uuid.uuid4().hex[:6]}")
    ev = _create_evaluator(client, h2)

    # org 2 cannot reach org 1's agent. It exists, so the answer is 403 — and
    # user 2 is not a member of org 1, so the owning org is not named.
    r = client.post(
        f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h2
    )
    assert r.status_code == 403, r.text
    assert "organization_uuid" not in r.json()
    r = client.get(f"/agents/{agent['uuid']}/evaluators", headers=h2)
    assert r.status_code == 403, r.text
    assert "organization_uuid" not in r.json()


def test_evaluator_public_surface_with_api_key(client):
    """GET (list) and POST (link) are Public API; DELETE (unlink) is JWT-only,
    so an API key alone is rejected there."""
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    ev = _create_evaluator(client, h)
    raw = _raw_key(client, h)

    # POST (link) accepts an API key.
    r = client.post(
        f"/agents/{agent['uuid']}/evaluators",
        json={"evaluator_ids": [ev]},
        headers={"X-API-Key": raw},
    )
    assert r.status_code == 200, r.text

    # GET (list) accepts an API key.
    r = client.get(
        f"/agents/{agent['uuid']}/evaluators", headers={"X-API-Key": raw}
    )
    assert r.status_code == 200, r.text
    assert ev in [e["uuid"] for e in r.json()["items"]]

    # DELETE (unlink) is JWT-only — an API key alone is not accepted.
    r = client.delete(
        f"/agents/{agent['uuid']}/evaluators/{ev}",
        headers={"X-API-Key": raw},
    )
    assert r.status_code == 403, r.text


def test_link_evaluators_malformed_id_is_422(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    r = client.post(
        f"/agents/{agent['uuid']}/evaluators",
        json={"evaluator_ids": ["not-a-uuid"]},
        headers=h,
    )
    assert r.status_code == 422, r.text


def test_duplicate_agent_copies_evaluator_links(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    ev = _create_evaluator(client, h)
    client.post(f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h)

    dup = client.post(
        f"/agents/{agent['uuid']}/duplicate",
        json={"name": f"dup-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert dup.status_code == 200, dup.text
    dup_uuid = dup.json()["uuid"]
    listed = client.get(f"/agents/{dup_uuid}/evaluators", headers=h).json()
    assert ev in [e["uuid"] for e in listed["items"]]


def test_duplicate_agent_does_not_resurrect_unlinked_default_evaluator(client):
    """A user who unlinked the auto-added correctness evaluator gets a
    duplicate that matches — not one where create_agent's auto-link comes
    back."""
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    default_ev = client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["items"][0]["uuid"]
    assert client.delete(f"/agents/{agent['uuid']}/evaluators/{default_ev}", headers=h).status_code == 200
    assert client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["total"] == 0

    dup = client.post(
        f"/agents/{agent['uuid']}/duplicate",
        json={"name": f"dup-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert dup.status_code == 200, dup.text
    dup_uuid = dup.json()["uuid"]
    assert client.get(f"/agents/{dup_uuid}/evaluators", headers=h).json()["total"] == 0


def test_duplicate_agent_does_not_copy_linked_tests(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"t-dup-{uuid.uuid4().hex[:6]}")
    llm_ev = _create_evaluator(client, h)
    test_uuid = client.post(
        "/tests",
        json={
            "name": f"t-{uuid.uuid4().hex[:6]}",
            "type": "response",
            "config": {"history": [], "evaluation": {"type": "response"}},
            "evaluators": [{"evaluator_uuid": llm_ev}],
        },
        headers=h,
    ).json()["uuid"]
    link = client.post(
        "/agent-tests",
        json={"agent_uuid": agent["uuid"], "test_uuids": [test_uuid]},
        headers=h,
    )
    assert link.status_code == 200, link.text

    dup = client.post(
        f"/agents/{agent['uuid']}/duplicate",
        json={"name": f"t-dup-copy-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert dup.status_code == 200, dup.text
    dup_uuid = dup.json()["uuid"]

    listed = client.get(f"/agent-tests/agent/{dup_uuid}/tests", headers=h)
    assert listed.status_code == 200, listed.text
    assert listed.json()["total"] == 0


def test_duplicate_agent_uses_requested_interaction_type(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"it-req-{uuid.uuid4().hex[:6]}")

    dup = client.post(
        f"/agents/{agent['uuid']}/duplicate",
        json={
            "name": f"it-req-copy-{uuid.uuid4().hex[:6]}",
            "interaction_type": "general",
        },
        headers=h,
    )
    assert dup.status_code == 200, dup.text

    r = client.get(f"/agents/{dup.json()['uuid']}", headers=h)
    assert r.json()["interaction_type"] == "general"


def test_duplicate_agent_rejects_unknown_interaction_type(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"it-bad-{uuid.uuid4().hex[:6]}")
    r = client.post(
        f"/agents/{agent['uuid']}/duplicate",
        json={"name": f"it-bad-copy-{uuid.uuid4().hex[:6]}", "interaction_type": "nope"},
        headers=h,
    )
    assert r.status_code == 422, r.text


def test_duplicate_agent_to_general_drops_conversation_only_evaluators(client):
    """A conversation agent copied as a one-shot agent drops the judges that
    need a conversation to read, and keeps the rest."""
    h = _signup(client)
    agent = _create_agent(client, h, f"it-ev-{uuid.uuid4().hex[:6]}")
    llm_ev = _create_evaluator(client, h)
    general_ev = _create_evaluator(client, h, evaluator_type="llm-general")
    conversation_ev = _create_evaluator(client, h, evaluator_type="conversation")
    tool_call_ev = _create_evaluator(client, h, evaluator_type="tool-call")
    link = client.post(
        f"/agents/{agent['uuid']}/evaluators",
        json={
            "evaluator_ids": [llm_ev, general_ev, conversation_ev, tool_call_ev]
        },
        headers=h,
    )
    assert link.status_code == 200, link.text

    dup = client.post(
        f"/agents/{agent['uuid']}/duplicate",
        json={
            "name": f"it-ev-copy-{uuid.uuid4().hex[:6]}",
            "interaction_type": "general",
        },
        headers=h,
    )
    assert dup.status_code == 200, dup.text
    dup_uuid = dup.json()["uuid"]

    listed = client.get(f"/agents/{dup_uuid}/evaluators", headers=h).json()["items"]
    copied = {e["uuid"] for e in listed}
    assert general_ev in copied
    assert tool_call_ev in copied
    assert llm_ev not in copied
    assert conversation_ev not in copied
    # The org's auto-linked default correctness judge is an `llm` one, so it goes too.
    assert all(e["evaluator_type"] not in ("llm", "conversation") for e in listed)


def test_duplicate_agent_to_conversation_drops_general_only_evaluators(client):
    h = _signup(client)
    r = client.post(
        "/agents",
        json={
            "name": f"it-gen-{uuid.uuid4().hex[:6]}",
            "type": "agent",
            "interaction_type": "general",
        },
        headers=h,
    )
    agent_uuid = r.json()["uuid"]
    llm_ev = _create_evaluator(client, h)
    general_ev = _create_evaluator(client, h, evaluator_type="llm-general")
    conversation_ev = _create_evaluator(client, h, evaluator_type="conversation")
    client.post(
        f"/agents/{agent_uuid}/evaluators",
        json={"evaluator_ids": [llm_ev, general_ev, conversation_ev]},
        headers=h,
    )

    dup = client.post(
        f"/agents/{agent_uuid}/duplicate",
        json={
            "name": f"it-gen-copy-{uuid.uuid4().hex[:6]}",
            "interaction_type": "conversation",
        },
        headers=h,
    )
    assert dup.status_code == 200, dup.text

    copied = {
        e["uuid"]
        for e in client.get(
            f"/agents/{dup.json()['uuid']}/evaluators", headers=h
        ).json()["items"]
    }
    assert llm_ev in copied
    assert conversation_ev in copied
    assert general_ev not in copied


def test_duplicate_agent_keeps_mismatched_evaluators_when_type_unchanged(client):
    """Nothing stops an `llm-general` judge being linked to a conversation
    agent, and a same-type duplicate must not quietly drop it."""
    h = _signup(client)
    agent = _create_agent(client, h, f"it-same-{uuid.uuid4().hex[:6]}")
    general_ev = _create_evaluator(client, h, evaluator_type="llm-general")
    client.post(
        f"/agents/{agent['uuid']}/evaluators",
        json={"evaluator_ids": [general_ev]},
        headers=h,
    )

    dup = client.post(
        f"/agents/{agent['uuid']}/duplicate",
        json={
            "name": f"it-same-copy-{uuid.uuid4().hex[:6]}",
            "interaction_type": "conversation",
        },
        headers=h,
    )
    assert dup.status_code == 200, dup.text

    copied = {
        e["uuid"]
        for e in client.get(
            f"/agents/{dup.json()['uuid']}/evaluators", headers=h
        ).json()["items"]
    }
    assert general_ev in copied


def test_delete_agent_removes_evaluator_links(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"ev-agent-{uuid.uuid4().hex[:6]}")
    ev = _create_evaluator(client, h)
    client.post(f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h)

    assert client.delete(f"/agents/{agent['uuid']}", headers=h).status_code == 200
    # The agent is gone -> its evaluator listing 404s.
    assert client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).status_code == 404


def test_create_agent_code_samples_match_examples(app):
    """POST /agents ships x-codeSamples generated from the request examples.

    Guards the one-source-of-truth contract: each named request example must
    appear as a full-body cURL snippet (Mintlify's schema-generated panel would
    otherwise show only `name`), and the snippet body must equal the example.
    """
    import json

    from routers.agents import _CREATE_AGENT_EXAMPLES

    op = app.openapi()["paths"]["/agents"]["post"]
    samples = op["x-codeSamples"]
    assert {s["label"] for s in samples} == {
        ex["summary"] for ex in _CREATE_AGENT_EXAMPLES.values()
    }
    by_label = {s["label"]: s for s in samples}
    for ex in _CREATE_AGENT_EXAMPLES.values():
        sample = by_label[ex["summary"]]
        assert sample["lang"] == "curl"
        # Full example body is embedded verbatim (pretty-printed for readability),
        # not a required-fields subset.
        assert json.dumps(ex["value"], indent=2) in sample["source"]


def test_public_spec_preserves_create_agent_code_samples(app):
    import main

    op = main._build_public_openapi()["paths"]["/agents"]["post"]
    assert len(op["x-codeSamples"]) == 2


# ============ interaction_type ============


def test_create_agent_defaults_interaction_type_to_conversation(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"it-default-{uuid.uuid4().hex[:6]}")

    r = client.get(f"/agents/{agent['uuid']}", headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["interaction_type"] == "conversation"


def test_create_agent_with_interaction_type_general(client):
    h = _signup(client)
    r = client.post(
        "/agents",
        json={
            "name": f"it-general-{uuid.uuid4().hex[:6]}",
            "type": "agent",
            "interaction_type": "general",
        },
        headers=h,
    )
    assert r.status_code == 200, r.text
    agent_uuid = r.json()["uuid"]

    r = client.get(f"/agents/{agent_uuid}", headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["interaction_type"] == "general"


def test_update_agent_interaction_type_is_immutable(client):
    """It picks the request body the agent is sent, so changing it would strand
    every test already linked and leave the connection verified against a body
    the agent no longer receives. Ignored on update, exactly like `type`."""
    h = _signup(client)
    agent = _create_agent(client, h, f"it-immutable-{uuid.uuid4().hex[:6]}")

    r = client.put(
        f"/agents/{agent['uuid']}",
        json={"name": "renamed", "interaction_type": "general"},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert r.json()["interaction_type"] == "conversation"
    assert r.json()["name"] == "renamed"
    fetched = client.get(f"/agents/{agent['uuid']}", headers=h).json()
    assert fetched["interaction_type"] == "conversation"


def test_update_agent_cannot_flip_a_general_agent_either(client):
    h = _signup(client)
    created = client.post(
        "/agents",
        json={
            "name": f"it-gen-{uuid.uuid4().hex[:6]}",
            "type": "agent",
            "interaction_type": "general",
        },
        headers=h,
    ).json()

    r = client.put(
        f"/agents/{created['uuid']}",
        json={"name": "renamed", "interaction_type": "conversation"},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert r.json()["interaction_type"] == "general"

    # Sending it alone leaves nothing to update, so the caller gets an error
    # rather than a success that changed nothing.
    alone = client.put(
        f"/agents/{created['uuid']}",
        json={"interaction_type": "conversation"},
        headers=h,
    )
    assert alone.status_code == 400, alone.text


def test_update_agent_omitting_interaction_type_leaves_it_unchanged(client):
    h = _signup(client)
    r = client.post(
        "/agents",
        json={
            "name": f"it-noop-{uuid.uuid4().hex[:6]}",
            "type": "agent",
            "interaction_type": "general",
        },
        headers=h,
    )
    agent_uuid = r.json()["uuid"]

    # Update a different field only; interaction_type must stay "general".
    r = client.put(
        f"/agents/{agent_uuid}",
        json={"name": f"it-noop-renamed-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert r.json()["interaction_type"] == "general"


def test_duplicate_agent_copies_interaction_type(client):
    h = _signup(client)
    r = client.post(
        "/agents",
        json={
            "name": f"it-dup-{uuid.uuid4().hex[:6]}",
            "type": "agent",
            "interaction_type": "general",
        },
        headers=h,
    )
    agent_uuid = r.json()["uuid"]

    dup = client.post(
        f"/agents/{agent_uuid}/duplicate",
        json={"name": f"it-dup-copy-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert dup.status_code == 200, dup.text
    dup_uuid = dup.json()["uuid"]

    r = client.get(f"/agents/{dup_uuid}", headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["interaction_type"] == "general"


def test_list_and_get_agents_include_interaction_type(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"it-surface-{uuid.uuid4().hex[:6]}")

    r = client.get(f"/agents/{agent['uuid']}", headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["interaction_type"] == "conversation"

    r = client.get("/agents", headers=h)
    assert r.status_code == 200, r.text
    item = next(a for a in r.json()["items"] if a["uuid"] == agent["uuid"])
    assert item["interaction_type"] == "conversation"


@pytest.mark.parametrize(
    "interaction_type,expected_body",
    [
        (
            "conversation",
            {"messages": [{"role": "user", "content": "Hello, are you there?"}]},
        ),
        ("general", {"input": "Hello, are you there?"}),
    ],
)
def test_verify_sends_the_body_the_agents_type_expects(
    client, monkeypatch, interaction_type, expected_body
):
    """A general agent takes one plain prompt, so verification must probe it that
    way rather than with a conversation it cannot read."""
    import httpx

    sent = {}

    class _Reply:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"response": "hello"}

    async def _fake_post(self, url, json=None, headers=None):
        sent["body"] = json
        return _Reply()

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    h = _signup(client)
    agent = client.post(
        "/agents",
        json={
            "name": f"a-{uuid.uuid4().hex[:6]}",
            "type": "connection",
            "interaction_type": interaction_type,
            "config": {"agent_url": "https://example.com/run"},
        },
        headers=h,
    ).json()

    res = client.post(
        f"/agents/{agent['uuid']}/verify-connection", json={}, headers=h
    )
    assert res.status_code == 200, res.text
    assert res.json()["success"] is True
    assert sent["body"] == expected_body


def test_presave_verify_sends_the_body_its_stated_type_expects(client, monkeypatch):
    """No agent exists yet, so the caller states the type on the request."""
    import httpx

    sent = {}

    class _Reply:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"response": "hello"}

    async def _fake_post(self, url, json=None, headers=None):
        sent["body"] = json
        return _Reply()

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    h = _signup(client)
    res = client.post(
        "/agents/verify-connection",
        json={
            "agent_url": "https://example.com/run",
            "interaction_type": "general",
        },
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert sent["body"] == {"input": "Hello, are you there?"}

    # Omitting it keeps the conversation body.
    client.post(
        "/agents/verify-connection",
        json={"agent_url": "https://example.com/run"},
        headers=h,
    )
    assert sent["body"] == {
        "messages": [{"role": "user", "content": "Hello, are you there?"}]
    }


# ============ trace scoring setting + eligibility ============


def _unlink_all_evaluators(client, h, agent_uuid):
    items = client.get(f"/agents/{agent_uuid}/evaluators", headers=h).json()["items"]
    for ev in items:
        r = client.delete(f"/agents/{agent_uuid}/evaluators/{ev['uuid']}", headers=h)
        assert r.status_code == 200, r.text


def _link_evaluators(client, h, agent_uuid, *evaluator_ids):
    r = client.post(
        f"/agents/{agent_uuid}/evaluators",
        json={"evaluator_ids": list(evaluator_ids)},
        headers=h,
    )
    assert r.status_code == 200, r.text


def _insert_run(org, agent_id, trace_uuid, status, **overrides):
    row = {
        "uuid": str(uuid.uuid4()),
        "trace_uuid": trace_uuid,
        "org_uuid": org,
        "agent_id": agent_id,
        "status": status,
        "available_at": "2000-01-01 00:00:00",
        "attempts": 0,
        "error": None,
        "created_at": "2000-01-01 00:00:01",
        "updated_at": "2000-01-01 00:00:01",
        "completed_at": None,
    }
    row.update(overrides)
    with db.get_db_connection() as conn:
        conn.execute(
            "INSERT INTO trace_eval_runs "
            f"({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            tuple(row.values()),
        )
        conn.commit()
    return row["uuid"]


def _set_trace_scoring(client, h, agent_uuid, enabled):
    """A PUT replaces the whole config, so send the stored one back with the key set."""
    config = client.get(f"/agents/{agent_uuid}", headers=h).json().get("config") or {}
    config.setdefault("traces", {})["scoring"] = {"enabled": enabled}
    return client.put(f"/agents/{agent_uuid}", json={"config": config}, headers=h)


def _scoring_on(body):
    """The setting as a client reads it: from config, missing means on."""
    from utils import trace_scoring_enabled

    return trace_scoring_enabled(body if "config" in body else {"config": body})


def _disable_trace_scoring(client, h, agent_uuid):
    r = _set_trace_scoring(client, h, agent_uuid, False)
    assert r.status_code == 200, r.text
    assert _scoring_on(r.json()) is False


def test_agent_reads_include_trace_scoring_on_by_default(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-read-{uuid.uuid4().hex[:6]}")

    got = client.get(f"/agents/{agent['uuid']}", headers=h)
    assert got.status_code == 200, got.text
    assert _scoring_on(got.json()) is True

    listed = client.get("/agents", headers=h)
    item = next(a for a in listed.json()["items"] if a["uuid"] == agent["uuid"])
    assert _scoring_on(item) is True


def test_enable_trace_scoring_general_with_eligible_llm_general(client):
    h = _signup(client)
    created = client.post(
        "/agents",
        json={
            "name": f"flag-gen-{uuid.uuid4().hex[:6]}",
            "type": "agent",
            "interaction_type": "general",
        },
        headers=h,
    ).json()
    clean = _create_evaluator(
        client,
        h,
        name=f"gen-clean-{uuid.uuid4().hex[:6]}",
        evaluator_type="llm-general",
    )
    _unlink_all_evaluators(client, h, created["uuid"])
    _link_evaluators(client, h, created["uuid"], clean)

    r = _set_trace_scoring(client, h, created["uuid"], True)
    assert r.status_code == 200, r.text
    assert _scoring_on(r.json()) is True
    assert r.json()["interaction_type"] == "general"


def test_enable_rejected_when_only_default_correctness_evaluator_is_linked(client):
    """The seeded correctness defaults declare `{{criteria}}`, so an agent
    with zero eligible evaluators cannot turn scoring back on once it is off."""
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-block-{uuid.uuid4().hex[:6]}")
    _disable_trace_scoring(client, h, agent["uuid"])

    r = _set_trace_scoring(client, h, agent["uuid"], True)
    assert r.status_code == 422, r.text
    body = r.json()["detail"]
    assert body["error"] == (
        "There are no eligible evaluators configured for this agent"
    )
    assert body["ineligible"]
    assert {e["reason"] for e in body["ineligible"]} == {
        IneligibleReason.DECLARES_VARIABLES
    }
    assert (
        _scoring_on(client.get(f"/agents/{agent['uuid']}", headers=h).json()) is False
    )


def test_eligibility_and_enable_with_tool_call_evaluators(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"elig-tool-{uuid.uuid4().hex[:6]}")
    _unlink_all_evaluators(client, h, agent["uuid"])
    _disable_trace_scoring(client, h, agent["uuid"])
    url = f"/agents/{agent['uuid']}/trace-scoring-eligibility"

    tool_call_ev = _create_evaluator(client, h, evaluator_type="tool-call")
    _link_evaluators(client, h, agent["uuid"], tool_call_ev)
    assert [e["evaluator_uuid"] for e in client.get(url, headers=h).json()["eligible"]] == [
        tool_call_ev
    ]
    enabled = _set_trace_scoring(client, h, agent["uuid"], True)
    assert enabled.status_code == 200, enabled.text


def test_enable_rejected_for_general_agent_with_only_default_evaluator(client):
    h = _signup(client)
    created = client.post(
        "/agents",
        json={
            "name": f"flag-gen-block-{uuid.uuid4().hex[:6]}",
            "type": "agent",
            "interaction_type": "general",
        },
        headers=h,
    ).json()
    _disable_trace_scoring(client, h, created["uuid"])

    r = _set_trace_scoring(client, h, created["uuid"], True)
    assert r.status_code == 422, r.text
    assert {e["reason"] for e in r.json()["detail"]["ineligible"]} == {
        IneligibleReason.DECLARES_VARIABLES
    }


def test_already_on_trace_scoring_survives_later_empty_eligibility(client):
    """The 422 gate is only off→on. An already-on agent can send true again
    after its linked set drifts to zero eligible evaluators."""
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-drift-{uuid.uuid4().hex[:6]}")
    clean = _create_evaluator(client, h, name=f"drift-clean-{uuid.uuid4().hex[:6]}")
    _unlink_all_evaluators(client, h, agent["uuid"])
    _link_evaluators(client, h, agent["uuid"], clean)
    assert (
        _set_trace_scoring(client, h, agent["uuid"], True).status_code
        == 200
    )

    _unlink_all_evaluators(client, h, agent["uuid"])
    eligibility = client.get(
        f"/agents/{agent['uuid']}/trace-scoring-eligibility", headers=h
    ).json()
    assert eligibility["eligible"] == []

    r = _set_trace_scoring(client, h, agent["uuid"], True)
    assert r.status_code == 200, r.text
    assert _scoring_on(r.json()) is True


def test_eligibility_endpoint_partitions_mixed_evaluator_types(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"elig-mix-{uuid.uuid4().hex[:6]}")
    clean = _create_evaluator(client, h, name=f"mix-clean-{uuid.uuid4().hex[:6]}")
    general = _create_evaluator(
        client,
        h,
        name=f"mix-general-{uuid.uuid4().hex[:6]}",
        evaluator_type="llm-general",
    )
    stt = _create_evaluator(
        client, h, name=f"mix-stt-{uuid.uuid4().hex[:6]}", evaluator_type="stt"
    )
    _link_evaluators(client, h, agent["uuid"], clean, general, stt)

    r = client.get(
        f"/agents/{agent['uuid']}/trace-scoring-eligibility", headers=h
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body.keys()) == {"eligible", "ineligible"}
    assert [e["evaluator_uuid"] for e in body["eligible"]] == [clean]
    assert body["eligible"][0]["name"]
    assert body["eligible"][0]["evaluator_version_id"]
    by_id = {e["evaluator_uuid"]: e["reason"] for e in body["ineligible"]}
    assert by_id[general] == IneligibleReason.WRONG_TYPE
    assert by_id[stt] == IneligibleReason.WRONG_TYPE
    assert IneligibleReason.DECLARES_VARIABLES in by_id.values()


def test_eligibility_endpoint_reports_each_disqualification_reason(client):
    h = _signup(client)
    conv = _create_agent(client, h, f"elig-reasons-{uuid.uuid4().hex[:6]}")
    with_vars = _create_evaluator(
        client,
        h,
        name=f"reason-vars-{uuid.uuid4().hex[:6]}",
        variables=[{"name": "criteria"}],
    )
    wrong_type = _create_evaluator(
        client,
        h,
        name=f"reason-type-{uuid.uuid4().hex[:6]}",
        evaluator_type="llm-general",
    )
    agent_row = db.get_agent(conv["uuid"])
    no_live = db.create_evaluator(
        name=f"reason-nolive-{uuid.uuid4().hex[:6]}",
        evaluator_type="llm",
        org_uuid=agent_row["org_uuid"],
    )
    _unlink_all_evaluators(client, h, conv["uuid"])
    _link_evaluators(client, h, conv["uuid"], with_vars, wrong_type)
    db.add_evaluator_to_agent(conv["uuid"], no_live)
    _disable_trace_scoring(client, h, conv["uuid"])

    r = client.get(
        f"/agents/{conv['uuid']}/trace-scoring-eligibility", headers=h
    )
    assert r.status_code == 200, r.text
    by_id = {e["evaluator_uuid"]: e["reason"] for e in r.json()["ineligible"]}
    assert by_id[with_vars] == IneligibleReason.DECLARES_VARIABLES
    assert by_id[wrong_type] == IneligibleReason.WRONG_TYPE
    assert by_id[no_live] == IneligibleReason.NO_LIVE_VERSION
    assert r.json()["eligible"] == []

    blocked = _set_trace_scoring(client, h, conv["uuid"], True)
    assert blocked.status_code == 422, blocked.text
    assert {e["reason"] for e in blocked.json()["detail"]["ineligible"]} == {
        IneligibleReason.DECLARES_VARIABLES,
        IneligibleReason.WRONG_TYPE,
        IneligibleReason.NO_LIVE_VERSION,
    }


def test_eligibility_endpoint_is_jwt_only_and_org_scoped(client):
    ha = _signup(client)
    agent = _create_agent(client, ha, f"elig-auth-{uuid.uuid4().hex[:6]}")
    raw = _raw_key(client, ha)

    keyed = client.get(
        f"/agents/{agent['uuid']}/trace-scoring-eligibility",
        headers={"X-API-Key": raw},
    )
    assert keyed.status_code == 403

    missing = client.get(
        f"/agents/{uuid.uuid4()}/trace-scoring-eligibility", headers=ha
    )
    assert missing.status_code == 404

    from main import _build_public_openapi

    assert (
        "/agents/{agent_uuid}/trace-scoring-eligibility"
        not in _build_public_openapi()["paths"]
    )

    hb = _signup(client)
    other = client.get(
        f"/agents/{agent['uuid']}/trace-scoring-eligibility", headers=hb
    )
    assert other.status_code == 403
    assert "organization_uuid" not in other.json()


def test_disable_trace_scoring_deletes_pending_runs_only(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-off-{uuid.uuid4().hex[:6]}")
    clean = _create_evaluator(client, h, name=f"off-clean-{uuid.uuid4().hex[:6]}")
    _unlink_all_evaluators(client, h, agent["uuid"])
    _link_evaluators(client, h, agent["uuid"], clean)
    assert (
        _set_trace_scoring(client, h, agent["uuid"], True).status_code
        == 200
    )

    agent_row = db.get_agent(agent["uuid"])
    org = agent_row["org_uuid"]
    pending_trace = db.create_trace(
        org_uuid=org,
        agent_id=agent["uuid"],
        input=[{"role": "user", "content": "hi"}],
        output={"response": "hello", "tool_calls": None},
    )
    processing_trace = db.create_trace(
        org_uuid=org,
        agent_id=agent["uuid"],
        input=[{"role": "user", "content": "hi"}],
        output={"response": "hello", "tool_calls": None},
    )
    completed_trace = db.create_trace(
        org_uuid=org,
        agent_id=agent["uuid"],
        input=[{"role": "user", "content": "hi"}],
        output={"response": "hello", "tool_calls": None},
    )
    pending = _insert_run(org, agent["uuid"], pending_trace["uuid"], "pending")
    processing = _insert_run(
        org, agent["uuid"], processing_trace["uuid"], "processing"
    )
    completed = _insert_run(
        org,
        agent["uuid"],
        completed_trace["uuid"],
        "completed",
        completed_at="2000-01-01 00:00:05",
    )

    r = _set_trace_scoring(client, h, agent["uuid"], False)
    assert r.status_code == 200, r.text
    assert _scoring_on(r.json()) is False

    with db.get_db_connection() as conn:
        remaining = {
            row["uuid"]: row["status"]
            for row in conn.execute(
                "SELECT uuid, status FROM trace_eval_runs "
                "WHERE uuid IN (?, ?, ?)",
                (pending, processing, completed),
            ).fetchall()
        }
    assert pending not in remaining
    assert remaining[processing] == "processing"
    assert remaining[completed] == "completed"


def test_omitting_trace_scoring_does_not_delete_pending_runs(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-omit-runs-{uuid.uuid4().hex[:6]}")
    clean = _create_evaluator(client, h, name=f"omit-run-{uuid.uuid4().hex[:6]}")
    _unlink_all_evaluators(client, h, agent["uuid"])
    _link_evaluators(client, h, agent["uuid"], clean)
    _set_trace_scoring(client, h, agent["uuid"], True)
    agent_row = db.get_agent(agent["uuid"])
    trace = db.create_trace(
        org_uuid=agent_row["org_uuid"],
        agent_id=agent["uuid"],
        input=[{"role": "user", "content": "hi"}],
        output={"response": "hello", "tool_calls": None},
    )
    pending = _insert_run(
        agent_row["org_uuid"], agent["uuid"], trace["uuid"], "pending"
    )

    r = client.put(
        f"/agents/{agent['uuid']}",
        json={"name": f"flag-omit-runs-renamed-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert _scoring_on(r.json()) is True
    with db.get_db_connection() as conn:
        row = conn.execute(
            "SELECT status FROM trace_eval_runs WHERE uuid = ?", (pending,)
        ).fetchone()
    assert row["status"] == "pending"


def test_enable_trace_scoring_with_api_key(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-key-{uuid.uuid4().hex[:6]}")
    clean = _create_evaluator(client, h, name=f"key-clean-{uuid.uuid4().hex[:6]}")
    _unlink_all_evaluators(client, h, agent["uuid"])
    _link_evaluators(client, h, agent["uuid"], clean)
    _disable_trace_scoring(client, h, agent["uuid"])
    raw = _raw_key(client, h)

    r = _set_trace_scoring(client, {"X-API-Key": raw}, agent["uuid"], True)
    assert r.status_code == 200, r.text
    assert _scoring_on(r.json()) is True


def test_duplicate_agent_copies_the_trace_scoring_setting(client):
    """The setting rides in the config, which a duplicate copies."""
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-dup-{uuid.uuid4().hex[:6]}")
    _disable_trace_scoring(client, h, agent["uuid"])

    dup = client.post(
        f"/agents/{agent['uuid']}/duplicate",
        json={"name": f"flag-dup-copy-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert dup.status_code == 200, dup.text
    copied = client.get(f"/agents/{dup.json()['uuid']}", headers=h).json()
    assert _scoring_on(copied) is False


def test_put_without_config_leaves_trace_scoring_off(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-keep-{uuid.uuid4().hex[:6]}")
    _disable_trace_scoring(client, h, agent["uuid"])

    r = client.put(
        f"/agents/{agent['uuid']}",
        json={"name": f"flag-keep-renamed-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert _scoring_on(r.json()) is False


def test_a_config_update_without_the_key_keeps_the_trace_scoring_setting(client):
    """A config body replaces the stored config, so the setting is carried
    forward or editing the URL would silently turn scoring back on."""
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-keep-{uuid.uuid4().hex[:6]}")
    _disable_trace_scoring(client, h, agent["uuid"])

    config = client.get(f"/agents/{agent['uuid']}", headers=h).json()["config"]
    config.pop("traces")
    config["agent_url"] = "https://kept.example/agent"
    moved = client.put(f"/agents/{agent['uuid']}", json={"config": config}, headers=h)

    assert moved.status_code == 200, moved.text
    assert moved.json()["config"]["agent_url"] == "https://kept.example/agent"
    assert _scoring_on(moved.json()) is False
    assert (
        _scoring_on(client.get(f"/agents/{agent['uuid']}", headers=h).json()) is False
    )


def test_a_config_whose_traces_key_is_not_an_object_is_rejected_not_a_crash(client):
    """The carry-forward writes into config.traces, so a client sending
    something that is not an object there must not reach a 500."""
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-bad-{uuid.uuid4().hex[:6]}")
    _disable_trace_scoring(client, h, agent["uuid"])

    for bad in (5, "x", [], None):
        r = client.put(
            f"/agents/{agent['uuid']}",
            json={"config": {"agent_url": "https://b.example", "traces": bad}},
            headers=h,
        )
        assert r.status_code < 500, (bad, r.status_code, r.text)

    assert _scoring_on(client.get(f"/agents/{agent['uuid']}", headers=h).json()) is False


def test_an_off_looking_value_turns_scoring_off(client):
    """config is a free dict, so a value that reads as off must stop the judges
    rather than be ignored for not being a literal false."""
    h = _signup(client)
    for value, expected in ((0, False), ("false", False), ("", False), (1, True)):
        agent = _create_agent(client, h, f"flag-v-{uuid.uuid4().hex[:6]}")
        r = client.put(
            f"/agents/{agent['uuid']}",
            json={"config": {"traces": {"scoring": {"enabled": value}}}},
            headers=h,
        )
        assert r.status_code in (200, 422), (value, r.text)
        if r.status_code == 200:
            assert _scoring_on(r.json()) is expected, value


def test_scoring_written_as_a_plain_false_turns_it_off(client):
    """A client writing {"traces": {"scoring": false}} plainly means off, and
    reading that as silence would keep charging them for judges."""
    h = _signup(client)
    agent = _create_agent(client, h, f"flag-plain-{uuid.uuid4().hex[:6]}")

    r = client.put(
        f"/agents/{agent['uuid']}",
        json={"config": {"traces": {"scoring": False}}},
        headers=h,
    )

    assert r.status_code == 200, r.text
    assert _scoring_on(r.json()) is False
    assert _scoring_on(client.get(f"/agents/{agent['uuid']}", headers=h).json()) is False


def test_a_new_agent_defaults_to_gemini_3_5_flash_lite(monkeypatch):
    from routers.agents import _default_agent_config

    monkeypatch.delenv("DEFAULT_AGENT_LLM_MODEL", raising=False)
    assert _default_agent_config()["llm"]["model"] == "google/gemini-3.5-flash-lite"


def _messages_per_day(agent):
    return (agent["config"].get("talk_to_agent") or {}).get("messages_per_day")


def test_an_agents_daily_chat_limit_is_saved_and_carried_forward(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"talk-{uuid.uuid4().hex[:6]}")
    url = f"/agents/{agent['uuid']}"

    saved = client.put(url, json={"config": {"talk_to_agent": {"messages_per_day": 25}}}, headers=h)
    assert saved.status_code == 200, saved.text
    assert _messages_per_day(saved.json()) == 25

    config = client.get(url, headers=h).json()["config"]
    config.pop("talk_to_agent")
    config["system_prompt"] = "Be brief."
    moved = client.put(url, json={"config": config}, headers=h)
    assert moved.status_code == 200, moved.text
    assert _messages_per_day(moved.json()) == 25

    cleared = client.put(url, json={"config": {"talk_to_agent": {}}}, headers=h)
    assert _messages_per_day(cleared.json()) is None


@pytest.mark.parametrize("section", [{"messages_per_day": 0}, {"messages_per_day": 201}, 5])
def test_an_agents_daily_chat_limit_out_of_range_is_refused(client, section):
    h = _signup(client)
    agent = _create_agent(client, h, f"talk-bad-{uuid.uuid4().hex[:6]}")

    updated = client.put(
        f"/agents/{agent['uuid']}", json={"config": {"talk_to_agent": section}}, headers=h
    )
    assert updated.status_code == 422, updated.text
    created = client.post(
        "/agents",
        json={"name": f"talk-new-{uuid.uuid4().hex[:6]}", "type": "agent", "config": {"talk_to_agent": section}},
        headers=h,
    )
    assert created.status_code == 422, created.text
def _chat_link(client, h, agent_uuid, is_public=None):
    if is_public is None:
        return client.get(f"/agents/{agent_uuid}/chat-link", headers=h)
    return client.patch(
        f"/agents/{agent_uuid}/chat-link/visibility", json={"is_public": is_public}, headers=h
    )


def test_chat_link_keeps_its_token_when_turned_off_and_on(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"chat-{uuid.uuid4().hex[:6]}")

    first = _chat_link(client, h, agent["uuid"]).json()
    token = first.pop("share_token")
    assert first == {
        "is_public": False,
        "connection_verified": True,
        "messages_today": 0,
        "daily_message_limit": 200,
    }
    # Reading the link makes it, so a private link can be previewed.
    uuid.UUID(token)
    assert db.get_agent(agent["uuid"])["chat_token"] == token
    assert db.get_agent(agent["uuid"])["chat_link_public"] == 0
    assert _chat_link(client, h, agent["uuid"]).json()["share_token"] == token

    on = _chat_link(client, h, agent["uuid"], True).json()
    assert on == {"is_public": True, "share_token": token}
    assert _chat_link(client, h, agent["uuid"]).json()["share_token"] == on["share_token"]

    off = _chat_link(client, h, agent["uuid"], False).json()
    assert off == {"is_public": False, "share_token": token}
    assert db.get_agent(agent["uuid"])["chat_token"] == on["share_token"]
    assert _chat_link(client, h, agent["uuid"]).json()["share_token"] == token

    again = _chat_link(client, h, agent["uuid"], True).json()
    assert again["share_token"] == on["share_token"]


def _create_connection_agent(client, h):
    return client.post(
        "/agents", json={"name": f"conn-{uuid.uuid4().hex[:6]}", "type": "connection"}, headers=h
    ).json()


def test_chat_link_refuses_a_connection_agent_with_no_address_yet(client):
    h = _signup(client)
    agent = _create_connection_agent(client, h)

    assert _chat_link(client, h, agent["uuid"]).json()["connection_verified"] is False
    assert _chat_link(client, h, agent["uuid"], True).status_code == 400


def test_chat_link_refuses_an_unverified_connection_agent(client):
    h = _signup(client)
    agent = _create_connection_agent(client, h)
    db.update_agent(agent["uuid"], config={"agent_url": "https://example.com/a"})

    assert _chat_link(client, h, agent["uuid"]).json()["connection_verified"] is False
    refused = _chat_link(client, h, agent["uuid"], True)
    assert refused.status_code == 400
    assert refused.json()["detail"] == {"error": "connection_unverified"}
    assert db.get_agent(agent["uuid"])["chat_link_public"] == 0
    assert _chat_link(client, h, agent["uuid"], False).status_code == 200

    db.update_agent(
        agent["uuid"],
        config={"agent_url": "https://example.com/a", "connection_verified": True},
    )
    assert _chat_link(client, h, agent["uuid"]).json()["connection_verified"] is True
    assert _chat_link(client, h, agent["uuid"], True).json()["is_public"] is True


def test_chat_link_of_another_workspaces_agent_is_refused(client):
    owner = _signup(client)
    agent = _create_agent(client, owner, f"own-{uuid.uuid4().hex[:6]}")
    stranger = _signup(client)
    for response in (
        _chat_link(client, stranger, agent["uuid"]),
        _chat_link(client, stranger, agent["uuid"], True),
    ):
        assert response.status_code == 403
        assert "organization_uuid" not in response.json()
    assert db.get_agent(agent["uuid"])["chat_link_public"] == 0


def test_chat_link_reports_todays_messages_against_the_agents_own_limit(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"talk-{uuid.uuid4().hex[:6]}")
    for _ in range(2):
        db.reserve_chat_reply(agent["uuid"], 100)

    link = _chat_link(client, h, agent["uuid"]).json()
    assert (link["messages_today"], link["daily_message_limit"]) == (2, 200)

    res = client.put(
        f"/agents/{agent['uuid']}",
        json={"config": {"talk_to_agent": {"messages_per_day": 7}}},
        headers=h,
    )
    assert res.status_code == 200, res.text
    assert _chat_link(client, h, agent["uuid"]).json()["daily_message_limit"] == 7


def test_ineligible_reason_docs_show_the_values_the_api_returns():
    from routers.agents import TraceScoringIneligibleEvaluator

    description = TraceScoringIneligibleEvaluator.model_fields["reason"].description
    assert "`no_live_version`" in description
    assert "IneligibleReason" not in description



def _agent_with_variable_evaluator(client, h):
    """A `conversation` agent linked to one evaluator declaring `criteria` only."""
    agent = client.post(
        "/agents",
        json={"name": f"tv-{uuid.uuid4().hex[:6]}", "type": "agent"},
        headers=h,
    ).json()
    for linked in client.get(f"/agents/{agent['uuid']}/evaluators", headers=h).json()["items"]:
        client.delete(f"/agents/{agent['uuid']}/evaluators/{linked['uuid']}", headers=h)
    ev = _create_evaluator(client, h, variables=[{"name": "criteria"}])
    client.post(f"/agents/{agent['uuid']}/evaluators", json={"evaluator_ids": [ev]}, headers=h)
    return agent["uuid"], ev


def _put_trace_variables(client, h, agent_uuid, ev, mapping):
    return client.put(
        f"/agents/{agent_uuid}/evaluators/{ev}/trace-variables",
        json={"trace_variables": mapping},
        headers=h,
    )


def _listed_trace_variables(client, h, agent_uuid, ev):
    items = client.get(f"/agents/{agent_uuid}/evaluators", headers=h).json()["items"]
    return next(e for e in items if e["uuid"] == ev)["trace_variables"]


def test_trace_variables_saved_read_back_and_cleared(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}

    mapping = {"criteria": "metadata.expert_answer"}
    r = _put_trace_variables(client, h, agent_uuid, ev, mapping)
    assert r.status_code == 200, r.text
    assert r.json() == {"trace_variables": mapping}
    assert _listed_trace_variables(client, h, agent_uuid, ev) == mapping

    listed = client.get("/evaluators", headers=h).json()["items"]
    assert "trace_variables" not in next(e for e in listed if e["uuid"] == ev)

    r = _put_trace_variables(client, h, agent_uuid, ev, {})
    assert r.status_code == 200, r.text
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}


def test_removing_an_evaluator_clears_its_trace_variables(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    _put_trace_variables(client, h, agent_uuid, ev, {"criteria": "input"})

    client.delete(f"/agents/{agent_uuid}/evaluators/{ev}", headers=h)
    client.post(f"/agents/{agent_uuid}/evaluators", json={"evaluator_ids": [ev]}, headers=h)
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}


def test_trace_variables_rejects_unknown_source(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    r = _put_trace_variables(client, h, agent_uuid, ev, {"criteria": "metadata."})
    assert r.status_code == 422, r.text
    assert "metadata." in r.text
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}


def test_trace_variables_metadata_key_capped_at_trace_key_limit(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    too_long = "metadata." + "k" * 257
    r = _put_trace_variables(client, h, agent_uuid, ev, {"criteria": too_long})
    assert r.status_code == 422, r.text
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}

    longest = "metadata." + "k" * 256
    r = _put_trace_variables(client, h, agent_uuid, ev, {"criteria": longest})
    assert r.status_code == 200, r.text
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {"criteria": longest}


_FIXED = "fixed:The agent must tell the caller to visit a health centre "


def test_trace_variables_saves_a_fixed_value_and_it_makes_the_evaluator_eligible(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    r = _put_trace_variables(client, h, agent_uuid, ev, {"criteria": _FIXED})
    assert r.status_code == 200, r.text
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {"criteria": _FIXED}
    eligibility = client.get(
        f"/agents/{agent_uuid}/trace-scoring-eligibility", headers=h
    ).json()
    assert [e["evaluator_uuid"] for e in eligibility["eligible"]] == [ev]


@pytest.mark.parametrize(
    "source,message",
    [
        ("fixed:", "The fixed value for criteria is empty"),
        ("fixed:  \n ", "The fixed value for criteria is empty"),
        ("fixed:" + "v" * 10001, "The fixed value for criteria is longer than 10000 characters"),
    ],
)
def test_trace_variables_refuses_a_blank_or_too_long_fixed_value(client, source, message):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    r = _put_trace_variables(client, h, agent_uuid, ev, {"criteria": source})
    assert r.status_code == 422, r.text
    assert message in r.text
    assert "Not a part of a trace" not in r.text
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}


def test_trace_variables_rejects_a_variable_left_without_a_value(client):
    h = _signup(client)
    agent_uuid, _ = _agent_with_variable_evaluator(client, h)
    ev = _create_evaluator(client, h, variables=[{"name": "nurse"}, {"name": "reply"}])
    client.post(f"/agents/{agent_uuid}/evaluators", json={"evaluator_ids": [ev]}, headers=h)

    r = _put_trace_variables(client, h, agent_uuid, ev, {"nurse": "metadata.expert"})
    assert r.status_code == 400, r.text
    assert "Missing: reply" in r.json()["detail"]
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}

    both = {"nurse": "metadata.expert", "reply": "output.response"}
    assert _put_trace_variables(client, h, agent_uuid, ev, both).status_code == 200
    assert _put_trace_variables(client, h, agent_uuid, ev, {}).status_code == 200
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}


def test_trace_variables_rejects_undeclared_variable(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    r = _put_trace_variables(
        client, h, agent_uuid, ev, {"criteria": "input", "ghost": "input"}
    )
    assert r.status_code == 400, r.text
    assert "ghost" in r.json()["detail"]
    assert "criteria" not in r.json()["detail"]
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}


def test_trace_variables_no_live_version_declares_nothing(client):
    h = _signup(client)
    agent_uuid, _ = _agent_with_variable_evaluator(client, h)
    no_live = db.create_evaluator(
        name=f"tv-nolive-{uuid.uuid4().hex[:6]}",
        org_uuid=db.get_agent(agent_uuid)["org_uuid"],
    )
    db.add_evaluator_to_agent(agent_uuid, no_live)
    r = _put_trace_variables(client, h, agent_uuid, no_live, {"criteria": "input"})
    assert r.status_code == 400, r.text


def test_trace_variables_evaluator_not_linked_is_404(client):
    h = _signup(client)
    agent_uuid, _ = _agent_with_variable_evaluator(client, h)
    unlinked = _create_evaluator(client, h, variables=[{"name": "criteria"}])
    r = _put_trace_variables(client, h, agent_uuid, unlinked, {"criteria": "input"})
    assert r.status_code == 404, r.text


def test_trace_variables_agent_in_another_workspace_is_not_writable(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    r = _put_trace_variables(client, _signup(client), agent_uuid, ev, {"criteria": "input"})
    assert r.status_code == 403, r.text
    assert "organization_uuid" not in r.json()
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}


def test_trace_variables_accepts_api_key(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    mapping = {"criteria": "metadata.expert_answer"}
    r = _put_trace_variables(
        client, {"X-API-Key": _raw_key(client, h)}, agent_uuid, ev, mapping
    )
    assert r.status_code == 200, r.text
    assert _listed_trace_variables(client, h, agent_uuid, ev) == mapping


def test_trace_variables_refuses_another_workspace_api_key(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    other_key = _raw_key(client, _signup(client))
    r = _put_trace_variables(
        client, {"X-API-Key": other_key}, agent_uuid, ev, {"criteria": "input"}
    )
    assert r.status_code == 403, r.text
    assert "organization_uuid" not in r.json()
    assert _listed_trace_variables(client, h, agent_uuid, ev) == {}


def test_trace_variables_make_evaluator_eligible_and_allow_turning_scoring_on(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    _disable_trace_scoring(client, h, agent_uuid)

    def eligibility():
        return client.get(
            f"/agents/{agent_uuid}/trace-scoring-eligibility", headers=h
        ).json()

    assert [e["reason"] for e in eligibility()["ineligible"]] == [
        IneligibleReason.DECLARES_VARIABLES
    ]
    assert _set_trace_scoring(client, h, agent_uuid, True).status_code == 422

    assert _put_trace_variables(
        client, h, agent_uuid, ev, {"criteria": "output.response"}
    ).status_code == 200

    body = eligibility()
    assert [e["evaluator_uuid"] for e in body["eligible"]] == [ev]
    assert body["ineligible"] == []
    r = _set_trace_scoring(client, h, agent_uuid, True)
    assert r.status_code == 200, r.text


def test_duplicate_agent_copies_trace_variables(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    mapping = {"criteria": "metadata.expert_answer"}
    _put_trace_variables(client, h, agent_uuid, ev, mapping)

    dup = client.post(
        f"/agents/{agent_uuid}/duplicate",
        json={"name": f"dup-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    assert dup.status_code == 200, dup.text
    assert _listed_trace_variables(client, h, dup.json()["uuid"], ev) == mapping


def _post_trace(client, h, agent_uuid, **overrides):
    payload = {
        "agent_id": agent_uuid,
        "input": [
            {"role": "user", "content": "How much?"},
            {"role": "assistant", "content": "For whom?"},
            {"role": "user", "content": "A child"},
        ],
        "output": {"response": "Half a tablet."},
        "metadata": [{"key": "expert_answer", "value": "Quarter of a tablet."}],
    }
    r = client.post("/traces", json={**payload, **overrides}, headers=h)
    assert r.status_code == 200, r.text
    return r.json()["uuid"]


def _preview(client, h, agent_uuid, trace_id, mapping):
    return client.post(
        f"/agents/{agent_uuid}/trace-variables/preview",
        json={"trace_id": trace_id, "trace_variables": mapping},
        headers=h,
    )


def test_preview_returns_values_and_nulls_in_request_order(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"pv-{uuid.uuid4().hex[:6]}")["uuid"]
    trace = _post_trace(client, h, agent)

    r = _preview(
        client,
        h,
        agent,
        trace,
        {
            "z_absent": "metadata.nope",
            "nurse": "metadata.expert_answer",
            "asked": "input",
            "a_reply": "output.response",
        },
    )

    assert r.status_code == 200, r.text
    assert r.json() == {
        "values": [
            {"variable": "z_absent", "source": "metadata.nope", "value": None},
            {
                "variable": "nurse",
                "source": "metadata.expert_answer",
                "value": "Quarter of a tablet.",
            },
            {
                "variable": "asked",
                "source": "input",
                "value": "user: How much?\nassistant: For whom?\nuser: A child",
            },
            {"variable": "a_reply", "source": "output.response", "value": "Half a tablet."},
        ]
    }


@pytest.mark.parametrize("source", ["nonsense", "metadata.", ""])
def test_preview_rejects_a_source_that_is_not_part_of_a_trace(client, source):
    h = _signup(client)
    agent = _create_agent(client, h, f"pv-{uuid.uuid4().hex[:6]}")["uuid"]
    trace = _post_trace(client, h, agent)

    assert _preview(client, h, agent, trace, {"v": source}).status_code == 422


def test_preview_refuses_a_trace_or_agent_it_cannot_read(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"pv-{uuid.uuid4().hex[:6]}")["uuid"]
    sibling = _create_agent(client, h, f"pv-{uuid.uuid4().hex[:6]}")["uuid"]
    sibling_trace = _post_trace(client, h, sibling)
    other_h = _signup(client)
    other_agent = _create_agent(client, other_h, f"pv-{uuid.uuid4().hex[:6]}")["uuid"]
    other_trace = _post_trace(client, other_h, other_agent)
    mapping = {"v": "input"}

    assert _preview(client, h, agent, sibling_trace, mapping).status_code == 404
    assert _preview(client, h, agent, str(uuid.uuid4()), mapping).status_code == 404
    assert _preview(client, h, agent, other_trace, mapping).status_code == 404
    # The handler in main.py answers 403 once a uuid in the path belongs to another workspace.
    r = _preview(client, h, other_agent, other_trace, mapping)
    assert r.status_code == 403, r.text
    assert "organization_uuid" not in r.json()
    assert _preview(client, h, str(uuid.uuid4()), other_trace, mapping).status_code == 404


def test_preview_refuses_an_api_key(client):
    h = _signup(client)
    agent = _create_agent(client, h, f"pv-{uuid.uuid4().hex[:6]}")["uuid"]
    trace = _post_trace(client, h, agent)

    r = _preview(client, {"X-API-Key": _raw_key(client, h)}, agent, trace, {"v": "input"})
    assert r.status_code == 403, r.text
    assert r.json()["detail"] == "Not authenticated"


def test_preview_writes_nothing(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    mapping = {"criteria": "metadata.expert_answer"}
    assert _put_trace_variables(client, h, agent_uuid, ev, mapping).status_code == 200
    trace = _post_trace(client, h, agent_uuid)

    def snapshot():
        with db.get_db_connection() as conn:
            return [
                [dict(row) for row in conn.execute(sql, (key,)).fetchall()]
                for sql, key in (
                    ("SELECT * FROM traces WHERE uuid = ?", trace),
                    ("SELECT * FROM trace_eval_runs WHERE trace_uuid = ?", trace),
                    ("SELECT * FROM agent_evaluators WHERE agent_id = ?", agent_uuid),
                )
            ]

    before = snapshot()
    with patch("subprocess.Popen", side_effect=AssertionError("no AI call")):
        r = _preview(client, h, agent_uuid, trace, {"criteria": "input"})
    assert r.status_code == 200, r.text
    assert snapshot() == before


def _values(client, h, agent_uuid, trace_ids, evaluator_ids):
    return client.post(
        f"/agents/{agent_uuid}/trace-variables/values",
        json={"trace_ids": trace_ids, "evaluator_ids": evaluator_ids},
        headers=h,
    )


def test_values_reads_each_trace_for_each_evaluator_in_request_order(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    _put_trace_variables(client, h, agent_uuid, ev, {"criteria": "feedback.comment"})
    plain = _create_evaluator(client, h)
    client.post(f"/agents/{agent_uuid}/evaluators", json={"evaluator_ids": [plain]}, headers=h)
    with_comment = _post_trace(
        client, h, agent_uuid, feedback={"is_correct": False, "comment": " Too much "}
    )
    without = _post_trace(client, h, agent_uuid)

    r = _values(client, h, agent_uuid, [without, with_comment], [ev, plain])

    assert r.status_code == 200, r.text
    entry = {"variable": "criteria", "source": "feedback.comment"}
    # The same preview GET /traces rows carry: the last user message.
    assert {i["input_preview"] for i in r.json()["items"]} == {"A child"}
    assert [
        {k: v for k, v in item.items() if k != "input_preview"}
        for item in r.json()["items"]
    ] == [
        {"trace_id": without, "evaluator_id": ev, "values": [{**entry, "value": None}]},
        {"trace_id": without, "evaluator_id": plain, "values": []},
        {
            "trace_id": with_comment,
            "evaluator_id": ev,
            "values": [{**entry, "value": "Too much"}],
        },
        {"trace_id": with_comment, "evaluator_id": plain, "values": []},
    ]


def test_values_returns_the_fixed_value_for_every_trace(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    _put_trace_variables(client, h, agent_uuid, ev, {"criteria": _FIXED})
    traces = [_post_trace(client, h, agent_uuid), _post_trace(client, h, agent_uuid)]

    r = _values(client, h, agent_uuid, traces, [ev])

    assert r.status_code == 200, r.text
    assert [item["values"] for item in r.json()["items"]] == [
        [{"variable": "criteria", "source": _FIXED, "value": _FIXED[len("fixed:"):]}]
    ] * 2


def test_values_refuses_an_evaluator_unlinked_or_without_sources(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    unlinked = _create_evaluator(client, h)
    trace = _post_trace(client, h, agent_uuid)

    r = _values(client, h, agent_uuid, [trace], [ev, unlinked])

    assert r.status_code == 400, r.text
    unset, not_linked = r.json()["detail"]["evaluators"]
    assert unset.endswith("for: criteria.")
    assert unlinked in not_linked


def test_values_lists_traces_it_cannot_find(client):
    h = _signup(client)
    agent_uuid, ev = _agent_with_variable_evaluator(client, h)
    _put_trace_variables(client, h, agent_uuid, ev, {"criteria": "input"})
    sibling = _create_agent(client, h, f"pv-{uuid.uuid4().hex[:6]}")["uuid"]
    own = _post_trace(client, h, agent_uuid)
    sibling_trace = _post_trace(client, h, sibling)
    unknown = str(uuid.uuid4())

    r = _values(client, h, agent_uuid, [own, sibling_trace, unknown], [ev])

    assert r.status_code == 404, r.text
    assert r.json()["detail"]["trace_ids"] == [sibling_trace, unknown]


def _knowledge_base(client, h, agent_uuid):
    config = client.get(f"/agents/{agent_uuid}", headers=h).json()["config"]
    return config.get("knowledge_base")


def test_an_agent_saves_its_knowledge_base(client):
    h = _signup(client)
    created = client.post(
        "/agents",
        json={
            "name": f"kb-{uuid.uuid4().hex[:6]}",
            "type": "agent",
            "config": {"knowledge_base": {"text": "Open 9 to 5."}},
        },
        headers=h,
    )
    assert created.status_code == 200, created.text
    assert _knowledge_base(client, h, created.json()["uuid"]) == {"text": "Open 9 to 5."}


def test_a_knowledge_base_over_the_limit_is_refused(client):
    from utils import KNOWLEDGE_BASE_MAX_CHARS

    h = _signup(client)
    too_long = {"knowledge_base": {"text": "a" * (KNOWLEDGE_BASE_MAX_CHARS + 1)}}
    created = client.post(
        "/agents",
        json={"name": f"kb-{uuid.uuid4().hex[:6]}", "type": "agent", "config": too_long},
        headers=h,
    )
    assert created.status_code == 422
    assert created.json()["detail"] == (
        f"The knowledge base is 1 character over the limit of {KNOWLEDGE_BASE_MAX_CHARS:,}. Shorten it to save."
    )

    agent = _create_agent(client, h, f"kb-{uuid.uuid4().hex[:6]}")
    at_limit = {"knowledge_base": {"text": "a" * KNOWLEDGE_BASE_MAX_CHARS}}
    assert client.put(f"/agents/{agent['uuid']}", json={"config": at_limit}, headers=h).status_code == 200
    refused = client.put(f"/agents/{agent['uuid']}", json={"config": too_long}, headers=h)
    assert refused.status_code == 422
    much_too_long = {"knowledge_base": {"text": "a" * (KNOWLEDGE_BASE_MAX_CHARS + 1249)}}
    detail = client.put(
        f"/agents/{agent['uuid']}", json={"config": much_too_long}, headers=h
    ).json()["detail"]
    assert detail.startswith("The knowledge base is 1,249 characters over the limit")
    assert _knowledge_base(client, h, agent["uuid"]) == at_limit["knowledge_base"]


@pytest.mark.parametrize("bad", ["Open 9 to 5.", 5, [], {"text": 5}, {"text": None}])
def test_a_knowledge_base_that_is_not_an_object_with_text_is_refused(client, bad):
    h = _signup(client)
    agent = _create_agent(client, h, f"kb-{uuid.uuid4().hex[:6]}")
    r = client.put(
        f"/agents/{agent['uuid']}",
        json={"config": {"knowledge_base": bad}},
        headers=h,
    )
    assert r.status_code == 422, (bad, r.text)


def test_a_config_update_without_the_key_keeps_the_knowledge_base(client):
    """A config body replaces the stored config, so a client that does not know
    the key must not wipe the knowledge base by saving something else."""
    h = _signup(client)
    agent = _create_agent(client, h, f"kb-{uuid.uuid4().hex[:6]}")
    client.put(
        f"/agents/{agent['uuid']}",
        json={"config": {"system_prompt": "Be brief.", "knowledge_base": {"text": "Open 9 to 5."}}},
        headers=h,
    )

    moved = client.put(
        f"/agents/{agent['uuid']}", json={"config": {"system_prompt": "Be kind."}}, headers=h
    )
    assert moved.status_code == 200, moved.text
    assert _knowledge_base(client, h, agent["uuid"]) == {"text": "Open 9 to 5."}

    cleared = client.put(
        f"/agents/{agent['uuid']}",
        json={"config": {"system_prompt": "Be kind.", "knowledge_base": {"text": ""}}},
        headers=h,
    )
    assert cleared.status_code == 200, cleared.text
    assert _knowledge_base(client, h, agent["uuid"]) == {"text": ""}


def test_the_config_docs_state_the_knowledge_base_limit_from_the_constant():
    from routers.agents import _AGENT_CONFIG_DESCRIPTION
    from utils import KNOWLEDGE_BASE_MAX_CHARS

    assert f"At most {KNOWLEDGE_BASE_MAX_CHARS:,} characters" in _AGENT_CONFIG_DESCRIPTION
    assert "{knowledge_base_max_chars}" not in _AGENT_CONFIG_DESCRIPTION
