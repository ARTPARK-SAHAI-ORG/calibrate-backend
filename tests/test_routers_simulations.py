"""Integration tests for /simulations.

CRUD on simulations, run-flow with queue-only path (threading.Thread mocked),
visibility, abort.
"""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import db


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
            "first_name": "S",
            "last_name": "U",
            "email": f"sim-{suffix}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {
        "headers": {"Authorization": f"Bearer {body['access_token']}"},
        "user_uuid": body["user"]["uuid"],
    }


def _create_persona(client, h, name=None):
    return client.post(
        "/personas",
        json={"name": name or f"p-{uuid.uuid4().hex[:6]}", "description": "d"},
        headers=h,
    ).json()


def _create_scenario(client, h, name=None):
    return client.post(
        "/scenarios",
        json={"name": name or f"s-{uuid.uuid4().hex[:6]}", "description": "d"},
        headers=h,
    ).json()


def _create_agent(client, h, name=None):
    return client.post(
        "/agents",
        json={"name": name or f"a-{uuid.uuid4().hex[:6]}", "type": "agent"},
        headers=h,
    ).json()


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------


def test_create_simulation_with_all_links(client):
    auth = _signup(client)
    h = auth["headers"]
    agent = _create_agent(client, h)
    persona = _create_persona(client, h)
    scenario = _create_scenario(client, h)

    create = client.post(
        "/simulations",
        json={
            "name": f"sim-{uuid.uuid4().hex[:6]}",
            "agent_uuid": agent["uuid"],
            "persona_uuids": [persona["uuid"]],
            "scenario_uuids": [scenario["uuid"]],
        },
        headers=h,
    )
    assert create.status_code == 200
    sim_uuid = create.json()["uuid"]

    # GET detail
    detail = client.get(f"/simulations/{sim_uuid}", headers=h)
    assert detail.status_code == 200
    body = detail.json()
    assert body["agent"]["uuid"] == agent["uuid"]
    assert len(body["personas"]) == 1
    assert len(body["scenarios"]) == 1

    # List
    listing = client.get("/simulations", headers=h)
    assert listing.status_code == 200
    assert any(s["uuid"] == sim_uuid for s in listing.json())

    # Get other-user denied: the simulation exists, but in another workspace
    other = _signup(client)
    denied = client.get(f"/simulations/{sim_uuid}", headers=other["headers"])
    assert denied.status_code == 403
    assert denied.json()["detail"] == "This resource belongs to a different workspace"


def test_list_simulations_batched_agent_hydration(client):
    """GET /simulations hydrates each row's agent from one batched query; a
    multi-item list must carry the same per-row agent summary as the detail
    endpoint, and distinct agents must not cross-contaminate."""
    auth = _signup(client)
    h = auth["headers"]
    agent_a = _create_agent(client, h, name=f"agent-a-{uuid.uuid4().hex[:6]}")
    agent_b = _create_agent(client, h, name=f"agent-b-{uuid.uuid4().hex[:6]}")

    sims = {}
    for agent in (agent_a, agent_b, agent_a):
        created = client.post(
            "/simulations",
            json={"name": f"sim-{uuid.uuid4().hex[:6]}", "agent_uuid": agent["uuid"]},
            headers=h,
        )
        assert created.status_code == 200
        sims[created.json()["uuid"]] = agent["uuid"]

    listing = client.get("/simulations", headers=h).json()
    by_uuid = {s["uuid"]: s for s in listing}
    for sim_uuid, agent_uuid in sims.items():
        assert sim_uuid in by_uuid
        # Each row's agent matches the one it was created with (correct bucketing)
        # and matches the detail endpoint's agent block (identical hydration).
        assert by_uuid[sim_uuid]["agent"]["uuid"] == agent_uuid
        detail = client.get(f"/simulations/{sim_uuid}", headers=h).json()
        assert by_uuid[sim_uuid]["agent"] == {
            k: detail["agent"][k] for k in by_uuid[sim_uuid]["agent"]
        }


def test_create_simulation_unknown_agent_404(client):
    auth = _signup(client)
    resp = client.post(
        "/simulations",
        json={"name": f"sim-{uuid.uuid4().hex[:6]}", "agent_uuid": "00000000-0000-4000-8000-000000000001"},
        headers=auth["headers"],
    )
    assert resp.status_code == 404


def test_create_simulation_unknown_persona_404(client):
    auth = _signup(client)
    resp = client.post(
        "/simulations",
        json={
            "name": f"sim-{uuid.uuid4().hex[:6]}",
            "persona_uuids": ["missing-p"],
        },
        headers=auth["headers"],
    )
    assert resp.status_code == 404


def test_create_simulation_unknown_scenario_404(client):
    auth = _signup(client)
    resp = client.post(
        "/simulations",
        json={
            "name": f"sim-{uuid.uuid4().hex[:6]}",
            "scenario_uuids": ["missing-s"],
        },
        headers=auth["headers"],
    )
    assert resp.status_code == 404


def test_create_simulation_with_invalid_evaluator(client):
    auth = _signup(client)
    resp = client.post(
        "/simulations",
        json={
            "name": f"sim-{uuid.uuid4().hex[:6]}",
            "evaluators": [{"evaluator_uuid": "00000000-0000-4000-8000-000000000001"}],
        },
        headers=auth["headers"],
    )
    assert resp.status_code == 404


def test_create_simulation_rejects_non_conversation_evaluator(client):
    # Simulations only accept `conversation` evaluators; linking an `llm` one → 400.
    auth = _signup(client)
    h = auth["headers"]
    evaluators = client.get("/evaluators", headers=h).json()["items"]
    llm_ev = next(e for e in evaluators if e.get("evaluator_type") == "llm")
    resp = client.post(
        "/simulations",
        json={
            "name": f"sim-{uuid.uuid4().hex[:6]}",
            "evaluators": [{"evaluator_uuid": llm_ev["uuid"]}],
        },
        headers=h,
    )
    assert resp.status_code == 400
    assert "conversation" in resp.json()["detail"]


def test_update_simulation_basic(client):
    auth = _signup(client)
    h = auth["headers"]
    create = client.post(
        "/simulations",
        json={"name": f"sim-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    sim_uuid = create.json()["uuid"]

    new_persona = _create_persona(client, h)
    new_scenario = _create_scenario(client, h)
    new_agent = _create_agent(client, h)
    upd = client.put(
        f"/simulations/{sim_uuid}",
        json={
            "name": f"renamed-{uuid.uuid4().hex[:6]}",
            "agent_uuid": new_agent["uuid"],
            "persona_uuids": [new_persona["uuid"]],
            "scenario_uuids": [new_scenario["uuid"]],
        },
        headers=h,
    )
    assert upd.status_code == 200
    assert len(upd.json()["personas"]) == 1

    # Update with unknown agent → 404
    bad = client.put(
        f"/simulations/{sim_uuid}",
        json={"agent_uuid": "00000000-0000-4000-8000-000000000001"},
        headers=h,
    )
    assert bad.status_code == 404

    # Clear agent with empty string
    clear = client.put(
        f"/simulations/{sim_uuid}",
        json={"agent_uuid": ""},
        headers=h,
    )
    assert clear.status_code == 200

    # Update with bogus persona / scenario uuids
    bad_p = client.put(
        f"/simulations/{sim_uuid}", json={"persona_uuids": ["00000000-0000-4000-8000-000000000001"]}, headers=h
    )
    assert bad_p.status_code == 404
    bad_s = client.put(
        f"/simulations/{sim_uuid}", json={"scenario_uuids": ["00000000-0000-4000-8000-000000000001"]}, headers=h
    )
    assert bad_s.status_code == 404
    bad_e = client.put(
        f"/simulations/{sim_uuid}",
        json={"evaluators": [{"evaluator_uuid": "00000000-0000-4000-8000-000000000001"}]},
        headers=h,
    )
    assert bad_e.status_code == 404

    # 404 / 403 paths
    other = _signup(client)
    assert (
        client.put(
            f"/simulations/{sim_uuid}",
            json={"name": "x"},
            headers=other["headers"],
        ).status_code
        == 403
    )
    assert (
        client.put(
            "/simulations/missing", json={"name": "x"}, headers=h
        ).status_code
        == 404
    )


def test_simulation_runs_listing(client):
    auth = _signup(client)
    h = auth["headers"]
    create = client.post(
        "/simulations",
        json={"name": f"sim-{uuid.uuid4().hex[:6]}"},
        headers=h,
    )
    sim_uuid = create.json()["uuid"]

    # No runs yet → empty list
    runs = client.get(f"/simulations/{sim_uuid}/runs", headers=h)
    assert runs.status_code == 200
    assert runs.json()["runs"] == []

    # 404 / 403
    assert client.get("/simulations/missing/runs", headers=h).status_code == 404
    other = _signup(client)
    assert (
        client.get(
            f"/simulations/{sim_uuid}/runs", headers=other["headers"]
        ).status_code
        == 403
    )

    # delete
    assert client.delete(f"/simulations/{sim_uuid}", headers=h).status_code == 200
    # again 404
    assert client.delete(f"/simulations/{sim_uuid}", headers=h).status_code == 404
    # missing
    assert client.delete("/simulations/missing", headers=h).status_code == 404
    # other-user delete
    create2 = client.post(
        "/simulations", json={"name": f"sim-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()
    assert (
        client.delete(
            f"/simulations/{create2['uuid']}", headers=other["headers"]
        ).status_code
        == 403
    )


# ---------------------------------------------------------------------------
# Run a simulation (queued path, no thread)
# ---------------------------------------------------------------------------


def test_run_simulation_validation_errors(client, monkeypatch):
    auth = _signup(client)
    h = auth["headers"]

    # No simulation
    assert (
        client.post(
            "/simulations/missing/run", json={"type": "text"}, headers=h
        ).status_code
        == 404
    )

    # Simulation has no agent → 400
    create = client.post(
        "/simulations",
        json={"name": f"sim-{uuid.uuid4().hex[:6]}"},
        headers=h,
    ).json()
    no_agent = client.post(
        f"/simulations/{create['uuid']}/run", json={"type": "text"}, headers=h
    )
    assert no_agent.status_code == 400

    # Other-user denied
    other = _signup(client)
    assert (
        client.post(
            f"/simulations/{create['uuid']}/run",
            json={"type": "text"},
            headers=other["headers"],
        ).status_code
        == 403
    )

    # Wire up an agent + verify "no personas" branch
    agent = _create_agent(client, h)
    client.put(
        f"/simulations/{create['uuid']}",
        json={"agent_uuid": agent["uuid"]},
        headers=h,
    )
    monkeypatch.setenv("S3_OUTPUT_BUCKET", "test-bucket")
    no_personas = client.post(
        f"/simulations/{create['uuid']}/run", json={"type": "text"}, headers=h
    )
    assert no_personas.status_code == 400

    # Wire up a persona + verify "no scenarios"
    persona = _create_persona(client, h)
    client.put(
        f"/simulations/{create['uuid']}",
        json={"persona_uuids": [persona["uuid"]]},
        headers=h,
    )
    no_scenarios = client.post(
        f"/simulations/{create['uuid']}/run", json={"type": "text"}, headers=h
    )
    assert no_scenarios.status_code == 400


def test_run_simulation_queued_path(client, monkeypatch):
    auth = _signup(client)
    h = auth["headers"]
    agent = _create_agent(client, h)
    persona = _create_persona(client, h)
    scenario = _create_scenario(client, h)
    create = client.post(
        "/simulations",
        json={
            "name": f"sim-{uuid.uuid4().hex[:6]}",
            "agent_uuid": agent["uuid"],
            "persona_uuids": [persona["uuid"]],
            "scenario_uuids": [scenario["uuid"]],
        },
        headers=h,
    ).json()

    monkeypatch.setenv("S3_OUTPUT_BUCKET", "test-bucket")
    with patch("routers.simulations.can_start_simulation_job", return_value=False), patch(
        "threading.Thread"
    ):
        resp = client.post(
            f"/simulations/{create['uuid']}/run",
            json={"type": "text"},
            headers=h,
        )
    assert resp.status_code == 200
    job_uuid = resp.json()["task_id"]
    assert resp.json()["status"] == "queued"

    # GET run status
    got = client.get(f"/simulations/run/{job_uuid}", headers=h)
    assert got.status_code == 200
    assert got.json()["status"] == "queued"

    # GET unknown run
    assert (
        client.get("/simulations/run/missing", headers=h).status_code == 404
    )

    # Visibility toggle
    on = client.patch(
        f"/simulations/run/{job_uuid}/visibility",
        json={"is_public": True},
        headers=h,
    )
    assert on.status_code == 200
    share_token = on.json()["share_token"]
    assert share_token
    off = client.patch(
        f"/simulations/run/{job_uuid}/visibility",
        json={"is_public": False},
        headers=h,
    )
    assert off.status_code == 200
    assert off.json()["share_token"] is None
    assert db.get_simulation_job_by_share_token(share_token) is None
    # Turning sharing back on brings back the same link
    on_again = client.patch(
        f"/simulations/run/{job_uuid}/visibility",
        json={"is_public": True},
        headers=h,
    )
    assert on_again.json()["share_token"] == share_token
    assert db.get_simulation_job_by_share_token(share_token) is not None
    assert (
        client.patch(
            "/simulations/run/missing/visibility",
            json={"is_public": True},
            headers=h,
        ).status_code
        == 404
    )

    # Abort a queued (not in-progress) job — should 400
    aborted = client.post(
        f"/simulations/run/{job_uuid}/abort", headers=h
    )
    assert aborted.status_code == 400

    # Delete run
    deleted = client.delete(f"/simulations/run/{job_uuid}", headers=h)
    assert deleted.status_code == 200
    # Already gone
    assert client.delete(f"/simulations/run/{job_uuid}", headers=h).status_code == 404
    assert client.delete("/simulations/run/missing", headers=h).status_code == 404


def _set_job_timestamps(job_uuid, created_at, updated_at):
    import db

    with db.get_db_connection() as conn:
        conn.execute(
            "UPDATE simulation_jobs SET created_at = ?, updated_at = ? WHERE uuid = ?",
            (created_at, updated_at, job_uuid),
        )
        conn.commit()


def test_simulation_runs_slim_ordering_and_naming(client):
    """Runs list numbers by creation order (Run 1 = oldest) yet returns
    most-recently-updated first, so the two orderings can diverge."""
    import db

    auth = _signup(client)
    h = auth["headers"]
    sim_uuid = client.post(
        "/simulations", json={"name": f"sim-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()["uuid"]

    # Created oldest→newest: A, B, C. Updated so C is freshest, then A, then B.
    job_a = db.create_simulation_job(sim_uuid, "text", status="done")
    job_b = db.create_simulation_job(sim_uuid, "voice", status="failed")
    job_c = db.create_simulation_job(sim_uuid, "text", status="in_progress")
    _set_job_timestamps(job_a, "2024-01-01 00:00:00", "2024-01-02 00:00:00")
    _set_job_timestamps(job_b, "2024-01-01 00:00:01", "2024-01-01 12:00:00")
    _set_job_timestamps(job_c, "2024-01-01 00:00:02", "2024-01-03 00:00:00")

    resp = client.get(f"/simulations/{sim_uuid}/runs", headers=h)
    assert resp.status_code == 200
    runs = resp.json()["runs"]
    assert len(runs) == 3

    by_uuid = {r["uuid"]: r for r in runs}
    # Names follow creation order regardless of position in the list.
    assert by_uuid[job_a]["name"] == "Run 1"
    assert by_uuid[job_b]["name"] == "Run 2"
    assert by_uuid[job_c]["name"] == "Run 3"

    # List order is most-recently-updated first: C, A, B.
    assert [r["uuid"] for r in runs] == [job_c, job_a, job_b]
    assert [r["name"] for r in runs] == ["Run 3", "Run 1", "Run 2"]

    assert by_uuid[job_a]["status"] == "done"
    assert by_uuid[job_a]["type"] == "text"
    assert by_uuid[job_b]["status"] == "failed"
    assert by_uuid[job_b]["type"] == "voice"
    assert by_uuid[job_c]["status"] == "in_progress"
    assert by_uuid[job_c]["updated_at"] == "2024-01-03 00:00:00"

    # Slim contract: exactly these keys, no heavy blobs.
    for r in runs:
        assert set(r.keys()) == {"uuid", "name", "status", "type", "updated_at"}
        assert "results" not in r
        assert "details" not in r


def test_simulation_runs_does_not_ship_heavy_blobs(client):
    """The slim summary path must never serialize a job's transcript results
    or config details into the list response."""
    import db

    auth = _signup(client)
    h = auth["headers"]
    sim_uuid = client.post(
        "/simulations", json={"name": f"sim-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()["uuid"]

    transcript_sentinel = "HEAVY_TRANSCRIPT_SENTINEL_" + uuid.uuid4().hex
    config_sentinel = "HEAVY_CONFIG_SENTINEL_" + uuid.uuid4().hex
    heavy_results = {
        "conversation": [
            {"role": "user", "content": transcript_sentinel} for _ in range(50)
        ],
        "judge_output": {"reasoning": transcript_sentinel},
    }
    heavy_details = {
        "config": {"system_prompt": config_sentinel, "pid": 1234},
        "blob": [config_sentinel] * 50,
    }
    for _ in range(3):
        db.create_simulation_job(
            sim_uuid, "text", status="done",
            details=heavy_details, results=heavy_results,
        )

    resp = client.get(f"/simulations/{sim_uuid}/runs", headers=h)
    assert resp.status_code == 200
    body = resp.text
    assert transcript_sentinel not in body
    assert config_sentinel not in body
    assert len(resp.json()["runs"]) == 3


def test_run_simulation_voice_connection_blocked(client, monkeypatch):
    """An agent_url-mode (connection) agent cannot run voice sims."""
    auth = _signup(client)
    h = auth["headers"]
    # Create connection-mode agent with verified flag and agent_url
    agent = client.post(
        "/agents",
        json={
            "name": f"conn-{uuid.uuid4().hex[:6]}",
            "type": "connection",
            "config": {
                "agent_url": "https://example.com/agent",
                "connection_verified": True,
            },
        },
        headers=h,
    ).json()
    persona = _create_persona(client, h)
    scenario = _create_scenario(client, h)
    create = client.post(
        "/simulations",
        json={
            "name": f"sim-{uuid.uuid4().hex[:6]}",
            "agent_uuid": agent["uuid"],
            "persona_uuids": [persona["uuid"]],
            "scenario_uuids": [scenario["uuid"]],
        },
        headers=h,
    ).json()

    monkeypatch.setenv("S3_OUTPUT_BUCKET", "test-bucket")
    resp = client.post(
        f"/simulations/{create['uuid']}/run",
        json={"type": "voice"},
        headers=h,
    )
    assert resp.status_code == 400


def test_run_simulation_text_accepts_default_inputs(client, monkeypatch):
    """A connection agent with custom fields can run a text simulation."""
    auth = _signup(client)
    h = auth["headers"]
    agent = client.post(
        "/agents",
        json={
            "name": f"conn-{uuid.uuid4().hex[:6]}",
            "type": "connection",
            "config": {
                "agent_url": "https://example.com/agent",
                "connection_verified": True,
                "default_inputs": {"foo": "bar"},
            },
        },
        headers=h,
    ).json()
    persona = _create_persona(client, h)
    scenario = _create_scenario(client, h)
    create = client.post(
        "/simulations",
        json={
            "name": f"sim-{uuid.uuid4().hex[:6]}",
            "agent_uuid": agent["uuid"],
            "persona_uuids": [persona["uuid"]],
            "scenario_uuids": [scenario["uuid"]],
        },
        headers=h,
    ).json()

    monkeypatch.setenv("S3_OUTPUT_BUCKET", "test-bucket")
    with patch("routers.simulations.can_start_simulation_job", return_value=True), patch(
        "threading.Thread"
    ):
        resp = client.post(
            f"/simulations/{create['uuid']}/run",
            json={"type": "text"},
            headers=h,
        )
    assert resp.status_code == 200, resp.text


@pytest.mark.parametrize("env", [None, {"OPENAI_API_KEY": "sk-org"}])
@pytest.mark.parametrize("sim_type", ["text", "voice"])
def test_simulation_spawns_with_the_workspace_provider_env(sim_type, env):
    import os
    from pathlib import Path
    from unittest.mock import MagicMock

    import db
    from routers.simulations import run_simulation_task

    user_uuid = db.create_user("P", "K", f"pk-{os.urandom(4).hex()}@x.com")
    org_uuid = db.get_personal_org_for_user(user_uuid)["uuid"]
    sim_uuid = db.create_simulation(
        name=f"sim-{os.urandom(4).hex()}", org_uuid=org_uuid, user_id=user_uuid
    )
    job_uuid = db.create_simulation_job(
        simulation_id=sim_uuid, job_type=sim_type, status="in_progress"
    )
    agent = {"uuid": "a", "name": "Agent", "config": {}, "org_uuid": org_uuid}
    seen = {}

    def fake_env(org):
        seen["org"] = org
        return env

    def popen(cmd, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    with patch("routers.simulations.provider_env", side_effect=fake_env), patch(
        "routers.simulations.subprocess.Popen", side_effect=popen
    ), patch("routers.simulations.get_s3_client", return_value=MagicMock()), patch(
        "routers.simulations.try_start_queued_simulation_job"
    ):
        run_simulation_task(
            job_uuid, agent,
            [{"uuid": "p1", "name": "Alex", "config": {}}],
            [{"uuid": "s1", "name": "Sc", "description": "d"}],
            [], "b", sim_type,
        )

    assert seen["org"] == org_uuid
    assert seen["env"] == env
    # calibrate reads .env from its cwd upward, so it must never run from src/.
    assert Path(seen["cwd"]).name == "output"


def _bulk_runs(client, h, n, status="done", details=None):
    sim = client.post(
        "/simulations",
        json={"name": f"sim-{uuid.uuid4().hex[:6]}"},
        headers=h,
    ).json()
    return [
        db.create_simulation_job(sim["uuid"], "text", status=status, details=details)
        for _ in range(n)
    ]


def test_bulk_delete_simulation_runs_deletes_every_run(client):
    h = _signup(client)["headers"]
    runs = _bulk_runs(client, h, 2) + _bulk_runs(client, h, 1, status="failed")
    with patch("routers.simulations.try_start_queued_simulation_job") as start:
        resp = client.post(
            "/simulations/runs/bulk-delete",
            json={"run_uuids": runs + [runs[0]]},
            headers=h,
        )
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"deleted_count": 3}
    assert all(db.get_simulation_job(r) is None for r in runs)
    start.assert_not_called()


@pytest.mark.parametrize("bad", ["unknown", "other_workspace"])
def test_bulk_delete_simulation_runs_rejects_whole_batch(client, bad):
    h = _signup(client)["headers"]
    runs = _bulk_runs(client, h, 2)
    bad_id = (
        str(uuid.uuid4())
        if bad == "unknown"
        else _bulk_runs(client, _signup(client)["headers"], 1)[0]
    )
    resp = client.post(
        "/simulations/runs/bulk-delete",
        json={"run_uuids": runs + [bad_id]},
        headers=h,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"]["not_found"] == [bad_id]
    assert resp.json()["detail"]["message"]
    survivors = runs if bad == "unknown" else runs + [bad_id]
    assert all(db.get_simulation_job(r) for r in survivors)


def test_bulk_delete_simulation_runs_stops_running_runs_and_starts_next_once(client):
    h = _signup(client)["headers"]
    running = _bulk_runs(client, h, 2, status="in_progress", details={"pid": 4242})
    calls = []
    with patch(
        "routers.simulations.kill_process_group",
        side_effect=lambda pid, job: calls.append(("kill", pid, job)),
    ), patch(
        "routers.simulations.try_start_queued_simulation_job",
        side_effect=lambda types: calls.append(
            ("start", [db.get_simulation_job(r) for r in running])
        ),
    ):
        resp = client.post(
            "/simulations/runs/bulk-delete",
            json={"run_uuids": running},
            headers=h,
        )
    assert resp.json() == {"deleted_count": 2}
    assert calls[:2] == [("kill", 4242, running[0]), ("kill", 4242, running[1])]
    # The next queued run starts once, after every run is already gone.
    assert calls[2:] == [("start", [None, None])]


def test_bulk_delete_simulation_runs_rejects_empty_list(client):
    h = _signup(client)["headers"]
    resp = client.post("/simulations/runs/bulk-delete", json={"run_uuids": []}, headers=h)
    assert resp.status_code == 422


def test_delete_running_simulation_run_without_pid_starts_next(client):
    h = _signup(client)["headers"]
    [run] = _bulk_runs(client, h, 1, status="in_progress")
    with patch("routers.simulations.kill_process_group") as kill, patch(
        "routers.simulations.try_start_queued_simulation_job"
    ) as start:
        resp = client.delete(f"/simulations/run/{run}", headers=h)
    assert resp.status_code == 200
    kill.assert_not_called()
    start.assert_called_once()


def test_delete_simulation_run_gone_before_delete_is_404(client):
    h = _signup(client)["headers"]
    [run] = _bulk_runs(client, h, 1)
    with patch("routers.simulations.delete_simulation_job", return_value=False):
        assert client.delete(f"/simulations/run/{run}", headers=h).status_code == 404


def _new_simulation(client, h):
    return client.post(
        "/simulations", json={"name": f"sim-{uuid.uuid4().hex[:6]}"}, headers=h
    ).json()["uuid"]


def _run_names(client, h, sim_uuid):
    runs = client.get(f"/simulations/{sim_uuid}/runs", headers=h).json()["runs"]
    return {r["uuid"]: r["name"] for r in runs}


def test_deleting_one_run_keeps_the_other_names(client):
    h = _signup(client)["headers"]
    sim = _new_simulation(client, h)
    a, b, c = [db.create_simulation_job(sim, "text", status="done") for _ in range(3)]
    for i, job in enumerate((a, b, c)):
        _set_job_timestamps(job, f"2024-01-01 00:00:0{i}", f"2024-01-01 00:00:0{i}")

    assert client.delete(f"/simulations/run/{b}", headers=h).status_code == 200

    assert _run_names(client, h, sim) == {a: "Run 1", c: "Run 3"}
    assert client.get(f"/simulations/run/{c}", headers=h).json()["name"] == "Run 3"
    token = uuid.uuid4().hex
    db.update_simulation_job_visibility(c, True, token)
    assert client.get(f"/public/simulation-run/{token}").json()["name"] == "Run 3"


def test_bulk_deleting_runs_keeps_the_other_names(client):
    h = _signup(client)["headers"]
    sim = _new_simulation(client, h)
    jobs = [db.create_simulation_job(sim, "text", status="done") for _ in range(4)]

    resp = client.post(
        "/simulations/runs/bulk-delete",
        json={"run_uuids": [jobs[0], jobs[2]]},
        headers=h,
    )

    assert resp.status_code == 200
    assert _run_names(client, h, sim) == {jobs[1]: "Run 2", jobs[3]: "Run 4"}


def test_deleted_newest_run_number_is_not_reused(client):
    h = _signup(client)["headers"]
    sim = _new_simulation(client, h)
    first, newest = [db.create_simulation_job(sim, "text", status="done") for _ in range(2)]
    db.delete_simulation_job(newest)
    third = db.create_simulation_job(sim, "voice", status="done")
    assert _run_names(client, h, sim) == {first: "Run 1", third: "Run 3"}

    db.delete_simulation_job(first)
    db.delete_simulation_job(third)
    fourth = db.create_simulation_job(sim, "text", status="done")
    assert _run_names(client, h, sim) == {fourth: "Run 4"}
    # Numbering is separate for each simulation.
    other = _new_simulation(client, h)
    job = db.create_simulation_job(other, "text", status="done")
    assert _run_names(client, h, other) == {job: "Run 1"}


def test_aborted_run_keeps_its_name(client):
    h = _signup(client)["headers"]
    sim = _new_simulation(client, h)
    first = db.create_simulation_job(sim, "text", status="done")
    running = db.create_simulation_job(sim, "text", status="in_progress")
    db.delete_simulation_job(first)
    with patch("routers.simulations.try_start_queued_simulation_job"):
        resp = client.post(f"/simulations/run/{running}/abort", headers=h)
    assert resp.json()["name"] == "Run 2"


def test_runs_created_at_the_same_moment_get_different_names(client):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    h = _signup(client)["headers"]
    sim = _new_simulation(client, h)
    barrier = Barrier(8)

    def create(_):
        barrier.wait()
        return db.create_simulation_job(sim, "text", status="done")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(create, range(8)))
    assert sorted(_run_names(client, h, sim).values()) == [f"Run {n}" for n in range(1, 9)]
