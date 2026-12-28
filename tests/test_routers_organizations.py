"""Tests for the organizations (workspaces) router and the underlying
multi-tenant primitives in db.py.

Covers:
  - signup auto-provisions a personal org with the user as owner
  - listing/creating/renaming/switching orgs
  - inviting an existing user vs an unregistered email (stub-user flow)
  - subsequent signup hydrates the stub user and preserves memberships
  - owner cannot be removed; admins can; current_org_uuid resets on removal
"""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from mailer import (
    MEMBER_ADDED_TEMPLATE,
    MEMBER_JOINED_TEMPLATE,
    WORKSPACE_INVITE_TEMPLATE,
)


@pytest.fixture(scope="module")
def app():
    import main as main_mod

    return main_mod.app


@pytest.fixture(scope="module")
def client(app):
    with patch("main.recover_pending_jobs"):
        with TestClient(app) as c:
            yield c


def _signup(client, email_prefix: str = "org", first_name: str = "O"):
    suffix = uuid.uuid4().hex[:8]
    email = f"{email_prefix}-{suffix}@example.com"
    body = client.post(
        "/auth/signup",
        json={
            "first_name": first_name,
            "last_name": "U",
            "email": email,
            "password": "passw0rd",
        },
    ).json()
    return {
        "headers": {"Authorization": f"Bearer {body['access_token']}"},
        "user_uuid": body["user"]["uuid"],
        "email": email,
        "access_token": body["access_token"],
    }


def test_signup_creates_personal_org_with_owner_membership(client):
    auth = _signup(client)
    resp = client.get("/organizations", headers=auth["headers"])
    assert resp.status_code == 200
    orgs = resp.json()
    assert len(orgs) == 1
    personal = orgs[0]
    assert personal["is_personal"] is True
    assert personal["created_by_user_id"] == auth["user_uuid"]
    assert personal["member_role"] == "owner"


def test_new_org_is_provisioned_with_editable_default_forks(client):
    """Both org-creation paths surface an editable fork of every seeded default
    through the API. A fresh org holds only forks, which read as `is_default`
    True (grouped under "Default", still editable) and expose no slug."""
    auth = _signup(client)
    h = auth["headers"]

    # Personal org (created at signup) — only forks yet, so all read as defaults.
    items = client.get("/evaluators", headers=h).json()["items"]
    assert items, "personal org should be provisioned with default forks"
    assert all(e["is_default"] is True for e in items)
    assert all(e.get("slug") is None for e in items)
    assert any(e["name"] == "Safety" for e in items)

    # Explicit workspace (scoped via X-Org-UUID) is provisioned too.
    org = client.post("/organizations", json={"name": "Acme"}, headers=h).json()
    scoped = {**h, "X-Org-UUID": org["uuid"]}
    new_items = client.get("/evaluators", headers=scoped).json()["items"]
    assert any(e["name"] == "Safety" for e in new_items)
    assert all(e["is_default"] is True for e in new_items)


def test_create_and_rename_org(client):
    auth = _signup(client)
    h = auth["headers"]

    create = client.post(
        "/organizations", json={"name": "Acme"}, headers=h
    )
    assert create.status_code == 201
    org = create.json()
    assert org["name"] == "Acme"
    assert org["is_personal"] is False
    assert org["member_role"] == "owner"

    rename = client.patch(
        f"/organizations/{org['uuid']}",
        json={"name": "Acme Inc"},
        headers=h,
    )
    assert rename.status_code == 200
    assert rename.json()["name"] == "Acme Inc"

    # Non-member sees 404
    other = _signup(client)
    other_resp = client.patch(
        f"/organizations/{org['uuid']}",
        json={"name": "Hacked"},
        headers=other["headers"],
    )
    assert other_resp.status_code == 404


def test_a_new_workspace_reads_every_setting_at_its_default(client):
    """Every comparison ran its models at the same time before a workspace
    could remember a choice, so that is what a new workspace starts with."""
    auth = _signup(client)
    org = client.post(
        "/organizations", json={"name": "Parallel"}, headers=auth["headers"]
    ).json()
    defaults = {
        "model_benchmarking": {
            "run_models_in_parallel": True,
            "show_likely_ranges": False,
        },
        "talk_to_agent": {"default_messages_per_day": 200},
        "labelling_jobs": {
            "comments_enabled": True,
            "show_rating_scores": True,
            "reasoning_mode": "optional",
            "welcome_heading": None,
            "welcome_description": None,
            "show_example_image": True,
        },
        "branding": {"primary_colour": None},
    }
    assert org["settings"] == defaults
    assert org["logo_url"] is None

    listed = client.get("/organizations", headers=auth["headers"]).json()
    assert all(o["settings"] == defaults for o in listed)


def test_showing_likely_ranges_is_remembered_beside_the_other_setting(client):
    auth = _signup(client)
    h = auth["headers"]
    org = client.post("/organizations", json={"name": "Ranges"}, headers=h).json()

    resp = client.patch(
        f"/organizations/{org['uuid']}",
        json={"settings": {"model_benchmarking": {"show_likely_ranges": True}}},
        headers=h,
    )
    assert resp.status_code == 200
    assert resp.json()["settings"]["model_benchmarking"] == {
        "run_models_in_parallel": True,
        "show_likely_ranges": True,
    }


def test_the_chat_limit_setting_saves_without_touching_the_other_one(client):
    auth = _signup(client)
    h = auth["headers"]
    org = client.post("/organizations", json={"name": "Chat"}, headers=h).json()
    url = f"/organizations/{org['uuid']}"

    resp = client.patch(
        url, json={"settings": {"talk_to_agent": {"default_messages_per_day": 40}}}, headers=h
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["settings"] == {
        "model_benchmarking": {"run_models_in_parallel": True, "show_likely_ranges": False},
        "talk_to_agent": {"default_messages_per_day": 40},
        "labelling_jobs": {
            "comments_enabled": True,
            "show_rating_scores": True,
            "reasoning_mode": "optional",
            "welcome_heading": None,
            "welcome_description": None,
            "show_example_image": True,
        },
        "branding": {"primary_colour": None},
    }
    for bad in (0, None, "x"):
        refused = client.patch(
            url, json={"settings": {"talk_to_agent": {"default_messages_per_day": bad}}}, headers=h
        )
        assert refused.status_code == 422, bad
    unknown = client.patch(
        url, json={"settings": {"talk_to_agent": {"messages_per_day": 3}}}, headers=h
    )
    assert unknown.status_code == 422


def test_the_labelling_defaults_save_one_at_a_time(client):
    h = _signup(client)["headers"]
    org = client.post("/organizations", json={"name": "Labels"}, headers=h).json()
    url = f"/organizations/{org['uuid']}"

    def save(section):
        return client.patch(url, json={"settings": {"labelling_jobs": section}}, headers=h)

    assert save({"comments_enabled": False}).status_code == 200
    saved = save({"reasoning_mode": "hidden"})
    assert saved.json()["settings"]["labelling_jobs"] == {
        "comments_enabled": False,
        "show_rating_scores": True,
        "reasoning_mode": "hidden",
        "welcome_heading": None,
        "welcome_description": None,
        "show_example_image": True,
    }
    for bad in (
        {"comments_enabled": None},
        {"show_example_image": None},
        {"welcome_heading": "x" * 201},
        {"welcome_description": "x" * 20001},
        {"reasoning_mode": "sometimes"},
        {"comments": False},
    ):
        assert save(bad).status_code == 422, bad


def test_the_chat_limit_default_cannot_pass_the_workspace_maximum(client, monkeypatch):
    from routers import org_limits

    auth = _signup(client)
    h = auth["headers"]
    org = client.post("/organizations", json={"name": "Capped"}, headers=h).json()
    url = f"/organizations/{org['uuid']}"
    body = {"settings": {"talk_to_agent": {"default_messages_per_day": 51}}}

    monkeypatch.setattr(org_limits, "DEFAULT_MAX_CHAT_REPLIES_PER_DAY", 50)
    refused = client.patch(url, json=body, headers=h)
    assert refused.status_code == 422
    assert refused.json()["detail"] == (
        "Messages per day cannot be more than 50, the most your workspace allows"
    )

    # On its own keys a workspace has no maximum.
    import provider_keys

    monkeypatch.setattr(provider_keys, "org_uses_own_keys", lambda o: True)
    assert client.patch(url, json=body, headers=h).status_code == 200


def test_running_models_one_after_another_is_remembered(client):
    auth = _signup(client)
    h = auth["headers"]
    org = client.post("/organizations", json={"name": "Serial"}, headers=h).json()

    resp = client.patch(
        f"/organizations/{org['uuid']}",
        json={"settings": {"model_benchmarking": {"run_models_in_parallel": False}}},
        headers=h,
    )
    assert resp.status_code == 200
    assert resp.json()["settings"]["model_benchmarking"]["run_models_in_parallel"] is False
    # Untouched by a write that only named a setting.
    assert resp.json()["name"] == "Serial"

    reread = client.get("/organizations", headers=h).json()
    saved = next(o for o in reread if o["uuid"] == org["uuid"])
    assert saved["settings"]["model_benchmarking"]["run_models_in_parallel"] is False
    assert saved["name"] == "Serial"


def test_renaming_leaves_the_settings_alone(client):
    auth = _signup(client)
    h = auth["headers"]
    org = client.post("/organizations", json={"name": "Keep"}, headers=h).json()
    client.patch(
        f"/organizations/{org['uuid']}",
        json={"settings": {"model_benchmarking": {"run_models_in_parallel": False}}},
        headers=h,
    )

    renamed = client.patch(
        f"/organizations/{org['uuid']}", json={"name": "Kept"}, headers=h
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "Kept"
    assert (
        renamed.json()["settings"]["model_benchmarking"]["run_models_in_parallel"]
        is False
    )


def test_update_workspace_with_nothing_to_change_is_rejected(client):
    auth = _signup(client)
    h = auth["headers"]
    org = client.post("/organizations", json={"name": "Empty"}, headers=h).json()

    resp = client.patch(f"/organizations/{org['uuid']}", json={}, headers=h)
    assert resp.status_code == 400
    assert "settings" in resp.json()["detail"]


@pytest.mark.parametrize(
    "settings",
    [
        {"model_benchmarking": {"run_models_in_paralel": False}},
        {"model_bencmarking": {"run_models_in_parallel": False}},
        {"model_benchmarking": {"run_models_in_parallel": None}},
        {"model_benchmarking": {"show_likely_ranges": None}},
    ],
    ids=["unknown key", "unknown section", "null parallel", "null ranges"],
)
def test_a_setting_we_do_not_have_is_refused(client, settings):
    """A misspelt setting, or one set to null, is rejected rather than stored
    where nothing reads it or where every later read of the workspace fails."""
    auth = _signup(client)
    h = auth["headers"]
    org = client.post("/organizations", json={"name": "Strict"}, headers=h).json()

    resp = client.patch(
        f"/organizations/{org['uuid']}", json={"settings": settings}, headers=h
    )
    assert resp.status_code == 422

    saved = client.get("/organizations", headers=h).json()
    unchanged = next(o for o in saved if o["uuid"] == org["uuid"])
    assert unchanged["settings"]["model_benchmarking"] == {
        "run_models_in_parallel": True,
        "show_likely_ranges": False,
    }


def test_non_member_cannot_change_the_settings(client):
    owner = _signup(client)
    org = client.post(
        "/organizations", json={"name": "Private"}, headers=owner["headers"]
    ).json()

    other = _signup(client)
    resp = client.patch(
        f"/organizations/{org['uuid']}",
        json={"settings": {"model_benchmarking": {"run_models_in_parallel": False}}},
        headers=other["headers"],
    )
    assert resp.status_code == 404


def test_the_welcome_window_and_colour_save_and_clear_with_null(client):
    h = _signup(client)["headers"]
    org = client.post("/organizations", json={"name": "Brand"}, headers=h).json()
    url = f"/organizations/{org['uuid']}"
    chosen = {
        "labelling_jobs": {
            "welcome_heading": "Welcome",
            "welcome_description": "<p>Read <b>each</b> reply</p>",
            "show_example_image": False,
        },
        "branding": {"primary_colour": "#1a73E8"},
    }
    saved = client.patch(url, json={"settings": chosen}, headers=h).json()["settings"]
    assert saved["labelling_jobs"]["welcome_heading"] == "Welcome"
    assert saved["labelling_jobs"]["welcome_description"] == "<p>Read <b>each</b> reply</p>"
    assert saved["labelling_jobs"]["show_example_image"] is False
    assert saved["branding"] == {"primary_colour": "#1a73E8"}

    cleared = client.patch(
        url,
        json={
            "settings": {
                "labelling_jobs": {"welcome_heading": None, "welcome_description": None},
                "branding": {"primary_colour": None},
            }
        },
        headers=h,
    ).json()["settings"]
    assert cleared["labelling_jobs"]["welcome_heading"] is None
    assert cleared["labelling_jobs"]["welcome_description"] is None
    assert cleared["labelling_jobs"]["show_example_image"] is False
    assert cleared["branding"] == {"primary_colour": None}


@pytest.mark.parametrize(
    "branding",
    [
        {"primary_colour": "red"},
        {"primary_colour": "#12345"},
        {"primary_colour": "#1234567"},
        {"logo_path": "org-logos/x/y.png"},
    ],
)
def test_a_bad_colour_or_a_logo_path_is_refused(client, branding):
    h = _signup(client)["headers"]
    org = client.post("/organizations", json={"name": "Bad"}, headers=h).json()
    resp = client.patch(
        f"/organizations/{org['uuid']}", json={"settings": {"branding": branding}}, headers=h
    )
    assert resp.status_code == 422


def _image(fmt="PNG", size=(120, 100)):
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format=fmt)
    return buffer.getvalue()


def _upload_logo(client, h, org_uuid, data, name="logo.png"):
    with patch("routers.organizations.upload_file_to_s3") as store, patch(
        "utils.generate_presigned_download_url",
        side_effect=lambda key, **_: f"https://signed/{key}",
    ):
        resp = client.post(
            f"/organizations/{org_uuid}/logo", files={"file": (name, data)}, headers=h
        )
        listed = client.get("/organizations", headers=h).json()
    return resp, store, listed


@pytest.mark.parametrize("fmt, extension", [("PNG", ".png"), ("JPEG", ".jpg")])
def test_a_logo_is_stored_and_signed_until_it_is_deleted(client, fmt, extension):
    h = _signup(client)["headers"]
    org = client.post("/organizations", json={"name": "Logo"}, headers=h).json()

    resp, store, listed = _upload_logo(client, h, org["uuid"], _image(fmt), name="x.bin")
    assert resp.status_code == 200, resp.text
    path = store.call_args.args[3]
    assert path.startswith(f"org-logos/{org['uuid']}/") and path.endswith(extension)
    assert resp.json()["logo_url"] == f"https://signed/{path}"
    assert resp.json()["member_role"] == "owner"
    assert "logo_path" not in resp.json()["settings"]["branding"]
    assert next(o for o in listed if o["uuid"] == org["uuid"])["logo_url"] == f"https://signed/{path}"

    deleted = client.delete(f"/organizations/{org['uuid']}/logo", headers=h)
    assert deleted.status_code == 200
    assert deleted.json()["logo_url"] is None


@pytest.mark.parametrize(
    "data, detail",
    [
        (_image(size=(99, 300)), "Choose a PNG or JPG that is at least 100 × 100 px"),
        (_image("GIF"), "Choose a PNG or JPG that is 5 MB or smaller"),
        (b"not an image", "Choose a PNG or JPG that is 5 MB or smaller"),
        (_image()[:40], "Choose a PNG or JPG that is 5 MB or smaller"),
    ],
    ids=["too small", "gif", "not an image", "cut short"],
)
def test_a_logo_that_is_not_a_big_enough_png_or_jpg_is_refused(client, data, detail):
    h = _signup(client)["headers"]
    org = client.post("/organizations", json={"name": "NoLogo"}, headers=h).json()
    resp, store, _ = _upload_logo(client, h, org["uuid"], data)
    assert resp.status_code == 400
    assert resp.json()["detail"] == detail
    store.assert_not_called()


def test_a_logo_over_5_mb_is_refused(client):
    h = _signup(client)["headers"]
    org = client.post("/organizations", json={"name": "Huge"}, headers=h).json()
    with patch("routers.organizations.MAX_LOGO_BYTES", 10):
        resp, store, _ = _upload_logo(client, h, org["uuid"], _image())
    assert resp.status_code == 413
    assert resp.json()["detail"] == "Choose a PNG or JPG that is 5 MB or smaller"
    store.assert_not_called()


def test_non_member_cannot_change_the_logo(client):
    owner = _signup(client)
    org = client.post("/organizations", json={"name": "Mine"}, headers=owner["headers"]).json()
    other = _signup(client)["headers"]
    resp, store, _ = _upload_logo(client, other, org["uuid"], _image())
    assert resp.status_code == 404
    store.assert_not_called()
    assert client.delete(f"/organizations/{org['uuid']}/logo", headers=other).status_code == 404


def test_personal_org_lookup_is_implicit_default(client):
    """No `current_org_uuid` is persisted; the personal org is resolved
    on-demand via `get_personal_org_for_user`. Verify it returns the auto-
    provisioned org from signup."""
    import db

    auth = _signup(client)
    personal = db.get_personal_org_for_user(auth["user_uuid"])
    assert personal is not None
    assert personal["is_personal"] is True
    assert personal["created_by_user_id"] == auth["user_uuid"]


def test_add_existing_user_as_member(client):
    owner = _signup(client)
    member_auth = _signup(client, email_prefix="invitee")

    org = client.post(
        "/organizations", json={"name": "Team A"}, headers=owner["headers"]
    ).json()

    resp = client.post(
        f"/organizations/{org['uuid']}/members",
        json={"email": member_auth["email"]},
        headers=owner["headers"],
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["role"] == "admin"

    # Invitee now sees the org in their list
    listing = client.get("/organizations", headers=member_auth["headers"]).json()
    assert any(o["uuid"] == org["uuid"] for o in listing)

    # Duplicate invite → 400
    dup = client.post(
        f"/organizations/{org['uuid']}/members",
        json={"email": member_auth["email"]},
        headers=owner["headers"],
    )
    assert dup.status_code == 400


def test_invite_email_case_insensitive_hydration(client):
    """Invite stores the email lowercased; signup must hydrate the same stub
    even if the user types a differently-cased email."""
    owner = _signup(client)
    stub_email_lower = f"mixedcase-{uuid.uuid4().hex[:8]}@example.com"
    stub_email_mixed = stub_email_lower.replace("mixedcase", "MixedCase")

    org = client.post(
        "/organizations", json={"name": "Casing"}, headers=owner["headers"]
    ).json()
    client.post(
        f"/organizations/{org['uuid']}/members",
        json={"email": stub_email_mixed},
        headers=owner["headers"],
    )

    # Stub signs up with UPPER variation — should hydrate, not create new.
    signup = client.post(
        "/auth/signup",
        json={
            "first_name": "Mixed",
            "last_name": "Case",
            "email": stub_email_mixed.upper(),
            "password": "passw0rd",
        },
    )
    assert signup.status_code == 200, signup.text
    headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
    listing = client.get("/organizations", headers=headers).json()
    # Pre-invited org appears alongside the personal one.
    assert any(o["uuid"] == org["uuid"] for o in listing)


def test_invite_unregistered_email_creates_stub_user(client):
    owner = _signup(client)
    stub_email = f"stub-{uuid.uuid4().hex[:8]}@example.com"

    org = client.post(
        "/organizations", json={"name": "Pre-invite"}, headers=owner["headers"]
    ).json()

    resp = client.post(
        f"/organizations/{org['uuid']}/members",
        json={"email": stub_email},
        headers=owner["headers"],
    )
    assert resp.status_code == 201, resp.text

    # Now stub user signs up via password — should hydrate, not 409, and on
    # login they should see the pre-invited org.
    signup = client.post(
        "/auth/signup",
        json={
            "first_name": "Stub",
            "last_name": "User",
            "email": stub_email,
            "password": "passw0rd",
        },
    )
    assert signup.status_code == 200, signup.text
    new_headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}

    listing = client.get("/organizations", headers=new_headers).json()
    org_uuids = [o["uuid"] for o in listing]
    assert org["uuid"] in org_uuids
    # And they got their own personal org too.
    assert any(o["is_personal"] for o in listing)

    # Second signup with the same email after hydration → 409.
    dup_signup = client.post(
        "/auth/signup",
        json={
            "first_name": "Stub",
            "last_name": "User",
            "email": stub_email,
            "password": "passw0rd",
        },
    )
    assert dup_signup.status_code == 409


def test_remove_member_and_owner_immutable(client):
    owner = _signup(client)
    member = _signup(client, email_prefix="rm")

    org = client.post(
        "/organizations", json={"name": "Team RM"}, headers=owner["headers"]
    ).json()
    client.post(
        f"/organizations/{org['uuid']}/members",
        json={"email": member["email"]},
        headers=owner["headers"],
    )

    # Owner cannot be removed
    bad = client.delete(
        f"/organizations/{org['uuid']}/members/{owner['user_uuid']}",
        headers=owner["headers"],
    )
    assert bad.status_code == 400

    # Admin removal works
    rm = client.delete(
        f"/organizations/{org['uuid']}/members/{member['user_uuid']}",
        headers=owner["headers"],
    )
    assert rm.status_code == 204

    # Removed member can no longer see the org
    listing = client.get("/organizations", headers=member["headers"]).json()
    assert not any(o["uuid"] == org["uuid"] for o in listing)


def test_members_list_only_visible_to_members(client):
    owner = _signup(client)
    outsider = _signup(client, email_prefix="out")

    org = client.post(
        "/organizations", json={"name": "Private"}, headers=owner["headers"]
    ).json()

    ok = client.get(
        f"/organizations/{org['uuid']}/members", headers=owner["headers"]
    )
    assert ok.status_code == 200
    assert len(ok.json()) == 1
    assert ok.json()[0]["role"] == "owner"

    denied = client.get(
        f"/organizations/{org['uuid']}/members",
        headers=outsider["headers"],
    )
    assert denied.status_code == 404


def test_superadmin_can_manage_org_without_membership(client, monkeypatch):
    """Superadmin bypass: a user matching SUPERADMIN_EMAIL can list members,
    add a member, and rename any existing org without being in org_members.
    """
    import auth_utils

    owner = _signup(client)
    outsider = _signup(client, email_prefix="superadmin")
    invitee = _signup(client, email_prefix="invitee-by-admin")

    org = client.post(
        "/organizations", json={"name": "Customer Org"}, headers=owner["headers"]
    ).json()

    # Promote outsider to superadmin via env override.
    monkeypatch.setattr(auth_utils, "SUPERADMIN_EMAIL", outsider["email"])

    # Listing members works even though outsider is not a member.
    listing = client.get(
        f"/organizations/{org['uuid']}/members", headers=outsider["headers"]
    )
    assert listing.status_code == 200

    # Adding a member works.
    added = client.post(
        f"/organizations/{org['uuid']}/members",
        json={"email": invitee["email"]},
        headers=outsider["headers"],
    )
    assert added.status_code == 201

    # Renaming works.
    renamed = client.patch(
        f"/organizations/{org['uuid']}",
        json={"name": "Customer Org Renamed"},
        headers=outsider["headers"],
    )
    assert renamed.status_code == 200

    # Bypass requires the org to actually exist.
    missing = client.patch(
        "/organizations/00000000-0000-0000-0000-000000000000",
        json={"name": "ghost"},
        headers=outsider["headers"],
    )
    assert missing.status_code == 404


def test_per_org_unique_indexes_exist_after_init(client):
    """The per-org partial unique indexes (`idx_*_org_name_active`) must be
    created on a fresh DB — i.e. they're created AFTER the `ALTER TABLE ...
    ADD COLUMN org_uuid` migration. Earlier ordering had them run first;
    SQLite would silently fail on `no such column: org_uuid`."""
    import db

    expected = {
        "idx_tests_org_name_active",
        "idx_agents_org_name_active",
        "idx_tools_org_name_active",
        "idx_personas_org_name_active",
        "idx_scenarios_org_name_active",
        "idx_simulations_org_name_active",
        "idx_annotation_tasks_org_name_active",
        "idx_annotators_org_name_active",
        "idx_evaluators_org_name_active",
    }
    with db.get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND name LIKE 'idx_%_org_name_active'"
        )
        present = {row["name"] for row in cursor.fetchall()}
    missing = expected - present
    assert not missing, f"missing per-org unique indexes: {sorted(missing)}"


def test_email_normalization_round_trip(client):
    """Every write path (signup, Google login, invite) and every read path
    (login lookup) must agree on the same normalized email so a user
    registered with mixed-case can be invited / looked up consistently."""
    import db

    suffix = uuid.uuid4().hex[:8]
    mixed = f"User-{suffix}@Example.COM"
    lowered = mixed.strip().lower()

    # Helper is the single source of truth.
    assert db.normalize_email(mixed) == lowered
    assert db.normalize_email(f"  {mixed}  ") == lowered
    assert db.normalize_email(None) == ""

    # Signup with mixed case stores lowercased; login with any casing finds it.
    signup = client.post(
        "/auth/signup",
        json={
            "first_name": "F",
            "last_name": "L",
            "email": mixed,
            "password": "passw0rd",
        },
    )
    assert signup.status_code == 200
    stored = db.get_user_by_email(mixed.upper())
    assert stored is not None
    assert stored["email"] == lowered


def test_add_organization_member_rejects_phantom_org(client):
    """`add_organization_member` must validate that `org_uuid` references an
    existing non-deleted org. The API path is already gated by membership, but
    the helper itself should refuse phantom UUIDs so future callers (admin
    scripts, backfills, new endpoints) can't quietly create orphan rows."""
    import db

    with pytest.raises(ValueError, match="organization not found"):
        db.add_organization_member(
            org_uuid="00000000-0000-0000-0000-000000000000",
            email=f"phantom-{uuid.uuid4().hex[:8]}@example.com",
        )


def test_init_db_backfill_is_idempotent(client):
    """Re-running init_db on an already-migrated DB must not create duplicate
    personal orgs or double-tag entity rows."""
    import db

    # Snapshot org count before
    auth = _signup(client)
    before = db.list_organizations_for_user(auth["user_uuid"])
    assert len(before) == 1

    db.init_db()
    db.init_db()

    after = db.list_organizations_for_user(auth["user_uuid"])
    assert len(after) == 1
    assert after[0]["uuid"] == before[0]["uuid"]


def _new_org(client, auth, name="Invite Co"):
    return client.post("/organizations", json={"name": name}, headers=auth["headers"]).json()["uuid"]


def test_invite_link_create_read_replace_and_revoke(client):
    owner = _signup(client, "inv-owner")
    org_uuid = _new_org(client, owner)

    assert client.get(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).status_code == 404

    created = client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"])
    assert created.status_code == 201
    token = created.json()["token"]
    assert created.json()["created_at"]

    read = client.get(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"])
    # What create returned must be what the workspace actually stored.
    assert read.status_code == 200 and read.json() == created.json()

    replaced = client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).json()["token"]
    assert replaced != token
    assert client.get(f"/public/invite/{token}").status_code == 404
    assert client.get(f"/public/invite/{replaced}").json() == {"organization_name": "Invite Co"}

    assert client.delete(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).status_code == 204
    assert client.get(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).status_code == 404
    assert client.get(f"/public/invite/{replaced}").status_code == 404


def test_invite_link_requires_membership(client):
    owner = _signup(client, "inv-owner2")
    stranger = _signup(client, "inv-stranger")
    org_uuid = _new_org(client, owner)
    client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"])

    for call in (
        lambda: client.get(f"/organizations/{org_uuid}/invite-link", headers=stranger["headers"]),
        lambda: client.post(f"/organizations/{org_uuid}/invite-link", headers=stranger["headers"]),
        lambda: client.delete(f"/organizations/{org_uuid}/invite-link", headers=stranger["headers"]),
    ):
        assert call().status_code == 404


def test_accept_invite_adds_admin_and_is_idempotent(client):
    owner = _signup(client, "inv-owner3")
    joiner = _signup(client, "inv-joiner")
    org_uuid = _new_org(client, owner, name="Joinable")
    token = client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).json()["token"]

    resp = client.post(f"/invites/{token}/accept", headers=joiner["headers"])
    assert resp.status_code == 200
    body = resp.json()
    assert body["uuid"] == org_uuid and body["name"] == "Joinable"
    assert body["member_role"] == "admin" and body["is_personal"] is False

    again = client.post(f"/invites/{token}/accept", headers=joiner["headers"])
    assert again.status_code == 200 and again.json()["member_role"] == "admin"

    members = client.get(f"/organizations/{org_uuid}/members", headers=owner["headers"]).json()
    assert sum(1 for m in members if m["user_id"] == joiner["user_uuid"]) == 1


def test_accept_invite_rejects_dead_token_and_keeps_members_after_revoke(client):
    owner = _signup(client, "inv-owner4")
    joiner = _signup(client, "inv-joiner2")
    latecomer = _signup(client, "inv-late")
    org_uuid = _new_org(client, owner)
    token = client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).json()["token"]
    client.post(f"/invites/{token}/accept", headers=joiner["headers"])

    client.delete(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"])
    assert client.post(f"/invites/{token}/accept", headers=latecomer["headers"]).status_code == 404
    assert client.post(f"/invites/{uuid.uuid4()}/accept", headers=latecomer["headers"]).status_code == 404

    # Revoking the link does not remove anyone who already joined through it.
    assert client.get(f"/organizations/{org_uuid}/members", headers=joiner["headers"]).status_code == 200


def test_accept_invite_restores_a_removed_member(client):
    owner = _signup(client, "inv-owner5")
    joiner = _signup(client, "inv-rejoin")
    org_uuid = _new_org(client, owner)
    token = client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).json()["token"]

    client.post(f"/invites/{token}/accept", headers=joiner["headers"])
    client.delete(
        f"/organizations/{org_uuid}/members/{joiner['user_uuid']}", headers=owner["headers"]
    )
    assert client.get(f"/organizations/{org_uuid}/members", headers=joiner["headers"]).status_code == 404

    assert client.post(f"/invites/{token}/accept", headers=joiner["headers"]).status_code == 200
    assert client.get(f"/organizations/{org_uuid}/members", headers=joiner["headers"]).status_code == 200


def test_invite_link_is_never_exposed_on_the_workspace_response(client):
    owner = _signup(client, "inv-owner6")
    org_uuid = _new_org(client, owner)
    client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"])
    for org in client.get("/organizations", headers=owner["headers"]).json():
        assert "invite_token" not in org


def test_create_invite_link_404s_when_the_workspace_vanished(client, monkeypatch):
    owner = _signup(client, "inv-owner7")
    org_uuid = _new_org(client, owner)
    monkeypatch.setattr("routers.organizations.create_org_invite", lambda _: None)
    resp = client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"])
    assert resp.status_code == 404


def test_create_org_invite_returns_nothing_for_an_unknown_workspace():
    from db import create_org_invite, get_org_invite, revoke_org_invite

    missing = str(uuid.uuid4())
    assert create_org_invite(missing) is None
    assert get_org_invite(missing) is None
    revoke_org_invite(missing)


@pytest.fixture
def sent_emails(monkeypatch):
    sent = []
    monkeypatch.setattr(
        "routers.organizations.send_email",
        lambda to, template, variables: sent.append(
            {"to": to, "template": template, "variables": variables}
        ),
    )
    monkeypatch.setattr("routers.organizations.frontend_url", lambda: "https://app.example.com")
    return sent


def test_adding_someone_emails_them_a_link_into_the_workspace(client, sent_emails):
    owner = _signup(client, "mail-owner")
    org_uuid = _new_org(client, owner, name="Mail Co")
    invitee = f"nobody-{uuid.uuid4().hex[:8]}@example.com"

    resp = client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": invitee},
        headers=owner["headers"],
    )
    assert resp.status_code == 201, resp.text

    assert len(sent_emails) == 1
    mail = sent_emails[0]
    assert mail["to"] == invitee
    assert mail["template"] == WORKSPACE_INVITE_TEMPLATE
    assert mail["variables"]["WORKSPACE"] == "Mail Co"
    assert mail["variables"]["URL"] == f"https://app.example.com/{org_uuid}/agents"
    assert mail["variables"]["INVITER"] == "O U"


def test_someone_who_already_has_an_account_gets_the_same_email(client, sent_emails):
    """The person is a member either way, so both cases read alike and land alike."""
    owner = _signup(client, "mail-owner2")
    member = _signup(client, "mail-invitee")
    org_uuid = _new_org(client, owner, name="Mail Co Two")

    resp = client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": member["email"]},
        headers=owner["headers"],
    )
    assert resp.status_code == 201, resp.text

    assert len(sent_emails) == 1
    mail = sent_emails[0]
    assert mail["to"] == member["email"]
    assert mail["template"] == WORKSPACE_INVITE_TEMPLATE
    assert mail["variables"]["WORKSPACE"] == "Mail Co Two"
    assert mail["variables"]["URL"] == f"https://app.example.com/{org_uuid}/agents"


def test_a_second_workspace_links_to_that_second_workspace(client, sent_emails):
    first = _signup(client, "mail-owner3")
    second = _signup(client, "mail-owner4")
    invitee = f"stubmail-{uuid.uuid4().hex[:8]}@example.com"

    first_org = _new_org(client, first, name="First Co")
    second_org = _new_org(client, second, name="Second Co")
    client.post(
        f"/organizations/{first_org}/members",
        json={"email": invitee},
        headers=first["headers"],
    )
    client.post(
        f"/organizations/{second_org}/members",
        json={"email": invitee},
        headers=second["headers"],
    )

    assert len(sent_emails) == 2
    assert sent_emails[0]["variables"]["URL"] == f"https://app.example.com/{first_org}/agents"
    assert sent_emails[1]["variables"]["WORKSPACE"] == "Second Co"
    assert sent_emails[1]["variables"]["URL"] == f"https://app.example.com/{second_org}/agents"


def test_a_failed_add_sends_nothing(client, sent_emails):
    owner = _signup(client, "mail-owner5")
    member = _signup(client, "mail-invitee2")
    org_uuid = _new_org(client, owner, name="Dup Co")

    client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": member["email"]},
        headers=owner["headers"],
    )
    sent_emails.clear()

    dup = client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": member["email"]},
        headers=owner["headers"],
    )
    assert dup.status_code == 400
    assert sent_emails == []


def test_names_reach_the_mailer_unescaped(client, sent_emails, monkeypatch):
    """The mailer strips markup itself, so escaping here would put `&amp;` in the
    subject the template renders."""
    owner = _signup(client, "mail-owner6")
    org_uuid = _new_org(client, owner, name="Tom & Jerry <Labs>")
    monkeypatch.setattr(
        "routers.organizations.get_user",
        lambda _: {"first_name": "Ann & <b>Bo</b>", "last_name": "O'Neil"},
    )
    invitee = f"plus+tag-{uuid.uuid4().hex[:8]}@example.com"

    resp = client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": invitee},
        headers=owner["headers"],
    )
    assert resp.status_code == 201, resp.text

    variables = sent_emails[0]["variables"]
    assert variables["WORKSPACE"] == "Tom & Jerry <Labs>"
    assert variables["INVITER"] == "Ann & <b>Bo</b> O'Neil"
    assert "&amp;" not in variables["WORKSPACE"]
    assert "&amp;" not in variables["INVITER"]
    assert variables["URL"] == f"https://app.example.com/{org_uuid}/agents"


def test_the_invite_goes_to_the_tidied_up_address(client, sent_emails):
    """A stray space or capital letter must not reach the mail provider."""
    owner = _signup(client, "mail-owner7")
    org_uuid = _new_org(client, owner, name="Padded")
    invitee = f"Mixed-{uuid.uuid4().hex[:8]}@Example.COM"

    resp = client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": f"  {invitee}  "},
        headers=owner["headers"],
    )
    assert resp.status_code == 201, resp.text

    assert [m["to"] for m in sent_emails] == [invitee.lower()]


def test_inviter_falls_back_to_their_email_when_they_have_no_name(
    client, sent_emails, monkeypatch
):
    owner = _signup(client, "mail-owner8")
    org_uuid = _new_org(client, owner, name="Nameless")
    monkeypatch.setattr(
        "routers.organizations.get_user", lambda _: {"email": "boss@example.com"}
    )

    resp = client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": f"fallback-{uuid.uuid4().hex[:8]}@example.com"},
        headers=owner["headers"],
    )
    assert resp.status_code == 201, resp.text
    assert sent_emails[0]["variables"]["INVITER"] == "boss@example.com"


def _owner_with_admin(client, sent_emails, name):
    owner = _signup(client, "notify-owner")
    admin = _signup(client, "notify-admin", first_name="Ravi")
    org_uuid = _new_org(client, owner, name=name)
    client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": admin["email"]},
        headers=owner["headers"],
    )
    sent_emails.clear()
    return owner, admin, org_uuid


def test_owner_adding_someone_does_not_email_the_owner(client, sent_emails):
    owner = _signup(client, "notify-owner")
    org_uuid = _new_org(client, owner, name="Quiet Co")
    client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": f"quiet-{uuid.uuid4().hex[:8]}@example.com"},
        headers=owner["headers"],
    )
    assert [m["template"] for m in sent_emails] == [WORKSPACE_INVITE_TEMPLATE]


def test_admin_adding_someone_tells_the_owner(client, sent_emails):
    owner, admin, org_uuid = _owner_with_admin(client, sent_emails, "Told Co")
    newcomer = _signup(client, "notify-new", first_name="Asha")

    resp = client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": newcomer["email"]},
        headers=admin["headers"],
    )
    assert resp.status_code == 201, resp.text

    assert [m["template"] for m in sent_emails] == [
        WORKSPACE_INVITE_TEMPLATE,
        MEMBER_ADDED_TEMPLATE,
    ]
    mail = sent_emails[1]
    assert mail["to"] == owner["email"]
    assert mail["variables"] == {
        "MEMBER": "Asha U",
        "INVITER": "Ravi U",
        "WORKSPACE": "Told Co",
        "URL": f"https://app.example.com/{org_uuid}/workspace-settings",
    }


def test_owner_is_told_the_email_of_a_person_with_no_name(client, sent_emails):
    _, admin, org_uuid = _owner_with_admin(client, sent_emails, "Stub Co")
    invitee = f"noname-{uuid.uuid4().hex[:8]}@example.com"

    client.post(
        f"/organizations/{org_uuid}/members",
        json={"email": invitee},
        headers=admin["headers"],
    )

    assert sent_emails[1]["variables"]["MEMBER"] == invitee


def test_joining_through_the_link_tells_the_owner(client, sent_emails):
    owner = _signup(client, "notify-owner")
    joiner = _signup(client, "notify-joiner", first_name="Asha")
    org_uuid = _new_org(client, owner, name="Link Co")
    token = client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).json()["token"]

    assert client.post(f"/invites/{token}/accept", headers=joiner["headers"]).status_code == 200

    assert sent_emails == [
        {
            "to": owner["email"],
            "template": MEMBER_JOINED_TEMPLATE,
            "variables": {
                "MEMBER": "Asha U",
                "WORKSPACE": "Link Co",
                "URL": f"https://app.example.com/{org_uuid}/workspace-settings",
            },
        }
    ]


def test_accepting_the_link_again_sends_nothing(client, sent_emails):
    owner = _signup(client, "notify-owner")
    joiner = _signup(client, "notify-joiner")
    org_uuid = _new_org(client, owner, name="Again Co")
    token = client.post(f"/organizations/{org_uuid}/invite-link", headers=owner["headers"]).json()["token"]
    client.post(f"/invites/{token}/accept", headers=joiner["headers"])
    sent_emails.clear()

    assert client.post(f"/invites/{token}/accept", headers=joiner["headers"]).status_code == 200
    assert client.post(f"/invites/{token}/accept", headers=owner["headers"]).status_code == 200
    assert sent_emails == []


def test_current_workspace_matches_the_key_not_the_last_one_opened(client):
    """An API key names exactly one workspace, and /organizations/current says which.

    This is what lets a programmatic client build a web address that opens the
    right workspace instead of whichever one the reader happened to open last.
    """
    owner = _signup(client, "cur")
    h = owner["headers"]

    personal = client.get("/organizations", headers=h).json()[0]
    other = client.post(
        "/organizations", json={"name": "Second workspace"}, headers=h
    ).json()
    assert other["uuid"] != personal["uuid"]

    # A key made while the personal workspace is current belongs to it.
    raw = client.post("/api-keys", json={"name": "ci"}, headers=h).json()["key"]

    r = client.get("/organizations/current", headers={"X-API-Key": raw})
    assert r.status_code == 200, r.text
    assert r.json() == {"uuid": personal["uuid"], "name": personal["name"]}

    # Asking as the signed-in user with no workspace named gives the same one,
    # and naming the other workspace gives that one.
    assert (
        client.get("/organizations/current", headers=h).json()["uuid"]
        == personal["uuid"]
    )
    assert (
        client.get(
            "/organizations/current",
            headers={**h, "X-Org-UUID": other["uuid"]},
        ).json()["uuid"]
        == other["uuid"]
    )


def test_current_workspace_needs_authentication(client):
    # 403, not 401: with no Authorization header at all the bearer scheme
    # rejects the request before the dependency runs. Same as every other
    # endpoint behind get_org_jwt_or_api_key.
    assert client.get("/organizations/current").status_code == 403
    assert (
        client.get(
            "/organizations/current", headers={"X-API-Key": "sk_not_a_real_key"}
        ).status_code
        == 401
    )


def test_current_workspace_is_in_the_public_api(client):
    spec = client.get("/public-api/openapi.json").json()
    assert "/organizations/current" in spec["paths"], sorted(spec["paths"])
