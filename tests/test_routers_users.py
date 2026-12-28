"""Tests for the signed-in user's preferences (`/users/me/preferences`)."""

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


def _headers(client):
    body = client.post(
        "/auth/signup",
        json={
            "first_name": "P",
            "last_name": "U",
            "email": f"prefs-{uuid.uuid4().hex[:8]}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {"Authorization": f"Bearer {body['access_token']}"}


URL = "/users/me/preferences"


def test_defaults_when_nothing_stored(client):
    got = client.get(URL, headers=_headers(client))
    assert got.status_code == 200
    assert got.json() == {
        "theme": None,
        "seen_tours": {},
        "skip_welcome_defaults_question": {},
    }


def test_patch_merges_maps_and_keeps_other_keys(client):
    h = _headers(client)
    client.patch(URL, json={"theme": "dark", "seen_tours": {"a": True}}, headers=h)
    client.patch(URL, json={"seen_tours": {"b": False}}, headers=h)
    out = client.patch(
        URL, json={"skip_welcome_defaults_question": {"t1": True}}, headers=h
    )
    assert out.status_code == 200
    assert out.json() == {
        "theme": "dark",
        "seen_tours": {"a": True, "b": False},
        "skip_welcome_defaults_question": {"t1": True},
    }
    assert client.get(URL, headers=h).json() == out.json()

    cleared = client.patch(URL, json={"theme": None}, headers=h).json()
    assert cleared["theme"] is None
    assert cleared["seen_tours"] == {"a": True, "b": False}


def test_preferences_are_per_user(client):
    client.patch(URL, json={"theme": "light"}, headers=_headers(client))
    assert client.get(URL, headers=_headers(client)).json()["theme"] is None


@pytest.mark.parametrize(
    "body",
    [
        {"colour": "red"},
        {"theme": "blue"},
        {"seen_tours": {"a": "yes"}},
        {"seen_tours": None},
        {"seen_tours": {"x" * 201: True}},
    ],
)
def test_bad_body_is_refused(client, body):
    assert client.patch(URL, json=body, headers=_headers(client)).status_code == 422


def test_too_large_is_refused_and_nothing_saved(client):
    h = _headers(client)
    big = {f"tour-{i:05d}-{'x' * 150}": True for i in range(500)}
    out = client.patch(URL, json={"seen_tours": big}, headers=h)
    assert out.status_code == 413
    assert client.get(URL, headers=h).json()["seen_tours"] == {}


def test_needs_sign_in(client):
    assert client.get(URL).status_code == 403
    assert client.patch(URL, json={}).status_code == 403
    assert client.get(URL, headers={"Authorization": "Bearer nope"}).status_code == 401
