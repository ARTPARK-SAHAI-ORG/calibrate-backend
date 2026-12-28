"""API-key access to datasets: reading one and uploading an item."""

from __future__ import annotations

import io
import uuid
import wave
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from routers import datasets as datasets_router


@pytest.fixture(scope="module")
def client():
    import main as main_mod

    with patch("main.recover_pending_jobs"):
        with TestClient(main_mod.app) as c:
            yield c


@pytest.fixture
def uploads(monkeypatch):
    stored = []
    monkeypatch.setattr(datasets_router, "get_s3_client", lambda: None)
    monkeypatch.setattr(
        datasets_router,
        "upload_file_to_s3",
        lambda _s3, path, bucket, key: stored.append((open(path, "rb").read(), bucket, key)),
    )
    monkeypatch.setattr(datasets_router, "presign_audio_path", lambda p: p)
    return stored


def _signup(client):
    suffix = uuid.uuid4().hex[:8]
    body = client.post(
        "/auth/signup",
        json={
            "first_name": "Ds",
            "last_name": "U",
            "email": f"ds-{suffix}@example.com",
            "password": "passw0rd",
        },
    ).json()
    return {"Authorization": f"Bearer {body['access_token']}"}


def _api_key(client, h):
    created = client.post("/api-keys", json={"name": "formbharo"}, headers=h)
    assert created.status_code == 201, created.text
    return {"X-API-Key": created.json()["key"]}


def _dataset(client, h, dataset_type="stt"):
    resp = client.post(
        "/datasets",
        json={"name": f"ds-{uuid.uuid4().hex[:8]}", "dataset_type": dataset_type},
        headers=h,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["uuid"]


def _new_upload(client, h) -> str:
    """The stored path of a recording this workspace just uploaded through /presigned-url."""
    with patch("main.generate_presigned_upload_url", return_value="https://signed.example/x"):
        resp = client.post(
            "/presigned-url",
            json={"task_type": "stt", "content_type": "audio/wav", "extension": "wav"},
            headers=h,
        )
    assert resp.status_code == 200, resp.text
    return resp.json()["s3_path"]


def _wav(seconds: float, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def _upload(client, headers, dataset_id, data, text="hello"):
    return client.post(
        f"/datasets/{dataset_id}/items/upload",
        files={"audio": ("clip.wav", data, "audio/wav")} if data is not None else None,
        data={"text": text},
        headers=headers,
    )


def test_api_key_uploads_item_and_reads_dataset(client, uploads):
    h = _signup(client)
    key = _api_key(client, h)
    ds = _dataset(client, h)
    client.post(
        f"/datasets/{ds}/items",
        json=[{"audio_path": _new_upload(client, h), "text": "first"}],
        headers=h,
    )
    clip = _wav(2, rate=16000)

    resp = _upload(client, key, ds, clip, text="corrected text")

    assert resp.status_code == 201, resp.text
    item = resp.json()
    assert item["text"] == "corrected text"
    assert item["order_index"] == 1
    [(data, bucket, s3_key)] = uploads
    assert data == clip
    assert bucket == "test-bucket"
    task, media, org, name = s3_key.split("/")
    assert (task, media, len(org)) == ("stt", "media", 36) and name.endswith(".wav")
    assert item["audio_path"] == f"s3://test-bucket/{s3_key}"

    detail = client.get(f"/datasets/{ds}", headers=key)
    assert detail.status_code == 200, detail.text
    assert [i["text"] for i in detail.json()["items"]] == ["first", "corrected text"]


def test_api_key_creates_dataset_in_its_workspace(client, uploads):
    h = _signup(client)
    key = _api_key(client, h)
    name = f"agent-{uuid.uuid4().hex[:8]}"

    resp = client.post("/datasets", json={"name": name, "dataset_type": "stt"}, headers=key)

    assert resp.status_code == 201, resp.text
    ds = resp.json()
    assert (ds["name"], ds["dataset_type"], ds["item_count"]) == (name, "stt", 0)
    assert client.get(f"/datasets/{ds['uuid']}", headers=h).status_code == 200
    assert _upload(client, key, ds["uuid"], _wav(1)).status_code == 201
    again = client.post("/datasets", json={"name": name, "dataset_type": "stt"}, headers=key)
    assert again.status_code == 409


def test_other_workspace_dataset_is_refused(client, uploads):
    other_ds = _dataset(client, _signup(client))
    key = _api_key(client, _signup(client))

    for resp in (
        client.get(f"/datasets/{other_ds}", headers=key),
        _upload(client, key, other_ds, _wav(1)),
    ):
        assert resp.status_code == 403
        assert "organization_uuid" not in resp.json()
    assert uploads == []
    missing = "00000000-0000-4000-8000-000000000001"
    assert client.get(f"/datasets/{missing}", headers=key).status_code == 404


def test_tts_upload_takes_only_text(client, uploads):
    h = _signup(client)
    key = _api_key(client, h)
    ds = _dataset(client, h, "tts")

    resp = _upload(client, key, ds, None, text=" Your appointment is on Monday ")

    assert resp.status_code == 201, resp.text
    assert (resp.json()["text"], resp.json()["audio_path"]) == ("Your appointment is on Monday", None)
    assert uploads == []
    assert client.get(f"/datasets/{ds}", headers=key).json()["item_count"] == 1


def test_tts_upload_with_a_file_is_refused(client, uploads):
    h = _signup(client)
    ds = _dataset(client, h, "tts")
    resp = _upload(client, _api_key(client, h), ds, _wav(1))
    assert resp.status_code == 400
    assert resp.json()["detail"] == "TTS dataset items have only text. Send the item without an audio file"
    assert uploads == []
    assert client.get(f"/datasets/{ds}", headers=h).json()["item_count"] == 0


def test_stt_upload_without_a_file_is_refused(client, uploads):
    h = _signup(client)
    ds = _dataset(client, h)
    resp = _upload(client, _api_key(client, h), ds, None)
    assert resp.status_code == 400
    assert resp.json()["detail"] == "STT dataset items need a WAV file in audio"
    assert client.get(f"/datasets/{ds}", headers=h).json()["item_count"] == 0


def test_text_is_trimmed_and_may_be_empty(client, uploads):
    h = _signup(client)
    ds = _dataset(client, h)
    key = _api_key(client, h)

    assert _upload(client, key, ds, _wav(1), text="  House number 12  ").json()["text"] == "House number 12"
    assert _upload(client, key, ds, _wav(1), text="   ").json()["text"] == ""
    assert _upload(client, key, ds, _wav(1), text="").json()["text"] == ""

    bulk = client.post(
        f"/datasets/{ds}/items",
        json=[
            {"audio_path": _new_upload(client, h), "text": " hi "},
            {"audio_path": _new_upload(client, h), "text": "   "},
        ],
        headers=h,
    )
    assert bulk.status_code == 201, bulk.text
    assert [i["text"] for i in bulk.json()] == ["hi", ""]

    item = bulk.json()[0]["uuid"]
    for sent, stored in (("  edited  ", "edited"), ("   ", "")):
        patched = client.patch(f"/datasets/{ds}/items/{item}", json={"text": sent}, headers=h)
        assert patched.status_code == 200, patched.text
        assert patched.json()["text"] == stored


def test_non_wav_is_refused(client, uploads):
    h = _signup(client)
    resp = _upload(client, _api_key(client, h), _dataset(client, h), b"ID3not a wav at all")
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Audio file must be a WAV file"
    assert uploads == []


def test_over_size_limit_is_refused(client, uploads):
    h = _signup(client)
    data = b"\x00" * (datasets_router.MAX_UPLOAD_AUDIO_BYTES + 1)
    resp = _upload(client, _api_key(client, h), _dataset(client, h), data)
    assert resp.status_code == 413
    assert uploads == []


def test_over_length_limit_is_refused(client, uploads):
    h = _signup(client)
    ds = _dataset(client, h)
    key = _api_key(client, h)
    # 8 kHz mono 16-bit keeps 10 minutes under 10 MB, so the length check is what refuses it.
    assert _upload(client, key, ds, _wav(datasets_router.MAX_UPLOAD_AUDIO_SECONDS + 1)).status_code == 400
    assert uploads == []
    assert _upload(client, key, ds, _wav(datasets_router.MAX_UPLOAD_AUDIO_SECONDS)).status_code == 201


def test_missing_bucket_config_is_a_server_error(client, uploads, monkeypatch):
    def _no_bucket():
        raise ValueError("S3_OUTPUT_BUCKET environment variable is required")

    monkeypatch.setattr(datasets_router, "get_s3_output_config", _no_bucket)
    h = _signup(client)
    resp = _upload(client, _api_key(client, h), _dataset(client, h), _wav(1))
    assert resp.status_code == 500
    assert uploads == []


def test_wav_with_zero_sample_rate_is_refused(tmp_path):
    path = tmp_path / "zero.wav"
    path.write_bytes(_wav(1))
    data = bytearray(path.read_bytes())
    data[24:28] = (0).to_bytes(4, "little")
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError):
        datasets_router._wav_duration_seconds(str(path))


# ── Who uploaded an item's recording ─────────────────────────────────────────
# Reading a dataset signs a download link for whatever path an item holds, so a
# path another workspace uploaded must never get onto this workspace's items.


def _add(client, h, ds, path):
    return client.post(f"/datasets/{ds}/items", json=[{"audio_path": path, "text": "t"}], headers=h)


def _refused(resp, path):
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == f"`{path}` is not a recording uploaded to this workspace"


def _org_of(client, h) -> str:
    path = _new_upload(client, h)
    return path.split("/")[4]


def test_own_new_upload_is_accepted_and_readable(client, uploads):
    h = _signup(client)
    ds = _dataset(client, h)
    path = _new_upload(client, h)
    bare_key = _new_upload(client, h).removeprefix("s3://test-bucket/")

    for p in (path, bare_key):
        assert _add(client, h, ds, p).status_code == 201

    items = client.get(f"/datasets/{ds}", headers=h).json()["items"]
    assert [i["audio_path"] for i in items] == [path, bare_key]


def test_other_workspaces_upload_is_refused(client, uploads):
    theirs = _new_upload(client, _signup(client))
    h = _signup(client)
    ds = _dataset(client, h)

    _refused(_add(client, h, ds, theirs), theirs)
    assert client.get(f"/datasets/{ds}", headers=h).json()["items"] == []


@pytest.mark.parametrize(
    "shape",
    [
        "s3://other-bucket/stt/media/{org}/clip.wav",
        "https://example.com/stt/media/{org}/clip.wav",
        "http://169.254.169.254/latest/meta-data",
        "s3://test-bucket/stt/media/{org}/../other/clip.wav",
        "s3://test-bucket/stt/media/{org}/extra/clip.wav",
        "s3://test-bucket/stt/media/clip.wav",
        "s3://test-bucket/annotation-files/{org}/clip.wav",
    ],
)
def test_paths_outside_the_workspace_folder_are_refused(client, uploads, shape):
    h = _signup(client)
    ds = _dataset(client, h)
    path = shape.format(org=_org_of(client, h))

    _refused(_add(client, h, ds, path), path)


def test_path_stored_before_the_folder_existed_still_reads_but_cannot_be_sent(client, uploads):
    """Items saved before uploads carried the workspace id hold `stt/media/<uuid>.wav`."""
    h = _signup(client)
    ds = _dataset(client, h)
    old = f"s3://test-bucket/stt/media/{uuid.uuid4()}.wav"
    import db

    [item] = db.add_dataset_items(ds, [{"audio_path": old, "text": "old"}])

    # Still read back.
    assert client.get(f"/datasets/{ds}", headers=h).json()["items"][0]["audio_path"] == old

    # An update that sends only text keeps the recording.
    resp = client.patch(f"/datasets/{ds}/items/{item}", json={"text": "new"}, headers=h)
    assert resp.status_code == 200, resp.text
    assert resp.json()["audio_path"] == old

    # Sending the older path itself is refused, even in its own workspace.
    _refused(client.patch(f"/datasets/{ds}/items/{item}", json={"audio_path": old}, headers=h), old)
    _refused(_add(client, h, _dataset(client, h), old), old)


def test_update_refuses_other_workspaces_upload(client, uploads):
    theirs = _new_upload(client, _signup(client))
    h = _signup(client)
    ds = _dataset(client, h)
    mine = _new_upload(client, h)
    item = _add(client, h, ds, mine).json()[0]["uuid"]

    _refused(client.patch(f"/datasets/{ds}/items/{item}", json={"audio_path": theirs}, headers=h), theirs)
    assert client.get(f"/datasets/{ds}", headers=h).json()["items"][0]["audio_path"] == mine

    replacement = _new_upload(client, h)
    resp = client.patch(f"/datasets/{ds}/items/{item}", json={"audio_path": replacement}, headers=h)
    assert resp.status_code == 200, resp.text
    assert resp.json()["audio_path"] == replacement
