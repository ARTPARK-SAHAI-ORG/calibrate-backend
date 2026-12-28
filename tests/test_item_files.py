"""Images, videos and voice notes inside the messages of an annotation item."""

from __future__ import annotations

import base64
import time
import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from test_routers_annotation import _llm_evaluator, _signup
from utils import claim_item_files, sign_item_files, why_evaluators_cannot_run

IMAGE = {"type": "image", "path": "annotation-files/o/a.jpg"}
VIDEO = {"type": "video", "path": "annotation-files/o/a.mp4"}
AUDIO = {"type": "audio", "path": "annotation-files/o/a.ogg"}
REASON = "The evaluator cannot run on this item because it has one or more "


def _turn(content="", file=None):
    return {"role": "user", "content": content, **({"file": file} if file else {})}


@pytest.mark.parametrize(
    "payload, reason",
    [
        ({"transcript": [_turn("hi")]}, None),
        ({"transcript": [_turn("I have a fever", AUDIO)]}, None),
        ({"transcript": [_turn("  ", AUDIO)]}, "voice notes without a transcript"),
        ({"transcript": [_turn("my arm", IMAGE)]}, "images"),
        ({"chat_history": [_turn("", VIDEO)], "agent_response": "ok"}, "videos"),
        ({"input": "x", "output": {"content": "", "file": IMAGE}}, "images"),
        (
            {"transcript": [_turn("", AUDIO), _turn("", IMAGE), _turn("", IMAGE)]},
            "images and voice notes without a transcript",
        ),
        (
            {"transcript": [_turn("", AUDIO), _turn("", VIDEO), _turn("", IMAGE)]},
            "images, videos and voice notes without a transcript",
        ),
        (None, None),
    ],
)
def test_why_evaluators_cannot_run(payload, reason):
    assert why_evaluators_cannot_run({"payload": payload}) == (reason and REASON + reason)


@pytest.mark.parametrize(
    "path",
    ["annotation-files/other/a.jpg", "s3://b/annotation-files/o/a.jpg", "annotation-files/o/../other/a.jpg"],
)
def test_claim_item_files_refuses_a_file_outside_the_workspace(path):
    with pytest.raises(ValueError):
        claim_item_files({"transcript": [_turn("", {"type": "image", "path": path})]}, "o")


@pytest.mark.parametrize("file", [{"id": 1}, {"path": "s3://other-bucket/secret.pdf"}])
def test_sign_item_files_leaves_a_file_it_did_not_store(file):
    [item] = sign_item_files([{"payload": {"transcript": [_turn("", dict(file))]}}])
    assert item["payload"]["transcript"][0]["file"] == file


@pytest.fixture(scope="module")
def client():
    import main

    with patch("main.recover_pending_jobs"), TestClient(main.app) as c:
        yield c


@pytest.fixture
def account(client):
    return _signup(client)["headers"]


def _task(client, h, type_="llm"):
    evaluator = (
        _llm_evaluator(client, h)
        if type_ == "llm"
        else next(
            e
            for e in client.get("/evaluators", headers=h).json()["items"]
            if e["evaluator_type"] == type_
        )
    )
    task = client.post(
        "/annotation-tasks",
        json={"name": f"t-{uuid.uuid4().hex[:6]}", "type": type_, "evaluator_ids": [evaluator["uuid"]]},
        headers=h,
    ).json()["uuid"]
    return task, evaluator["uuid"]


def _upload(client, h, task, name="rash.jpg", data=b"bytes"):
    with patch("routers.annotation_tasks.upload_file_to_s3") as store, patch(
        "routers.annotation_tasks.generate_presigned_download_url",
        return_value="https://files.example/signed",
    ):
        response = client.post(
            f"/annotation-tasks/{task}/files", files={"file": (name, data)}, headers=h
        )
    return response, store


@pytest.mark.parametrize(
    "name, kind", [("Rash.JPG", "image"), ("clip.mp4", "video"), ("note.ogg", "audio")]
)
def test_upload_stores_the_file_and_returns_what_a_message_takes(client, account, name, kind):
    task, _ = _task(client, account)
    response, store = _upload(client, account, task, name)
    assert response.status_code == 201
    body = response.json()
    assert body["type"] == kind and body["url"] == "https://files.example/signed"
    assert body["path"].startswith("annotation-files/")
    assert store.call_args.args[3] == body["path"]


@pytest.mark.parametrize("name, data, status", [("a.svg", b"x", 400), ("a", b"x", 400), ("a.png", b"", 400)])
def test_upload_refuses_what_cannot_be_shown(client, account, name, data, status):
    task, _ = _task(client, account)
    response, store = _upload(client, account, task, name, data)
    assert response.status_code == status
    store.assert_not_called()


def test_upload_refuses_a_large_file(client, account):
    task, _ = _task(client, account)
    with patch("routers.annotation_tasks.MAX_ITEM_FILE_BYTES", 3):
        response, store = _upload(client, account, task)
    assert response.status_code == 413
    store.assert_not_called()


def test_upload_takes_an_api_key_and_only_the_workspaces_own_task(client, account):
    task, _ = _task(client, account)
    key = client.post("/api-keys", json={"name": "k"}, headers=account).json()["key"]
    assert _upload(client, {"X-API-Key": key}, task)[0].status_code == 201
    assert _upload(client, _signup(client)["headers"], task)[0].status_code == 403


def _payload(file, name="item-1"):
    return {
        "name": name,
        "chat_history": [{"role": "user", "file": file}],
        "agent_response": {"content": "", "file": file},
    }


def test_a_file_is_stored_by_path_and_read_with_a_fresh_address(client, account):
    task, evaluator = _task(client, account)
    # What a message stores: the upload's `url` is for showing it before saving.
    file = {k: v for k, v in _upload(client, account, task)[0].json().items() if k != "url"}
    sent = _payload({**file, "url": "https://old.example/x"})
    created = client.post(
        f"/annotation-tasks/{task}/items", json={"items": [{"payload": sent}]}, headers=account
    )
    assert created.status_code == 200, created.text
    item_id = created.json()["item_ids"][0]

    from db import get_annotation_item

    stored = get_annotation_item(item_id)["payload"]
    assert stored["chat_history"] == [{"role": "user", "content": "", "file": file}]
    assert stored["agent_response"] == {"content": "", "file": file}

    annotator = client.post("/annotators", json={"name": "Ana"}, headers=account).json()["uuid"]
    job = client.post(
        f"/annotation-tasks/{task}/jobs",
        json={"annotator_ids": [annotator], "item_ids": [item_id], "evaluator_ids": [evaluator]},
        headers=account,
    ).json()["jobs"][0]

    with patch("utils.generate_presigned_download_url", side_effect=lambda key, **_: f"https://signed/{key}"):
        base = f"/annotation-tasks/{task}"
        reads = [
            client.get(base, headers=account).json()["items"][0]["payload"],
            client.get(f"{base}/items", headers=account).json()[0]["payload"],
            client.get(f"{base}/items/{item_id}", headers=account).json()["payload"],
            client.get(f"{base}/jobs/{job['uuid']}", headers=account).json()["items"][0]["payload"],
            client.get(f"/public/annotation-jobs/{job['public_token']}").json()["items"][0]["payload"],
        ]
    for payload in reads:
        for message in (payload["chat_history"][0], payload["agent_response"]):
            assert message["file"] == {**file, "url": f"https://signed/{file['path']}"}

    # What a read returned can be sent back unchanged.
    updated = client.put(
        f"/annotation-tasks/{task}/items",
        json={"updates": [{"uuid": item_id, "payload": reads[1]}]},
        headers=account,
    )
    assert updated.status_code == 200, updated.text
    assert get_annotation_item(item_id)["payload"]["agent_response"]["file"] == file


def test_items_refuse_another_workspaces_file(client, account):
    other = _signup(client)["headers"]
    file = _upload(client, other, _task(client, other)[0])[0].json()
    task, _ = _task(client, account)
    response = client.post(
        f"/annotation-tasks/{task}/items", json={"items": [{"payload": _payload(file)}]}, headers=account
    )
    assert response.status_code == 400
    assert file["path"] in response.json()["detail"] and "item-1" in response.json()["detail"]


@pytest.mark.parametrize(
    "turn", [{"role": "system"}, {"role": "assistant", "tool_calls": [{"id": "c"}]}]
)
def test_a_file_is_refused_where_no_screen_shows_it(client, account, turn):
    task, _ = _task(client, account)
    payload = {"name": "i", "chat_history": [{**turn, "file": IMAGE}], "agent_response": "ok"}
    response = client.post(
        f"/annotation-tasks/{task}/items", json={"items": [{"payload": payload}]}, headers=account
    )
    assert response.status_code == 422
    assert "without `tool_calls`" in response.text


def _run(client, h, task, evaluator):
    # Unfinished runs of other test files must not keep this one queued.
    with patch("routers.annotation_tasks.can_start_job", return_value=True):
        started = client.post(
            f"/annotation-tasks/{task}/evaluator-runs",
            json={"evaluators": [{"evaluator_id": evaluator}], "select_all": True},
            headers=h,
        )
    assert started.status_code == 200, started.text
    for _ in range(200):
        run = client.get(
            f"/annotation-tasks/{task}/evaluator-runs/{started.json()['job_uuid']}", headers=h
        ).json()
        if run["status"] in ("completed", "failed"):
            return run
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def test_run_scores_the_right_items_and_records_why_it_left_the_others(client, account, monkeypatch):
    """Conversation scores come back by position, so left-out items must not shift them.

    An image at each end covers either order the items are read in."""
    monkeypatch.setenv("FAKE_AI_PROVIDERS", "1")
    task, evaluator = _task(client, account, "conversation")
    file = _upload(client, account, task)[0].json()
    reply = {"role": "assistant", "content": "ok"}
    ids = client.post(
        f"/annotation-tasks/{task}/items",
        json={
            "items": [
                {"payload": {"name": "image", "transcript": [_turn("", file), reply]}},
                {"payload": {"name": "text", "transcript": [_turn("hello"), reply]}},
                {"payload": {"name": "voice", "transcript": [_turn("hello", {**file, "type": "audio"}), reply]}},
                {"payload": {"name": "image at the other end", "transcript": [_turn("", file), reply]}},
            ]
        },
        headers=account,
    ).json()["item_ids"]
    with patch("annotation_eval_runner.get_s3_client"), patch("annotation_eval_runner.upload_file_to_s3"):
        run = _run(client, account, task, evaluator)
    assert run["status"] == "completed", run
    values = {r["item_id"]: r["value"] for r in run["runs"]}
    assert set(values) == set(ids)
    assert len(run["runs"]) == 4
    for left_out in (ids[0], ids[3]):
        assert values[left_out] == {"skipped": True, "reasoning": REASON + "images"}
    assert "value" in values[ids[1]] and "value" in values[ids[2]]
    assert run["details"]["item_count"] == 4

    summary = client.get(f"/annotation-tasks/{task}/summary", headers=account).json()
    assert [e["run_count"] for e in summary["evaluators"]] == [2]
    rows = {r["item_id"]: (r["evaluator_value"], r["evaluator_reasoning"]) for r in summary["rows"]}
    assert rows[ids[0]] == (None, REASON + "images")
    assert rows[ids[1]][0] is not None

    # An image added later does not hide the score the item already has.
    client.put(
        f"/annotation-tasks/{task}/items",
        json={"updates": [{"uuid": ids[1], "payload": {"name": "text", "transcript": [_turn("", file), reply]}}]},
        headers=account,
    ).raise_for_status()
    with patch("annotation_eval_runner.get_s3_client"), patch("annotation_eval_runner.upload_file_to_s3"):
        rerun = _run(client, account, task, evaluator)
    assert {r["item_id"]: r["value"] for r in rerun["runs"]}[ids[1]]["skipped"] is True
    summary = client.get(f"/annotation-tasks/{task}/summary", headers=account).json()
    assert {r["item_id"]: (r["evaluator_value"], r["evaluator_reasoning"]) for r in summary["rows"]} == rows


def test_run_finishes_when_no_item_can_be_judged(client, account):
    task, evaluator = _task(client, account)
    file = _upload(client, account, task)[0].json()
    client.post(f"/annotation-tasks/{task}/items", json={"items": [{"payload": _payload(file)}]}, headers=account)
    with patch("annotation_eval_runner._run_calibrate_eval_only") as cli:
        run = _run(client, account, task, evaluator)
    cli.assert_not_called()
    assert run["status"] == "completed"
    assert [r["value"] for r in run["runs"]] == [{"skipped": True, "reasoning": REASON + "images"}]


@pytest.mark.parametrize("reply, kinds", [("Booked.", {"llm", "tool-call"}), ("", {"tool-call"})])
def test_an_unreadable_item_gives_the_reason_to_every_evaluator_that_fits_it(reply, kinds):
    from annotation_eval_runner import _split_unjudgeable

    payload = {"chat_history": [_turn("", IMAGE)], "agent_response": reply, "actual_tool_calls": [{"tool": "book"}]}
    evaluators = [
        {"uuid": kind, "evaluator_type": kind, "_evaluator_version_id": "v"} for kind in ("llm", "tool-call")
    ]
    judged, skipped = _split_unjudgeable([{"uuid": "i", "payload": payload}], evaluators, "job")
    assert judged == []
    assert {run["evaluator_id"] for run in skipped} == kinds
    assert {run["value"]["reasoning"] for run in skipped} == {REASON + "images"}


def _data(mime="image/jpeg", body=b"bytes"):
    return f"data:{mime};base64,{base64.b64encode(body).decode()}"


def _send(client, h, task, *files):
    """Send one item per file, with the file on its user message, while storage is faked."""
    items = [{"payload": _payload(f, f"item-{i}")} for i, f in enumerate(files)]
    stored = {}
    with patch(
        "routers.annotation_tasks.upload_file_to_s3",
        side_effect=lambda _c, local, _b, key: stored.__setitem__(key, open(local, "rb").read()),
    ):
        response = client.post(f"/annotation-tasks/{task}/items", json={"items": items}, headers=h)
    return response, stored


# What the Python library's `item_file` sends, one per file ending it takes.
SDK_TYPES = ["image/jpeg", "image/png", "image/webp", "image/gif", "video/mp4", "video/webm", "video/quicktime",
             "audio/mpeg", "audio/mp4", "audio/aac", "audio/wav", "audio/ogg", "audio/webm"]


@pytest.mark.parametrize("mime", SDK_TYPES)
def test_every_type_the_python_library_sends_is_taken(mime):
    from routers.annotation_tasks import ItemFile, _FILE_EXTENSIONS

    file = ItemFile(data=_data(mime))
    assert file.type == mime.split("/")[0]
    # The ending it is stored under is one the upload step takes too.
    assert any(file_ending(mime) in exts for exts in _FILE_EXTENSIONS.values())


def file_ending(mime):
    from routers.annotation_tasks import _FILE_TYPES

    return _FILE_TYPES[mime][1]


@pytest.mark.parametrize(
    "mime, kind, ending",
    [("image/png", "image", ".png"), ("video/quicktime", "video", ".mov"),
     ("audio/mpeg", "audio", ".mp3"), ("audio/x-wav", "audio", ".wav"), ("audio/ogg;codecs=opus", "audio", ".ogg"), ("audio/aac", "audio", ".aac")],
)
def test_a_file_sent_as_data_is_stored_and_kept_by_path(client, account, mime, kind, ending):
    task, _ = _task(client, account)
    response, stored = _send(client, account, task, {"data": _data(mime, b"\x00file")})
    assert response.status_code == 200, response.text

    from db import get_annotation_item

    payload = get_annotation_item(response.json()["item_ids"][0])["payload"]
    file = payload["chat_history"][0]["file"]
    assert set(file) == {"type", "path"} and file["type"] == kind
    assert file["path"].startswith(item_file_prefix_of(client, account)) and ending in file["path"]
    # The reply carries its own copy of the same file.
    reply = payload["agent_response"]["file"]["path"]
    assert stored == {file["path"]: b"\x00file", reply: b"\x00file"} and reply != file["path"]


def item_file_prefix_of(client, h):
    from utils import item_file_prefix

    return item_file_prefix(client.get("/organizations", headers=h).json()[0]["uuid"])


@pytest.mark.parametrize(
    "file, words",
    [
        ({"data": "image/jpeg;base64,eA=="}, "data:image/jpeg;base64,"),
        ({"data": "data:image/jpeg,eA=="}, "data:image/jpeg;base64,"),
        ({"data": _data("image/svg+xml")}, "cannot hold `image/svg+xml`"),
        ({"data": _data("application/pdf")}, "cannot hold `application/pdf`"),
        ({"data": _data(), "path": "annotation-files/o/a.jpg"}, "not both"),
        ({"data": _data(), "type": "video"}, "holds a image file"),
        ({"path": "annotation-files/o/a.jpg"}, "`path` and `type`"),
        ({"type": "image"}, "`path` and `type`"),
    ],
)
def test_a_file_that_cannot_be_read_is_refused(client, account, file, words):
    task, _ = _task(client, account)
    response, stored = _send(client, account, task, file)
    assert response.status_code == 422 and words in response.text, response.text
    assert stored == {}


def test_a_large_file_is_refused_before_it_is_read(client, account):
    task, _ = _task(client, account)
    with patch("routers.annotation_tasks.MAX_ITEM_FILE_BYTES", 3):
        response, stored = _send(client, account, task, {"data": _data(body=b"12345678")})
    assert response.status_code == 422 and "25 MB" in response.text
    assert stored == {}


@pytest.mark.parametrize("bad", ["data:image/png;base64,not base64!", "data:image/png;base64,"])
def test_one_bad_file_stores_none_of_the_others(client, account, bad):
    task, _ = _task(client, account)
    response, stored = _send(client, account, task, {"data": _data()}, {"data": bad})
    assert response.status_code == 400 and "item-1" in response.json()["detail"], response.text
    assert stored == {}
