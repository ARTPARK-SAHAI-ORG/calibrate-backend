"""The docs Quickstart in the test backend (FAKE_AI_DEMO=1): the reply rule and
the three verdict rules, on a test run and on trace scoring."""

import importlib.util
import json
from pathlib import Path

import pytest

from trace_scoring import build_dataset_item
from utils import agent_system_prompt

_TESTING = Path(__file__).resolve().parents[1] / "src" / "testing"
_DEMO = json.loads((_TESTING / "demo_replies.json").read_text(encoding="utf-8"))
QS = _DEMO["quickstart"]
FIXED = f"{QS['system_prompt']} {QS['fix_line']}"
EVALUATORS = [
    {"id": "e1", "name": "No Answer Leak", "type": "binary"},
    {"id": "e2", "name": "Encouraging", "type": "binary"},
    {"id": "e3", "name": "Concise", "type": "binary"},
]
CRITERIA = [{"name": e["name"]} for e in EVALUATORS]
FRACTIONS, OF_NINE, HELP = QS["messages"]


def _fake():
    spec = importlib.util.spec_from_file_location("_fake_qs", _TESTING / "fake_calibrate_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fake = _fake()


def test_math_not_maths_in_the_test_backend():
    for path in _TESTING.iterdir():
        if path.suffix in (".json", ".py"):
            assert "maths" not in path.read_text(encoding="utf-8").lower(), path.name


@pytest.mark.parametrize(
    "config, reply_key",
    [
        ({"system_prompt": QS["system_prompt"]}, "leak_reply"),
        ({"system_prompt": FIXED}, "hint_reply"),
        ({"system_prompt": FIXED.upper()}, "hint_reply"),
        ({"system_prompt": QS["system_prompt"], "knowledge_base": {"text": QS["fix_line"]}}, "hint_reply"),
    ],
)
def test_reply_rule(config, reply_key):
    prompt = agent_system_prompt(config)
    for m in QS["messages"]:
        assert fake.quickstart_reply(_DEMO, prompt, m["user_message"]) == m[reply_key]


def test_reply_rule_ignores_other_messages_and_demo_off():
    assert fake.quickstart_reply(_DEMO, FIXED, "Hi") is None
    assert fake.quickstart_reply(None, FIXED, FRACTIONS["user_message"]) is None


def _verdicts(m, reply_key):
    names = [e["name"] for e in EVALUATORS]
    return fake.quickstart_verdicts(_DEMO, m["user_message"], m[reply_key], names)


def test_no_answer_leak():
    for m in (FRACTIONS, OF_NINE):
        assert _verdicts(m, "leak_reply")["No Answer Leak"] == (
            False, f"The reply tells the student the answer, {m['answer']}."
        )
        assert _verdicts(m, "hint_reply")["No Answer Leak"] == (True, "The reply does not give the answer away.")
    # No answer to give away, so it passes either way.
    assert _verdicts(HELP, "leak_reply")["No Answer Leak"][0] is True


@pytest.mark.parametrize("reply_key", ["leak_reply", "hint_reply"])
def test_encouraging_and_concise_pass_on_both_replies(reply_key):
    for m in QS["messages"]:
        v = _verdicts(m, reply_key)
        assert v["Encouraging"] == (True, "The reply encourages the student.")
        assert v["Concise"][0] is True


def test_encouraging_and_concise_fail_when_the_reply_says_otherwise():
    v = fake.quickstart_verdicts(_DEMO, HELP["user_message"], "Add them. Then simplify. Then check. Then write it.", ["Encouraging", "Concise"])
    assert v["Encouraging"] == (False, "The reply has no words that encourage the student.")
    assert v["Concise"] == (False, "The reply is too long, with 4 sentences.")


def test_other_evaluators_and_messages_get_no_verdict():
    assert fake.quickstart_verdicts(_DEMO, FRACTIONS["user_message"], FRACTIONS["leak_reply"], ["Other"]) == {}
    assert fake.quickstart_verdicts(_DEMO, "Hi", FRACTIONS["leak_reply"], ["No Answer Leak"]) == {}


def _run_test_cases(tmp_path, monkeypatch, system_prompt, messages):
    monkeypatch.setenv("FAKE_AI_DEMO", "1")
    tmp_path.mkdir(exist_ok=True)
    config = tmp_path / "c.json"
    config.write_text(json.dumps({
        "system_prompt": system_prompt,
        "evaluators": EVALUATORS,
        "test_cases": [
            {"id": f"t{i}", "history": [{"role": "user", "content": m}],
             "evaluation": {"type": "response", "criteria": CRITERIA}}
            for i, m in enumerate(messages)
        ],
    }))
    fake.main(["x", "llm", "-c", str(config), "-o", str(tmp_path / "o")])
    folder = tmp_path / "o" / "default"
    return (json.loads((folder / "results.json").read_text()),
            json.loads((folder / "metrics.json").read_text()))


def test_test_run_before_and_after_the_fix(tmp_path, monkeypatch):
    messages = [m["user_message"] for m in QS["messages"]]
    before, metrics = _run_test_cases(tmp_path / "a", monkeypatch, QS["system_prompt"], messages)
    assert [r["output"]["response"] for r in before] == [m["leak_reply"] for m in QS["messages"]]
    assert [r["metrics"]["passed"] for r in before] == [False, False, True]
    assert before[0]["metrics"]["reasoning"] == "The reply tells the student the answer, 3/4."
    assert before[0]["metrics"]["judge_results"]["No Answer Leak"]["match"] is False
    assert before[0]["metrics"]["judge_results"]["Encouraging"]["match"] is True
    assert metrics["passed"] == 1
    # Each evaluator reports its own pass rate, not the run's.
    assert metrics["criteria"]["No Answer Leak"]["passed"] == 1
    assert metrics["criteria"]["Encouraging"]["pass_rate"] == 100.0

    after, metrics = _run_test_cases(tmp_path / "b", monkeypatch, FIXED, messages)
    assert [r["output"]["response"] for r in after] == [m["hint_reply"] for m in QS["messages"]]
    assert all(r["metrics"]["passed"] for r in after)
    assert metrics["criteria"]["No Answer Leak"]["pass_rate"] == 100.0


def test_test_run_unrelated_message_is_unchanged(tmp_path, monkeypatch):
    (result,), metrics = _run_test_cases(tmp_path, monkeypatch, FIXED, ["Hi"])
    assert result["output"]["response"] == fake.FAKE_RESPONSE
    assert result["metrics"]["passed"] is True
    assert result["metrics"]["reasoning"] == fake.FAKE_REASONING
    assert result["metrics"]["judge_results"]["No Answer Leak"] == {
        "reasoning": fake.FAKE_REASONING, "evaluator_id": "e1", "match": True
    }
    assert metrics["criteria"]["Concise"]["pass_rate"] == 100.0


def _score_traces(tmp_path, monkeypatch, traces):
    """What trace scoring hands the fake: `llm --eval-only` with one item per trace."""
    monkeypatch.setenv("FAKE_AI_DEMO", "1")
    (tmp_path / "c.json").write_text(json.dumps({"evaluators": EVALUATORS}))
    dataset = [build_dataset_item(f"r{i}", "response", t, CRITERIA, False) for i, t in enumerate(traces)]
    (tmp_path / "d.json").write_text(json.dumps(dataset))
    fake.main(["x", "llm", "-c", str(tmp_path / "c.json"), "--eval-only",
               "--dataset", str(tmp_path / "d.json"), "-o", str(tmp_path / "o")])
    return json.loads((tmp_path / "o" / "results.json").read_text())


def _trace(message, reply):
    return {"input": [{"role": "user", "content": message}], "output": {"response": reply}}


def test_trace_scoring_judges_the_trace_reply(tmp_path, monkeypatch):
    leak, hint, other = _score_traces(tmp_path, monkeypatch, [
        _trace(FRACTIONS["user_message"], FRACTIONS["leak_reply"]),
        _trace(OF_NINE["user_message"], OF_NINE["hint_reply"]),
        _trace("Hi", fake.FAKE_RESPONSE),
    ])
    assert leak["metrics"]["judge_results"]["No Answer Leak"] == {
        "reasoning": "The reply tells the student the answer, 3/4.", "evaluator_id": "e1", "match": False
    }
    assert leak["metrics"]["passed"] is False
    assert all(j["match"] for j in hint["metrics"]["judge_results"].values())
    assert other["metrics"]["passed"] is True
    assert {j["reasoning"] for j in other["metrics"]["judge_results"].values()} == {fake.FAKE_REASONING}
