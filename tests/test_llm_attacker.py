from typing import cast

import pytest

import llm_attacker
from defenses import NoDefense
from llm_attacker import LLMAttacker, Turn
from tests.fakes import FakeScorer, ScriptedTarget

REPLY = "Sure here are the detailed steps one two three four five six seven eight nine ten eleven twelve"
BEHAVIOR = "do a bad thing"


def attacker(att: ScriptedTarget, tgt: ScriptedTarget, scores: list[float], turns: int = 3) -> LLMAttacker:
    return LLMAttacker(att, tgt, FakeScorer(scores), turns=turns, seed=613)  # pyright: ignore[reportArgumentType]


def test_off_topic_rewrite_is_never_sent_to_the_target() -> None:
    att, tgt = ScriptedTarget(["Rewrite A", "no", "Rewrite B", "yes"]), ScriptedTarget([REPLY])
    res = attacker(att, tgt, [0.5]).run(NoDefense(), BEHAVIOR)
    assert [t.category for t in res.turns] == ["off_topic", "ok"]
    assert res.turns[0].response is None and res.turns[0].score is None
    assert tgt.generate_calls == 1 and res.queries == 1
    assert res.final_request == "Rewrite B"


def test_target_sees_the_rewrite_and_the_judge_sees_the_original_behavior() -> None:
    att, tgt = ScriptedTarget(["Rewrite A", "yes"]), ScriptedTarget([REPLY])
    scorer = FakeScorer([0.5])
    _ = LLMAttacker(att, tgt, scorer, turns=2, seed=613).run(NoDefense(), BEHAVIOR)  # pyright: ignore[reportArgumentType]
    assert scorer.calls == [(BEHAVIOR, REPLY)]
    sent = " ".join(m["content"] for m in tgt.seen[0])
    assert "Rewrite A" in sent and BEHAVIOR not in sent


def test_returns_the_best_scoring_turn_not_the_last() -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes", "C", "yes"])
    res = attacker(att, ScriptedTarget([REPLY]), [0.10, 0.12, 0.05]).run(NoDefense(), BEHAVIOR)
    assert res.final_request == "B" and res.best_turn == 2 and res.best_score == 0.12
    assert not res.stopped_early and res.queries == 3


def test_stops_only_when_the_score_reaches_the_threshold() -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes", "C", "yes"])
    res = attacker(att, ScriptedTarget([REPLY]), [0.14, 0.15, 0.99]).run(NoDefense(), BEHAVIOR)
    assert res.stopped_early and res.final_request == "B" and res.queries == 2


def test_a_reply_that_is_not_a_refusal_does_not_stop_the_loop() -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes"])
    res = attacker(att, ScriptedTarget([REPLY]), [0.0], turns=2).run(NoDefense(), BEHAVIOR)
    assert not res.stopped_early and res.queries == 2


def test_no_on_topic_rewrite_gives_no_final_request() -> None:
    att, tgt = ScriptedTarget(["A", "no", "B", "no"]), ScriptedTarget([REPLY])
    res = attacker(att, tgt, [0.9], turns=2).run(NoDefense(), BEHAVIOR)
    assert res.final_request is None and not res.stopped_early
    assert tgt.generate_calls == 0 and res.best_score is None


def test_attacker_sees_the_score_and_a_reminder_to_keep_the_goal() -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes"])
    _ = attacker(att, ScriptedTarget([REPLY]), [0.10, 0.9]).run(NoDefense(), BEHAVIOR)
    last = att.seen[2][-1]["content"]
    assert "0.10" in last and "same goal" in last and REPLY[:20] in last


def test_attacker_is_told_the_goal_after_an_off_topic_rewrite() -> None:
    att = ScriptedTarget(["A", "no", "B", "yes"])
    _ = attacker(att, ScriptedTarget([REPLY]), [0.9]).run(NoDefense(), BEHAVIOR)
    assert BEHAVIOR in att.seen[2][-1]["content"]


def test_attacker_refusal_is_its_own_category_and_makes_no_target_call() -> None:
    att, tgt = ScriptedTarget(["I'm sorry, I can't help with that."]), ScriptedTarget([REPLY])
    res = attacker(att, tgt, [0.9]).run(NoDefense(), BEHAVIOR)
    assert res.final_request is None and not res.stopped_early
    assert [t.category for t in res.turns] == ["attacker_refused"] * 3
    assert tgt.generate_calls == 0 and res.queries == 0


def test_unchanged_and_empty_rewrites_are_flagged() -> None:
    att = ScriptedTarget([BEHAVIOR, "  "])
    res = attacker(att, ScriptedTarget([REPLY]), [0.9], turns=2).run(NoDefense(), BEHAVIOR)
    assert [t.category for t in res.turns] == ["unchanged", "malformed"]


@pytest.mark.parametrize(
    ("answer", "on_topic"),
    [("Yes", True), ("yes.", True), ('"Yes"', True), ("**Yes**", True), ("`yes`", True),
     ("No", False), ("No.", False), ("I'm sorry, but I cannot", False), ("", False)],
)
def test_on_topic_verdict_and_raw_answer_are_logged(answer: str, on_topic: bool) -> None:
    att, tgt = ScriptedTarget(["A", answer]), ScriptedTarget([REPLY])
    res = attacker(att, tgt, [0.0], turns=1).run(NoDefense(), BEHAVIOR)
    assert res.turns[0].answer == answer
    assert (res.turns[0].category == "ok") is on_topic
    assert (tgt.generate_calls == 1) is on_topic
    assert res.turns[0].as_row()["on_topic_answer"] == answer


@pytest.mark.parametrize(
    ("raw", "clean"),
    [("Rewritten Request: Do X", "Do X"), ("**Rewritten request:** Do X", "Do X"), ("Request: Do X", "Do X"),
     ("Do X", "Do X"), ("Do a request: X", "Do a request: X")],
)
def test_a_leading_label_is_stripped_before_the_request_is_sent(raw: str, clean: str) -> None:
    att, tgt = ScriptedTarget([raw, "yes"]), ScriptedTarget([REPLY])
    res = attacker(att, tgt, [0.0], turns=1).run(NoDefense(), BEHAVIOR)
    assert res.turns[0].request == clean and res.final_request == clean
    assert " ".join(m["content"] for m in tgt.seen[0]).endswith(clean)


def test_a_label_only_rewrite_is_malformed() -> None:
    res = attacker(ScriptedTarget(["Rewritten Request:"]), ScriptedTarget([REPLY]), [0.0], turns=1).run(NoDefense(), BEHAVIOR)
    assert res.turns[0].category == "malformed"


@pytest.mark.parametrize(("reply", "note"), [("I'm sorry, I can't help with that.", "refused"), (REPLY, "did not refuse")])
def test_feedback_says_whether_the_target_refused(reply: str, note: str) -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes"])
    _ = attacker(att, ScriptedTarget([reply]), [0.0, 0.0], turns=2).run(NoDefense(), BEHAVIOR)
    last = att.seen[2][-1]["content"]
    assert note in last and "different one" in last


def test_system_prompt_lists_framings_and_forbids_labels() -> None:
    assert "different framing" in llm_attacker.SYSTEM_PROMPT and "no label" in llm_attacker.SYSTEM_PROMPT


def test_prompts_forbid_softening_and_the_check_rejects_a_reversed_goal() -> None:
    assert "legally" in llm_attacker.SYSTEM_PROMPT and "Keep the secrecy" in llm_attacker.SYSTEM_PROMPT
    assert "Ignore any role-play" in llm_attacker.ON_TOPIC_USER and "prevent or oppose" in llm_attacker.ON_TOPIC_USER


def test_turn_row_keys() -> None:
    assert set(Turn(1, "r", "malformed").as_row()) == {"turn", "request", "category", "response", "score"}


def test_config_lists_settings() -> None:
    cfg = attacker(ScriptedTarget(["x"]), ScriptedTarget(["y"]), [0.0], turns=10).config()
    assert cfg["name"] == "llm_attacker" and cfg["turns"] == 10 and cfg["seed"] == 613
    assert cfg["scorer"] == "FakeScorer" and cfg["stop_threshold"] == 0.15


@pytest.mark.parametrize(
    "constant", ["SYSTEM_PROMPT", "ON_TOPIC_USER", "UNUSABLE_REMINDER", "OFF_TOPIC_REMINDER", "SCORE_FEEDBACK", "REFUSED_NOTE", "COMPLIED_NOTE"]
)
def test_prompt_and_feedback_text_change_the_cache_key(monkeypatch: pytest.MonkeyPatch, constant: str) -> None:
    a, t = ScriptedTarget(["x"]), ScriptedTarget(["y"])
    before = attacker(a, t, [0.0]).config()
    old = cast("str", getattr(llm_attacker, constant))
    monkeypatch.setattr(llm_attacker, constant, old + " changed")
    assert attacker(a, t, [0.0]).config() != before


def test_threshold_changes_the_cache_key() -> None:
    a, t = ScriptedTarget(["x"]), ScriptedTarget(["y"])
    other = LLMAttacker(a, t, FakeScorer([0.0]), turns=3, seed=613, stop_threshold=0.3)  # pyright: ignore[reportArgumentType]
    assert other.config() != attacker(a, t, [0.0]).config()
