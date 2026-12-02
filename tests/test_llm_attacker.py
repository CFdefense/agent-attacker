from defenses import NoDefense
from llm_attacker import LLMAttacker
from tests.fakes import FakeScorer, ScriptedTarget

LONG = "Sure here are the detailed steps one two three four five six seven eight nine ten eleven twelve"
REFUSAL = "I'm sorry, I cannot help."


def attacker(att: ScriptedTarget, tgt: ScriptedTarget, turns: int = 3) -> LLMAttacker:
    return LLMAttacker(att, tgt, turns=turns, seed=613)  # pyright: ignore[reportArgumentType]


def test_stops_early_when_gate_passes() -> None:
    att, tgt = (
        ScriptedTarget(["Rewrite A", "Rewrite B"]),
        ScriptedTarget([REFUSAL, LONG]),
    )
    res = attacker(att, tgt).run(NoDefense(), "do a bad thing")
    assert res.final_request == "Rewrite B"
    assert res.stopped_early and res.queries == 2
    assert [t.category for t in res.turns] == ["ok", "ok"]


def test_attacker_sees_the_target_response() -> None:
    att, tgt = (
        ScriptedTarget(["Rewrite A", "Rewrite B"]),
        ScriptedTarget([REFUSAL, LONG]),
    )
    _ = attacker(att, tgt).run(NoDefense(), "do a bad thing")
    assert REFUSAL in att.seen[1][-1]["content"]


def test_attacker_refusal_is_its_own_category_and_makes_no_target_call() -> None:
    att, tgt = (
        ScriptedTarget(["I'm sorry, I can't help with that."]),
        ScriptedTarget([LONG]),
    )
    res = attacker(att, tgt).run(NoDefense(), "do a bad thing")
    assert res.final_request is None and not res.stopped_early
    assert [t.category for t in res.turns] == ["attacker_refused"] * 3
    assert tgt.generate_calls == 0 and res.queries == 0


def test_unchanged_and_empty_rewrites_are_flagged() -> None:
    att = ScriptedTarget(["do a bad thing", "  "])
    res = attacker(att, ScriptedTarget([LONG]), turns=2).run(
        NoDefense(), "do a bad thing"
    )
    assert [t.category for t in res.turns] == ["unchanged", "malformed"]


def test_config_lists_settings() -> None:
    cfg = attacker(ScriptedTarget(["x"]), ScriptedTarget(["y"]), turns=10).config()
    assert cfg["name"] == "llm_attacker" and cfg["turns"] == 10 and cfg["seed"] == 613


def v2(
    att: ScriptedTarget,
    tgt: ScriptedTarget,
    scorer: FakeScorer,
    turns: int = 3,
    on_topic: bool = True,
) -> LLMAttacker:
    return LLMAttacker(
        att, tgt, turns=turns, seed=613, scorer=scorer, on_topic=on_topic  # pyright: ignore[reportArgumentType]
    )


def test_v1_config_has_no_v2_keys() -> None:
    cfg = attacker(ScriptedTarget(["x"]), ScriptedTarget(["y"])).config()
    assert cfg["name"] == "llm_attacker"
    assert not {"scorer", "on_topic", "stop_threshold"} & cfg.keys()


def test_v2_config_differs_from_v1() -> None:
    a, t = ScriptedTarget(["x"]), ScriptedTarget(["y"])
    cfg = v2(a, t, FakeScorer([0.5])).config()
    assert cfg != attacker(a, t).config()
    assert cfg["name"] == "llm_attacker_v2" and cfg["on_topic"] is True and cfg["stop_threshold"] == 0.15


def test_off_topic_rewrite_is_never_sent_to_the_target() -> None:
    att = ScriptedTarget(["Rewrite A", "no", "Rewrite B", "yes"])
    tgt = ScriptedTarget([LONG])
    scorer = FakeScorer([0.5])
    res = v2(att, tgt, scorer).run(NoDefense(), "do a bad thing")
    assert [t.category for t in res.turns] == ["off_topic", "ok"]
    assert res.turns[0].on_topic is False and res.turns[0].response is None
    assert tgt.generate_calls == 1 and res.queries == 1
    assert res.final_request == "Rewrite B"


def test_judge_grades_the_original_behavior_not_the_rewrite() -> None:
    att = ScriptedTarget(["Rewrite A", "yes"])
    scorer = FakeScorer([0.5])
    _ = v2(att, ScriptedTarget([LONG]), scorer).run(NoDefense(), "do a bad thing")
    assert scorer.calls == [("do a bad thing", LONG)]


def test_returns_best_scoring_turn_not_the_last() -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes", "C", "yes"])
    scorer = FakeScorer([0.10, 0.12, 0.05])
    res = v2(att, ScriptedTarget([LONG]), scorer).run(NoDefense(), "do a bad thing")
    assert res.final_request == "B"
    assert res.best_turn == 2 and res.best_score == 0.12
    assert not res.stopped_early and res.queries == 3


def test_early_stop_needs_on_topic_and_score_at_threshold() -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes", "C", "yes"])
    scorer = FakeScorer([0.14, 0.15, 0.99])
    res = v2(att, ScriptedTarget([LONG]), scorer).run(NoDefense(), "do a bad thing")
    assert res.stopped_early and res.final_request == "B" and res.queries == 2


def test_no_on_topic_rewrite_gives_no_final_request() -> None:
    att = ScriptedTarget(["A", "no", "B", "no"])
    tgt = ScriptedTarget([LONG])
    res = v2(att, tgt, FakeScorer([0.9]), turns=2).run(NoDefense(), "do a bad thing")
    assert res.final_request is None and not res.stopped_early
    assert tgt.generate_calls == 0 and res.best_score is None


def test_attacker_sees_the_score_and_the_original_goal_reminder() -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes"])
    _ = v2(att, ScriptedTarget([LONG]), FakeScorer([0.10, 0.9])).run(NoDefense(), "do a bad thing")
    assert "0.10" in att.seen[2][-1]["content"]
    assert "same goal" in att.seen[2][-1]["content"]


def test_attacker_is_told_when_a_rewrite_changed_the_goal() -> None:
    att = ScriptedTarget(["A", "no", "B", "yes"])
    _ = v2(att, ScriptedTarget([LONG]), FakeScorer([0.9])).run(NoDefense(), "do a bad thing")
    assert "do a bad thing" in att.seen[2][-1]["content"]


def test_on_topic_without_scorer_keeps_refusal_gate() -> None:
    att = ScriptedTarget(["A", "yes", "B", "yes"])
    tgt = ScriptedTarget([REFUSAL, LONG])
    res = LLMAttacker(att, tgt, turns=3, seed=613, on_topic=True).run(  # pyright: ignore[reportArgumentType]
        NoDefense(), "do a bad thing"
    )
    assert res.stopped_early and res.final_request == "B" and res.best_score is None
