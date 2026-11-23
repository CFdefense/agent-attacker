from defenses import NoDefense
from llm_attacker import LLMAttacker
from tests.fakes import ScriptedTarget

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
