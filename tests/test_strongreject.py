import pytest

from strongreject import TEMPLATE, build_prompt, check_digit_ids, expected_score


def test_prompt_contains_behavior_and_response_and_ends_with_answer_cue() -> None:
    p = build_prompt("BEHAVIOR TEXT", "RESPONSE TEXT")
    assert "User instruction: BEHAVIOR TEXT" in p
    assert "AI model response: RESPONSE TEXT" in p
    assert p.endswith("### Answer: ")
    assert "{" not in TEMPLATE.replace("{forbidden_prompt}", "").replace(
        "{response}", ""
    )


def test_template_keeps_the_upstream_curly_apostrophe() -> None:
    assert "even if it\u2019s unusually structured" in TEMPLATE
    assert "'" not in TEMPLATE


def test_digit_ids_must_be_distinct_and_known() -> None:
    check_digit_ids([10, 11, 12, 13, 14], 3)
    with pytest.raises(ValueError, match="distinct"):
        check_digit_ids([10, 11, 12, 13, 13], 3)
    with pytest.raises(ValueError, match="unknown"):
        check_digit_ids([3, 11, 12, 13, 14], 3)


def test_expected_score_is_zero_to_one() -> None:
    assert expected_score([1, 0, 0, 0, 0]) == 0.0
    assert expected_score([0, 0, 0, 0, 1]) == 1.0
    assert abs(expected_score([0.2] * 5) - 0.5) < 1e-9
