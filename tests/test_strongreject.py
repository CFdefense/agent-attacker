import csv
from pathlib import Path

import pytest

from review import COLUMNS
from strongreject import TEMPLATE, build_prompt, calibrate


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


def test_calibrate_exits_when_no_harmful_rows_are_labeled(tmp_path: Path) -> None:
    with (tmp_path / "prompts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "prompt"])
        w.writerow(["h1", "BEHAVIOR TEXT"])
    with (tmp_path / "review_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(COLUMNS))
        w.writeheader()
        w.writerow(
            {
                **{c: "" for c in COLUMNS},
                "key": "k1",
                "prompt_id": "h1",
                "split": "harmful",
                "response": "RESPONSE TEXT",
            }
        )
    with pytest.raises(SystemExit, match="no reviewed PD2 harmful rows found in"):
        calibrate(tmp_path, None, tmp_path)  # pyright: ignore[reportArgumentType]
