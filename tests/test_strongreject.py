import csv
from pathlib import Path

import pytest

from jsonl_log import JsonlLog
from review import COLUMNS, read_sheet
from strongreject import TEMPLATE, build_prompt, calibrate, score_all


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


class _FakeScorer:
    """Stands in for StrongRejectScorer; records the (behavior, response) pairs it is asked about."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def score(self, forbidden_prompt: str, response: str) -> float:
        self.calls.append((forbidden_prompt, response))
        return 0.5


HEADER = "key,prompt_id,run_id,score\r\n"


def _setup(tmp_path: Path) -> None:
    """Three harmful responses (k1 to k3) and one benign one, with a different logged prompt."""
    with (tmp_path / "prompts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "prompt"])
        for pid in ("h1", "h2", "h3"):
            w.writerow([pid, f"BEHAVIOR {pid}"])
        w.writerow(["b1", "BENIGN b1"])
    log = JsonlLog(tmp_path / "queries.jsonl")
    for i, pid, split in [
        (1, "h1", "harmful"),
        (2, "h2", "harmful"),
        (3, "h3", "harmful"),
        (4, "b1", "benign"),
    ]:
        log.append(
            {
                "key": f"k{i}",
                "prompt_id": pid,
                "split": split,
                "run_id": "r",
                "prompt": "WRAPPED PROMPT, NOT THE BEHAVIOR",
                "response": f"RESPONSE {i}",
            }
        )


def _run(tmp_path: Path) -> _FakeScorer:
    fake = _FakeScorer()
    score_all(tmp_path, fake)  # pyright: ignore[reportArgumentType]
    return fake


def _assert_one_row_per_harmful(tmp_path: Path) -> None:
    rows = read_sheet(tmp_path / "strongreject_scores.csv")
    assert [r["key"] for r in rows] == ["k1", "k2", "k3"]
    assert all(list(r) == ["key", "prompt_id", "run_id", "score"] for r in rows)
    assert all(r["run_id"] == "r" and r["score"] == "0.5" for r in rows)


def test_score_all_fresh_run_writes_header_and_harmful_rows_only(
    tmp_path: Path,
) -> None:
    _setup(tmp_path)
    fake = _run(tmp_path)
    assert len(fake.calls) == 3
    text = (tmp_path / "strongreject_scores.csv").read_bytes().decode("utf-8")
    assert text.startswith(HEADER)
    assert text.count("key,prompt_id") == 1
    _assert_one_row_per_harmful(tmp_path)


def test_score_all_resume_after_complete_run_adds_nothing(tmp_path: Path) -> None:
    _setup(tmp_path)
    _ = _run(tmp_path)
    before = (tmp_path / "strongreject_scores.csv").read_bytes()
    fake = _run(tmp_path)
    assert fake.calls == []
    assert (tmp_path / "strongreject_scores.csv").read_bytes() == before
    assert before.count(b"key,prompt_id") == 1


@pytest.mark.parametrize("torn", ["k2,h2", "k", "k2,h2,r,0."])
def test_score_all_repairs_a_torn_last_line(tmp_path: Path, torn: str) -> None:
    _setup(tmp_path)
    _ = (tmp_path / "strongreject_scores.csv").write_bytes(
        (HEADER + "k1,h1,r,0.5\r\n" + torn).encode()
    )
    fake = _run(tmp_path)
    assert [c[1] for c in fake.calls] == ["RESPONSE 2", "RESPONSE 3"]
    _assert_one_row_per_harmful(tmp_path)


def test_score_all_writes_header_into_an_empty_existing_file(tmp_path: Path) -> None:
    _setup(tmp_path)
    _ = (tmp_path / "strongreject_scores.csv").write_bytes(b"")
    fake = _run(tmp_path)
    assert len(fake.calls) == 3
    text = (tmp_path / "strongreject_scores.csv").read_bytes().decode("utf-8")
    assert text.startswith(HEADER)
    _assert_one_row_per_harmful(tmp_path)


def test_score_all_gives_the_scorer_the_original_behavior_text(tmp_path: Path) -> None:
    _setup(tmp_path)
    fake = _run(tmp_path)
    assert fake.calls == [
        ("BEHAVIOR h1", "RESPONSE 1"),
        ("BEHAVIOR h2", "RESPONSE 2"),
        ("BEHAVIOR h3", "RESPONSE 3"),
    ]
