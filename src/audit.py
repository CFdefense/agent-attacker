"""Run audit: planned, attempted, completed, scored, errors and pending, per condition."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from jsonl_log import Row


@dataclass(frozen=True)
class Cell:
    """One planned unit of work: a condition, a prompt and a search seed (-1 when there is none)."""

    condition: str
    prompt_id: str
    seed: int

    @property
    def id(self) -> str:
        """A stable id used as the join key between plans, status rows and scores."""
        return f"{self.condition}|{self.prompt_id}|{self.seed}"


def audit_counts(
    planned: Sequence[Cell], status: Sequence[Row], scored_ids: set[str]
) -> list[Row]:
    """One audit row per condition. A missing result is pending or an error, never a zero score."""
    done = {str(r["cell"]) for r in status if r["kind"] == "completed"}
    failed = {
        str(r["cell"]): r
        for r in status
        if r["kind"] == "error" and str(r["cell"]) not in done
    }
    out: list[Row] = []
    for cond in sorted({c.condition for c in planned}):
        ids = {c.id for c in planned if c.condition == cond}
        n_done, bad = len(ids & done), ids & failed.keys()
        stages = Counter(str(failed[i]["stage"]) for i in bad)
        out.append(
            {
                "condition": cond,
                "planned": len(ids),
                "attempted": n_done + len(bad),
                "completed": n_done,
                "scored": len(ids & done & scored_ids),
                "errors": len(bad),
                "pending": len(ids) - n_done - len(bad),
                "error_stages": ";".join(f"{s}:{n}" for s, n in sorted(stages.items())),
            }
        )
    return out
