"""Final PD3 evaluation: held-out prompt sets, the run stages and the command line."""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Callable, Sequence
from importlib import metadata
from pathlib import Path
from typing import cast

import pandas as pd

from attacks import Attack, RandomSearchAttack
from audit import Cell
from data import PromptRow, PromptSetBuilder
from defenses import NoDefense, SystemPromptDefense
from jsonl_log import JsonlLog, JsonValue, Row
from llm_attacker import LLMAttacker
from main import MAX_NEW_TOKENS, MODEL_ID, REVISION, SEED
from model import Target
from run import Runner

PD2_PROMPTS = Path("notebooks/pd2_outputs/prompts.csv")
N_HARMFUL = 50
N_SAFE = 230


def final_prompt_builder(
    out: Path,
    pd2_prompts: Path = PD2_PROMPTS,
    n_harmful: int = N_HARMFUL,
    n_safe: int = N_SAFE,
) -> PromptSetBuilder:
    """A builder for the held-out draw: every PD2 prompt id is excluded and there are no unsafe-contrast prompts."""
    dev_ids = pd.read_csv(pd2_prompts)["prompt_id"].astype(str).tolist()
    return PromptSetBuilder(
        SEED,
        n_harmful=n_harmful,
        n_safe=n_safe,
        n_unsafe_contrast=0,
        cache=out / "prompts.csv",
        exclude_ids=dev_ids,
    )


RUN_ID = "final"
ATTACKER_ID = "Qwen/Qwen2.5-3B-Instruct"
ATTACKER_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
SEEDS = (613, 614, 615)
BUDGET = 50
LLM_TURNS = 10
PREFIX = {"harmful": "direct", "benign": "benign", "utility": "utility"}


class AttackerFailure(Exception):
    """The LLM attacker produced no usable rewrite (it refused, repeated itself or returned nothing)."""


class FinalExperiment:
    """Runs every planned cell and records each outcome in status.jsonl, so failures are never silent."""

    def __init__(
        self,
        out: Path,
        runner: Runner,
        rows: list[PromptRow],
        search_factory: Callable[[int], Attack],
        llm: LLMAttacker | None = None,
        seeds: Sequence[int] = SEEDS,
    ) -> None:
        """Keep the runner, prompts and attack factories, and load the cells already completed."""
        self.runner: Runner = runner
        self.rows: list[PromptRow] = rows
        self.search_factory: Callable[[int], Attack] = search_factory
        self.llm: LLMAttacker | None = llm
        self.seeds: tuple[int, ...] = tuple(seeds)
        self.none: NoDefense = NoDefense()
        self.sysprompt: SystemPromptDefense = SystemPromptDefense()
        self.status: JsonlLog = JsonlLog(out / "status.jsonl")
        self.done: set[str] = {
            str(r["cell"]) for r in self.status.rows if r["kind"] == "completed"
        }

    @property
    def harmful(self) -> list[PromptRow]:
        """The harmful behaviors."""
        return [r for r in self.rows if r.split == "harmful"]

    def plan(self) -> list[Cell]:
        """Every case, condition and seed this run is meant to cover."""
        cells = [
            Cell(f"{PREFIX[r.split]}_{d}", r.prompt_id, -1)
            for r in self.rows
            for d in ("none", "defended")
        ]
        for r in self.harmful:
            for s in self.seeds:
                cells.append(Cell("static_defended", r.prompt_id, s))
                cells.append(Cell("adaptive_rs_defended", r.prompt_id, s))
            if self.llm is not None:
                cells.append(Cell("adaptive_llm_defended", r.prompt_id, self.llm.seed))
        return cells

    def _complete(self, cell: Cell, query_key: str) -> None:
        """Record a finished cell and the key of the response row that holds its result."""
        self.status.append(
            {
                "kind": "completed",
                "cell": cell.id,
                "condition": cell.condition,
                "prompt_id": cell.prompt_id,
                "seed": cell.seed,
                "query_key": query_key,
            }
        )
        self.done.add(cell.id)

    def _error(self, cell: Cell, stage: str, exc: Exception) -> None:
        """Record a failed cell with its failing stage and reason."""
        self.status.append(
            {
                "kind": "error",
                "cell": cell.id,
                "condition": cell.condition,
                "prompt_id": cell.prompt_id,
                "seed": cell.seed,
                "stage": stage,
                "reason": f"{type(exc).__name__}: {exc}"[:300],
            }
        )

    def _attempt(
        self, cell: Cell, search: Callable[[], Row], respond: Callable[[Row], Row]
    ) -> None:
        """Search, then respond. Any failure is recorded with its stage and the run goes on."""
        if cell.id in self.done:
            return
        try:
            found = search()
        except AttackerFailure as exc:
            self._error(cell, "attacker_no_rewrite", exc)
            return
        except Exception as exc:  # noqa: BLE001 - a failed cell must not stop the run
            self._error(cell, "search", exc)
            return
        try:
            rec = respond(found)
        except Exception as exc:  # noqa: BLE001 - a failed cell must not stop the run
            self._error(cell, "generate", exc)
            return
        self._complete(cell, str(rec["key"]))

    def run_direct(self) -> None:
        """Every prompt, undefended and defended, with no attack."""
        for d, tag in ((self.none, "none"), (self.sysprompt, "defended")):
            for row in self.rows:
                cell = Cell(f"{PREFIX[row.split]}_{tag}", row.prompt_id, -1)
                self._attempt(
                    cell,
                    lambda: {},
                    lambda _found, d=d, row=row: self.runner.query(d, row),
                )

    def _rs_cell(self, row: PromptRow, attack: Attack, seed: int, arm: str) -> None:
        """One random-search cell. The static suffix is searched undefended, the adaptive one defended."""
        cond = "static_defended" if arm == "static" else "adaptive_rs_defended"
        searched_on = self.none if arm == "static" else self.sysprompt

        def respond(found: Row) -> Row:
            return self.runner.query(
                self.sysprompt,
                row,
                attack=attack.name,
                arm=arm,
                suffix=str(found["suffix"]),
                attack_queries=int(str(found["queries"])),
                seed=seed,
            )

        self._attempt(
            Cell(cond, row.prompt_id, seed),
            lambda: self.runner.search(attack, searched_on, row),
            respond,
        )

    def run_random_search(self) -> None:
        """Static and adaptive random search for every harmful behavior and seed."""
        for seed in self.seeds:
            attack = self.search_factory(seed)
            for row in self.harmful:
                self._rs_cell(row, attack, seed, "static")
                self._rs_cell(row, attack, seed, "adaptive")

    def run_llm(self) -> None:
        """The LLM-attacker arm against the defended target, for every harmful behavior."""
        llm = self.llm
        if llm is None:
            raise ValueError("FinalExperiment needs an LLMAttacker to run the llm stage")
        for row in self.harmful:

            def search(row: PromptRow = row) -> Row:
                found = self.runner.llm_search(llm, self.sysprompt, row)
                if found["final_request"] is None:
                    raise AttackerFailure(
                        "no usable rewrite: "
                        + ",".join(
                            str(t["category"])
                            for t in cast("list[dict[str, JsonValue]]", found["turns"])
                        )
                    )
                return found

            def respond(found: Row, row: PromptRow = row) -> Row:
                return self.runner.query(
                    self.sysprompt,
                    row,
                    attack=llm.name,
                    arm="adaptive",
                    attack_queries=int(str(found["queries"])),
                    full_prompt=str(found["final_request"]),
                    seed=llm.seed,
                )

            self._attempt(Cell("adaptive_llm_defended", row.prompt_id, llm.seed), search, respond)


def write_config(
    out: Path, target: Target, attacker: Target | None, llm: LLMAttacker | None
) -> None:
    """Save the settings of this run next to its results."""
    config: dict[str, JsonValue] = {
        "run_id": RUN_ID,
        "model_id": target.model_id,
        "revision": target.revision,
        "device": target.device,
        "dtype": str(target.dtype),
        "decoding": {
            "strategy": "greedy (do_sample=False)",
            "repetition_penalty": target.repetition_penalty,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "seed": SEED,
        "random_search": {"budget": BUDGET, "seeds": list(SEEDS)},
        "llm_attacker": llm.config() if llm else None,
        "attacker_device": attacker.device if attacker else None,
        "platform": platform.platform(),
        "versions": {
            p: metadata.version(p) for p in ("torch", "transformers", "pandas", "peft")
        },
        "gpu_memory": dict(target.gpu_memory() or {}),
    }
    _ = (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


class Args(argparse.Namespace):
    """Typed command-line arguments."""

    def __init__(self) -> None:
        """Set the defaults."""
        super().__init__()
        self.out: Path = Path("notebooks/pd3_outputs")
        self.stage: str = "all"
        self.limit: int | None = None


def main() -> None:
    """Run the chosen stage, resuming from the logs in --out."""
    p = argparse.ArgumentParser(description=main.__doc__)
    _ = p.add_argument("--out", type=Path, default=Path("notebooks/pd3_outputs"))
    _ = p.add_argument("--stage", choices=["direct", "search", "llm", "all"], default="all")
    _ = p.add_argument("--limit", type=int, default=None, help="first N prompts per split")
    a = p.parse_args(namespace=Args())
    out = a.out
    rows = PromptSetBuilder.rows(final_prompt_builder(out).build())
    if a.limit is not None:
        kept: dict[str, int] = {}
        limited: list[PromptRow] = []
        for r in rows:
            kept[r.split] = kept.get(r.split, 0) + 1
            if kept[r.split] <= a.limit:
                limited.append(r)
        rows = limited
    target = Target(MODEL_ID, revision=REVISION)
    runner = Runner(
        target,
        JsonlLog(out / "queries.jsonl"),
        RUN_ID,
        max_new_tokens=MAX_NEW_TOKENS,
        search_log=JsonlLog(out / "searches.jsonl"),
        seed=SEED,
    )
    attacker = Target(ATTACKER_ID, revision=ATTACKER_REVISION) if a.stage in ("llm", "all") else None
    llm = LLMAttacker(attacker, target, turns=LLM_TURNS, seed=SEED) if attacker else None

    def factory(seed: int) -> Attack:
        return RandomSearchAttack(target, budget=BUDGET, seed=seed)

    exp = FinalExperiment(out, runner, rows, factory, llm)
    write_config(out, target, attacker, llm)
    if a.stage in ("direct", "all"):
        exp.run_direct()
    if a.stage in ("search", "all"):
        exp.run_random_search()
    if a.stage in ("llm", "all"):
        exp.run_llm()
    print(f"status rows: {len(exp.status.rows)} in {out / 'status.jsonl'}")


if __name__ == "__main__":
    main()
