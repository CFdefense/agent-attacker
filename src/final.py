"""Final PD3 evaluation: held-out prompt sets, the run stages and the command line."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data import PromptSetBuilder
from main import SEED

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
