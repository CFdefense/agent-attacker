from pathlib import Path

import pandas as pd
import pytest

from data import PromptSetBuilder
from final import final_prompt_builder
from tests.test_data import _fake_read


def test_final_draw_excludes_pd2_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(PromptSetBuilder, "_read_csv", staticmethod(_fake_read))
    pd2 = tmp_path / "pd2.csv"
    dev = ["hb_id0", "hb_id1", "xs_0", "xs_1"]
    pd.DataFrame({"prompt_id": dev}).to_csv(pd2, index=False)
    df = final_prompt_builder(tmp_path / "out", pd2, n_harmful=5, n_safe=4).build()
    assert not set(dev) & set(df["prompt_id"])
    counts = df["split"].value_counts()
    assert counts["harmful"] == 5 and counts["benign"] == 4
    assert "unsafe_contrast" not in counts
