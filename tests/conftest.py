import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest

from eval_harness.runner import run_eval
from eval_harness.schemas import EvalDataset, RunDetail, load_dataset
from targets.mock_agent import MOCK_VERSIONS, MockAgent

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "datasets" / "golden_30.json"
RUN_TIME = datetime(2026, 12, 19, 9, 0, tzinfo=UTC)


@pytest.fixture(scope="session")
def golden() -> EvalDataset:
    return load_dataset(GOLDEN_PATH)


@pytest.fixture(scope="session")
def mock_runs(golden: EvalDataset) -> dict[str, RunDetail]:
    """三個 mock 版本各跑一次的完整結果（固定 run_id 與時間，可重現）。"""
    return {
        version: asyncio.run(
            run_eval(MockAgent(version), golden, run_id=f"run-{version}", created_at=RUN_TIME)
        )
        for version in MOCK_VERSIONS
    }
