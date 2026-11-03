import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_generated_configs_match_the_checkpoints() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/dump_configs.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "configs/*.yaml no longer match the committed checkpoints; "
        f"run scripts/dump_configs.py\n{result.stdout}\n{result.stderr}"
    )
