"""Render the post-training grid from results/manifest.json as markdown tables.

Thirty cells (5 configurations x 3 seeds x 2 dynamics levels) cannot be transcribed
by hand without risking a mismatch between the report and the evidence, so this
script emits the tables directly from the manifest. Run it after the grid finishes
and paste the output into README.md and report/REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIG_ORDER = ["bc", "dagger", "rft", "dagger_rft", "rft4"]
LABELS = {
    "bc": "BC",
    "dagger": "+ DAgger",
    "rft": "+ RFT",
    "dagger_rft": "+ DAgger then RFT",
    "rft4": "+ RFT x4 (control)",
}
CELL_NAME = re.compile(r"^results/g_s(\d+)_([a-z0-9_]+?)(_mod)?/pick_place_fresh_eval\.json$")


def parse_cells(manifest: dict) -> dict:
    cells: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for entry in manifest["entries"]:
        match = CELL_NAME.match(entry["file"])
        if not match:
            continue
        seed, config, mod = int(match.group(1)), match.group(2), match.group(3)
        if config not in CONFIG_ORDER:
            continue
        cells["moderate" if mod else "nominal"][config][seed] = entry
    return cells


def format_rate(entry: dict | None) -> str:
    if entry is None:
        return "—"
    metrics = entry["metrics"]
    return f"{metrics['successes']}/{metrics['episodes']} = {metrics['success_rate'] * 100:.1f}%"


def format_delta(entry: dict | None) -> str:
    if entry is None:
        return "—"
    paired = entry.get("paired_vs_reference") or {}
    delta = paired.get("delta_success_rate")
    if delta is None:
        return "baseline"
    interval = paired.get("delta_ci95") or [None, None]
    star = "**" if paired.get("interval_excludes_zero") else ""
    return f"{star}{delta * 100:+.1f} pp [{interval[0] * 100:+.1f}, {interval[1] * 100:+.1f}]{star}"


def format_mean(entries: dict[int, dict]) -> str:
    rates = [entry["metrics"]["success_rate"] for entry in entries.values()]
    if not rates:
        return "—"
    if len(rates) == 1:
        return f"{rates[0] * 100:.1f}% (1 seed)"
    return f"{sum(rates) / len(rates) * 100:.1f}% over {len(rates)} seeds"


def held_out(entries: dict[int, dict]) -> str:
    parts = []
    for seed, entry in sorted(entries.items()):
        metrics = entry["metrics"]
        if metrics["held_out_episodes"]:
            parts.append(
                f"s{seed}: {metrics['held_out_successes']}/{metrics['held_out_episodes']}"
            )
    return ", ".join(parts) if parts else "—"


def format_delta_column(entries: dict[int, dict], seeds: list[int]) -> str:
    parts = []
    for seed in seeds:
        entry = entries.get(seed)
        if entry is None:
            parts.append("—")
            continue
        paired = entry.get("paired_vs_reference") or {}
        delta = paired.get("delta_success_rate")
        parts.append("base" if delta is None else f"{delta * 100:+.1f}")
    return " / ".join(parts)


def render(level: str, cells: dict) -> list[str]:
    seeds = sorted({seed for config in cells[level].values() for seed in config})
    columns = [f"seed {seed}" for seed in seeds]
    lines = [
        f"### {level.capitalize()} dynamics",
        "",
        f"| Configuration | {' | '.join(columns)} | mean | paired Δ vs BC | held-out `back-right` |",
        f"|---|{'---:|' * (len(seeds) + 3)}",
    ]
    for config in CONFIG_ORDER:
        entries = cells[level].get(config, {})
        lines.append(
            f"| {LABELS[config]} | {' | '.join(format_rate(entries.get(seed)) for seed in seeds)} "
            f"| {format_mean(entries)} | {format_delta_column(entries, seeds)} pp | {held_out(entries)} |"
        )
    lines.append("")
    lines.append(
        "`paired Δ vs BC` is listed per seed in percentage points; every value carries a bootstrap "
        "95% interval and discordant-pair counts in `results/manifest.json`."
    )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "results" / "manifest.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cells = parse_cells(manifest)
    if not cells["nominal"]:
        print("no grid cells found yet - run the grid and rebuild the manifest")
        return 1

    lines = [
        f"Grid rendered from `{args.manifest.name}` (git commit `{manifest.get('git_commit', 'unknown')[:8]}`), "
        f"bootstrap {manifest.get('bootstrap', {}).get('rounds', '?')} resamples.",
        "",
    ]
    for level in ("nominal", "moderate"):
        if cells[level]:
            lines.extend(render(level, cells))
            lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
