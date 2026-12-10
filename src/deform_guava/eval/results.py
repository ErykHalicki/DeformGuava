"""Summarize an eval output directory (OUT/<task>/trial_XX): per-task success counts and per-trial outcomes.

    python -m deform_guava.eval.results outputs/guava/<run>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RESCORE = {
    "genesis_separate_ropes": ("both ropes at least 30% inside their own mats",
                               lambda m: m["red_in_red_zone"] >= 0.3 and m["blue_in_blue_zone"] >= 0.3),
    "genesis_pour_mug": ("at least 80% of the water poured out of the mug into the bowl",
                         lambda m: 1.0 - m["liquid_fraction_in_mug"] - m["liquid_fraction_spilled"] >= 0.8),
}


def scored(task: str, final: dict, strict: bool) -> bool:
    """Success under RESCORE's rule for the task, from the final scorer metrics, or the task's own verdict."""
    rule = RESCORE.get(task)
    return rule[1](final["scorer_audit"]["metrics"]) if rule else strict


def trials(task_dir: Path):
    for d in sorted(task_dir.glob("trial_*")):
        summary = d / "run" / "summary.json"
        exit_code = (d / "exit").read_text().strip() if (d / "exit").exists() else None
        if summary.exists():
            r = json.loads(summary.read_text())[0]
            yield {"trial": d.name, "success": scored(r["task"], r["final"], bool(r["success"])),
                   "strict_success": bool(r["success"]), "end_reason": r["end_reason"],
                   "actions": r["actions"], "minutes": round(r["wall_seconds"] / 60, 1),
                   "checks": r["final"]["scorer_audit"].get("checks", {}),
                   "video": str(next((d / "run").glob("full/episode_*/episode.mp4"), "")), "exit": exit_code}
        else:
            yield {"trial": d.name, "success": False, "end_reason": "running" if exit_code is None else f"crash({exit_code})",
                   "actions": None, "minutes": None, "checks": {}, "video": "", "exit": exit_code}


def main():
    root = Path(sys.argv[1])
    table = {t.name: list(trials(t)) for t in sorted(root.iterdir()) if t.is_dir() and any(t.glob("trial_*"))}
    for name, rows in table.items():
        done = [r for r in rows if r["end_reason"] != "running"]
        note = f" [{RESCORE[name][0]}; strict {sum(r['strict_success'] for r in done)}]" if name in RESCORE else ""
        print(f"{name}: {sum(r['success'] for r in done)}/{len(done)} success ({len(rows) - len(done)} running){note}")
        for r in rows:
            print(f"  {r['trial']} {'OK ' if r['success'] else '-- '} {r['end_reason']:<16} actions={r['actions']} "
                  f"min={r['minutes']} {r['checks']}")
    (root / "results.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
