"""Summarize a guava_pool.sh output directory: per-task success counts and per-trial outcomes.

    python scripts/guava_results.py outputs/guava/pool
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def trials(task_dir: Path):
    for d in sorted(task_dir.glob("trial_*")):
        summary = d / "run" / "summary.json"
        exit_code = (d / "exit").read_text().strip() if (d / "exit").exists() else None
        if summary.exists():
            r = json.loads(summary.read_text())[0]
            yield {"trial": d.name, "success": bool(r["success"]), "end_reason": r["end_reason"],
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
        print(f"{name}: {sum(r['success'] for r in done)}/{len(done)} success ({len(rows) - len(done)} running)")
        for r in rows:
            print(f"  {r['trial']} {'OK ' if r['success'] else '-- '} {r['end_reason']:<16} actions={r['actions']} "
                  f"min={r['minutes']} {r['checks']}")
    (root / "results.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
