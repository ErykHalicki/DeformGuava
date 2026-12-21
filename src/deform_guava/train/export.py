"""Export evaluation episodes as a model-agnostic ShareGPT dataset: data.jsonl plus the observation images.

Each record is the conversation exactly as the teacher saw and wrote it: the system prompt, the initial observation
(task, tool list, gripper; or for the code harness the directive, arms and camera views), every reply verbatim, and
the feedback after it. Observations carry their images as leading <image> markers. A reply's native reasoning
summary, when the provider returned one, is kept beside the reply in ``reasoning`` and was never part of the model's
context. Student-specific formats (Qwen native, ms-swift) are built from this by the adapters in
deform_guava.train.students.

    python -m deform_guava.train.export outputs/guava/<run> --out outputs/datasets/<name>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from deform_guava.eval.results import scored

ROLES = {"user": "human", "assistant": "gpt", "tool": "tool"}


def episodes(roots: list[Path]):
    for root in roots:
        for path in sorted(root.rglob("full/episode_*/result.json")):
            yield root, path


def _link(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def record(result_path: Path, out: Path, prefix: str) -> dict:
    folder = result_path.parent
    run = folder.parent.parent
    result = json.loads(result_path.read_text())
    messages = json.loads((folder / "messages.json").read_text())
    responses = json.loads((folder / "responses.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text()) if (run / "protocol.json").exists() else {}
    if not messages or messages[0]["role"] != "system":
        raise ValueError("messages.json must start with the system prompt")
    replies = iter(r for r in responses if r.get("finish_reason") != "length")
    conversations, images = [], []
    for m in messages[1:]:
        role = ROLES[m["role"]]
        if isinstance(m["content"], str):
            turn = {"from": role, "value": m["content"]}
        else:
            markers, texts = [], []
            for part in m["content"]:
                if part["type"] == "text":
                    texts.append(part["text"])
                elif part["type"] == "image_url":
                    src = folder / Path(part["image_url"]["url"]).name
                    dst = out / "images" / f"{prefix}_{src.name}"
                    _link(src, dst)
                    images.append(str(dst.relative_to(out)))
                    markers.append("<image>")
            turn = {"from": role, "value": "\n".join(markers + texts)}
        if role == "gpt":
            reply = next(replies)
            if reply["content"] != turn["value"]:
                raise ValueError("responses.json and messages.json disagree")
            reasoning = (reply.get("response_audit") or {}).get("reasoning")
            if reasoning:
                turn["reasoning"] = reasoning
        conversations.append(turn)
    task = result["task"]
    cost = sum((r.get("usage") or {}).get("cost") or 0.0 for r in responses)
    metadata = {
        "task": task, "seed": result["seed_label"], "success": scored(task, result["final"], result["success"]),
        "task_success": result["success"], "end_reason": result["end_reason"], "terminal": result["terminal"],
        "actions": result["actions"], "decisions": result["decisions"], "model": protocol.get("model"),
        "provider": next(((r.get("response_audit") or {}).get("provider") for r in responses
                          if (r.get("response_audit") or {}).get("provider")), None),
        "prompt": Path(protocol["prompt"]).name if protocol.get("prompt") else None,
        "harness": protocol.get("harness", "guava"),
        "coordinate_frame": "arm_base" if protocol.get("harness") == "code" else "table_aligned",
        "cost_usd": round(cost, 6), "source": str(folder),
    }
    return {"id": prefix, "system": messages[0]["content"], "conversations": conversations, "images": images,
            "metadata": metadata}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path, help="eval output directories, searched recursively")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include", choices=("success", "all"), default="success",
                    help="success: only episodes that pass the task rule (eval.results.RESCORE where set)")
    a = ap.parse_args()
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    kept, skipped, ids = [], {}, set()
    for root, path in episodes(a.roots):
        result = json.loads(path.read_text())
        if result["end_reason"] == "infrastructure_error":
            skipped["infrastructure_error"] = skipped.get("infrastructure_error", 0) + 1
            continue
        if a.include == "success" and not scored(result["task"], result["final"], result["success"]):
            skipped["failure"] = skipped.get("failure", 0) + 1
            continue
        trial = next((p for p in path.parts if p.startswith("trial_")), "trial")
        prefix = (f"{root.resolve().name}_{result['task']}_{trial}_seed{result['seed_label']}"
                  f"_ep{result['episode']:03d}")
        if prefix in ids:
            raise SystemExit(f"two episodes share the id {prefix}; pass each run folder as its own root")
        ids.add(prefix)
        kept.append(record(path, a.out, prefix))
    with (a.out / "data.jsonl").open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_task = {}
    for r in kept:
        by_task[r["metadata"]["task"]] = by_task.get(r["metadata"]["task"], 0) + 1
    print(json.dumps({"records": len(kept), "by_task": by_task, "skipped": skipped, "out": str(a.out)}))


if __name__ == "__main__":
    main()
