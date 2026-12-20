"""Convert a ShareGPT dataset (deform_guava.train.export) to the layout of AIcell/Guava-4B-SFT-data's training.jsonl:
ms-swift messages with string content, tool feedback as user turns, the reasoning and tool call inline in each
assistant turn, loss set on every assistant turn and metadata as a JSON string. Image paths are relative to the repo
root, where scripts/run_sft.sh runs. A hosted teacher's <plan> tags are written as <think>, in its replies and in its
system prompt, and whitespace around a reply is dropped. Episodes that do not fit are left out and listed in
summary.json: a reply without reasoning or without one valid tool call, or an episode that does not end on the
teacher's own "Task complete." or "Task failed.".

    python -m deform_guava.train.students.guava_sft outputs/datasets/<name>/data.jsonl

writes training.jsonl and summary.json next to the input.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from deform_guava import REPO
from deform_guava.train.students.qwen35 import parse_assistant_turn


def think_tags(text: str) -> str:
    return text.replace("<plan>", "<think>").replace("</plan>", "</think>")


def convert_row(row: dict, image_path) -> dict:
    messages = [{"role": "system", "content": think_tags(row["system"])}]
    reply = None
    for turn in row["conversations"]:
        if turn["from"] != "gpt":
            messages.append({"role": "user", "content": turn["value"]})
            continue
        value = think_tags(turn["value"]).strip()
        try:
            reply = parse_assistant_turn(value)
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(str(e).split(": ")[0]) from e
        if "reasoning_content" not in reply:
            raise ValueError("reply without reasoning")
        messages.append({"role": "assistant", "content": value, "loss": True})
    if reply is None or row["conversations"][-1]["from"] != "gpt" or "tool_calls" in reply:
        raise ValueError("episode does not end on the teacher's terminal reply")
    if sum(m["content"].count("<image>") for m in messages) != len(row["images"]):
        raise ValueError("image markers and image list disagree")
    return {"id": row["id"], "messages": messages, "images": [image_path(p) for p in row["images"]],
            "metadata": json.dumps(row["metadata"], ensure_ascii=False)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="ShareGPT data.jsonl from deform_guava.train.export")
    a = ap.parse_args()
    folder = a.input.resolve().parent
    kept, by_task, skipped = [], {}, {}
    with a.input.open() as f:
        for line in f:
            row = json.loads(line)
            try:
                kept.append(convert_row(row, lambda p: os.path.relpath(folder / p, REPO)))
            except ValueError as e:
                skipped[row["id"]] = str(e)
                continue
            by_task[row["metadata"]["task"]] = by_task.get(row["metadata"]["task"], 0) + 1
    with (folder / "training.jsonl").open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"episodes": len(kept), "by_task": by_task,
               "assistant_turns": sum(m["role"] == "assistant" for r in kept for m in r["messages"]),
               "images": sum(len(r["images"]) for r in kept), "skipped": skipped}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
