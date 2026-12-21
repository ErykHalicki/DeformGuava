"""One code-harness episode: show the model the directive, the arms and every camera, run the python block of each
reply in the episode's sandbox, send back what it printed, any error, the images it showed and the cameras after it
moved, until it calls ``done``, a limit is reached or the model stops writing code.

The run folder matches the guava episode's (``deform_guava.agent.engine.episode``): messages.json (images by file
name), responses.json, actions.json (one entry per code call), result.json with the same keys, final.png, and
episode.mp4 when recorded, so evaluation summaries and dataset export read both harnesses alike. Images are JPEG and
the model gets exactly the saved bytes.
"""
from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path

from deform_guava.agent.code import draw
from deform_guava.agent.code.arm import Namespace
from deform_guava.agent.code.prompt import first_message
from deform_guava.agent.code.sandbox import Sandbox
from deform_guava.agent.engine.episode import MAX_TOKENS, write
from deform_guava.agent.engine.rollout_env import _save_png

PREAMBLE = "import numpy as np\nimport scipy\nimport cv2\nnp.set_printoptions(legacy='1.25')\n"
CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
NUDGE = ("That reply had no ```python block, so nothing ran. Reply with your intent and one ```python block; call "
         "done() from the code when the directive is carried out.")
MAX_TEXT_ONLY = 3


def code_of(text: str) -> tuple[str | None, int]:
    """The first python block of a reply (None without one), and how many blocks the reply has."""
    blocks = CODE_BLOCK.findall(text)
    return (blocks[0] if blocks else None), len(blocks)


def state(engine, ns):
    score = engine.env.rob.score()
    return {"success": score["success"], "scorer_audit": score, "arms": ns.status_line()}


class _Images:
    """Saves each image the model gets as JPEG in the episode folder and builds its message parts."""

    def __init__(self, folder: Path, quality: int):
        self.folder, self.quality, self.count = folder, quality, 0

    def parts(self, items, text):
        """(parts for the model, parts for messages.json): the images, then ``text`` with their labels in order."""
        sent, saved, labels = [], [], []
        for item in items:
            data = draw.jpeg(item["image"], self.quality)
            path = self.folder / f"image_{self.count:03d}.jpg"
            path.write_bytes(data)
            self.count += 1
            h, w = item["image"].shape[:2]
            labels.append(f"{len(labels) + 1}. {item['label']} ({w}x{h})")
            sent.append({"type": "image_url",
                         "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}})
            saved.append({"type": "image_url", "image_url": {"url": str(path.resolve())}})
        if labels:
            text = f"{text}\n\nImages, in order:\n" + "\n".join(labels)
        part = {"type": "text", "text": text}
        return sent + [part], saved + [part]


def result_text(run, ns_error, k, engine, ns, robot_s):
    parts = []
    if run.output:
        parts.append(f"Output:\n{run.output.rstrip()}")
    if run.error:
        parts.append(f"Error:\n{run.error.rstrip()}")
    if ns_error:
        parts.append(f"Error:\n{ns_error}")
    if not parts:
        parts.append("The code ran with no output.")
    parts.append(ns.status_line())
    parts.append(f"Call {k} of at most {engine.max_actions}; this call ran the robot for {robot_s:.1f} s.")
    return "\n\n".join(parts)


def run_code_episode(engine, client, index, root, seed):
    folder = root / "full" / f"episode_{index:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    env, opts = engine.env, engine.opts
    env.reset(seed=seed)
    if engine.initial_settle_steps:
        env._settle(engine.initial_settle_steps)
    ns = Namespace(env, engine.cameras, opts, engine.segmenter)
    ns.begin_episode()
    sandbox = Sandbox(ns.handlers(), preamble=PREAMBLE, timeout_s=opts.exec_timeout_s,
                      max_output_chars=opts.max_output_chars)
    images = _Images(folder, opts.jpeg_quality)
    from deform_guava.sim.video import record_episode
    try:
        with record_episode(env, folder / "episode.mp4", engine.record_video, engine.video_fps):
            return _run(engine, client, index, folder, seed, ns, sandbox, images)
    finally:
        sandbox.close()


def _run(engine, client, index, folder, seed, ns, sandbox, images):
    env = engine.env
    actions, responses, audit_messages = [], [], []
    messages = [{"role": "system", "content": engine.system_prompt}]
    terminal, end_reason = None, "action_limit"
    started = time.time()

    def add(role, sent, saved):
        messages.append({"role": role, "content": sent})
        audit_messages.append({"role": role, "content": saved})

    def save_messages():
        write(folder / "messages.json", [{"role": "system", "content": engine.system_prompt}] + audit_messages)

    initial_state = state(engine, ns)
    text = first_message(env.rob.task_instruction, [a.name for a in ns.arms], ns.views.names, ns.status_line())
    add("user", *images.parts(ns.camera_views(), text))
    text_only = 0
    try:
        while len(actions) < engine.max_actions and len(responses) < engine.max_decisions:
            response = client.chat.completions.create(model=engine.model_name, messages=messages, temperature=0,
                                                       max_tokens=MAX_TOKENS)
            reply = response.choices[0].message.content or ""
            responses.append({"content": reply, "finish_reason": response.choices[0].finish_reason,
                              "usage": response.usage.model_dump() if response.usage else None})
            if getattr(response, "response_audit", None) is not None:
                responses[-1]["response_audit"] = response.response_audit
            write(folder / "responses.json", responses)
            if response.choices[0].finish_reason == "length":
                end_reason = "incomplete_model_output"
                break
            messages.append({"role": "assistant", "content": reply})
            audit_messages.append({"role": "assistant", "content": reply})
            code, blocks = code_of(reply)
            if code is None:
                text_only += 1
                if text_only >= MAX_TEXT_ONLY:
                    end_reason = "invalid_model_output"
                    break
                add("user", [{"type": "text", "text": NUDGE}], [{"type": "text", "text": NUDGE}])
                save_messages()
                continue
            text_only = 0
            entry = {"index": len(actions), "code": code, "blocks": blocks, "before": state(engine, ns),
                     "sim_start": env.sim_time}
            actions.append(entry)
            ns.begin_call()
            t0 = time.time()
            run = sandbox.run(code, idle=engine.idle)
            shown, finished, moved, ns_error = ns.end_call()
            if ns.fault is not None:
                raise ns.fault
            robot_s = ns.robot.ticks / ns.robot.fps
            entry.update(output=run.output, error=run.error or ns_error, timed_out=run.timed_out,
                         seconds=time.time() - t0, robot_seconds=robot_s, sim_end=env.sim_time,
                         after=state(engine, ns), done=finished)
            feedback = result_text(run, ns_error, len(actions), engine, ns, robot_s)
            if blocks > 1:
                feedback = f"Only the first of the reply's {blocks} python blocks ran.\n\n{feedback}"
            views = ns.camera_views(" after the call") if moved else []
            sent, saved = images.parts(shown + views, feedback)
            entry["images"] = [p["image_url"]["url"] for p in saved if p["type"] == "image_url"]
            add("user", sent, saved)
            write(folder / "actions.json", actions)
            save_messages()
            if finished is not None:
                terminal = {"success": finished[0], "summary": finished[1]}
                end_reason = "model_terminal"
                break
    except Exception as exc:
        end_reason = "infrastructure_error"
        write(folder / "error.json", {"type": type(exc).__name__, "error": str(exc)})
    final = state(engine, ns)
    _save_png(ns.views.frame(ns.views.names[0])[0], folder / "final.png")
    save_messages()
    write(folder / "actions.json", actions)
    result = {"task": engine.cfg.sim.task, "mode": "full", "episode": index, "seed_label": seed,
              "initial": initial_state, "final": final, "success": final["success"],
              "success_at_stop": final["success"], "stable_final_audits": [],
              "ever_success": initial_state["success"] or any(a["after"]["success"] for a in actions if "after" in a),
              "end_reason": end_reason, "terminal": terminal, "actions": len(actions),
              "decisions": len(responses), "seconds": time.time() - started}
    write(folder / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("initial", "final")}, default=str), flush=True)
    return result
