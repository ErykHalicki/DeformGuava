"""The code harness: its sandbox, the arm namespace on both rigs, camera geometry, a scripted episode and a batched
run. Tests that render need EGL (PYOPENGL_PLATFORM=egl) and are skipped without it."""
import json
import os
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from deform_guava.agent.code.arm import CodeOptions, Namespace
from deform_guava.agent.code.episode import PREAMBLE, code_of
from deform_guava.agent.code.sandbox import Sandbox

renders = pytest.mark.skipif(os.environ.get("PYOPENGL_PLATFORM") != "egl", reason="rendering needs EGL")


def test_sandbox_namespace_handlers_and_limits():
    calls, idle = [], []

    def move(x):
        time.sleep(0.3)
        calls.append(x)
        return {"q": np.arange(3)}

    def boom():
        raise ValueError("bad pose")

    @contextmanager
    def waiting():
        idle.append(threading.current_thread())
        yield

    sb = Sandbox({"arm.move": move, "arm.boom": boom, "done": lambda ok: ok}, preamble=PREAMBLE, timeout_s=1.0)
    try:
        r = sb.run("x = 41\nfor i in range(5): arm.move(i)\nx + 1", idle=waiting)
        assert (r.output, r.error, r.timed_out) == ("42\n", None, False)
        assert calls == list(range(5)) and idle and all(t is threading.current_thread() for t in idle)
        r = sb.run("print(x); arm.boom()")
        assert r.output == "41\n" and "HandlerError: ValueError: bad pose" in r.error
        r = sb.run("print(type(arm.move(9)['q']).__name__); done(True)")
        assert r.output == "ndarray\nTrue\n" and r.error is None
        assert sb.run("while True: pass").timed_out
        assert "NameError" in sb.run("x").error
        r = sb.run("import os; os._exit(3)")
        assert "exit code 3" in r.error
        assert sb.run("np.ones(2).sum()").output == "2.0\n"
    finally:
        sb.close()


def test_reply_parsing():
    assert code_of("Lift it.\n```python\narm.wait(1)\n```\n") == ("arm.wait(1)\n", 1)
    assert code_of("a\n```py\nx = 1\n```\nb\n```python\ny = 2\n```") == ("x = 1\n", 2)
    assert code_of("No code here.") == (None, 0)


def _env(task, rig=None, **kw):
    from deform_guava.sim.env import make_genesis_env

    env = make_genesis_env(task, rig=rig, **kw)
    env.reset(seed=0)
    return env


@pytest.mark.parametrize("rig", ["franka", "bimanual_yam"])
def test_arms_move_check_and_queue(rig):
    env = _env("genesis_cube_stack_reverse", rig, render=False)
    ns = Namespace(env, [], CodeOptions())
    ns.begin_episode()
    assert [a.name for a in ns.arms] == [s.name for s in env.rig.arms]
    for a in ns.arms:
        ns.begin_call()
        goal = [0.3, 0.0, 0.12] if rig == "bimanual_yam" else [0.45, 0.0, 0.15]
        state = a.move_to({"xyz": goal, "rpy": [0, 90, 30]})
        ee = state["end_effector"]
        sim = env.scene.arm(a.i)
        opened = env.scene.link_pose(sim.left_finger)[:3, 3]
        assert np.linalg.norm(np.subtract(ee["xyz"], goal)) < 0.01
        np.testing.assert_allclose(ee["approach"], [0, 0, -1], atol=0.03)
        expected = [-np.sin(np.radians(30)), np.cos(np.radians(30)), 0.0]
        assert abs(np.dot(ee["closing"], expected)) > 0.97
        assert a.set_gripper(0.0)["gripper"] < 0.05
        travel = np.linalg.inv(a.base)[:3, :3] @ (opened - env.scene.link_pose(sim.left_finger)[:3, 3])
        assert abs(np.dot(travel / np.linalg.norm(travel), expected)) > 0.97
        assert a.set_gripper(1.0)["gripper"] > 0.95
        before = ns.robot.ticks
        with pytest.raises(ValueError, match="below the table top"):
            a.move_to({"xyz": [goal[0], goal[1], a.z_min - 0.03]}, free="rpy")
        assert ns.robot.ticks == before
        lifted = a.move_ee([0, 0, 0.05], frame="base")["end_effector"]["xyz"]
        assert abs(lifted[2] - ee["xyz"][2] - 0.05) < 0.01
        assert ns.end_call()[2]
    if len(ns.arms) == 2:
        ns.begin_call()
        left, right = ns.arms
        solo = []
        for a in ns.arms:
            t = ns.robot.ticks
            a.move_ee([0, 0, -0.04], frame="base")
            solo.append(ns.robot.ticks - t)
        t = ns.robot.ticks
        left.move_ee([0, 0, 0.04], frame="base", wait=False)
        assert ns.robot.ticks == t
        right.move_ee([0, 0, 0.04], frame="base")
        assert ns.robot.ticks - t < 0.75 * sum(solo)
        ns.end_call()
        z = [a.state()["end_effector"]["xyz"][2] for a in ns.arms]
        assert abs(z[0] - z[1]) < 0.01


@renders
def test_camera_geometry():
    env = _env("genesis_cube_stack_reverse", camera_width=160, camera_height=160, backdrop="none")
    cams = ["frontview", "left_wrist"]
    ns = Namespace(env, cams, CodeOptions())
    ns.begin_episode()
    arm = ns.arms[0]
    for cam in cams:
        rgb, depth, pts = arm.camera(cam), arm.depth(cam), arm.points(cam, "base")
        assert rgb.shape[:2] == depth.shape == pts.shape[:2] and rgb.dtype == np.uint8
        h, w = depth.shape
        table = np.isfinite(pts[..., 2]) & (np.abs(pts[..., 2] - arm.z_min) < 0.025)
        assert table.sum() > 0.02 * h * w
        if cam == "frontview":
            g = env.scene.cameras[cam]
            v, u = np.mgrid[:h, :w]
            ray = np.stack([(u + 0.5 - g.cx) / g.f, (v + 0.5 - g.cy) / g.f, np.ones((h, w))], -1)
            world = (depth[..., None] * ray) @ (np.asarray(g.transform)[:3, :3] @ np.diag([1, -1, -1])).T
            world = world + np.asarray(g.transform)[:3, 3]
            ours = pts @ arm.base[:3, :3].T + arm.base[:3, 3]
            assert np.nanmax(np.abs(ours - world)) < 1e-4
        vs, us = np.nonzero(table)
        k = len(vs) // 2
        u, v = us[k], vs[k]
        np.testing.assert_allclose(arm.project(cam, pts[v, u]), [u, v], atol=0.6)
        np.testing.assert_allclose(arm.pixel_to_plane(cam, u, v, float(pts[v, u, 2])), pts[v, u], atol=2e-3)
    marks = arm.annotate("frontview", points={"goal": [0.3, 0.0, 0.0]})
    assert marks["goal"] is not None and marks["ee"] is not None and len(ns.shown) == 1


def _reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
                           usage=None)


class ScriptedModel:
    """Replies from a script by how many replies the conversation already has, so one instance serves many episodes
    at once."""

    def __init__(self, replies):
        self.replies = replies
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, messages, **kw):
        return _reply(self.replies[sum(m["role"] == "assistant" for m in messages)])


def script(arm):
    """A four-reply episode driving the arm named ``arm``."""
    return [
        f"Look at the scene and keep the start pose.\n```python\nimport time\nstart = {arm}.state()['end_effector']\n"
        f"def lift(dz):\n    return {arm}.move_ee([0, 0, dz], frame='base')\n"
        f"print({arm}.cameras(), bool(np.nanmin({arm}.depth({arm}.cameras()[0])) > 0))\n```",
        f"Lift 5 cm, think a little, and look closer.\n```python\nlift(0.05)\ntime.sleep(0.5)\n"
        f"show({arm}.cameras()[0], crop=[0, 0, 64, 64], label='corner')\n```",
        "I will think without code this time.",
        f"Finish.\n```python\nprint(round({arm}.state()['end_effector']['xyz'][2] - start['xyz'][2], 2))\n"
        "done(False, 'scripted')\n```",
    ]


def _check_episode(folder):
    result = json.loads((folder / "result.json").read_text())
    assert result["end_reason"] == "model_terminal" and result["terminal"] == {"success": False,
                                                                               "summary": "scripted"}
    assert (result["actions"], result["decisions"]) == (3, 4)
    actions = json.loads((folder / "actions.json").read_text())
    assert [a["error"] for a in actions] == [None, None, None]
    assert actions[0]["output"].endswith("True\n") and actions[2]["output"].startswith("0.05\n")
    assert actions[1]["robot_seconds"] > 0 and len(actions[1]["images"]) == 3
    messages = json.loads((folder / "messages.json").read_text())
    assert [m["role"] for m in messages] == ["system", "user"] + ["assistant", "user"] * 4
    assert "no ```python block" in messages[7]["content"][0]["text"]
    for m in messages:
        for part in m["content"] if isinstance(m["content"], list) else []:
            if part["type"] == "image_url":
                assert (folder / os.path.basename(part["image_url"]["url"])).exists()
    return result


@renders
def test_scripted_episode_and_export(tmp_path):
    from deform_guava.agent.code.engine import CodeEngine
    from deform_guava.agent.code.episode import run_code_episode
    from deform_guava.eval.run import task_config
    from deform_guava.train.export import record

    cfg = task_config("genesis_cube_stack_reverse", size=128, sam3_url="none", backdrop="none")
    engine = CodeEngine(cfg, ["frontview", "left_wrist"])
    run_code_episode(engine, ScriptedModel(script("left")), 0, tmp_path, 0)
    folder = tmp_path / "full" / "episode_000"
    _check_episode(folder)
    out = tmp_path / "export"
    (out / "images").mkdir(parents=True)
    rec = record(folder / "result.json", out, "ep")
    assert rec["system"] == engine.system_prompt and len(rec["images"]) == 2 + 3
    assert [t["from"] for t in rec["conversations"]] == ["human"] + ["gpt", "human"] * 4


@renders
def test_batched_episodes(tmp_path, monkeypatch):
    import argparse

    import deform_guava.eval.batch as batch

    ap = argparse.ArgumentParser()
    batch.add_eval_arguments(ap)
    a = ap.parse_args(["--task", "genesis_cube_stack_reverse", "--harness", "code", "--sam3-url", "none",
                       "--size", "128", "--backdrop", "none", "--cameras", "frontview", "left_wrist",
                       "--output-dir", str(tmp_path)])
    a.batch, a.mode = 2, "free"
    monkeypatch.setattr(batch, "model_client", lambda _: ScriptedModel(script("left")))
    task_dir = tmp_path / a.task
    task_dir.mkdir()
    batch.run_batched(a, [0, 1], task_dir)
    for k in (0, 1):
        assert (task_dir / f"trial_{k:02d}" / "exit").read_text() == "0\n"
        _check_episode(task_dir / f"trial_{k:02d}" / "run" / "full" / "episode_000")
    stats = json.loads(next(task_dir.glob("batch_*.json")).read_text())
    assert stats["batch"] == 2 and stats["exit_codes"] == [0, 0]
