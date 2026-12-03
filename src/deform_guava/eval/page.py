"""Build a swipeable HTML page of guava eval videos, one box per task, with tool-call and reasoning overlays.

    python -m deform_guava.eval.page outputs/guava/batch outputs/guava/pool --out outputs/guava/eval_page
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import yaml
from deform_guava.eval.results import RESCORE, scored

TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
REASONING_RE = re.compile(r"<(think|plan)>(.*?)</\1>", re.S)


def reasoning(text: str) -> str:
    m = REASONING_RE.search(text)
    return " ".join((m[2] if m else TOOL_RE.sub("", text)).split())


def tool_call(text: str):
    m = TOOL_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def fmt_value(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, list):
        return "[" + ", ".join(fmt_value(x) for x in v) + "]"
    if isinstance(v, str):
        return repr(v)
    return str(v)


def fmt_call(name, kwargs):
    return f"{name}(" + ", ".join(f"{k}={fmt_value(v)}" for k, v in (kwargs or {}).items()) + ")"


def episode(ep: Path):
    res = json.loads((ep / "result.json").read_text())
    video = json.loads((ep / "episode.video.json").read_text())
    actions = json.loads((ep / "actions.json").read_text()) if (ep / "actions.json").exists() else []
    responses = json.loads((ep / "responses.json").read_text()) if (ep / "responses.json").exists() else []
    t0, t1 = video["simulation_start"], video["simulation_end"]
    span = max(t1 - t0, 1e-6)
    timed = all("sim_start" in a for a in actions)
    steps, j = [], 0
    for r in responses:
        text = r.get("content") or ""
        call = tool_call(text)
        why = reasoning(text)
        if call and j < len(actions) and actions[j]["name"] == call.get("name"):
            a = actions[j]
            start = a["sim_start"] - t0 if timed else span * j / max(len(actions), 1)
            end = a.get("sim_end", a["sim_start"]) - t0 if timed else span * (j + 1) / max(len(actions), 1)
            steps.append({"t": round(start, 2), "end": round(end, 2), "call": fmt_call(a["name"], a.get("kwargs")),
                          "result": "" if a.get("ok") else str(a.get("error", "failed"))[:80],
                          "ok": bool(a.get("ok")), "why": why})
            j += 1
        elif not call:
            steps.append({"t": round(steps[-1]["end"] if steps else 0.0, 2), "end": round(span, 2),
                          "call": " ".join(TOOL_RE.sub("", REASONING_RE.sub("", text)).split())[:80],
                          "result": "", "ok": True, "why": why})
    return {"success": scored(res["task"], res["final"], bool(res["final"]["success"])), "seed": res.get("seed_label"), "steps": steps}


def collect(roots):
    tasks = {}
    for root in roots:
        for mp4 in sorted(Path(root).glob("**/full/episode_*/episode.mp4")):
            ep = mp4.parent
            if not (ep / "result.json").exists() or "failed" in mp4.relative_to(root).parts:
                continue
            res = json.loads((ep / "result.json").read_text())
            task = res["task"]
            cfg = next((p / "effective-config.yaml" for p in ep.parents if (p / "effective-config.yaml").exists()), None)
            instruction = yaml.safe_load(cfg.read_text())["task_name"] if cfg else task
            entry = tasks.setdefault(task, {"task": task, "instruction": instruction, "trials": {}})
            key = res.get("seed_label")
            if key in entry["trials"]:
                continue
            e = episode(ep)
            e["src"] = mp4
            entry["trials"][key] = e
    return tasks


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Guava Deformable Evals</title>
<link href="https://fonts.googleapis.com/css2?family=Roboto+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--lav:#E2DFFE;--lav50:#F1EFFF;--pink:#DC98AC;--pink50:#EECCD6;--green:#6B855A;--green50:#B5C2AD;
--bg:#fff;--fg:#222;--mute:#666;--line:#e6e6e6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#16151b;--fg:#eee;--mute:#aaa;--line:#2c2b33}}
:root[data-theme="dark"]{--bg:#16151b;--fg:#eee;--mute:#aaa;--line:#2c2b33}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 'Roboto Mono',monospace}
header{padding:20px 16px 4px;max-width:1500px;margin:auto}h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mute);font-size:12px}

main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,400px),1fr));gap:16px;padding:12px 16px 32px;max-width:1500px;margin:auto}
.box{border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
.top{padding:10px 12px;background:var(--lav);color:#222}.top h2{font-size:14px;margin:0}.top .ins{font-size:11.5px;color:#444;margin-top:2px}
.rate{display:flex;align-items:center;gap:8px;margin-top:6px;font-weight:600}
.dots{display:flex;gap:3px}.dots b{width:12px;height:12px;border-radius:3px;cursor:pointer;border:2px solid transparent}
.dots b.ok{background:var(--green)}.dots b.no{background:var(--pink)}.dots b.cur{border-color:#222}
.stage{position:relative;background:#000;aspect-ratio:1;touch-action:pan-y;user-select:none}
video{width:100%;height:100%;display:block;object-fit:contain}
.ov{position:absolute;left:0;right:0;bottom:0;padding:8px 10px;background:linear-gradient(transparent,rgba(0,0,0,.82) 22%);color:#fff;font-size:11.5px;pointer-events:none}
.ov .call{font-weight:600;word-break:break-word}
.ov .res.no{color:var(--pink)}
.ov .why{color:#ddd;margin-top:3px;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.arr{position:absolute;top:42%;width:36px;height:52px;border:0;border-radius:6px;background:rgba(226,223,254,.85);color:#222;font:600 20px 'Roboto Mono',monospace;cursor:pointer}
.arr.l{left:6px}.arr.r{right:6px}.arr:disabled{opacity:.25;cursor:default}
</style></head><body>
<header><h1>Guava on Genesis deformables</h1>__SUB__</header>
<main id="m"></main>
<script>
const D=__DATA__;const SPEED=__SPEED__;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const boxes=[];
D.forEach((T,ti)=>{
  const ok=T.trials.filter(t=>t.success).length;
  const el=document.createElement('section');el.className='box';
  el.innerHTML=`<div class="top"><h2>${esc(T.task.replace('genesis_','').replace(/_/g,' '))}</h2><div class="ins">${esc(T.instruction)}</div>${T.rule?`<div class="ins">success: ${esc(T.rule)}</div>`:''}
  <div class="rate">${ok}/${T.trials.length}<div class="dots">${T.trials.map((t,i)=>`<b class="${t.success?'ok':'no'}" data-i="${i}" title="trial ${t.seed}"></b>`).join('')}</div></div></div>
  <div class="stage"><video muted playsinline loop preload="metadata"></video>
  <button class="arr l" aria-label="previous trial">‹</button><button class="arr r" aria-label="next trial">›</button><div class="ov"></div></div>`;
  document.getElementById('m').appendChild(el);
  const B={T,i:0,el,v:el.querySelector('video'),ov:el.querySelector('.ov'),last:-2};
  boxes.push(B);
  el.querySelector('.l').onclick=()=>show(B,B.i-1);el.querySelector('.r').onclick=()=>show(B,B.i+1);
  el.querySelectorAll('.dots b').forEach(d=>d.onclick=()=>show(B,+d.dataset.i));
  let x0=null;const st=el.querySelector('.stage');
  st.addEventListener('touchstart',e=>x0=e.touches[0].clientX,{passive:true});
  st.addEventListener('touchend',e=>{if(x0===null)return;const dx=e.changedTouches[0].clientX-x0;x0=null;if(Math.abs(dx)>40)show(B,B.i+(dx<0?1:-1));});
  st.addEventListener('mouseenter',()=>active=B);
  B.v.addEventListener('timeupdate',()=>overlay(B));
  show(B,0);
});
let active=boxes[0];
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')show(active,active.i+1);if(e.key==='ArrowLeft')show(active,active.i-1);});
function show(B,i){
  const n=B.T.trials.length;if(i<0||i>=n)return;B.i=i;const t=B.T.trials[i];
  B.v.src=t.video;B.v.defaultPlaybackRate=B.v.playbackRate=SPEED;B.v.play().catch(()=>{});B.last=-2;
  B.el.querySelector('.l').disabled=i===0;B.el.querySelector('.r').disabled=i===n-1;
  B.el.querySelectorAll('.dots b').forEach((d,k)=>d.classList.toggle('cur',k===i));
  overlay(B);
}
function overlay(B){
  const t=B.T.trials[B.i],s=B.v.currentTime;let k=-1;
  t.steps.forEach((p,j)=>{if(p.t<=s+1e-3)k=j;});
  if(k===B.last)return;B.last=k;
  if(k<0){B.ov.innerHTML='';return;}
  const p=t.steps[k];
  B.ov.innerHTML=`<div class="call">${esc(p.call)}${p.ok?'':` <span class="res no">${esc(p.result)}</span>`}</div>
  <div class="why">${esc(p.why)}</div>`;
}
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--speed", type=float, default=4.0)
    a = ap.parse_args()
    tasks = collect(a.roots)
    vid = a.out / "videos"
    vid.mkdir(parents=True, exist_ok=True)
    data = []
    for name in sorted(tasks):
        T = tasks[name]
        trials = [T["trials"][k] for k in sorted(T["trials"], key=lambda s: (s is None, s))]
        for t in trials:
            dst = vid / f"{name}_{t['seed']}.mp4"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(t.pop("src")), "-c", "copy", "-movflags", "+faststart",
                            str(dst)], check=True)
            t["video"] = f"videos/{dst.name}"
        data.append({"task": name, "instruction": T["instruction"], "trials": trials,
                     "rule": RESCORE[name][0] if name in RESCORE else ""})
    ok = sum(t["success"] for T in data for t in T["trials"])
    n = sum(len(T["trials"]) for T in data)
    sub = " · ".join(x for x in (a.subtitle, f"{len(data)} tasks", f"{ok}/{n} successful") if x)
    html = PAGE.replace("__SUB__", f'<div class="sub">{sub}</div>').replace("__SPEED__", str(a.speed)).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    (a.out / "index.html").write_text(html)
    print(a.out / "index.html")


if __name__ == "__main__":
    main()
