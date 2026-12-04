"""Side-by-side HTML page comparing models on the same tasks: an erykstyle success-rate figure, then one row per task
with a video player per model.

    python -m deform_guava.eval.compare_page --out outputs/guava/compare_page \\
        --run "Gemini 4 Neon=outputs/guava/gemini4neon_plan_retry,outputs/guava/proto_gemini4neon_cachefix" \\
        --run "guava=outputs/guava/full20"

Runs are listed in plot order (the last one is drawn green). Within a run, earlier roots win: a trial found in an
earlier root replaces the same trial in later roots, and a trial directory there without a result yet is shown as a
pending placeholder.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml
from deform_guava.eval.page import episode
from deform_guava.eval.results import RESCORE, scored

sys.path.insert(0, str(Path.home() / "projects/paper-figures"))
import erykstyle as es  # noqa: E402

COLORS = {1: [es.GREEN], 2: [es.LAVENDER, es.GREEN], 3: [es.LAVENDER, es.PINK, es.GREEN]}


def trial_index(d: Path) -> int:
    return int(d.name.split("_")[1])


def collect(roots):
    tasks, instructions = {}, {}
    for root in roots:
        for task_dir in sorted(Path(root).glob("genesis_*")):
            got = tasks.setdefault(task_dir.name, {})
            for d in sorted(task_dir.glob("trial_*")):
                k = trial_index(d)
                if k in got:
                    continue
                ep = next(d.glob("run/full/episode_*"), None)
                if ep is None or not (ep / "result.json").exists():
                    got[k] = {"seed": k, "pending": True}
                    continue
                cfg = d / "run" / "effective-config.yaml"
                if cfg.exists():
                    instructions.setdefault(task_dir.name, " ".join(str(yaml.safe_load(cfg.read_text())["task_name"]).split()))
                if (ep / "episode.video.json").exists():
                    e = episode(ep)
                else:
                    res = json.loads((ep / "result.json").read_text())
                    e = {"success": scored(res["task"], res["final"], bool(res["final"]["success"])), "steps": []}
                e.update(seed=k, pending=False, src=ep / "episode.mp4" if (ep / "episode.mp4").exists() else None)
                got[k] = e
    return {t: [v[k] for k in sorted(v)] for t, v in tasks.items()}, instructions


def short(task):
    return task.replace("genesis_", "").replace("_", " ")


def figure(names, runs, task_names, out: Path):
    labels = [short(t).replace(" ", "\n") for t in task_names] + ["Overall"]
    series, ns = {}, []
    for name in names:
        counts = []
        for t in task_names:
            done = [x for x in runs[name].get(t, []) if not x["pending"]]
            counts.append((sum(x["success"] for x in done), len(done)))
        counts.append((sum(c[0] for c in counts), sum(c[1] for c in counts)))
        per_task = sorted({n for _, n in counts[:-1]})
        tag = f"n={per_task[0]}" if len(per_task) == 1 else f"n={per_task[0]}-{per_task[-1]}"
        rate, (plus, minus) = es.binomial(counts)
        series[f"{name} ({tag} per task)"] = (rate, (plus.clip(0), minus.clip(0)))
        ns.append(counts)
    for dark, suffix in ((False, ""), (True, "_dark")):
        fig, ax = es.figure(9.0, 3.0, dark=dark)
        es.bars(ax, labels, series, COLORS[len(names)])
        es.divider(ax, len(task_names) - 0.5)
        es.percent(ax)
        ax.set_ylabel("Success Rate")
        es.legend(ax, ncol=len(names))
        es.save(fig, out / f"success{suffix}.svg")
    return ns


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Guava vs Gemini</title>
<link href="https://fonts.googleapis.com/css2?family=Roboto+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--lav:#E2DFFE;--pink:#DC98AC;--green:#6B855A;--bg:#fff;--card:#fff;--fg:#222;--mute:#666;--line:#e3e3e3;--ph:#f3f3f5}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#16161A;--card:#1D1D23;--fg:#E6E6EA;--mute:#a0a0aa;--line:#3A3A44;--ph:#24242b}}
:root[data-theme="dark"]{--bg:#16161A;--card:#1D1D23;--fg:#E6E6EA;--mute:#a0a0aa;--line:#3A3A44;--ph:#24242b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 'Roboto Mono',monospace}
.wrap{max-width:1200px;margin:auto;padding:20px 16px 40px}h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mute);font-size:12px}
figure{margin:16px 0 8px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}
figure img{width:100%;display:block}.fig-dark{display:none}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .fig-light{display:none}:root:not([data-theme="light"]) .fig-dark{display:block}}
:root[data-theme="dark"] .fig-light{display:none}:root[data-theme="dark"] .fig-dark{display:block}
figcaption{color:var(--mute);font-size:11.5px;margin-top:6px}
.task{margin-top:22px;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card)}
.thead{padding:10px 12px;border-bottom:1px solid var(--line)}.thead h2{font-size:15px;margin:0}.ins{font-size:11.5px;color:var(--mute);margin-top:2px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr))}
.col{border-right:1px solid var(--line)}.col:last-child{border-right:0}
.who{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 12px;font-weight:600}
.sw{width:12px;height:12px;border-radius:3px;border:1px solid #0005}
.dots{display:flex;gap:3px;flex-wrap:wrap}.dots b{width:12px;height:12px;border-radius:3px;cursor:pointer;border:2px solid transparent}
.dots b.ok{background:var(--green)}.dots b.no{background:var(--pink)}.dots b.pend{background:transparent;outline:1px dashed var(--mute);outline-offset:-2px}
.dots b.cur{border-color:var(--fg)}
.stage{position:relative;background:#000;aspect-ratio:1;touch-action:pan-y;user-select:none}
video{width:100%;height:100%;display:block;object-fit:contain}
.ph{position:absolute;inset:0;display:none;align-items:center;justify-content:center;flex-direction:column;gap:6px;background:var(--ph);color:var(--mute);text-align:center;padding:16px}
.ph.on{display:flex}.ph b{font-size:14px;color:var(--fg)}
.ov{position:absolute;left:0;right:0;bottom:0;padding:8px 10px;background:linear-gradient(transparent,rgba(0,0,0,.82) 22%);color:#fff;font-size:11.5px;pointer-events:none}
.ov .call{font-weight:600;word-break:break-word}.ov .res{color:var(--pink)}
.ov .why{color:#ddd;margin-top:3px;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.arr{position:absolute;top:42%;width:36px;height:52px;border:0;border-radius:6px;background:rgba(226,223,254,.85);color:#222;font:600 20px 'Roboto Mono',monospace;cursor:pointer;z-index:2}
.arr.l{left:6px}.arr.r{right:6px}.arr:disabled{opacity:.25;cursor:default}
.meta{padding:6px 12px 10px;color:var(--mute);font-size:11.5px;min-height:2.6em}
</style></head><body><div class="wrap">
<h1>Guava vs Gemini on Genesis tasks</h1><div class="sub">__SUB__</div>
<figure><img class="fig-light" src="success.svg" alt="Success rate per task for each model"><img class="fig-dark" src="success_dark.svg" alt="">
<figcaption>__CAP__</figcaption></figure>
<div id="m"></div></div>
<script>
const D=__DATA__,RUNS=__RUNS__,SPEED=__SPEED__;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const players=[];let active=null;
D.forEach(T=>{
  const el=document.createElement('section');el.className='task';
  el.innerHTML=`<div class="thead"><h2>${esc(T.label)}</h2><div class="ins">${esc(T.instruction)}</div>${T.rule?`<div class="ins">success: ${esc(T.rule)}</div>`:''}</div><div class="cols"></div>`;
  document.getElementById('m').appendChild(el);
  RUNS.forEach((R,ri)=>{
    const trials=T.runs[ri],done=trials.filter(t=>!t.pending),ok=done.filter(t=>t.success).length;
    const c=document.createElement('div');c.className='col';
    c.innerHTML=`<div class="who"><span class="sw" style="background:${R.color}"></span>${esc(R.name)} ${ok}/${done.length}${trials.length>done.length?` (+${trials.length-done.length} pending)`:''}
    <div class="dots">${trials.map((t,i)=>`<b class="${t.pending?'pend':t.success?'ok':'no'}" data-i="${i}" title="trial ${t.seed}"></b>`).join('')}</div></div>
    <div class="stage"><video muted playsinline loop preload="none"></video><div class="ph"></div>
    <button class="arr l" aria-label="previous trial">‹</button><button class="arr r" aria-label="next trial">›</button><div class="ov"></div></div>
    <div class="meta"></div>`;
    el.querySelector('.cols').appendChild(c);
    const P={trials,i:0,el:c,v:c.querySelector('video'),ov:c.querySelector('.ov'),ph:c.querySelector('.ph'),meta:c.querySelector('.meta'),last:-2};
    players.push(P);
    c.querySelector('.l').onclick=()=>show(P,P.i-1);c.querySelector('.r').onclick=()=>show(P,P.i+1);
    c.querySelectorAll('.dots b').forEach(d=>d.onclick=()=>show(P,+d.dataset.i));
    let x0=null;const st=c.querySelector('.stage');
    st.addEventListener('touchstart',e=>x0=e.touches[0].clientX,{passive:true});
    st.addEventListener('touchend',e=>{if(x0===null)return;const dx=e.changedTouches[0].clientX-x0;x0=null;if(Math.abs(dx)>40)show(P,P.i+(dx<0?1:-1));});
    st.addEventListener('mouseenter',()=>active=P);
    P.v.addEventListener('timeupdate',()=>overlay(P));
    show(P,0,false);
  });
});
const io=new IntersectionObserver(es=>es.forEach(e=>{const v=e.target;if(e.isIntersecting){if(v.dataset.src&&v.src!==v.dataset.src)v.src=v.dataset.src;v.play().catch(()=>{});}else v.pause();}),{rootMargin:'200px'});
players.forEach(P=>io.observe(P.v));
document.addEventListener('keydown',e=>{if(!active)return;if(e.key==='ArrowRight')show(active,active.i+1);if(e.key==='ArrowLeft')show(active,active.i-1);});
function show(P,i,play=true){
  const n=P.trials.length;if(i<0||i>=n)return;P.i=i;const t=P.trials[i];
  P.el.querySelector('.l').disabled=i===0;P.el.querySelector('.r').disabled=i===n-1;
  P.el.querySelectorAll('.dots b').forEach((d,k)=>d.classList.toggle('cur',k===i));
  P.last=-2;P.ov.innerHTML='';
  if(t.pending||!t.video){
    P.v.pause();P.v.removeAttribute('src');delete P.v.dataset.src;P.v.load();
    P.ph.innerHTML=t.pending?`<b>trial ${t.seed}: video pending</b><span>this trial is still running</span>`:`<b>trial ${t.seed}: no video</b>`;
    P.ph.classList.add('on');P.meta.textContent=t.pending?'pending':(t.end_reason||'');return;
  }
  P.ph.classList.remove('on');P.v.dataset.src=t.video;
  if(play){P.v.src=t.video;P.v.play().catch(()=>{});}
  P.v.defaultPlaybackRate=P.v.playbackRate=SPEED;
  P.meta.textContent=`trial ${t.seed} · ${t.success?'success':'fail'} · ${t.end_reason} · ${t.actions} actions`;
}
function overlay(P){
  P.v.playbackRate=SPEED;
  const t=P.trials[P.i];if(!t||t.pending)return;const s=P.v.currentTime;let k=-1;
  t.steps.forEach((p,j)=>{if(p.t<=s+1e-3)k=j;});
  if(k===P.last)return;P.last=k;
  if(k<0){P.ov.innerHTML='';return;}
  const p=t.steps[k];
  P.ov.innerHTML=`<div class="call">${esc(p.call)}${p.ok?'':` <span class="res">${esc(p.result)}</span>`}</div><div class="why">${esc(p.why)}</div>`;
}
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=root[,root...] in plot order")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--speed", type=float, default=4.0)
    a = ap.parse_args()
    names, runs, instructions = [], {}, {}
    for spec in a.run:
        name, roots = spec.split("=", 1)
        names.append(name)
        runs[name], ins = collect(roots.split(","))
        for k, v in ins.items():
            instructions.setdefault(k, v)
    task_names = sorted(set().union(*(runs[n] for n in names)))
    vid = a.out / "videos"
    vid.mkdir(parents=True, exist_ok=True)
    for ri, name in enumerate(names):
        for t in task_names:
            for e in runs[name].get(t, []):
                src = e.pop("src", None)
                if e["pending"] or src is None:
                    e["video"] = None
                    continue
                res = json.loads((src.parent / "result.json").read_text())
                e["end_reason"] = res.get("end_reason") or ""
                e["actions"] = len(json.loads((src.parent / "actions.json").read_text())) if (src.parent / "actions.json").exists() else 0
                dst = vid / f"r{ri}_{t}_{e['seed']:02d}.mp4"
                if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-c", "copy", "-movflags",
                                    "+faststart", str(dst)], check=True)
                e["video"] = f"videos/{dst.name}"
    counts = figure(names, runs, task_names, a.out)
    colors = COLORS[len(names)]
    data = [{"task": t, "label": short(t), "instruction": instructions.get(t, ""),
             "rule": RESCORE[t][0] if t in RESCORE else "", "runs": [runs[n].get(t, []) for n in names]}
            for t in task_names]
    overall = [f"{n} {c[-1][0]}/{c[-1][1]}" for n, c in zip(names, counts)]
    pending = sum(e["pending"] for n in names for t in task_names for e in runs[n].get(t, []))
    sub = " · ".join(x for x in (a.subtitle, f"{len(task_names)} tasks", *overall,
                                 f"{pending} trial(s) pending" if pending else "") if x)
    cap = ("Success rate per task with Wilson ±1σ intervals; pending trials are excluded. "
           "Rescored tasks use the rule shown under their name.")
    html = (PAGE.replace("__SUB__", sub).replace("__CAP__", cap).replace("__SPEED__", str(a.speed))
            .replace("__RUNS__", json.dumps([{"name": n, "color": c} for n, c in zip(names, colors)]))
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    (a.out / "index.html").write_text(html)
    print(a.out / "index.html")


if __name__ == "__main__":
    main()
