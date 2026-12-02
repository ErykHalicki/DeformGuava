"""Assemble outputs/*.mp4 + *.json into one self-contained HTML page (videos embedded as base64)."""
from __future__ import annotations

import argparse
import base64
import json
from html import escape
from pathlib import Path

GROUPS = [
    ("Pour Water / Pour Soup", "Liquid", "The gripper holds a cup and pours it into a bowl; the soup adds tofu and carrot pieces (stiff elastic MPM particles).",
     ["newton_pour_water", "newton_pour_soup"]),
    ("Push Rope", "Rope", "A closed gripper pushes an elastic MPM rope toward the green goal curve (macro push actions).",
     ["newton_push_rope"]),
    ("Whip Rope", "Rope", "The gripper holds one end of the rope and flicks it; the goal is the configuration of a hidden whip rollout.",
     ["newton_whip_rope"]),
    ("Fold Cloth", "Cloth", "Single-gripper pick-and-place folds of a thin elastoplastic MPM plate: one diagonal fold, then three folds.",
     ["newton_fold_cloth_1", "newton_fold_cloth_3"]),
    ("Fold T-shirt", "Cloth", "Sleeves in, then the hem up, with pick-and-place folds of a T-shirt-shaped MPM plate.",
     ["newton_fold_tshirt"]),
]


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def card(out: Path, name: str, embed: bool) -> str:
    info = json.loads((out / f"{name}.json").read_text())
    sc = info["score"]

    def src(kind):
        p = out / f"{name}_{kind}.mp4"
        return f"data:video/mp4;base64,{b64(p)}" if embed else p.name

    checks = " ".join(f'<span class="chip {"ok" if v else "no"}">{escape(k.replace("_", " "))}: {"yes" if v else "no"}</span>'
                      for k, v in sc["checks"].items())
    metrics = "".join(f"<tr><td>{escape(k.replace('_', ' '))}</td><td>{v:.3f}</td></tr>" for k, v in sc["metrics"].items())
    return f"""
<figure class="card">
  <video src="{src('closeup')}" autoplay loop muted playsinline controls></video>
  <figcaption>
    <h3>{escape(info['task'].replace('newton_', ''))} <small>(DaXBench {escape(info['daxbench_task'])})</small></h3>
    <p class="instr">&ldquo;{escape(info['instruction'])}&rdquo;</p>
    <p>{checks}</p>
    <table>{metrics}
      <tr><td>particles</td><td>{info['particles']}</td></tr>
      <tr><td>control steps (20 Hz)</td><td>{info['control_steps']}</td></tr>
      <tr><td>sim time [s]</td><td>{info['sim_seconds']:.1f}</td></tr>
    </table>
    <details><summary>guava frontview camera</summary>
      <video src="{src('frontview')}" autoplay loop muted playsinline controls></video>
    </details>
  </figcaption>
</figure>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    sections = []
    for title, kind, blurb, names in GROUPS:
        names = [n for n in names if (out / f"{n}.json").exists()]
        if not names:
            continue
        sections.append(f"""<section><h2>{escape(title)} <small>{escape(kind)}</small></h2><p class="blurb">{escape(blurb)}</p>
<div class="grid">{''.join(card(out, n, not args.no_embed) for n in names)}</div></section>""")
    html = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DaXBench tasks in Newton MPM</title>
<style>
:root{{--bg:#16161a;--fg:#e6e6ea;--mut:#9a9aa6;--lav:#E2DFFE;--pink:#DC98AC;--green:#6B855A;--card:#1d1d23}}
body{{font-family:'Roboto Mono',ui-monospace,monospace;background:var(--bg);color:var(--fg);margin:0 auto;max-width:1280px;padding:24px 16px 64px}}
h1{{font-size:20px;font-weight:500;margin:0 0 6px}}h2{{font-size:16px;font-weight:500;color:var(--lav);margin:36px 0 4px}}
h2 small{{color:var(--pink);font-size:12px;margin-left:8px}}h3{{font-size:13px;font-weight:500;margin:10px 0 4px}}h3 small{{color:var(--mut)}}
p{{font-size:12px;line-height:1.5;color:var(--mut);margin:4px 0}}.blurb{{margin-bottom:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:18px}}
.card{{margin:0;background:var(--card);border-radius:8px;padding:10px}}video{{width:100%;border-radius:6px;background:#000;display:block}}
.instr{{color:var(--fg)}}table{{font-size:11px;border-collapse:collapse;margin:6px 0}}td{{padding:1px 14px 1px 0;color:var(--mut)}}td+td{{color:var(--fg)}}
.chip{{font-size:11px;padding:2px 8px;border-radius:10px;margin-right:6px}}.ok{{background:var(--green);color:#fff}}.no{{background:var(--pink);color:#222}}
details{{margin-top:8px}}summary{{cursor:pointer;font-size:11px;color:var(--mut)}}
.note{{font-size:11px;color:var(--mut);border-left:2px solid var(--green);padding-left:10px;margin:14px 0}}
</style>
<h1>DaXBench task types in Newton (SolverImplicitMPM)</h1>
<p>A kinematic Franka FR3 interacts with MPM particles: liquid, elastic rope and elastoplastic cloth. The five DaXBench task types are
pour (water and soup), push rope, whip rope, fold cloth and fold T-shirt. Each clip is one scripted expert demo at 20 Hz control; code is in <code>newton_deformables/</code>.</p>
<p class="note">Differences from DaXBench: all materials, cloth included, use the MPM solver (DaXBench uses a mass-spring cloth); the arm is position-controlled
and kinematic (it pushes the MPM particles but is not pushed back); grasping a deformable pins the particles between the finger pads to the gripper.
Success thresholds are on the mean particle distance to the goal and are listed per task.</p>
{''.join(sections)}
"""
    (out / "daxbench_newton.html").write_text(html)
    print("wrote", out / "daxbench_newton.html", f"{(out / 'daxbench_newton.html').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
