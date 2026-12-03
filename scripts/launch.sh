#!/bin/bash
# Submit deform_guava.eval.launch for a placement layout, requesting one whole GPU of each type the layout uses locally.
#   bash scripts/launch.sh <layout.yaml> [extra sbatch args]
# The layout may set slurm: {cpus: 8, mem: 24000, time: "12:00:00"}.
set -eu
LAYOUT=$(realpath "$1"); shift
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
PY=$ROOT/.venv/bin/python
read -r GRES CPUS MEM TIME OUT < <($PY - "$LAYOUT" <<'EOF'
import sys, yaml
l = yaml.safe_load(open(sys.argv[1]))
devs = [s["device"] for s in l["sim"] if s["device"] != "cpu"] + [l[k]["device"] for k in ("vlm", "sam3") if not {"url", "provider"} & set(l.get(k, {}))]
gres = ",".join(f"gpu:{d.lower().replace('tesla', '').strip()}:1" for d in dict.fromkeys(d.lower() for d in devs))
s = l.get("slurm", {})
cpus = s.get("cpus", min(12, 2 + 2 * len(l["sim"]) + sum(x["n_envs"] for x in l["sim"]) // 3))
print(gres, cpus, s.get("mem", 24000), s.get("time", "12:00:00"), l.get("out", "outputs/guava/batch"))
EOF
)
case $OUT in /*) ;; *) OUT=$ROOT/$OUT ;; esac
mkdir -p "$OUT/_launch"
sbatch -p main --gres="$GRES" -c "$CPUS" --mem="$MEM" -t "$TIME" -J guava-batch -o "$OUT/_launch/slurm_%j.log" "$@" \
  --wrap "cd $ROOT && $PY -u -m deform_guava.eval.launch $LAYOUT"
