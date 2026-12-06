#!/bin/zsh
# Re-measure the wave at x = 885 m for each run: regenerate film frames from the checkpoints around the engine gauge's
# maximum (-1 s to +7 s), analyse them with gauge885_remeasure.py, then delete the frames.
# usage: analysis/gauge885_batch.sh <run> [<run> ...]   -> analysis/gauge885_work/results.jsonl
cd "$(dirname "$0")/.."
W=$(pwd)/analysis/gauge885_work; mkdir -p $W
for r in "$@"; do
  w=$(python3 -c "
import json
S=[json.loads(l) for l in open('runs/$r/stats.jsonl')]
c=json.load(open('runs/$r/config.json')); gi=c['gauges'].index(885.0); fps=c.get('fps',30)
g=max(S,key=lambda s:s['gauges'][gi][1]); f=g['f']
print(max(0,f-30), f+int(7*fps))")
  set -- ${=w}; f0=$1; f1=$2
  python3 run.py film $r $f0 $f1 30 > $W/log_$r.txt 2>&1
  python3 analysis/gauge885_remeasure.py results/film/${r}_$f0 | tail -1 >> $W/results.jsonl
  rm -rf results/film/${r}_$f0
done
