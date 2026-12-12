[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=1 FRAMES=1 EVAL=$HOME/d1/eval/g3v3 WEIGHTS=$HOME/d1/runs/stageA/adapter_009600.npz SETS='stonehenge_lookaway wall_lookaway stonehenge_return wall_return' bash train/g3_runs.sh
