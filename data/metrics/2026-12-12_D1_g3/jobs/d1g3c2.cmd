[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=2 FRAMES=1 EVAL=$HOME/d1/eval/g3v3 WEIGHTS=$HOME/d1/runs/stageA/adapter_009600.npz SETS='wall_lookaway_all' bash train/g3_runs.sh
