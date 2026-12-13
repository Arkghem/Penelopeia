[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=1 FRAMES=1 EVAL=$HOME/d1/eval/g3v3 SETS='wall_lookaway stonehenge_return wall_return' bash train/g3_runs.sh
