[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=0 FRAMES=1 EVAL=$HOME/d1/eval/g3v3 SETS='stonehenge_lookaway wall_lookaway_all' bash train/g3_runs.sh
