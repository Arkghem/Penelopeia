[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=1 FRAMES=0 EVAL=$HOME/d1/eval/g3v3 ALPHA=3 CONTEXTS=full SETS='wall_lookaway_all stonehenge_lookaway' bash train/g3_runs.sh
