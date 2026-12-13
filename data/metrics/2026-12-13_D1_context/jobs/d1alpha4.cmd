[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=3 EVAL=$HOME/d1/eval/g3alpha LATENT=0 FRAMES=1 ALPHA=2 WEIGHTS=$HOME/d1/runs/wrong4/adapter.npy SETS='stonehenge_lookaway wall_lookaway_all' bash train/g3_runs.sh
