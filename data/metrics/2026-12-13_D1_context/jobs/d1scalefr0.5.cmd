[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=1 SCALE=0.5 LATENT=0 FRAMES=1 EVAL=$HOME/d1/eval/g3scalefr WEIGHTS="$HOME/d1/runs/stageA/adapter_009600.npz $HOME/d1/runs/wrong4/adapter.npy" SETS='stonehenge_lookaway wall_lookaway_all' bash train/g3_runs.sh
