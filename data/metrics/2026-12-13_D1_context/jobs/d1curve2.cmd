[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=1 EVAL=$HOME/d1/eval/g3curve LATENT=0 FRAMES=0 WEIGHTS="$HOME/d1/runs/wrong2/adapter_000400.npz $HOME/d1/runs/wrong2/adapter_000800.npz $HOME/d1/runs/wrong2/adapter_001200.npz" SETS='stonehenge_lookaway wall_lookaway_all' bash train/g3_runs.sh
