[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=2 SCALE=0.25 LATENT=0 CONTEXTS=0,full EVAL=$HOME/d1/eval/g3scale WEIGHTS="$HOME/d1/runs/pilot4/adapter.npy $HOME/d1/runs/stageA/adapter_009600.npz" SETS='stonehenge_lookaway wall_lookaway_all' bash train/g3_runs.sh
