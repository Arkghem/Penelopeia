[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=3 FRAMES=1 EVAL=$HOME/d1/eval/latent bash train/g3_runs.sh
