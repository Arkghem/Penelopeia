[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
cd ~/Penelopeia && GPU=0 ORDER="adapter base" OUT=$HOME/d1/g4c bash train/g4_bridge.sh
