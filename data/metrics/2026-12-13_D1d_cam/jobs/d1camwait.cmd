[ -f "/root/g1/env.sh" ] && . "/root/g1/env.sh"
until [ -s ~/d1/eval/cam1_heldout.json ] && [ -s ~/d1/eval/cam2_heldout.json ] && [ -s ~/d1/eval/cam4_heldout.json ]; do sleep 20; done; echo first-alpha-1-wall-evaluations-are-there; ls -la ~/d1/eval/cam*_heldout.json ~/d1/eval/cam*_stonehenge.json 2>/dev/null
