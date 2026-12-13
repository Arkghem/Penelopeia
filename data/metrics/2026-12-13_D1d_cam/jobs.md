| 任务 | 开始（UTC） | 退出码 | 命令 |
|---|---|---|---|
| d1cam：四组训练 + 第一遍 G2（作废） | 2026-12-12T23:57:20Z | 0 | `cd ~/Penelopeia && bash train/pilot_cam.sh` |
| d1camg2：第二遍 G2（用的那一遍） | 2026-12-13T03:02:51Z | 0 | `cd ~/Penelopeia && G2_ONLY=1 bash train/pilot_cam.sh` |
| d1camwait：等第一遍 G2 的文件（文件没有生成，一直在等；手动结束） | 2026-12-13T00:02:17Z | 1 | `until [ -s ~/d1/eval/cam1_heldout.json ] && [ -s ~/d1/eval/cam2_heldout.json ] && [ -s ~/d1/eval/cam4_heldout.json ]; do sleep 20; done; echo first-alpha-1-wall-evaluations-are-there; ls -la ~/d1/eval/cam*_heldout.json ~/d1/eval/cam*_stonehenge.json 2>/dev/null` |
| d1dframes：整幅的量（frames.py，对着全部帧；13 日补的） | 2026-12-13T04:24:52Z | 0 | `cd /tmp/d1d && . ~/lingbot-world-v2-realtime/.venv/bin/activate && python frames.py ~/d1/eval/frames --out /tmp/d1d` |
| d1dsmoke：烟测，相机入口 | 2026-12-12T23:55:10Z | 0 | `cd ~/Penelopeia && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && . ~/lingbot-world-v2-realtime/.venv/bin/activate && CUDA_VISIBLE_DEVICES=0 python train/smoke_cam.py --data $HOME/d1/recordings/wall_forward_s102 --out $HOME/d1/eval/d1d_smoke.json` |
| d1dsmokepatch：烟测，第 0 层的入口（对照） | 2026-12-12T23:55:11Z | 0 | `cd ~/Penelopeia && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && . ~/lingbot-world-v2-realtime/.venv/bin/activate && CUDA_VISIBLE_DEVICES=1 python train/smoke_cam.py --entry patch --data $HOME/d1/recordings/wall_forward_s102 --out $HOME/d1/eval/d1d_smoke_patch.json` |
