"""G2 的一个检查：桥接收不到 SIGUSR1。按桥接的导入顺序一步一步来，每一步之后看 SIGUSR1 在 C 层的处理函数地址
变没变，再给自己发一次，看 Python 层的处理函数收不收得到。"""
import ctypes, os, signal, sys, time

class SigAction(ctypes.Structure):
    _fields_ = [("handler", ctypes.c_void_p), ("mask", ctypes.c_ubyte * 128),
                ("flags", ctypes.c_int), ("restorer", ctypes.c_void_p)]

libc = ctypes.CDLL(None, use_errno=True)
got = []
signal.signal(signal.SIGUSR1, lambda *_: got.append(1))
base = None

def probe(stage):
    global base
    old = SigAction()
    libc.sigaction(signal.SIGUSR1, None, ctypes.byref(old))
    if base is None:
        base = old.handler
    n0 = len(got)
    os.kill(os.getpid(), signal.SIGUSR1)
    time.sleep(0.3)
    print(f"{stage}: C 层处理函数 {old.handler:#x}（{'和一开始一样' if old.handler == base else '换了'}），"
          f"这一步收到 {len(got) - n0} 次", flush=True)

probe("纯 Python")
import torch
probe("import torch 以后")
import cv2, numpy, PIL
probe("import cv2、numpy、PIL 以后")
from lingbot import cli
probe("import lingbot.cli 以后")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(cli.REPO, ".inductor_cache"))
from lingbot.play.control import InputState
from lingbot.play.live import LiveSource, build_pipe, output_size
probe("import lingbot.play.live 以后")
scene_dir = os.path.join(cli.REPO, cli.SCENES["lake"])
pipe = build_pipe(os.path.join(cli.REPO, cli.CKPT_DIR), os.path.join(cli.REPO, cli.ASSETS_DIR))
probe("build_pipe 以后")
os._exit(0)
