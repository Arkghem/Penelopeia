"""assets/drone/prepare.py against a small GLB built here (C18b).

The script turns the downloaded Inspire 2 model into the file the renderer loads: the display stand's node and
everything under it go, then the meshes and materials nothing uses any more, and animation channels that aimed at
removed nodes. It refuses anything that is not that model (no four propeller pivots), anything with skins or
cameras (it does not renumber joints), a file that is not a GLB, and an output that exists (unless --force).

Standard library only. The script is run in a subprocess with -I, as the instructions in it say.

    python3 -m unittest mock/test_drone_asset -v
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PREPARE = _HERE.parent / "assets" / "drone" / "prepare.py"
PIVOTS = ("PROPELLER1_low", "PROPELLER2_low", "PROPELLER3_low", "PROPELLER4_low")


def make_glb(path: Path, *, stand: bool = True, pivots: tuple[str, ...] = PIVOTS, skins: bool = False,
             cameras: bool = False) -> bytes:
    """A GLB in the shape of the downloaded model, tiny: a body mesh with material 0, four pivots (nodes without a
    mesh) each over a blade mesh with material 0, and with `stand` a node "PISTE" (mesh with material 1) over a child
    "PISTE_PISTE_0" (mesh with material 1). One animation with a channel per node. Five bufferViews of a few bytes
    each stand for the vertex data."""
    nodes: list[dict] = [{"name": "body", "mesh": 0}]
    meshes = [{"name": "body", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}]
    for k, name in enumerate(pivots):
        nodes.append({"name": name, "translation": [1.0 * k, 0.0, 0.0], "children": [len(nodes) + 1]})
        nodes.append({"name": f"{name}_HELICES_0", "mesh": len(meshes), "translation": [3.0, 0.0, 0.0]})
        meshes.append({"name": f"blade{k}", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]})
    roots = [0]
    if stand:
        roots.append(len(nodes))
        nodes.append({"name": "PISTE", "mesh": len(meshes), "children": [len(nodes) + 1]})
        nodes.append({"name": "PISTE_PISTE_0", "mesh": len(meshes) + 1})
        meshes.append({"name": "stand", "primitives": [{"attributes": {"POSITION": 2}, "indices": 3, "material": 1}]})
        meshes.append({"name": "stand_top", "primitives": [{"attributes": {"POSITION": 2}, "indices": 3, "material": 1}]})
    if cameras:
        nodes[0]["camera"] = 0
    document = {
        "asset": {"version": "2.0", "generator": "test"}, "scene": 0, "scenes": [{"nodes": roots}],
        "nodes": nodes, "meshes": meshes,
        "materials": [{"name": "drone"}, {"name": "stand"}],
        "animations": [{"name": "Take 001", "samplers": [{"input": 4, "output": 4, "interpolation": "LINEAR"}],
                        "channels": [{"sampler": 0, "target": {"node": i, "path": "rotation"}} for i in range(len(nodes))]}],
        "accessors": [{"bufferView": v, "componentType": 5126, "count": 1, "type": "SCALAR"} for v in range(5)],
        "bufferViews": [{"buffer": 0, "byteOffset": 4 * v, "byteLength": 4} for v in range(5)],
        "buffers": [{"byteLength": 20}],
    }
    if skins:
        document["skins"] = [{"joints": [0], "skeleton": 0}]
    if cameras:
        document["cameras"] = [{"type": "perspective"}]
    binary = b"".join(struct.pack("<f", float(v)) for v in range(5))                     # 20 字节
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob = (struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(binary))
            + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(binary), 0x004E4942) + binary)
    path.write_bytes(blob)
    return blob


def read_glb(data: bytes) -> tuple[dict, bytes, int]:
    magic, version, length = struct.unpack_from("<III", data, 0)
    json_len, kind = struct.unpack_from("<II", data, 12)
    assert (magic, version, length, kind) == (0x46546C67, 2, len(data), 0x4E4F534A)
    assert json_len % 4 == 0
    document = json.loads(data[20:20 + json_len])
    bin_len, kind = struct.unpack_from("<II", data, 20 + json_len)
    assert kind == 0x004E4942 and length == 12 + 8 + json_len + 8 + bin_len
    return document, data[28 + json_len:], json_len


class PrepareTests(unittest.TestCase):
    def run_prepare(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-I", str(PREPARE), *args], capture_output=True, text=True, timeout=30)

    def test_removes_the_stand(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "downloads" / "model.glb", Path(tmp) / "assets" / "drone" / "inspire2.glb"
            source.parent.mkdir()
            original = make_glb(source)
            result = self.run_prepare(str(source), str(target))
            self.assertEqual(result.returncode, 0, result.stderr)
            out = target.read_bytes()
        document, binary, _ = read_glb(out)
        names = [n.get("name") for n in document["nodes"]]
        self.assertNotIn("PISTE", names)
        self.assertNotIn("PISTE_PISTE_0", names)
        self.assertEqual(len(names), 9, "机身加四个枢轴和四个桨")
        self.assertEqual([n["mesh"] for n in document["nodes"] if "mesh" in n], [0, 1, 2, 3, 4], "网格重新编号：机身的还是 0")
        self.assertEqual([m["name"] for m in document["meshes"]], ["body", "blade0", "blade1", "blade2", "blade3"], "展示台的两个网格删了")
        self.assertEqual([m["name"] for m in document["materials"]], ["drone"], "展示台的材质删了")
        self.assertTrue(all(p["material"] == 0 for m in document["meshes"] for p in m["primitives"]))
        self.assertEqual(document["nodes"][1]["children"], [2], "枢轴下面还是它的桨")
        self.assertEqual([n for scene in document["scenes"] for n in scene["nodes"]], [0], "场景的根里没有展示台了")
        channels = document["animations"][0]["channels"]
        self.assertEqual(sorted(c["target"]["node"] for c in channels), list(range(9)), "指着展示台的两条通道删了，其余的重编号")
        self.assertEqual(document["accessors"][2]["bufferView"], 2, "访问器和 bufferView 没动")
        self.assertEqual(binary, b"".join(struct.pack("<f", float(v)) for v in range(5)), "BIN 块逐字节不变")
        self.assertEqual(hashlib.sha256(original).hexdigest(), result.stdout.split("sha256 ")[1].split()[0])
        self.assertIn("去掉了 2 个节点", result.stdout)

    def test_without_a_stand_it_only_renumbers(self):
        """A file that already has no stand comes out with the same nodes, meshes and binary (the material nothing used
        still goes)."""
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "model.glb", Path(tmp) / "out.glb"
            make_glb(source, stand=False)
            result = self.run_prepare(str(source), str(target))
            self.assertEqual(result.returncode, 0, result.stderr)
            document, binary, _ = read_glb(target.read_bytes())
            original, original_binary, _ = read_glb(source.read_bytes())
        for key in ("nodes", "meshes", "animations", "scenes", "accessors", "bufferViews", "buffers"):
            self.assertEqual(document[key], original[key], key)
        self.assertEqual(binary, original_binary)
        self.assertEqual(document["materials"], [{"name": "drone"}], "没有网格用的材质照样删")
        self.assertIn("去掉了 0 个节点", result.stdout)

    def test_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "model.glb", Path(tmp) / "out.glb"
            # 不是这个模型：没有四个桨的枢轴
            make_glb(source, pivots=("PROPELLER1_low",))
            result = self.run_prepare(str(source), str(target))
            self.assertEqual(result.returncode, 2)
            self.assertIn("找不到桨的枢轴 PROPELLER2_low、PROPELLER3_low、PROPELLER4_low", result.stderr)
            self.assertFalse(target.exists())
            # 带皮肤
            make_glb(source, skins=True)
            result = self.run_prepare(str(source), str(target))
            self.assertEqual(result.returncode, 2)
            self.assertIn("皮肤", result.stderr)
            # 带相机
            make_glb(source, cameras=True)
            result = self.run_prepare(str(source), str(target))
            self.assertEqual(result.returncode, 2)
            self.assertIn("相机", result.stderr)
            # 不是 GLB
            source.write_bytes(b"glTF" + b"\0" * 64)
            result = self.run_prepare(str(source), str(target))
            self.assertEqual(result.returncode, 2)
            self.assertIn("不是 GLB 2.0", result.stderr)
            self.assertFalse(target.exists())
            # 已经有了
            make_glb(source)
            target.write_bytes(b"old")
            result = self.run_prepare(str(source), str(target))
            self.assertEqual(result.returncode, 2)
            self.assertEqual(target.read_bytes(), b"old")
            result = self.run_prepare(str(source), str(target), "--force")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(target.read_bytes()[:4], b"glTF")
            # 参数不对
            self.assertEqual(self.run_prepare().returncode, 2)
            self.assertEqual(self.run_prepare(str(source)).returncode, 2)


if __name__ == "__main__":
    unittest.main()
