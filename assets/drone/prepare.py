#!/usr/bin/env python3
"""Prepare the drone model for the renderer (C18b): the downloaded GLB minus its display stand.

The model is geoffreycouppey's "DJI INSPIRE 2 with ZENMUSE X5S" (CC BY-NC 4.0, see 来源说明.md next to this
script). It ships with a display stand under the aircraft, node "PISTE", whose mesh is bigger than the drone: the
renderer fits the model by its bounding box, so with the stand in it the aircraft is a fifth of the size it should
be. This script drops that node (and everything under it), then whatever nothing references any more: meshes,
materials, animation channels aimed at removed nodes. Textures, accessors and the binary chunk are left as they
are. It also checks that the four propeller pivots the renderer turns are still there.

The input is a downloaded file: treat it as data only. Run with -I and pass the paths as arguments:

    python3 -I assets/drone/prepare.py ~/Downloads/dji_inspire_2_with_zenmuse_x5s.glb assets/drone/inspire2.glb

Standard library only. Exit status 0 on success, 2 on a refused input, 1 on anything else.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942

# 去掉的节点（和它们下面的所有东西）：模型自带的展示台
REMOVE_NODES = ("PISTE",)
# 渲染器按名字认不认得出枢轴是几何的，可这个脚本是给这一个模型写的：四个桨的枢轴要在，不然不是这个文件
REQUIRED_NODES = ("PROPELLER1_low", "PROPELLER2_low", "PROPELLER3_low", "PROPELLER4_low")


class Refused(Exception):
    """The input is not what this script expects."""


def read_glb(data: bytes) -> tuple[dict, bytes]:
    """A GLB as (its JSON, its binary chunk). Only the container is checked here; the renderer's importer does the rest."""
    if len(data) < 20:
        raise Refused("文件太短，不是 GLB")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or length != len(data):
        raise Refused("不是 GLB 2.0（文件头对不上，或者长度和文件不一样）")
    json_len, json_kind = struct.unpack_from("<II", data, 12)
    if json_kind != JSON_CHUNK or 20 + json_len > len(data):
        raise Refused("第一个块不是 JSON")
    try:
        document = json.loads(data[20:20 + json_len].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise Refused(f"JSON 解析不了：{e}") from None
    binary = b""
    pos = 20 + json_len
    while pos + 8 <= len(data):
        chunk_len, chunk_kind = struct.unpack_from("<II", data, pos)
        pos += 8
        if pos + chunk_len > len(data):
            raise Refused("块的长度超出文件")
        if chunk_kind == BIN_CHUNK:
            if binary:
                raise Refused("BIN 块不止一个")
            binary = data[pos:pos + chunk_len]
        pos += chunk_len
    return document, binary


def write_glb(document: dict, binary: bytes) -> bytes:
    text = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 4)                       # JSON 的块用空格补到 4 的倍数
    padded = binary + b"\0" * (-len(binary) % 4)         # BIN 的块用 0
    return (struct.pack("<III", GLB_MAGIC, 2, 12 + 8 + len(text) + 8 + len(padded))
            + struct.pack("<II", len(text), JSON_CHUNK) + text
            + struct.pack("<II", len(padded), BIN_CHUNK) + padded)


def prepare(document: dict, binary: bytes) -> tuple[dict, int]:
    """Remove the stand from the parsed model. Returns (the new document, how many nodes went)."""
    nodes = document.get("nodes") or []
    if document.get("skins"):
        raise Refused("模型带皮肤，这个脚本没有处理关节的序号")
    by_name = {}
    for index, node in enumerate(nodes):
        by_name.setdefault(node.get("name", ""), []).append(index)
    missing = [name for name in REQUIRED_NODES if name not in by_name]
    if missing:
        raise Refused("不是 Inspire 2 那个模型：找不到桨的枢轴 " + "、".join(missing))
    roots = [name for name in REMOVE_NODES if name in by_name]

    # 去掉的节点：REMOVE_NODES 和它们下面的所有东西
    gone = set()
    stack = [index for name in roots for index in by_name[name]]
    while stack:
        index = stack.pop()
        if index in gone:
            continue
        gone.add(index)
        stack.extend(nodes[index].get("children", []))

    # 节点留下来的重新编号
    keep = [i for i in range(len(nodes)) if i not in gone]
    new_index = {old: new for new, old in enumerate(keep)}
    new_nodes = []
    for old in keep:
        node = {k: v for k, v in nodes[old].items() if k != "children"}
        if "children" in nodes[old]:
            node["children"] = [new_index[c] for c in nodes[old]["children"] if c not in gone]
        new_nodes.append(node)

    # 没人引用的网格、材质跟着删，序号重排
    used_meshes = sorted({n["mesh"] for n in new_nodes if "mesh" in n})
    mesh_index = {old: new for new, old in enumerate(used_meshes)}
    meshes = document.get("meshes") or []
    new_meshes = []
    for old in used_meshes:
        if old >= len(meshes):
            raise Refused(f"节点引用的网格 {old} 不存在")
        mesh = meshes[old]
        new_meshes.append({**mesh, "primitives": [dict(p) for p in mesh["primitives"]]})
    used_materials = sorted({p["material"] for m in new_meshes for p in m["primitives"] if "material" in p})
    material_index = {old: new for new, old in enumerate(used_materials)}
    materials = document.get("materials") or []
    if any(m >= len(materials) for m in used_materials):
        raise Refused("网格引用的材质不存在")
    for mesh in new_meshes:
        for primitive in mesh["primitives"]:
            if "material" in primitive:
                primitive["material"] = material_index[primitive["material"]]
    for node in new_nodes:
        if "mesh" in node:
            node["mesh"] = mesh_index[node["mesh"]]

    # 动画：指着去掉了的节点的通道删掉，其余的重编号
    animations = []
    for animation in document.get("animations") or []:
        samplers = animation.get("samplers", [])
        channels = [c for c in animation.get("channels", []) if c["target"].get("node") not in gone]
        if not channels and animation.get("channels"):
            continue                                 # 整段动画都是展示台的
        for channel in channels:
            target = channel["target"]
            if "node" in target:
                target["node"] = new_index[target["node"]]
            if channel["sampler"] >= len(samplers):
                raise Refused("动画的通道引用的采样器不存在")
        animations.append({**animation, "channels": channels})

    out = {k: v for k, v in document.items() if k not in ("nodes", "meshes", "materials", "animations", "scenes")}
    out["nodes"] = new_nodes
    out["meshes"] = new_meshes
    out["materials"] = [materials[i] for i in used_materials]
    if animations:
        out["animations"] = animations
    if document.get("scenes"):
        out["scenes"] = [{**scene, "nodes": [new_index[n] for n in scene.get("nodes", []) if n not in gone]}
                         for scene in document["scenes"]]
    if document.get("cameras"):
        raise Refused("模型带相机节点，这个脚本没有处理它们的序号")
    return out, len(gone)


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if a != "--force"]
    force = "--force" in argv[1:]
    if len(args) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    source, target = Path(args[0]), Path(args[1])
    if not source.is_file():
        print(f"读不到 {source}", file=sys.stderr)
        return 2
    if target.exists() and not force:
        print(f"{target} 已经有了；要覆盖加 --force", file=sys.stderr)
        return 2
    data = source.read_bytes()
    try:
        document, binary = read_glb(data)
        prepared, gone = prepare(document, binary)
        out = write_glb(prepared, binary)
        # 写出来的再读一遍：容器是好的，四个枢轴都在
        again, binary2 = read_glb(out)
        names = {n.get("name", "") for n in again["nodes"]}
        assert all(name in names for name in REQUIRED_NODES) and binary2 == binary
    except (Refused, KeyError, TypeError, ValueError, IndexError, AssertionError) as e:
        print(f"没有处理 {source}：{e}", file=sys.stderr)
        return 2
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(out)
    parts = sum(1 for n in prepared["nodes"] if "mesh" in n)
    print(f"去掉了 {gone} 个节点（{'、'.join(REMOVE_NODES)} 和它们下面的）；剩下 {len(prepared['nodes'])} 个节点、"
          f"{parts} 个带网格的、{len(prepared['meshes'])} 个网格、{len(prepared['materials'])} 个材质")
    print(f"原文件 {len(data)} 字节，sha256 {hashlib.sha256(data).hexdigest()}")
    print(f"写出 {target}（{len(out)} 字节）")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except OSError as e:
        print(f"写不了：{e}", file=sys.stderr)
        sys.exit(1)
