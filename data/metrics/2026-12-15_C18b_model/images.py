"""C18b 的截图：无人机的轮廓有多大（不开后处理时画和不画的两张相减），它在不在按模型的顶点算的包络里，
泛光从它身上带出去多少（开着后处理时），再裁出来放大。

用法：python3 images.py <输出目录> <模型的 glb>（run_shots.sh 的最后自己跑一遍）。要 numpy 和 Pillow。
读 images/*.png（run_shots.sh 存的，还没转成 JPEG 的时候）、shots/plain_model_12/ 里的指标和 shots/model_12/ 的日志，
写 silhouette.txt、images/crop_*.jpg、images/crops.jpg。

包络：模型的每一个顶点按这一拍的机体位姿和相机位姿做针孔投影（和渲染器同一条式子），桨绕枢轴的转轴从 0 到 360 度扫一遍
（截图那一刻桨转到了哪里不知道），桨盘按圆。画出来的像素不该落在它外面：抗锯齿的边和半透明的桨盘的边各算半个像素，
所以判据是每一侧最多出 1 个像素。模型怎么摆到机体上、枢轴是哪个节点，照 Drone.cpp 的做法用日志里的数重算一遍，
摆出来的大小对不上日志就报错。只管悬停那一拍（机体水平、机头对着相机）。"""
import csv
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1])
model_path = Path(sys.argv[2])
WINDOW = (1664, 928)
STREAM = (832, 464)
THRESHOLD = 16                      # 画和不画的差超过这么多灰阶算无人机的像素


# ---- 读模型（只当数据读） ----
def read_glb(path):
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert (magic, version, length) == (0x46546C67, 2, len(data)), "不是 GLB 2.0"
    json_len = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20:20 + json_len])
    binary = b""
    pos = 20 + json_len
    while pos + 8 <= len(data):
        chunk_len, kind = struct.unpack_from("<II", data, pos)
        pos += 8
        if kind == 0x004E4942:
            binary = data[pos:pos + chunk_len]
        pos += chunk_len
    return document, binary


def local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T      # glTF 是按列存的
    m = np.eye(4)
    m[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) @ np.diag(
        node.get("scale", [1.0, 1.0, 1.0]))
    return m


def accessor(document, binary, index):
    a = document["accessors"][index]
    assert "sparse" not in a, "稀疏的访问器没有处理"
    view = document["bufferViews"][a["bufferView"]]
    dtype = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]])
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    return np.ndarray((a["count"], n), dtype, binary, offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
                      strides=(view.get("byteStride") or dtype.itemsize * n, dtype.itemsize)).copy()


document, binary = read_glb(model_path)
nodes = document["nodes"]
parent = {}
for i, n in enumerate(nodes):
    for c in n.get("children", []):
        assert c not in parent, "一个节点不止一个父节点"
        parent[c] = i
order = []                                   # 父节点在子节点前面


def visit(i):
    order.append(i)
    for c in nodes[i].get("children", []):
        visit(c)


for i in range(len(nodes)):
    if i not in parent:
        visit(i)
assert len(order) == len(nodes), "节点表里有环"
world = np.zeros((len(nodes), 4, 4))
for i in order:
    world[i] = (world[parent[i]] if i in parent else np.eye(4)) @ local_matrix(nodes[i])
mesh_nodes = [i for i, n in enumerate(nodes) if "mesh" in n]


def vertices_of(i, indexed):
    """带网格的节点 i 的顶点（网格自己的坐标）。indexed：只要索引用到的；不然是缓冲里的全部（o-5M 的包围盒用的）"""
    parts = []
    for primitive in document["meshes"][nodes[i]["mesh"]]["primitives"]:
        position = accessor(document, binary, primitive["attributes"]["POSITION"]).astype(np.float64)
        if indexed and "indices" in primitive:
            position = position[np.unique(accessor(document, binary, primitive["indices"]).ravel())]
        parts.append(position)
    return np.concatenate(parts)


# ---- 日志：摆到机体上的大小和枢轴 ----
log = (out / "shots" / "model_12" / "stdout.txt").read_text(encoding="utf-8")
size = re.search(r"摆到机体上前后 ([0-9.]+) 米、左右 ([0-9.]+) 米、高 ([0-9.]+) 米（比例 ([0-9.]+)）", log)
front_back, left_right, height, scale_log = (float(size.group(k)) for k in range(1, 5))
pivots = re.findall(r"桨的枢轴 (\S+)：在机体的 \(([+-][0-9.]+) ([+-][0-9.]+) ([+-][0-9.]+)\) 米，对到 (\d) 号电机（([^)]+)），"
                    r"半径 ([0-9.]+) 米，桨盘在枢轴上方 ([0-9.-]+) 毫米，转轴离竖直 ([0-9.]+) 度", log)
assert len(pivots) == 4, pivots
pivot_of_name = {p[0]: k for k, p in enumerate(pivots)}

# ---- 摆到机体上（Drone.cpp：每个部件的包围盒八个角乘上世界变换，取并集；缩放让水平方向最长的一边是 sizeMeters） ----
lower = np.full(3, np.inf)
upper = np.full(3, -np.inf)
for i in mesh_nodes:
    v = vertices_of(i, indexed=False)
    lo, hi = v.min(axis=0), v.max(axis=0)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    p = corners @ world[i][:3, :3].T + world[i][:3, 3]
    lower = np.minimum(lower, p.min(axis=0))
    upper = np.maximum(upper, p.max(axis=0))
extent = upper - lower
scale = max(front_back, left_right) / max(extent[0], extent[2])
assert all(abs(a - b) < 0.0006 for a, b in zip((scale * extent[2], scale * extent[0], scale * extent[1]),
                                              (front_back, left_right, height))), "按顶点算的包围盒摆出来和日志里的不一样"
assert abs(scale / scale_log - 1) < 0.002, (scale, scale_log)
center = (lower + upper) / 2
axes = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])       # 模型的 (x, y, z) → 机体的 (z, x, y)


def fit(p):
    """模型的坐标（米以前）→ 机体的坐标（米）"""
    return (p - center) @ (axes * scale).T


def direction(p):
    return p @ (axes * scale).T


# ---- 这一拍的机体和相机（shots/plain_model_12 的最后一拍） ----
with open(out / "shots" / "plain_model_12" / "client_frames.csv", newline="") as f:
    beat = list(csv.DictReader(f))[-1]
with open(out / "shots" / "plain_model_12" / "client_session.csv", newline="") as f:
    session = list(csv.DictReader(f))[0]
assert all(float(beat[k]) == 0.0 for k in ("drone_heading_deg", "drone_roll_deg", "drone_pitch_deg", "cam_yaw_deg")), \
    "只管悬停那一拍：机体水平、机头对着相机"
metres_per_u = float(session["meters_per_u"])
drone_at = np.array([float(beat[k]) for k in ("drone_x_m", "drone_y_m", "drone_z_m")])
cam_at = np.array([float(beat[k]) for k in ("cam_x", "cam_y", "cam_z")]) * metres_per_u
pitch = np.radians(float(beat["cam_pitch_deg"]))
# 飞行的世界：x 前、y 左、z 上；相机：x 右、y 下、z 前，俯仰是正的往下看
right, down, forward = np.array([0.0, -1.0, 0.0]), np.array([-np.sin(pitch), 0.0, -np.cos(pitch)]), \
    np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
sx, sy = WINDOW[0] / STREAM[0], WINDOW[1] / STREAM[1]
fx, fy, cx, cy = (float(session[k]) * s for k, s in (("fx", sx), ("fy", sy), ("cx", sx), ("cy", sy)))


def project(points_body):
    """机体里的点（米）→ 像素坐标（像素中心的连续坐标）"""
    p = drone_at + points_body - cam_at
    z = p @ forward
    assert (z > 0).all()
    return np.stack([cx + fx * (p @ right) / z, cy + fy * (p @ down) / z], axis=1)


# ---- 包络 ----
model_up = np.array([0.0, 1.0, 0.0])          # glTF 的 y 向上
degrees = np.arange(0.0, 360.0, 1.0)


def sweep(pivot, mesh_node):
    """桨的顶点绕枢轴的转轴转一圈，机体的坐标。枢轴的世界变换的列里最接近竖直的那一根是转轴，再掰成朝上（Drone.cpp 的做法）"""
    wp = world[pivot]
    columns = wp[:3, :3] / np.linalg.norm(wp[:3, :3], axis=0)
    best = int(np.argmax(np.abs(columns.T @ model_up)))
    axis = np.eye(3)[best] * (1.0 if columns[:, best] @ model_up >= 0 else -1.0)
    to_pivot = np.linalg.inv(wp) @ world[mesh_node]
    v = vertices_of(mesh_node, indexed=True) @ to_pivot[:3, :3].T + to_pivot[:3, 3]
    k = axis
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    a = np.radians(degrees)
    rot = np.cos(a)[:, None, None] * np.eye(3) + np.sin(a)[:, None, None] * cross + (1 - np.cos(a))[:, None, None] * np.outer(k, k)
    turned = v @ rot.transpose(0, 2, 1)                                   # (角度, 顶点, 3)，枢轴的坐标
    return fit((turned @ wp[:3, :3].T + wp[:3, 3]).reshape(-1, 3)), fit(wp[None, :3, 3])[0], \
        direction(wp[:3, :3] @ axis) / np.linalg.norm(direction(wp[:3, :3] @ axis))


cloud, nose = [], {}
for i in mesh_nodes:
    body = fit(vertices_of(i, indexed=True) @ world[i][:3, :3].T + world[i][:3, 3])
    # 从带网格的节点往上找，第一个在日志的枢轴名里的节点是它的枢轴（可以是它自己）
    j, pivot = i, None
    while True:
        if nodes[j].get("name") in pivot_of_name:
            pivot = j
            break
        if j not in parent:
            break
        j = parent[j]
    if pivot is not None:
        swept, hub, axis_b = sweep(pivot, i)
        info = pivots[pivot_of_name[nodes[pivot]["name"]]]
        centre = np.array([float(info[1]), float(info[2]), float(info[3])])        # 日志里枢轴在机体的位置
        assert np.linalg.norm(centre - hub) < 0.002, (centre, hub)               # 按顶点算的枢轴和日志对得上
        e1 = np.cross(axis_b, np.eye(3)[int(np.argmin(np.abs(axis_b)))])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis_b, e1)
        phi = np.radians(degrees)
        cloud.append(swept)
        cloud.append(centre + axis_b * float(info[7]) / 1000.0
                     + float(info[6]) * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))
    else:
        cloud.append(body)
    name = nodes[i].get("name", "")
    for key in ("BLOCK_AVANT", "BATTERIE", "LENTILLE"):
        if key in name:
            nose.setdefault(key, []).append(float(body[:, 0].mean()))
assert len(nose) == 3 and all(len(v) >= 1 for v in nose.values()), nose
envelope = project(np.concatenate(cloud))
env_u0, env_v0 = envelope.min(axis=0)
env_u1, env_v1 = envelope.max(axis=0)

# ---- 轮廓：不开后处理的两张相减 ----
def load(name):
    return np.asarray(Image.open(out / "images" / (name + ".png")).convert("RGB")).astype(np.int16)


plain = load("plain_12")
diff = np.abs(load("plain_model_12") - plain).max(axis=2)
changed = diff >= THRESHOLD
ys, xs = np.nonzero(changed)
assert len(xs) > 0, "不开后处理的两张图差不到 16 个灰阶，找不到无人机"
left, right, top, bottom = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
outside = (env_u0 - (left + 0.5), (right - 0.5) - env_u1, env_v0 - (top + 0.5), (bottom - 0.5) - env_v1)
box = np.ones_like(changed)
box[max(top - 20, 0):bottom + 20, max(left - 20, 0):right + 20] = False
distance = float(np.linalg.norm(drone_at - cam_at))
width_want = left_right * fx / distance
nose_mean = {k: float(np.mean(v)) for k, v in nose.items()}
lines = [f"模型摆到机体上：前后 {size.group(1)} 米、左右 {size.group(2)} 米、高 {size.group(3)} 米",
         "枢轴：" + "；".join(f"{name} 在 ({x}, {y}, {z}) 米，{motor} 号电机（{which}），半径 {r} 米，桨盘在枢轴上方 {disc} 毫米，"
                            f"离竖直 {tilt} 度" for name, x, y, z, motor, which, r, disc, tilt in pivots),
         f"   清单里事先写的估计：0.70 米在 {distance:.3f} 米外约 250 个像素（写的时候把前后那一边当成了宽）；"
         f"量到的宽 {right - left}，是它的 {(right - left) / 250.0:.3f} 倍。按包围盒左右的 {size.group(2)} 米算是 {width_want:.0f} 个像素，"
         f"量到的是 {(right - left) / width_want:.3f} 倍：第 12 个神经帧时桨已经转过了，桨尖扫到的地方比静止时宽",
         f"   包络（模型的每一个顶点按这一拍的位姿做针孔投影，桨转一圈、桨盘按圆）：u {env_u0:.1f} 到 {env_u1:.1f}（宽 {env_u1 - env_u0:.1f}）、"
         f"v {env_v0:.1f} 到 {env_v1:.1f}（高 {env_v1 - env_v0:.1f}）；变了 {THRESHOLD} 个灰阶以上的像素 {int(changed.sum())} 个，"
         f"u {left} 到 {right}、v {top} 到 {bottom}（宽 {right - left}、高 {bottom - top}），"
         f"每一侧落在包络外面的最多 {max(outside):.1f} 个像素（左 {outside[0]:+.1f}、右 {outside[1]:+.1f}、上 {outside[2]:+.1f}、"
         f"下 {outside[3]:+.1f}；正的在外面）",
         f"   机头：前部（BLOCK_AVANT）的顶点平均在机体的 x = {nose_mean['BLOCK_AVANT']:+.3f} 米，电池（BATTERIE）在 x = {nose_mean['BATTERIE']:+.3f} 米，"
         f"镜头（LENTILLE）在 x = {nose_mean['LENTILLE']:+.3f} 米；追尾相机在机体的 x = {(cam_at - drone_at)[0]:+.2f} 米，"
         f"所以默认的偏航下机头背着相机",
         f"   不开后处理，画和不画的两张在轮廓的方块外 20 像素以外：最大的差 {int(diff[box].max())} 个灰阶，"
         f"差 1 个灰阶的像素 {100.0 * (diff[box] >= 1).mean():.2f}%（背景在两次运行之间逐字节相同，这点差是 RGBA16F 来回的舍入）"]

# ---- 开着后处理：泛光从无人机身上带出去多少 ----
post = np.abs(load("model_12") - load("nodrone_12")).max(axis=2)
inside = np.zeros_like(changed)
inside[top:bottom, left:right] = True
far_post = post.copy()
far_post[max(top - 60, 0):bottom + 60, max(left - 60, 0):right + 60] = 0
lines.append(f"悬停，开着后处理：和 --post 不画的相比，轮廓的方块里最大的差 {int(post[inside].max())}；轮廓外 60 像素以内最大的差 "
             f"{int(np.where(inside, 0, post).max())}；再往外 {int(far_post.max())}，再往外变了 16 个灰阶以上的像素 {int((far_post >= 16).sum())} 个")

# ---- 裁图 ----
cx0, cy0 = (left + right) // 2, (top + bottom) // 2
crops = []
for name in ("model_12", "model_back_12", "model_60"):
    image = Image.open(out / "images" / (name + ".png")).convert("RGB")
    box = (max(cx0 - 330, 0), max(cy0 - 220, 0), min(cx0 + 330, image.width), min(cy0 + 220, image.height))
    crop = image.crop(box)
    crops.append(crop)
    crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS).save(out / "images" / f"crop_{name}.jpg", quality=95)
for name in ("nodrone_12", "plain_12", "plain_model_12"):
    image = Image.open(out / "images" / (name + ".png")).convert("RGB")
    box = (max(cx0 - 330, 0), max(cy0 - 220, 0), min(cx0 + 330, image.width), min(cy0 + 220, image.height))
    crop = image.crop(box)
    crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS).save(out / "images" / f"crop_{name}.jpg", quality=95)
sheet = Image.new("RGB", (sum(c.width for c in crops) + 20 * (len(crops) - 1), max(c.height for c in crops)), (16, 16, 16))
x = 0
for crop in crops:
    sheet.paste(crop, (x, 0))
    x += crop.width + 20
sheet.save(out / "images" / "crops.jpg", quality=95)

(out / "silhouette.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
