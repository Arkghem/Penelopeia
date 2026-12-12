#!/usr/bin/env python3
"""The client's persistent map, in the form the revisit evaluation (G3 of docs/深度条件训练方案.md) needs
it offline. What the client knows is what it has already seen: the depth labels of the first visit, q in
1/u at the latent grid. Kept in the world (each cell unprojected along its ray with the camera's pose at
the time), those points can be drawn into the camera of a later latent: the view then as far as the map
reaches, 0 (NO_INFORMATION) where it does not. At play time the bridge feeds the adapter with the same
function, once per chunk.

    X_world = A_k (ray / q)      A_k: camera k's pose in camera 0's frame (depth_units.chain), q > 0 only
    x_m = A_m^-1 X_world         the point in the camera of latent m; dropped when behind it or out of frame
    per cell the nearest point wins (the largest inverse depth that lands there)

A label is one inverse depth for a whole 8x8 cell, so a first-visit cell gives one point: about six
thousand a latent, 32 latents of walking about two hundred thousand. numpy, CPU, a few milliseconds.
"""
from __future__ import annotations

import numpy as np

SKY = 1e-3           # inverse depth in 1/u below which a cell is sky or nearly: no point (depth_units.SKY)


def rays(lat_h: int, lat_w: int, K, stride: int = 8) -> np.ndarray:
    """[lat_h, lat_w, 3] rays through the centres of the latent cells, z = 1, in pixels of the frame:
    ((u - cx) / fx, (v - cy) / fy, 1). K is fx fy cx cy of the frame."""
    v = (np.arange(lat_h) + 0.5) * stride
    u = (np.arange(lat_w) + 0.5) * stride
    vv, uu = np.meshgrid(v, u, indexing="ij")
    fx, fy, cx, cy = (float(k) for k in K)
    return np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)


def world_points(q: np.ndarray, A: np.ndarray, ray: np.ndarray) -> np.ndarray:
    """The cells of one latent's inverse depth [lat_h, lat_w] as points in the world [n, 3], seen from the
    camera whose pose in camera 0's frame is A [4, 4] (camera-to-world). Sky is left out."""
    keep = q > SKY
    x = ray[keep] / q[keep][:, None]                                       # in this camera
    return x @ A[:3, :3].T + A[:3, 3]


def map_view(points: np.ndarray, A_m: np.ndarray, lat_h: int, lat_w: int, K, stride: int = 8) -> np.ndarray:
    """The world points [n, 3] as the inverse depth [lat_h, lat_w] the camera at pose A_m would see, the
    nearest one a cell where several land, 0 where none does."""
    out = np.zeros((lat_h, lat_w))
    if not len(points):
        return out
    T = np.linalg.inv(A_m)
    x = points @ T[:3, :3].T + T[:3, 3]                                    # in this camera
    front = x[:, 2] > SKY
    x = x[front]
    if not len(x):
        return out
    fx, fy, cx, cy = (float(k) for k in K)
    u = fx * x[:, 0] / x[:, 2] + cx
    v = fy * x[:, 1] / x[:, 2] + cy
    col, row = (u / stride).astype(np.int64), (v / stride).astype(np.int64)
    inside = (col >= 0) & (col < lat_w) & (row >= 0) & (row < lat_h)
    np.maximum.at(out, (row[inside], col[inside]), 1.0 / x[inside, 2])
    return out


def first_visit_map(visited, A_m, lat_h, lat_w, K, stride: int = 8) -> np.ndarray:
    """visited: [(q [lat_h, lat_w], A [4, 4])] the labels and poses of the latents seen before; the rest as
    map_view."""
    ray = rays(lat_h, lat_w, K, stride)
    points = [world_points(q, A, ray) for q, A in visited]
    return map_view(np.concatenate(points) if points else np.zeros((0, 3)), A_m, lat_h, lat_w, K, stride)
