#!/usr/bin/env python3
"""The client's persistent map, in the form the revisit evaluation (G3 of docs/深度条件训练方案.md) needs
it offline. What the client knows is what it has already seen: the depth labels of the first visit, q in
1/u at the latent grid. Kept in the world (each cell unprojected along its ray with the camera's pose at
the time), those points can be drawn into the camera of a later latent: the view then as far as the map
reaches, 0 (NO_INFORMATION) where it does not. At play time the bridge feeds the adapter with the same
function, once per chunk.

    X_world = A_k (ray / q)      A_k: camera k's pose in camera 0's frame (depth_units.chain), q > 0 only
    x_m = A_m^-1 X_world         the point in the camera of latent m; dropped when behind it or out of frame
    per cell the nearest point wins (the largest inverse depth that lands there), or the median of the
    points that land there when the labels are not to be trusted that far (map_view); a cell is written
    only where points of several latents land (map_view's sources and min_views)

A label is one inverse depth for a whole 8x8 cell, so a first-visit cell gives one point: about six
thousand a latent, 32 latents of walking about two hundred thousand. numpy, CPU: a few milliseconds
nearest-wins, about a second for the median over a 37-latent visit (G3 draws four maps a chunk).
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


def map_view(points: np.ndarray, A_m: np.ndarray, lat_h: int, lat_w: int, K, stride: int = 8,
             splat: int = 0, reduce: str = "max", sources=None, min_views: int = 1) -> np.ndarray:
    """The world points [n, 3] as the inverse depth [lat_h, lat_w] the camera at pose A_m would see, 0
    where none is trusted.

    splat: a point lands on the (2 s + 1)² cells around the one its centre falls in. A label is a whole
      8x8 cell of the view it was read in, and seen from another camera that cell is a patch, not a
      point: with s = 0 a view from elsewhere gets single cells scattered over the frame.
    reduce: "max", the nearest point a cell: a z-buffer, right when the points are right. "median" of
      what lands in a cell: robust when they are not (the labels come from several views of a picture
      whose scale and rigidity are only approximate), at the price of blurring an edge where a near
      thing covers a far one.
    sources [n], min_views: which latent (camera) each point was read in; a cell is written only when
      points of at least min_views different ones land near it. A spread point covers the frame from
      one view alone, at the wrong depth wherever the view was not the revisit's; several views
      agreeing is what makes it a map."""
    out = np.zeros((lat_h, lat_w))
    if not len(points):
        return out
    T = np.linalg.inv(A_m)
    x = points @ T[:3, :3].T + T[:3, 3]                                    # in this camera
    front = x[:, 2] > SKY
    x = x[front]
    if not len(x):
        return out
    src = None if sources is None else np.asarray(sources)[front]
    fx, fy, cx, cy = (float(k) for k in K)
    u = fx * x[:, 0] / x[:, 2] + cx
    v = fy * x[:, 1] / x[:, 2] + cy
    col = np.floor(u / stride).astype(np.int64)
    row = np.floor(v / stride).astype(np.int64)
    q = 1.0 / x[:, 2]
    if splat > 0:
        offs = np.arange(-splat, splat + 1)
        dr, dc = np.meshgrid(offs, offs, indexing="ij")
        row = (row[:, None] + dr.ravel()[None, :]).ravel()
        col = (col[:, None] + dc.ravel()[None, :]).ravel()
        q = np.repeat(q, len(offs) ** 2)
        if src is not None:
            src = np.repeat(src, len(offs) ** 2)
    inside = (col >= 0) & (col < lat_w) & (row >= 0) & (row < lat_h)
    row, col, q = row[inside], col[inside], q[inside]
    if src is not None:
        src = src[inside]
    if not len(q):                                                      # all of them out of the frame
        return out
    if reduce == "max" and src is None:
        np.maximum.at(out, (row, col), q)
        return out
    if reduce not in ("max", "median"):
        raise ValueError(f"no reduction {reduce!r}: max or median")
    key = row * lat_w + col
    order = np.lexsort((src if src is not None else key, key))          # by cell, then by source
    key, q = key[order], q[order]
    starts = np.flatnonzero(np.diff(key)) + 1
    firsts = np.r_[0, starts]                                           # the first point of every cell
    sizes = np.diff(np.r_[firsts, len(key)])
    cells = key[firsts]
    if reduce == "max":
        value = np.maximum.reduceat(q, firsts)
    else:
        value = np.array([np.median(q[a:a + n]) for a, n in zip(firsts, sizes)])
    if src is not None:
        src = src[order]
        fresh = np.r_[True, (key[1:] != key[:-1]) | (src[1:] != src[:-1])]   # a point of a source not seen yet in this cell
        views = np.bincount(np.repeat(np.arange(len(cells)), sizes), weights=fresh)
        value = value[views >= min_views]
        cells = cells[views >= min_views]
    out.flat[cells] = value
    return out


def first_visit_map(visited, A_m, lat_h, lat_w, K, stride: int = 8, splat: int = 0,
                    reduce: str = "max", min_views: int = 1) -> np.ndarray:
    """visited: [(q [lat_h, lat_w], A [4, 4])] the labels and poses of the latents seen before; the rest as
    map_view, each latent a source."""
    ray = rays(lat_h, lat_w, K, stride)
    parts = [world_points(q, A, ray) for q, A in visited]
    points = np.concatenate(parts) if parts else np.zeros((0, 3))
    sources = np.concatenate([np.full(len(p), k) for k, p in enumerate(parts)]) if parts else None
    return map_view(points, A_m, lat_h, lat_w, K, stride, splat, reduce, sources, min_views)
