"""不規則障礙物：真實形狀（旋轉矩形 / 圓的聯集）與給 MPC 用的圓形近似。

params.yaml 的 objects 中，每個物件由數個 part 組成：
  box: [x, y, yaw, 長, 寬]   或   circle: [x, y, r]
"""
import math

import numpy as np


def parts_of(objects):
    return [p for o in objects for p in o["parts"]]


def cover_box(box, cell):
    """把矩形切成約 cell 大小的格子，每格用外接圓包住；聯集必定蓋滿矩形。"""
    x, y, yaw, lx, ly = box
    nx, ny = max(1, int(round(lx / cell))), max(1, int(round(ly / cell)))
    sx, sy, c, s = lx / nx, ly / ny, math.cos(yaw), math.sin(yaw)
    out = []
    for i in range(nx):
        for j in range(ny):
            u, v = -lx / 2 + sx * (i + 0.5), -ly / 2 + sy * (j + 0.5)
            out.append((x + c * u - s * v, y + s * u + c * v, 0.5 * math.hypot(sx, sy)))
    return out


def enclosing_circle(parts):
    """包住整個物件的單一圓（迭代逼近最小外接圓，半徑取實際最大值，必定包住）。"""
    P = []
    for p in parts:
        if "circle" in p:
            x, y, r = p["circle"]
            P += [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 33)[:-1]]
        else:
            x, y, yaw, lx, ly = p["box"]
            c, s = math.cos(yaw), math.sin(yaw)
            P += [(x + c * u - s * v, y + s * u + c * v) for u in (-lx / 2, lx / 2) for v in (-ly / 2, ly / 2)]
    P = np.array(P)
    q = P.mean(axis=0)
    for k in range(1, 5000):
        q = q + (P[np.argmax(np.hypot(*(P - q).T))] - q) / (k + 1)
    return float(q[0]), float(q[1]), float(np.hypot(*(P - q).T).max())


def to_circles(objects, approx="multi", cell=0.25):
    if approx == "single":
        return [enclosing_circle(o["parts"]) for o in objects]
    if approx != "multi":
        raise ValueError("approx must be 'multi' or 'single', got %r" % approx)
    out = []
    for p in parts_of(objects):
        out += [tuple(p["circle"])] if "circle" in p else cover_box(p["box"], cell)
    return out


def shapes_array(objects):
    """N x 5 [x, y, yaw, 長, 寬]；圓以長 = -1、寬 = 半徑表示。"""
    return np.array([[p["circle"][0], p["circle"][1], 0.0, -1.0, p["circle"][2]] if "circle" in p else p["box"]
                     for p in parts_of(objects)], dtype=float)


def surface_distance(px, py, shapes):
    """點到最近真實表面的距離（內部為負）。px, py 可為純量或陣列。"""
    px, py = np.atleast_1d(px).astype(float), np.atleast_1d(py).astype(float)
    best = np.full(px.shape, np.inf)
    for x, y, yaw, lx, ly in shapes:
        if lx < 0:
            d = np.hypot(px - x, py - y) - ly
        else:
            c, s = math.cos(yaw), math.sin(yaw)
            u = np.abs(c * (px - x) + s * (py - y)) - lx / 2
            v = np.abs(-s * (px - x) + c * (py - y)) - ly / 2
            d = np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0)
        best = np.minimum(best, d)
    return best
