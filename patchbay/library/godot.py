"""Read Audio Zones maps (Godot .tscn) into plain top-down JSON: zones, shapes, positions and their beds.

Only what a map needs is read: each AudioZone node's shape, size/radius, transform (composed with its
parents, flattened to x/z + yaw), places, priority, fade and the streams of its layers.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

HEAD = re.compile(r"^\[(\w+)\s*(.*)\]\s*$")
ATTR = re.compile(r'(\w+)=("[^"]*"|\S+)')
NUMS = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def _attrs(s: str) -> dict[str, str]:
    return {k: v.strip('"') for k, v in ATTR.findall(s)}


def parse_tscn(text: str) -> tuple[dict, dict, list[dict]]:
    ext, sub, nodes, cur = {}, {}, [], None
    for line in text.splitlines():
        m = HEAD.match(line)
        if m:
            kind, a = m.group(1), _attrs(m.group(2))
            cur = {"_kind": kind, **a}
            if kind == "ext_resource":
                ext[a.get("id")] = a
            elif kind == "sub_resource":
                sub[a.get("id")] = cur
            elif kind == "node":
                nodes.append(cur)
            continue
        if cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    return ext, sub, nodes


def _xform(v: str | None) -> tuple:
    """Transform3D(...) -> top-down affine (a, b, c, d, x, z): world = [[a, b], [c, d]] @ (x, z) + (x0, z0).

    Godot writes the basis row by row, then the origin, so row 0 = (n0, n1, n2) and row 2 = (n6, n7, n8).
    """
    inner = (v or "").partition("(")[2]  # skip the "3" in "Transform3D"
    n = [float(x) for x in NUMS.findall(inner)]
    if len(n) < 12:
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    return (n[0], n[2], n[6], n[8], n[9], n[11])


def _compose(p: tuple, c: tuple) -> tuple:
    a, b, cc, d, x, z = p
    a2, b2, c2, d2, x2, z2 = c
    return (a * a2 + b * c2, a * b2 + b * d2, cc * a2 + d * c2, cc * b2 + d * d2, a * x2 + b * z2 + x, cc * x2 + d * z2 + z)


def read_map(path: Path) -> dict[str, Any]:
    ext, sub, nodes = parse_tscn(path.read_text(encoding="utf-8"))
    zone_script = next((i for i, e in ext.items() if e.get("path", "").endswith("/audio_zone.gd")), None)
    ref = lambda v: (re.search(r'"([^"]+)"', v or "") or [None, None])[1]
    world: dict[str, tuple] = {}
    ident = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    zones = []
    root_name = nodes[0]["name"] if nodes else ""
    for n in nodes:
        parent = n.get("parent")
        key = "." if parent is None else (n["name"] if parent == "." else f"{parent}/{n['name']}")
        world[key] = _compose(world.get(parent, ident), _xform(n.get("transform"))) if parent is not None \
            else _xform(n.get("transform"))
        if zone_script is None or ref(n.get("script")) != zone_script:
            continue
        a, b, c, d, x, z = world[key]
        yaw = math.atan2(b, a)
        size = [float(v) for v in NUMS.findall(n.get("size", "").partition("(")[2])] or [10.0, 6.0, 10.0]
        beds = []
        for sid in re.findall(r'SubResource\("([^"]+)"\)', n.get("layers", "")):
            res = sub.get(sid, {})
            stream = ext.get(ref(res.get("stream")), {}).get("path", "")
            if stream:
                beds.append({"layer": res.get("id", "").lstrip("&").strip('"'), "stream": stream})
        zones.append({
            "name": n["name"], "shape": "sphere" if n.get("shape", "0") == "1" else "box",
            "x": round(x, 3), "z": round(z, 3), "yaw_deg": round(math.degrees(yaw), 2),
            "m": [round(a, 5), round(b, 5), round(c, 5), round(d, 5)],
            "w": size[0], "d": size[2] if len(size) > 2 else size[0], "r": float(n.get("radius", 5.0)),
            "fade": float(n.get("fade", 4.0)), "priority": int(n.get("priority", 0)),
            "places": re.findall(r'&"([^"]+)"', n.get("places", "")), "beds": beds,
        })
    return {"id": path.stem, "root": root_name, "zones": zones}
