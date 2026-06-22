#!/usr/bin/env python3
"""Generate simplified closed collision meshes for L10 from visual STLs.

Outputs watertight meshes under graspqp/assets/L10/meshes/collisions/.
Optionally patches robot.urdf so <collision> tags reference collisions/<link>.stl
(mesh_path in l10.py is assets/L10/meshes, so paths are relative to that directory).

Usage:
    conda activate graspqp
    python scripts/gen_l10_collision_meshes.py
    python scripts/gen_l10_collision_meshes.py --update-urdf
    python scripts/gen_l10_collision_meshes.py --link thumb_metacarpals_base2 --method convex

URDF change (applied with --update-urdf):
    visual:    meshes/<link>.STL
    collision: collisions/<link>.stl
"""

from __future__ import annotations

import argparse
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh as tm

ASSET_DIR = os.path.join(os.path.dirname(__file__), "..", "graspqp", "assets", "L10")
MESH_DIR = os.path.join(ASSET_DIR, "meshes")
COLL_DIR = os.path.join(MESH_DIR, "collisions")
URDF_PATH = os.path.join(ASSET_DIR, "robot.urdf")

# method: "convex" (watertight hull) or "decimate" (quadric decimation + repair)
# shrink: scale about mesh centroid to reduce inter-link overlap at joints
LINK_CONFIG: dict[str, dict] = {
    "hand_base_link": {"method": "decimate", "target_faces": 4500, "shrink": 0.98},
    "thumb_metacarpals_base1": {"method": "convex", "shrink": 0.95},
    "thumb_metacarpals_base2": {"method": "convex", "shrink": 0.92},
    "thumb_metacarpals": {"method": "decimate", "target_faces": 2200, "shrink": 0.96},
    "thumb_proximal": {"method": "decimate", "target_faces": 1400, "shrink": 0.97},
    "thumb_distal": {"method": "convex", "max_faces": 400, "shrink": 0.97},
    "index_metacarpals": {"method": "decimate", "target_faces": 700, "shrink": 0.97},
    "index_proximal": {"method": "decimate", "target_faces": 1100, "shrink": 0.98},
    "index_middle": {"method": "decimate", "target_faces": 700, "shrink": 0.98},
    "index_distal": {"method": "convex", "max_faces": 350, "shrink": 0.98},
    "middle_proximal": {"method": "decimate", "target_faces": 1100, "shrink": 0.98},
    "middle_middle": {"method": "decimate", "target_faces": 700, "shrink": 0.98},
    "middle_distal": {"method": "convex", "max_faces": 350, "shrink": 0.98},
    "ring_metacarpals": {"method": "decimate", "target_faces": 700, "shrink": 0.97},
    "ring_proximal": {"method": "decimate", "target_faces": 1100, "shrink": 0.98},
    "ring_middle": {"method": "decimate", "target_faces": 700, "shrink": 0.98},
    "ring_distal": {"method": "convex", "max_faces": 350, "shrink": 0.98},
    "pinky_metacarpals": {"method": "decimate", "target_faces": 700, "shrink": 0.97},
    "pinky_proximal": {"method": "decimate", "target_faces": 1100, "shrink": 0.98},
    "pinky_middle": {"method": "decimate", "target_faces": 700, "shrink": 0.98},
    "pinky_distal": {"method": "convex", "max_faces": 350, "shrink": 0.98},
}


def _clean_mesh(mesh: tm.Trimesh) -> tm.Trimesh:
    m = mesh.copy()
    m.merge_vertices()
    m.update_faces(m.unique_faces())
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    return m


def _shrink(mesh: tm.Trimesh, factor: float) -> tm.Trimesh:
    if factor >= 1.0:
        return mesh
    c = mesh.vertices.mean(axis=0)
    out = mesh.copy()
    out.vertices = c + factor * (out.vertices - c)
    return out


def _boundary_edge_count(mesh: tm.Trimesh) -> int:
    from collections import Counter

    ec = Counter(tuple(sorted(e)) for e in mesh.edges)
    return sum(1 for c in ec.values() if c == 1)


def _make_watertight(mesh: tm.Trimesh) -> tm.Trimesh:
    m = mesh.copy()
    if m.is_watertight:
        return m
    try:
        tm.repair.fill_holes(m)
    except Exception:
        pass
    m.merge_vertices()
    m.remove_unreferenced_vertices()
    if m.is_watertight:
        return m
    # last resort: convex hull (always closed)
    return m.convex_hull


def _decimate(mesh: tm.Trimesh, target_faces: int) -> tm.Trimesh:
    m = _clean_mesh(mesh)
    n_faces = len(m.faces)
    target = max(80, min(target_faces, max(n_faces - 1, 80)))
    if n_faces <= target:
        return m

    candidates = []
    try:
        candidates.append(m.simplify_quadric_decimation(target))
    except Exception:
        pass
    try:
        import fast_simplification

        ratio = max(0.01, min(0.99, target / n_faces))
        verts, faces = fast_simplification.simplify(m.vertices, m.faces, ratio)
        candidates.append(tm.Trimesh(vertices=verts, faces=faces, process=False))
    except Exception:
        pass

    best = None
    for c in candidates:
        c = _clean_mesh(c)
        if best is None or abs(len(c.faces) - target) < abs(len(best.faces) - target):
            best = c

    if best is None:
        return _clean_mesh(mesh).convex_hull

    # Iteratively decimate if still far above target (common on open CAD STLs).
    for _ in range(6):
        if len(best.faces) <= int(target * 1.25):
            break
        prev = len(best.faces)
        try:
            best = _clean_mesh(best.simplify_quadric_decimation(target))
        except Exception:
            try:
                import fast_simplification

                ratio = max(0.02, min(0.75, target / len(best.faces)))
                verts, faces = fast_simplification.simplify(best.vertices, best.faces, ratio)
                best = _clean_mesh(tm.Trimesh(vertices=verts, faces=faces, process=False))
            except Exception:
                break
        if len(best.faces) >= prev:
            break

    return best


def build_collision_mesh(link: str, cfg: dict, method_override: str | None = None) -> tm.Trimesh:
    src = os.path.join(MESH_DIR, link + ".STL")
    if not os.path.exists(src):
        raise FileNotFoundError(src)

    method = method_override or cfg.get("method", "decimate")
    shrink = cfg.get("shrink", 0.98)
    raw = tm.load(src, process=False)

    if method == "convex":
        m = _clean_mesh(raw).convex_hull
        max_faces = cfg.get("max_faces", 500)
        if len(m.faces) > max_faces:
            m = _decimate(m, max_faces)
    elif method == "decimate":
        m = _decimate(raw, cfg.get("target_faces", 1000))
        m = _make_watertight(m)
    else:
        raise ValueError(f"unknown method: {method}")

    m = _shrink(m, shrink)
    m.merge_vertices()
    m.remove_unreferenced_vertices()
    if not m.is_watertight:
        m = m.convex_hull
    return m


def collision_links_from_urdf() -> list[str]:
    tree = ET.parse(URDF_PATH)
    links = []
    for link in tree.findall("link"):
        if link.find("collision") is not None:
            links.append(link.get("name"))
    return links


def update_urdf(collision_links: list[str]) -> None:
    """Point <collision><mesh filename=...> to meshes/collisions/<link>.stl."""
    link_set = set(collision_links)
    with open(URDF_PATH) as f:
        lines = f.readlines()

    current_link = None
    in_collision = False
    patched = 0
    out = []
    for line in lines:
        m = re.search(r'<link name="([^"]+)"', line)
        if m:
            current_link = m.group(1)
            in_collision = False
        if "<collision>" in line:
            in_collision = True
        if "</collision>" in line:
            in_collision = False

        if in_collision and current_link in link_set and "mesh filename=" in line:
            line = re.sub(
                r'filename="[^"]+"',
                f'filename="collisions/{current_link}.stl"',
                line,
            )
            patched += 1
        out.append(line)

    with open(URDF_PATH, "w") as f:
        f.writelines(out)
    print(f"updated {URDF_PATH} ({patched} collision paths)")


def main():
    parser = argparse.ArgumentParser(description="Generate L10 simplified collision meshes")
    parser.add_argument("--link", action="append", help="process only these links (repeatable)")
    parser.add_argument("--method", choices=["convex", "decimate"], help="override method for all selected links")
    parser.add_argument("--update-urdf", action="store_true", help="patch robot.urdf collision paths")
    parser.add_argument("--dry-run", action="store_true", help="analyze only, do not write files")
    args = parser.parse_args()

    os.makedirs(COLL_DIR, exist_ok=True)
    urdf_links = collision_links_from_urdf()
    links = args.link if args.link else urdf_links

    print(f"collision links: {len(links)}")
    print(f"output dir: {COLL_DIR}\n")
    print(f"{'link':28s} {'method':8s} {'V_in':>7s} {'F_in':>7s} -> {'V_out':>6s} {'F_out':>6s}  {'wt':>5s} {'bnd':>4s}")

    generated = []
    for link in links:
        if link not in LINK_CONFIG:
            print(f"{link}: SKIP (no config entry)")
            continue
        src = os.path.join(MESH_DIR, link + ".STL")
        raw = tm.load(src, process=False)
        cfg = LINK_CONFIG[link]
        method = args.method or cfg.get("method", "decimate")

        if args.dry_run:
            print(
                f"{link:28s} {method:8s} {len(raw.vertices):7d} {len(raw.faces):7d} -> (dry-run)"
            )
            continue

        out_mesh = build_collision_mesh(link, cfg, method_override=args.method)
        out_path = os.path.join(COLL_DIR, link + ".stl")
        out_mesh.export(out_path)
        generated.append(link)

        wt = out_mesh.is_watertight
        bnd = _boundary_edge_count(out_mesh)
        print(
            f"{link:28s} {method:8s} {len(raw.vertices):7d} {len(raw.faces):7d} -> "
            f"{len(out_mesh.vertices):6d} {len(out_mesh.faces):6d}  {str(wt):>5s} {bnd:4d}"
        )

    if not args.dry_run and generated:
        total_f = sum(len(tm.load(os.path.join(COLL_DIR, l + ".stl"), process=False).faces) for l in generated)
        print(f"\nwrote {len(generated)} meshes, total {total_f:,} collision faces")

    if args.update_urdf:
        if args.dry_run:
            print("--update-urdf ignored in dry-run")
        else:
            update_urdf(generated if generated else links)

    if not args.dry_run:
        print("\nURDF scheme (visual unchanged, collision -> collisions/):")
        print("  <visual><mesh filename=\"meshes/<link>.STL\"/></visual>")
        print("  <collision><mesh filename=\"collisions/<link>.stl\"/></collision>")
        print("\nVerify:")
        print("  python scripts/vis/visualize_hand_model.py --hand_name l10 --show_occupancy_grid")


if __name__ == "__main__":
    main()
