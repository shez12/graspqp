#!/usr/bin/env python3
"""Generate L10 penetration_points.json from +x-side mesh geometry."""

import json
import os

import numpy as np
import trimesh as tm

MESH_DIR = os.path.join(os.path.dirname(__file__), "..", "graspqp", "assets", "L10", "meshes")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "graspqp", "assets", "L10", "penetration_points.json")

# links with collision meshes that need penetration spheres
# optional per-link radius override (m); default from mesh span
LINK_RADIUS = {
    "thumb_metacarpals_base1": 0.014,
    "thumb_metacarpals_base2": 0.012,
    "thumb_metacarpals": 0.016,
    "index_metacarpals": 0.011,
    "ring_metacarpals": 0.011,
    "pinky_metacarpals": 0.011,
}

LINK_SPHERES = {
    "hand_base_link": "palm",
    "thumb_metacarpals_base1": 2,
    "thumb_metacarpals_base2": 2,
    "thumb_metacarpals": 4,
    "thumb_proximal": 3,
    "thumb_distal": 2,
    "index_metacarpals": 2,
    "index_proximal": 3,
    "index_middle": 2,
    "index_distal": 2,
    "middle_proximal": 3,
    "middle_middle": 2,
    "middle_distal": 2,
    "ring_metacarpals": 2,
    "ring_proximal": 3,
    "ring_middle": 2,
    "ring_distal": 2,
    "pinky_metacarpals": 2,
    "pinky_proximal": 3,
    "pinky_middle": 2,
    "pinky_distal": 2,
}


def _spheres_for_mesh(mesh: tm.Trimesh, n_spheres: int, link: str = "") -> list:
    v = mesh.vertices
    span = mesh.bounds[1] - mesh.bounds[0]

    # Favor +x pad side (same convention as contact patches).
    x_th = np.quantile(v[:, 0], 0.52)
    mask = v[:, 0] >= x_th
    if mask.sum() < max(20, len(v) // 50):
        mask = np.ones(len(v), dtype=bool)
    vv = v[mask]

    z_lo, z_hi = np.quantile(vv[:, 2], [0.30, 0.88])
    zs = np.linspace(z_lo, z_hi, n_spheres)

    default_r = float(np.clip(max(span) * 0.24, 0.009, 0.016))
    r = LINK_RADIUS.get(link, default_r)

    spheres = []
    for z in zs:
        band = vv[np.abs(vv[:, 2] - z) <= max(span[2] * 0.14, 0.004)]
        if len(band) < 5:
            band = vv
        cx, cy = band[:, 0].mean(), band[:, 1].mean()
        cz = float(z)
        spheres.append([round(cx, 4), round(cy, 4), round(cz, 4), round(r, 4)])
    return spheres


def _thumb_metacarpals_spheres(mesh: tm.Trimesh) -> list:
    """Pad-side spheres along the link plus one extra at the proximal (base) end."""
    along = _spheres_for_mesh(mesh, 3, "thumb_metacarpals")
    v = mesh.vertices
    x_th = np.quantile(v[:, 0], 0.50)
    low = v[(v[:, 2] <= np.quantile(v[:, 2], 0.35)) & (v[:, 0] >= x_th)]
    if len(low) < 5:
        low = v[v[:, 2] <= np.quantile(v[:, 2], 0.35)]
    root = [
        round(float(low[:, 0].mean()), 4),
        round(float(low[:, 1].mean()), 4),
        round(float(low[:, 2].mean()), 4),
        LINK_RADIUS["thumb_metacarpals"],
    ]
    return [root] + along


def _metacarpals_spheres(mesh: tm.Trimesh, link: str) -> list:
    """Knuckle links: sample from top 35% +x vertices (pad faces palm-side +x)."""
    v = mesh.vertices
    span = mesh.bounds[1] - mesh.bounds[0]
    x_th = np.quantile(v[:, 0], 0.65)
    vv = v[v[:, 0] >= x_th]
    if len(vv) < 20:
        vv = v
    z_lo, z_hi = np.quantile(vv[:, 2], [0.25, 0.80])
    r = LINK_RADIUS.get(link, 0.011)
    spheres = []
    for z in np.linspace(z_lo, z_hi, 2):
        band = vv[np.abs(vv[:, 2] - z) <= max(span[2] * 0.18, 0.005)]
        if len(band) < 5:
            band = vv
        spheres.append([
            round(float(band[:, 0].mean()), 4),
            round(float(band[:, 1].mean()), 4),
            round(float(z), 4),
            r,
        ])
    return spheres


def _palm_spheres(mesh: tm.Trimesh) -> list:
    v = mesh.vertices
    fn = mesh.face_normals
    fc = mesh.triangles_center
    fmask = fn[:, 0] > 0.45
    xlo, xhi = np.quantile(v[:, 0], [0.15, 0.85])
    fmask &= (fc[:, 0] >= xlo) & (fc[:, 0] <= xhi)
    sel_x = fc[fmask, 0]
    x_th = np.quantile(sel_x, 0.50)
    fmask &= fc[:, 0] >= x_th

    pts = fc[fmask]
    if len(pts) < 4:
        pts = v

    candidates = []
    # Finger MCP row (high z).
    for z in np.quantile(pts[:, 2], [0.45, 0.70]):
        for y in np.quantile(pts[:, 1], [0.30, 0.70]):
            band = pts[(np.abs(pts[:, 2] - z) < 0.025) & (np.abs(pts[:, 1] - y) < 0.025)]
            if len(band) < 3:
                continue
            candidates.append([
                round(band[:, 0].mean(), 4),
                round(band[:, 1].mean(), 4),
                round(band[:, 2].mean(), 4),
                0.020,
            ])

    # Thumb saddle (low z, near thumb CMC).
    thumb_zone = v[(v[:, 2] > 0.04) & (v[:, 2] < 0.09) & (v[:, 1] > -0.01) & (v[:, 1] < 0.04)]
    if len(thumb_zone) >= 20:
        x_th = np.quantile(thumb_zone[:, 0], 0.55)
        pad = thumb_zone[thumb_zone[:, 0] >= x_th]
        for z in [0.055, 0.065, 0.075]:
            band = pad[np.abs(pad[:, 2] - z) < 0.012]
            if len(band) < 5:
                continue
            candidates.append([
                round(float(band[:, 0].mean()), 4),
                round(float(band[:, 1].mean()), 4),
                round(float(band[:, 2].mean()), 4),
                0.018,
            ])

    if len(candidates) < 4:
        return _spheres_for_mesh(mesh, 4)
    return candidates


def main():
    out = {}
    metacarpal_links = {"index_metacarpals", "ring_metacarpals", "pinky_metacarpals"}
    for link, spec in LINK_SPHERES.items():
        mesh = tm.load(os.path.join(MESH_DIR, link + ".STL"), process=False)
        if spec == "palm":
            out[link] = _palm_spheres(mesh)
        elif link == "thumb_metacarpals":
            out[link] = _thumb_metacarpals_spheres(mesh)
        elif link in metacarpal_links:
            out[link] = _metacarpals_spheres(mesh, link)
        else:
            out[link] = _spheres_for_mesh(mesh, spec, link)
        print(f"{link}: {len(out[link])} spheres")

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=4)
        f.write("\n")
    print("wrote", OUT_PATH)


if __name__ == "__main__":
    main()
