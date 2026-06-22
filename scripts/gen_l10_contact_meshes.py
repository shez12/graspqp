#!/usr/bin/env python3
"""Regenerate L10 contact patch meshes on volar (finger-pad) surfaces."""

import os

import fast_simplification
import numpy as np
import trimesh as tm

MESH_DIR = os.path.join(os.path.dirname(__file__), "..", "graspqp", "assets", "L10", "meshes")
OUT_DIR = os.path.join(MESH_DIR, "contacts")

LINK_TYPES = {
    "thumb_proximal": "thumb",
    "thumb_distal": "thumb_distal",
    "index_proximal": "proximal",
    "index_middle": "middle",
    "index_distal": "distal",
    "middle_proximal": "proximal",
    "middle_middle": "middle",
    "middle_distal": "distal",
    "ring_proximal": "proximal",
    "ring_middle": "middle",
    "ring_distal": "distal",
    "pinky_proximal": "proximal",
    "pinky_middle": "middle",
    "pinky_distal": "distal",
    "hand_base_link": "palm",
}

SIMPLIFY_TARGETS = {
    "distal": 120,
    "middle": 80,
    "proximal": 80,
    "thumb": 80,
    "thumb_distal": 120,
    "palm": 200,
}


def extract_volar_pad(mesh: tm.Trimesh, link_type: str) -> tm.Trimesh:
    v = mesh.vertices
    fc = mesh.triangles_center
    fn = mesh.face_normals

    if link_type == "palm":
        fmask = fn[:, 0] > 0.45
        xlo, xhi = np.quantile(v[:, 0], [0.18, 0.82])
        zlo, zhi = np.quantile(v[:, 2], [0.22, 0.78])
        fmask &= (fc[:, 0] >= xlo) & (fc[:, 0] <= xhi)
        fmask &= (fc[:, 2] >= zlo) & (fc[:, 2] <= zhi)
        sel_x = fc[fmask, 0]
        x_th = np.quantile(sel_x, 0.55)
        fmask &= fc[:, 0] >= x_th
    else:
        # Finger pads face +x in L10 link frames.
        fmask = fn[:, 0] > 0.5

        if link_type == "distal":
            fmask &= fc[:, 2] >= np.quantile(v[:, 2], 0.55)
        elif link_type == "middle":
            lo, hi = np.quantile(v[:, 2], [0.30, 0.82])
            fmask &= (fc[:, 2] >= lo) & (fc[:, 2] <= hi)
        elif link_type == "proximal":
            fmask &= fc[:, 2] >= np.quantile(v[:, 2], 0.42)
        elif link_type in ("thumb", "thumb_distal"):
            fmask &= fc[:, 2] >= np.quantile(v[:, 2], 0.40)

        if fmask.sum() == 0:
            raise RuntimeError(f"No +x volar faces found for link_type={link_type}")

        # Keep the outermost +x band on the pad side.
        sel_x = fc[fmask, 0]
        x_th = np.quantile(sel_x, 0.60)
        fmask &= fc[:, 0] >= x_th

    if fmask.sum() == 0:
        raise RuntimeError(f"No volar faces found for link_type={link_type}")

    face_idx = np.where(fmask)[0]
    if len(face_idx) == 0:
        raise RuntimeError(f"Empty pad after tightening for link_type={link_type}")

    return mesh.submesh([face_idx], append=True, repair=True)


def simplify_mesh(mesh: tm.Trimesh, target_faces: int) -> tm.Trimesh:
    if len(mesh.faces) <= target_faces:
        return mesh
    verts, faces = fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=target_faces)
    return tm.Trimesh(vertices=verts, faces=faces, process=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for link, link_type in LINK_TYPES.items():
        src = os.path.join(MESH_DIR, link + ".STL")
        mesh = tm.load_mesh(src, process=False)
        pad = extract_volar_pad(mesh, link_type)
        pad = simplify_mesh(pad, SIMPLIFY_TARGETS[link_type])
        out = os.path.join(OUT_DIR, link + ".obj")
        pad.export(out)
        print(
            f"{link}: {len(mesh.faces)} -> {len(pad.faces)} faces, "
            f"center={pad.vertices.mean(0).round(4)}, span={(pad.bounds[1]-pad.bounds[0]).round(4)}"
        )


if __name__ == "__main__":
    main()
