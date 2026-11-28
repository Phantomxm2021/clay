"""Conservative cleanup on the delivery mesh, before UV generation."""

from clay.mesh_quality import inspect_mesh

MAX_EDITED_AREA = 0.01
HOLE_LIMIT_VOXELS = 8


def _snapshot(mesh):
    vertices, faces = mesh.read()
    return vertices, faces, inspect_mesh(vertices.cpu().numpy(), faces.cpu().numpy())


def repair_delivery_mesh(mesh, topology, voxel_size):
    """Remove invalid faces and try local repairs on explicitly closed assets.

    A cut-and-fill candidate is kept only if it resolves topology defects
    without adding openings or changing a significant amount of surface area.
    """
    _, _, original = _snapshot(mesh)
    mesh.remove_degenerate_faces()
    mesh.remove_duplicate_faces()
    mesh.unify_face_orientations()
    vertices, faces, clean = _snapshot(mesh)
    result = {"input": original, "cleaned": clean, "closed_repair": "skipped"}
    if topology != "closed" or not (clean["boundary_edges"] or clean["nonmanifold_edges"]):
        return result

    # CuMesh's removals can open a hole. Limit both the material removed
    # and the area of new geometry, and keep the old candidate for rollback.
    saved_vertices, saved_faces = vertices.clone(), faces.clone()
    if clean["nonmanifold_edges"]:
        mesh.remove_non_manifold_faces()
    _, _, cut = _snapshot(mesh)
    mesh.fill_holes(max_hole_perimeter=float(voxel_size.max()) * HOLE_LIMIT_VOXELS)
    mesh.remove_degenerate_faces()
    mesh.remove_duplicate_faces()
    mesh.unify_face_orientations()
    _, _, patched = _snapshot(mesh)
    removed = max(0, clean["surface_area"] - cut["surface_area"])
    added = max(0, patched["surface_area"] - cut["surface_area"])
    accepted = (
        removed + added <= MAX_EDITED_AREA * clean["surface_area"]
        and patched["boundary_edges"] <= clean["boundary_edges"]
        and patched["nonmanifold_edges"] <= clean["nonmanifold_edges"]
        and patched["boundary_edges"] + patched["nonmanifold_edges"]
        < clean["boundary_edges"] + clean["nonmanifold_edges"]
    )
    if not accepted:
        mesh.init(saved_vertices, saved_faces)
    result.update(closed_repair="applied" if accepted else "rolled_back",
                  removed_area=removed, patched_area=added)
    return result
