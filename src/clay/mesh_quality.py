"""Geometry and UV checks for the opt-in Game Ready export path."""

import numpy as np

TOPOLOGIES = ("auto", "closed", "open")


def _boundary_components(edges, vertex_count):
    neighbors = {}
    for edge in edges.tolist():
        a, b = divmod(edge, vertex_count)
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    junctions = sum(len(adjacent) != 2 for adjacent in neighbors.values())
    count = 0
    while neighbors:
        count += 1
        pending = [next(iter(neighbors))]
        while pending:
            pending.extend(neighbors.pop(pending.pop(), ()))
    return count, junctions


def inspect_mesh(vertices, faces, *, uv=None, vertex_map=None):
    """Inspect actual triangles. A UV split uses its original topology vertex IDs."""
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0
            or faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)
            or not np.isfinite(vertices).all()):
        raise ValueError("Expected finite vertices and valid, nonempty triangle indices")

    a, b, c = (vertices[faces[:, i]] for i in range(3))
    area = np.cross(b - a, c - a)
    valid = np.any(area != 0, axis=1)
    surface_area = float(np.linalg.norm(area, axis=1).sum(dtype=np.float64) / 2)
    del a, b, c, area

    if vertex_map is not None:
        vertex_map = np.asarray(vertex_map)
        if (vertex_map.shape != (len(vertices),) or vertex_map.dtype.kind not in "iu"
                or vertex_map.min() < 0 or vertex_map.max() >= 2**31):
            raise ValueError("Invalid UV-to-mesh vertex mapping")
        topology = vertex_map[faces[valid]]
        vertex_count = int(vertex_map.max()) + 1
    else:
        topology = faces[valid]
        vertex_count = len(vertices)

    topology = topology.astype(np.uint32, copy=False)
    # An edge key stores the undirected pair and a winding bit. This keeps the
    # largest intermediate array to three integers per face on high meshes.
    keys = np.empty((3, len(topology)), dtype=np.uint64)
    for i in range(3):
        a, b = topology[:, i], topology[:, (i + 1) % 3]
        edge = np.minimum(a, b).astype(np.uint64) * vertex_count + np.maximum(a, b)
        keys[i] = edge * 2 + (a < b)
    keys = keys.ravel()
    keys.sort()
    edges, first, incidence = np.unique(keys >> 1, return_index=True, return_counts=True)
    pairs = first[incidence == 2]
    boundary = edges[incidence == 1]
    loops, junctions = _boundary_components(boundary, vertex_count)
    report = {
        "vertices": len(vertices),
        "triangles": len(faces),
        "surface_area": surface_area,
        "degenerate_faces": int(len(faces) - np.count_nonzero(valid)),
        "boundary_edges": len(boundary),
        "boundary_components": loops,
        "boundary_junctions": junctions,
        "nonmanifold_edges": int(np.count_nonzero(incidence > 2)),
        "winding_conflicts": int(np.count_nonzero(keys[pairs] == keys[pairs + 1])),
    }
    if uv is not None:
        uv = np.asarray(uv)
        if uv.shape != (len(vertices), 2):
            raise ValueError("Expected one UV coordinate per delivery vertex")
        finite = np.isfinite(uv).all(axis=1)
        uv_faces = faces[finite[faces].all(axis=1)]
        a, b, c = (uv[uv_faces[:, i]].astype(np.float64) for i in range(3))
        u, v = b - a, c - a
        double_area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        outside = np.any((uv < -1e-6) | (uv > 1 + 1e-6), axis=1)
        report.update(
            duplicate_faces=len(topology) - len(np.unique(np.sort(topology, axis=1), axis=0)),
            uv_zero_area_faces=int(np.count_nonzero(double_area == 0)),
            uv_nonfinite_vertices=int(np.count_nonzero(~finite)),
            uv_outside_vertices=int(np.count_nonzero(outside & finite)),
            uv_triangle_area_sum=round(float(double_area.sum() / 2), 8),
        )
    return report


def quality_report(topology, stages):
    if topology not in TOPOLOGIES:
        raise ValueError("Unknown Game Ready topology")
    source = stages["source"]
    final = stages["pre_bake"]
    failures = [field for field in (
        "degenerate_faces", "duplicate_faces", "nonmanifold_edges", "winding_conflicts",
        "boundary_junctions", "uv_zero_area_faces", "uv_nonfinite_vertices", "uv_outside_vertices",
    ) if final[field]]
    # A sum greater than one proves some UV coverage overlaps. The converse
    # is not a guarantee of a clean atlas.
    if final["uv_triangle_area_sum"] > 1.00001:
        failures.append("uv_area_exceeds_atlas")
    review = []
    if topology == "closed" and final["boundary_edges"]:
        failures.append("open_boundary_on_closed_asset")
    if topology == "auto" and (source["boundary_edges"] or final["boundary_edges"]):
        review.append("boundary_intent_unknown")
    if topology == "open" and source["boundary_components"] != final["boundary_components"]:
        review.append("open_boundary_components_changed")
    return {
        "version": 1, "topology": topology, "stages": stages,
        "status": "rejected" if failures else "review" if review else "passed",
        "failures": failures, "review": review,
    }
