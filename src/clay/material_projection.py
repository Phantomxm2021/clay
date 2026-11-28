"""Reproject the decoded material field onto a repaired mesh's new UV atlas."""

import torch

PROJECT_BATCH = 131_072
MAX_PROJECTION_VOXELS = 4
MAX_GAP_PASSES = 2


class MaterialProjectionError(RuntimeError):
    def __init__(self, coverage):
        super().__init__("Some delivery texels have no reliable source material")
        self.coverage = coverage


def _compatible_projection(target, reference, target_triangles, reference_triangles, voxel_size):
    def normals(triangles):
        a, b, c = triangles.unbind(dim=1)
        return torch.nn.functional.normalize(torch.linalg.cross(b - a, c - a))

    aligned = (normals(target_triangles) * normals(reference_triangles)).sum(dim=1) > 0
    distance = torch.linalg.vector_norm((target - reference) / voxel_size, dim=1)
    return aligned & (distance <= MAX_PROJECTION_VOXELS)


def _fill_local_gaps(attrs, supported, face_ids, mask):
    height, width = supported.shape
    for _ in range(MAX_GAP_PASSES):
        y, x = torch.where(mask & ~supported)
        if not len(y):
            return
        color = attrs.new_zeros((len(y), attrs.shape[-1]))
        count = attrs.new_zeros(len(y))
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = (y + dy).clamp(0, height - 1), (x + dx).clamp(0, width - 1)
            use = supported[ny, nx] & (face_ids[ny, nx] == face_ids[y, x])
            color += attrs[ny, nx] * use[:, None]
            count += use
        fill = count > 0
        attrs[y[fill], x[fill]] = color[fill] / count[fill, None]
        supported[y[fill], x[fill]] = True


def reproject_material(geom, raster, mask, positions, volume, coords, sample, coverage):
    """Track voxel support independently of color, including genuine black paint."""
    face_ids = raster[0, ..., 3]
    locations = positions[mask]
    target_face_ids = face_ids[mask].int() - 1
    source_faces, source_vertices = geom["faces"], geom["vertices"]
    target_faces, target_vertices = geom["out_faces"], geom["out_vertices"]
    origin, voxel_size = geom["aabb"][0], geom["voxel_size"]
    # In the pinned sparse sampler, present neighbors have normalized weights.
    # Appending 1 lets us identify misses without treating black as a miss.
    voxel_attrs = torch.cat((volume, torch.ones_like(volume[:, :1])), dim=1)
    sample_coords = torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)
    shape = torch.Size((1, voxel_attrs.shape[1], *geom["grid_size"].tolist()))
    all_samples = positions.new_zeros((len(locations), volume.shape[1]))
    all_valid = torch.zeros(len(locations), device=locations.device, dtype=torch.bool)
    for start in range(0, len(locations), PROJECT_BATCH):
        batch = slice(start, start + PROJECT_BATCH)
        target = locations[batch].contiguous()
        _, source_ids, barycentric = geom["bvh"].unsigned_distance(target, return_uvw=True)
        source_ids = source_ids.long()
        valid_id = (source_ids >= 0) & (source_ids < len(source_faces))
        safe_ids = source_ids.clamp(0, len(source_faces) - 1)
        reference_triangles = source_vertices[source_faces[safe_ids]]
        target_triangles = target_vertices[target_faces[target_face_ids[batch].long()]]
        projected = (reference_triangles * barycentric.unsqueeze(-1)).sum(dim=1)
        valid = valid_id & _compatible_projection(
            target, projected, target_triangles, reference_triangles, voxel_size,
        )
        # NaN or distant projections never reach the sparse lookup kernel.
        query = torch.where(valid[:, None], (projected - origin) / voxel_size, -1)
        values = sample(voxel_attrs, sample_coords, shape=shape,
                        grid=query.reshape(1, -1, 3), mode="trilinear")[0]
        valid &= (values[:, -1] > 0.5) & torch.isfinite(values).all(dim=1)
        all_samples[batch] = torch.where(valid[:, None], values[:, :-1], 0)
        all_valid[batch] = valid

    attrs = positions.new_zeros((*mask.shape, volume.shape[1]))
    supported = torch.zeros_like(mask)
    attrs[mask], supported[mask] = all_samples, all_valid
    covered = int(all_valid.sum())
    # Preserve UV islands and leave large or entirely unobserved areas for review.
    if covered and covered >= 0.95 * len(locations):
        _fill_local_gaps(attrs, supported, face_ids, mask)
    unresolved = len(locations) - int(supported.sum())
    coverage.update(texels=len(locations), supported=covered,
                    recovered=len(locations) - covered - unresolved, unresolved=unresolved)
    if not len(locations) or unresolved:
        raise MaterialProjectionError(coverage)
    return attrs
