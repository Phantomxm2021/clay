import pytest

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")

from clay.delivery_repair import repair_delivery_mesh  # noqa: E402
from clay.material_projection import MaterialProjectionError, reproject_material  # noqa: E402
from clay.mesh_quality import inspect_mesh  # noqa: E402


class LocalMesh:
    """CPU stand-in for the pinned native cleanup interface."""

    def __init__(self, mesh, closing):
        self.mesh = mesh
        self.closing = closing

    def read(self):
        return torch.tensor(self.mesh.vertices), torch.tensor(self.mesh.faces)

    def init(self, vertices, faces):
        self.mesh = trimesh.Trimesh(vertices.numpy(), faces.numpy(), process=False)

    def remove_degenerate_faces(self):
        self.mesh.update_faces(self.mesh.nondegenerate_faces())

    def remove_duplicate_faces(self):
        self.mesh.update_faces(self.mesh.unique_faces())

    def unify_face_orientations(self):
        self.mesh.fix_normals(multibody=True)

    def fill_holes(self, max_hole_perimeter):
        assert max_hole_perimeter > 0
        self.closing(self.mesh)


@pytest.mark.parametrize(("topology", "expected"), [("closed", "applied"), ("open", "skipped")])
def test_only_the_closed_profile_patches_a_small_boundary(topology, expected):
    sphere = trimesh.creation.icosphere(subdivisions=2)
    sphere.update_faces(range(1, len(sphere.faces)))
    mesh = LocalMesh(sphere, lambda candidate: candidate.fill_holes())
    result = repair_delivery_mesh(mesh, topology, torch.tensor([0.1, 0.1, 0.1]))
    assert result["closed_repair"] == expected
    assert inspect_mesh(*mesh.read())["boundary_edges"] == (0 if topology == "closed" else 3)


def test_large_repair_is_rolled_back():
    cube = trimesh.creation.box()
    cube.update_faces(range(1, len(cube.faces)))
    mesh = LocalMesh(cube, lambda candidate: candidate.fill_holes())
    result = repair_delivery_mesh(mesh, "closed", torch.tensor([0.1, 0.1, 0.1]))
    assert result["closed_repair"] == "rolled_back"
    assert inspect_mesh(*mesh.read())["boundary_edges"] == 3


def planar_projection(*, isolated_pixel=False, reversed_source=False):
    vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    faces = torch.tensor([[0, 1, 2], [0, 1, 2]])

    class PlaneBVH:
        def unsigned_distance(self, query, *, return_uvw):
            assert return_uvw
            barycentric = torch.stack((1 - query[:, 0], query[:, 0], query[:, 1]), dim=1)
            if reversed_source:
                barycentric = barycentric[:, [2, 1, 0]]
            return None, torch.zeros(len(query), dtype=torch.int32), barycentric

    geom = {"vertices": vertices, "faces": faces.flip(1) if reversed_source else faces,
            "out_vertices": vertices, "out_faces": faces,
            "aabb": torch.tensor([[0., 0., 0.], [1., 1., 1.]]),
            "voxel_size": torch.tensor([0.125] * 3), "grid_size": torch.tensor([8] * 3),
            "bvh": PlaneBVH()}
    raster = torch.ones((1, 1, 30, 4))
    if isolated_pixel:
        raster[0, 0, 15, 3] = 2
    positions = torch.zeros((1, 30, 3))
    positions[..., 0] = torch.arange(30) / 32
    mask = torch.ones((1, 30), dtype=torch.bool)

    def sample(values, coords, *, shape, grid, mode):
        assert mode == "trilinear" and values.shape[1] == 7 and tuple(shape) == (1, 7, 8, 8, 8)
        assert (values[:, -1] == 1).all()
        out = grid.new_ones((1, grid.shape[1], 7))
        out[:, 4, :3] = 0  # Genuine black paint has voxel support.
        out[:, 15] = 0     # This texel missed all sparse voxels.
        return out

    return geom, raster, mask, positions, torch.zeros((1, 6)), torch.zeros((1, 3)), sample


def test_projection_preserves_real_black_and_fills_an_isolated_miss():
    coverage = {}
    colors = reproject_material(*planar_projection(), coverage=coverage)
    assert coverage == {"texels": 30, "supported": 29, "recovered": 1, "unresolved": 0}
    assert (colors[0, 4, :3] == 0).all()
    assert (colors[0, 15] == 1).all()


@pytest.mark.parametrize("reason", ["isolated_pixel", "reversed_source"])
def test_projection_does_not_fill_from_a_different_surface(reason):
    with pytest.raises(MaterialProjectionError) as review:
        reproject_material(*planar_projection(**{reason: True}), coverage={})
    assert review.value.coverage["unresolved"] == (1 if reason == "isolated_pixel" else 30)
