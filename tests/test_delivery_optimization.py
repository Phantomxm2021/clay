import pytest

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")

from rp_inference import _prepare_bake_source  # noqa: E402

from clay.delivery_repair import repair_delivery_mesh  # noqa: E402
from clay.material_projection import MaterialProjectionError, reproject_material  # noqa: E402
from clay.mesh_quality import inspect_mesh  # noqa: E402
from clay.pbr_bake import _read_glb  # noqa: E402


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

    def remove_unreferenced_vertices(self):
        self.mesh.remove_unreferenced_vertices()


def glb_face_count(path):
    doc, _ = _read_glb(path.read_bytes())
    primitive = doc["meshes"][0]["primitives"][0]
    return doc["accessors"][primitive["indices"]]["count"] // 3


def test_bake_source_budget_is_optional_and_preserves_the_projection_mesh(tmp_path):
    box = trimesh.creation.box()
    vertices, faces = torch.tensor(box.vertices), torch.tensor(box.faces)
    path = tmp_path / "bake-source.glb"

    def reduce(mesh, target):
        mesh.mesh.update_faces(range(target))

    def make_mesh():
        return LocalMesh(None, None)

    options = {"make_mesh": make_mesh, "simplify": reduce}
    initial = _prepare_bake_source(path, vertices, faces, None, **options)
    assert initial["triangles"] == 12 and initial["simplify_s"] == 0
    original = path.read_bytes()
    unchanged = _prepare_bake_source(path, vertices, faces, 15, preserve=True, **options)
    assert unchanged["triangles"] == 12 and path.read_bytes() == original
    assert not path.with_name("projection-source.glb").exists()

    result = _prepare_bake_source(path, vertices, faces, 6, preserve=True, **options)
    assert result["target_tris"] == 6 and result["source_tris"] == 12
    assert result["triangles"] == glb_face_count(path) == 6
    assert result["size_bytes"] == path.stat().st_size
    assert path.with_name("projection-source.glb").read_bytes() == original
    assert torch.equal(faces, torch.tensor(box.faces))


def test_bake_source_budget_failure_leaves_the_preserved_source(tmp_path):
    box = trimesh.creation.box()
    vertices, faces = torch.tensor(box.vertices), torch.tensor(box.faces)
    path = tmp_path / "bake-source.glb"
    options = {"make_mesh": lambda: LocalMesh(None, None), "simplify": lambda *_: None}
    _prepare_bake_source(path, vertices, faces, None, **options)
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match="requested triangle budget"):
        _prepare_bake_source(path, vertices, faces, 6, preserve=True, **options)
    assert path.read_bytes() == original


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
