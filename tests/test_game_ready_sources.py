import base64
import json
from io import BytesIO
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
trimesh = pytest.importorskip("trimesh")
Image = pytest.importorskip("PIL.Image")

import rp_handler  # noqa: E402
import rp_process  # noqa: E402

from clay.material_source import MaterialSource  # noqa: E402
from clay.mesh_quality import inspect_mesh, quality_report  # noqa: E402


def mesh_for(kind):
    if kind == "hard_surface":
        return trimesh.creation.box()
    if kind == "organic":
        return trimesh.creation.icosphere(subdivisions=2)
    if kind == "thin_sheet":
        return trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                               faces=[[0, 1, 2], [0, 2, 3]], process=False)
    head = trimesh.creation.box(extents=[0.5, 1, 1]).apply_translation([1.5, 0, 0])
    return trimesh.util.concatenate([trimesh.creation.box(), head])


def with_atlas(vertices, faces):
    # Each triangle has an independent UV island but shares the input topology.
    count = len(faces)
    side = int(np.ceil(np.sqrt(count)))
    offsets = np.column_stack((np.arange(count) % side, np.arange(count) // side))[:, None, :]
    uv = ((offsets + [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]) / side).reshape(-1, 2)
    mapping = faces.ravel()
    return vertices[mapping], np.arange(mapping.size).reshape(-1, 3), uv, mapping


def report_for(source, topology, output=None, *, damage_uv=False):
    vertices, faces = output if output is not None else (source.vertices, source.faces)
    split, triangles, uv, mapping = with_atlas(vertices, faces)
    if damage_uv:
        uv[0:3] = 0
    return quality_report(topology, {
        "source": inspect_mesh(source.vertices, source.faces),
        "rebuilt": inspect_mesh(source.vertices, source.faces),
        "decimated": inspect_mesh(vertices, faces),
        "pre_bake": inspect_mesh(split, triangles, uv=uv, vertex_map=mapping),
    })


@pytest.mark.parametrize(("kind", "topology", "boundaries"), [
    ("hard_surface", "closed", 0), ("organic", "auto", 0),
    ("thin_sheet", "open", 4), ("multipart", "closed", 0),
])
def test_profiles_preserve_real_topology_across_uv_splits(kind, topology, boundaries):
    report = report_for(mesh_for(kind), topology)
    assert report["status"] == "passed"
    assert report["stages"]["pre_bake"]["boundary_edges"] == boundaries


def test_detects_damage_by_stage_and_requires_review_for_unknown_open_boundaries():
    box = mesh_for("hard_surface")
    damaged = report_for(box, "closed", (box.vertices, box.faces[1:]), damage_uv=True)
    assert damaged["status"] == "rejected"
    assert damaged["stages"]["source"]["boundary_edges"] == 0
    assert damaged["stages"]["decimated"]["boundary_edges"] == 3
    assert damaged["failures"] == ["uv_zero_area_faces", "open_boundary_on_closed_asset"]
    thin = report_for(mesh_for("thin_sheet"), "auto")
    assert thin["status"] == "review" and thin["review"] == ["boundary_intent_unknown"]
    assert "nonmanifold_edges" in report_for(
        box, "closed", (box.vertices, np.vstack((box.faces, box.faces[0]))),
    )["failures"]


def test_sparse_material_round_trip_supports_new_sample_positions(tmp_path):
    coords = np.indices((2, 2, 2)).reshape(3, 8).T
    attrs = np.column_stack((coords, coords[:, 0], 1 - coords[:, 1], np.ones(8))).astype(np.float16)
    layout = {
        "base_color": slice(0, 3), "metallic": slice(3, 4),
        "roughness": slice(4, 5), "alpha": slice(5, 6),
    }
    field = MaterialSource(coords, attrs, np.array([[-0.5] * 3, [0.5] * 3], dtype=np.float32),
                           np.array([0.5] * 3, dtype=np.float32), (2, 2, 2), layout)
    path = tmp_path / "material-v1.npz"
    field.save(path)
    restored = MaterialSource.load(path)
    np.testing.assert_array_equal(restored.coords, coords)
    np.testing.assert_array_equal(restored.attrs, attrs)
    assert restored.attrs.dtype == attrs.dtype
    assert restored.layout == layout
    # Sample a new point in the source voxel frame, independent of any export UV.
    point = (np.array([-0.375, -0.25, -0.125]) - restored.aabb[0]) / restored.voxel_size
    weights = np.where(restored.coords == 0, 1 - point, point).prod(axis=1)
    result = (restored.attrs * weights[:, None]).sum(axis=0)
    np.testing.assert_allclose(result, [0.25, 0.5, 0.75, 0.25, 0.5, 1])


def test_invalid_uv_is_measured_in_the_quality_report():
    box = mesh_for("hard_surface")
    vertices, faces, uv, mapping = with_atlas(box.vertices, box.faces)
    uv[0] = np.nan
    metrics = inspect_mesh(vertices, faces, uv=uv, vertex_map=mapping)
    stages = {**report_for(box, "closed")["stages"], "pre_bake": metrics}
    result = quality_report("closed", stages)
    assert result["status"] == "rejected"
    assert result["failures"] == ["uv_nonfinite_vertices"]


@pytest.mark.parametrize("status", [
    "passed", "review", "rejected", "export_error", "passed_with_budget",
])
def test_runpod_archives_sources_and_gates_the_bake_handoff(monkeypatch, status):
    pytest.importorskip("botocore")
    for name, value in {
        "CLAY_IMAGE_BACKEND": "sprint3d", "CLAY_OUTPUT_BUCKET": "test-bucket",
        "CLAY_OUTPUT_ENDPOINT_URL": "https://r2.example.com", "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
    }.items():
        monkeypatch.setenv(name, value)
    objects = {}

    class R2:
        def put_object(self, **kwargs):
            body = kwargs["Body"]
            objects[kwargs["Key"]] = body.read() if hasattr(body, "read") else body

        def generate_presigned_url(self, operation, **kwargs):
            return operation + ":" + kwargs["Params"]["Key"]

    def exchange(backend, request, timeout):
        assert request["game_ready"] == "closed"
        if status == "passed_with_budget":
            assert request["bake_source_tris"] == 200_000
        output = Path(request["output"])
        output.with_name("bake-source.glb").write_bytes(b"glTF high")
        output.with_name("material-v1.npz").write_bytes(b"material archive")
        report = report_for(mesh_for("hard_surface"), "closed")
        worker_status = "passed" if status in ("export_error", "passed_with_budget") else status
        report["status"] = worker_status
        output.with_name("quality-v1.json").write_text(json.dumps(report))
        if status == "export_error":
            raise RuntimeError("simulated GPU export error")
        if status == "passed_with_budget":
            output.with_name("projection-source.glb").write_bytes(b"glTF original")
        if worker_status == "passed":
            output.write_bytes(b"glTF low")
        return {"game_ready_status": worker_status, "triangles": 12}

    monkeypatch.setattr(rp_handler, "_storage_client", lambda _: R2())
    monkeypatch.setattr(rp_process, "_exchange", exchange)
    photo = BytesIO()
    Image.new("RGB", (8, 8)).save(photo, format="PNG")
    job = rp_handler.handler({"id": "fixture", "input": {
        "image_b64": base64.b64encode(photo.getvalue()).decode(),
        "pbr_bake": True, "game_ready": "closed",
        **({"bake_source_tris": 200_000} if status == "passed_with_budget" else {}),
    }})
    archive = job["game_ready"]
    expected = {"export_error": "rejected", "passed_with_budget": "passed"}.get(status, status)
    assert archive["status"] == expected
    if status == "export_error":
        assert archive["failures"] == ["material_export_failed"]
    expected_mesh = b"glTF original" if status == "passed_with_budget" else b"glTF high"
    assert objects[archive["source_keys"]["high_mesh"]] == expected_mesh
    assert objects[archive["source_keys"]["material_field"]] == b"material archive"
    assert json.loads(objects[archive["source_keys"]["quality_report"]])["status"] == expected
    if expected == "passed":
        assert "pbr_bake" in job and "error" not in job
        assert len(objects) == (5 if status == "passed_with_budget" else 4)
        assert objects[job["pbr_bake"]["high_url"].split(":", 1)[1]] == b"glTF high"
    else:
        assert "error" in job and "pbr_bake" not in job and "object_key" not in job
        assert len(objects) == 3
