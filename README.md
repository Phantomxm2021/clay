<div align="center">

<img src="docs/assets/clay-textmark.png" alt="OpenX Clay" width="260" />

### OpenX Clay — Meshy/Rodin, but yours.

Open-source, self-hostable **image / text → game-ready 3D assets**. Feed it an
image (or a prompt); get back a clean mesh with PBR textures — remeshed to your
poly budget, UV-unwrapped, exported as GLB/FBX. You own everything.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/OpenX-Inc/clay/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenX-Inc/clay/actions/workflows/ci.yml)

</div>

---

## What it does

```
image / text  →  3D generation (open models)  →  game-ready post-processing  →  GLB / FBX
```

Raw AI meshes are unusable in games — 500k-tri blobs with messy UVs. **Clay's job
is the post-processing**: remesh/decimate to a target tri-count, clean UVs, pack
PBR maps, and export in a real game format. Clay ships **game-ready assets, not
blobs**.

## The 3D sibling to [Flow](https://github.com/OpenX-Inc/flow)

Same ethos: an **orchestrator** (runs anywhere) that talks to a **swappable GPU
backend** over one HTTP contract, a **pluggable model-provider registry**, and
**agent + MCP** surfaces over a single tool registry — all headless and
config-driven.

```
┌───────────────────────────────┐        ┌──────────────────────────────┐
│      ORCHESTRATOR (any box)    │  HTTP  │       GPU BACKEND (cloud)     │
│  providers → generate →        │───────▶│  TRELLIS-2 / Hunyuan3D /      │
│  post-process → export         │        │  Hi3DGen  (Modal/RunPod/self) │
└───────────────────────────────┘        └──────────────────────────────┘
```

## Models (pluggable)

| Category | Provider | License | Status |
|----------|----------|---------|--------|
| shape | TRELLIS-2 (default) | MIT | ✅ validated (A10G) |
| shape | Hunyuan3D-2.1 | non-commercial | ✅ validated (A10G) |
| shape | Hi3DGen | MIT | ✅ validated (A10G) |
| material | StableMaterials (default) | Apache-2.0 | ✅ validated (A10G) |
| texture | Hunyuan3D-Paint | non-commercial | ✅ validated (A10G) |
| texture | Paint3D / SyncMVD | commercial-OK | pluggable slot |

Swap via config — like Flow's TTS providers. Providers are metadata descriptors
in the orchestrator; the actual model inference runs on the GPU backend.
Metrics per runtime: [`benchmarks/results/MODEL_RUNTIMES.md`](benchmarks/results/MODEL_RUNTIMES.md).

> **Honest status:** the orchestrator, the game-ready post-processing (the
> differentiator), `clay deploy`, and the agent + MCP surfaces are implemented
> and tested. Every wired model runtime (TRELLIS-2, Hunyuan3D-2.1, Hi3DGen,
> StableMaterials, Hunyuan3D-Paint) has produced **real output validated on
> Modal A10G** — inference is still GPU-gated (needs a deployed backend with a
> CUDA device), and unwired providers/modes fail *visibly*, never with fake
> output. MIT shape (TRELLIS-2, Hi3DGen) is commercial-OK; Hunyuan weights are
> non-commercial self-host only.

## Game-ready asset tools

Beyond `generate`, Clay ships general-purpose asset tools — each surfaced
everywhere: a **registry tool** (so the **agent + MCP** get it for free), a
**CLI subcommand**, and an **opt-in `generate` flag** that folds the stage into a
run. The default `generate` (image/text → mesh) is unchanged; stages only run
when asked.

| Tool | Does | Engine |
|------|------|--------|
| `export_fbx` | mesh → FBX (meshes + UVs + skeleton) | Blender |
| `make_collision` | convex/box/simplified/compound (VHACD) collider | trimesh (CPU) |
| `make_lods` | LOD chain at descending ratios | trimesh (CPU) |
| `retopo_asset` | clean quad topology + re-unwrap | Blender (Quadriflow) |
| `bake_normals` | high→low tangent-space normal (+AO) bake | Blender (Cycles) |
| `rig_asset` | auto-rig: humanoid/quadruped/**vehicle**/generic → skinned/parented FBX | Blender |
| `generate_material` | tiling PBR material set + `material.json` | GPU (pluggable provider) |
| `texture_asset` | UV-aware (re)texture / livery / skin (+ decals) | GPU (pluggable provider) |
| `generate_variations` | N seed-varied generations | shape provider |

```bash
# opt-in stages fold into a generate run:
clay generate --image van.png --rig --rig-type vehicle --with-lods --collision

# or run any capability standalone:
clay rig van.glb --type vehicle          # → body + per-wheel bones/sockets
clay collision prop.glb --kind compound   # → VHACD collider
clay material --kind facade --prompt "Nairobi CBD glass facade"
```

Blender-backed tools use a headless Blender (set `CLAY_BLENDER` / `[blender].path`)
and **fail visibly** if it's absent; GPU model tools (material/texture) are
**GPU-gated** — pluggable providers per category, honest errors until a backend
is deployed. Pure-geometry steps (collision, LODs) are CPU-only.

## Deploy the GPU backend

Generation needs a GPU backend — the open-source server in
[`src/clay/gpu_backend/`](src/clay/gpu_backend/). It exposes one base64 HTTP
contract (`POST /generate/image-to-3d|text-to-3d`, `/remesh`, `/texture`,
`GET /health`) that the orchestrator consumes, whether it runs on Modal, RunPod,
a self-hosted box, or your own cloud.

> A provider token **is not enough on its own** — the backend has to be
> *deployed* into your account first. That deploy is what produces the endpoint
> URL your jobs route to.

```bash
uv sync --extra gpu && pip install modal && modal token new   # one-time Modal auth

# Deploy as a NAMED instance (stand up several — an A100 pool, an H100 pool…)
clay deploy modal --name clay-gpu-a100 --gpu A100-80GB
# → prints the base URL, e.g. https://<workspace>--clay-gpu-a100.modal.run
```

Put that URL in `[gpu_backend].url`. Deploy defaults live in the `[deploy]`
section of your config; CLI flags override them. Modal auth can be passed
per-invocation (`--modal-token-id/--modal-token-secret`, scoped to that deploy
only). `clay deploy aws` / `clay deploy gcp` print the concrete manual steps —
they never fake a deployment.

**Self-hosted / RunPod:** run the same app directly and point `[gpu_backend].url`
at it:

```bash
uvicorn clay.gpu_backend.server:app --host 0.0.0.0 --port 8000
```

## Agent + MCP (one tool registry)

Beyond the CLI, Clay ships an **agent** (an LLM that drives the tools) and an
**MCP server** — both over the *same* tool registry (`generate_asset`,
`remesh_asset`, `list_assets`, `list_providers`), so behavior never drifts.

```bash
# Chat with the agent (default model: kimi via NVIDIA build)
export CLAY_NVIDIA_API_KEY="nvapi-..."
clay agent -m "generate a low-poly sword from sword.png at 20k tris"

# Or expose the same tools to external coding agents over MCP
export CLAY_MCP_TOKEN="your-secret"
clay mcp                       # http://127.0.0.1:8770/mcp  (Claude Code, Cursor, Codex)

# Serving parallel agents? Scale to N worker processes (stateless — safe):
clay mcp --workers 4 --timeout-keep-alive 120
```

- **Connect Claude Code:** `claude mcp add --transport http clay http://127.0.0.1:8770/mcp`
- **Concurrent serving:** `--workers N` runs N uvicorn workers so a slow
  generation on one worker no longer blocks parallel callers (the session
  manager is `stateless`, so there's no cross-worker affinity). Bump
  `--timeout-keep-alive` for long GPU generations.
- The agent + MCP server are dependency-light and self-hostable; `remesh_asset`
  runs on CPU, `generate_asset` needs the deployed GPU backend.
- Configure under `[agent]` / `[mcp]` — see `config/config.example.toml`.

## Commands

| Command | What it does |
|---------|--------------|
| `clay generate` | image/text → game-ready asset (opt-in: `--collision --with-lods --retopo --bake --rig --material --texture`) |
| `clay export-fbx` | convert a mesh to FBX (Blender) |
| `clay collision` | build a physics collider (convex/box/simplified/compound) |
| `clay lods`     | build an LOD chain |
| `clay retopo`   | quad retopology (Blender Quadriflow) |
| `clay bake`     | high→low normal (+AO) bake (Blender) |
| `clay rig`      | auto-rig per profile — humanoid/quadruped/vehicle/generic (Blender) |
| `clay material` | tiling PBR material set (GPU-gated) |
| `clay texture`  | UV-aware (re)texture a mesh (GPU-gated) |
| `clay variations` | N seed-varied generations |
| `clay deploy`   | deploy the GPU backend as a named instance |
| `clay agent` / `clay mcp` | agent REPL / MCP server over the tool registry |
| `clay providers`| list the model providers |

## Quick start

```bash
git clone https://github.com/OpenX-Inc/clay.git && cd clay
uv sync --extra postprocess

cp config/config.example.toml config/config.toml   # set your GPU backend URL

# Validate the plan with no backend / GPU needed
clay generate --prompt "a low-poly treasure chest" --dry-run

# image → game-ready GLB, 60k tris (needs a deployed backend)
clay generate --image nganya.png --format glb --target-tris 60000
```

## Editions

- **Open-source headless core** (this repo) — CLI/API, no UI. Self-hostable from day one.
- **OpenX Clay (managed cloud)** — `openx-clay.stanl.ink`, coming later. Same pipeline, zero infra.

| | Self-Hosted (this repo) | OpenX Clay (managed) |
|--|--|--|
| **Setup** | You deploy, you manage | We handle everything |
| **GPU** | Your own (Modal, RunPod, …) | Ours |
| **Cost** | GPU rental only | Pay per asset |
| **Best for** | Developers, studios, high-volume | Teams who want zero infra |

## Roadmap

- [x] Orchestrator → GPU-backend HTTP contract
- [x] Game-ready post-processing — decimate to tri budget, UV unwrap, GLB/OBJ export
- [x] Pluggable model-provider registry (TRELLIS-2 / Hunyuan3D / Hi3DGen)
- [x] GPU backend (FastAPI contract) + parameterized Modal deploy
- [x] Agent + MCP over one tool registry
- [x] TRELLIS-2 inference — image-to-3D validated on GPU (real textured GLBs)
- [x] FBX export + rig / retopo / normal-bake (headless Blender engine)
- [x] Colliders (VHACD/convex) · LOD chains · seed variations
- [x] Material + texture + Hunyuan3D-2.1/Hi3DGen shape runtimes — validated on Modal A10G
- [ ] AWS + GCP first-class backend deploy
- [~] OpenX Clay managed service — later

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licensed.

Built by [OpenX-Inc](https://github.com/OpenX-Inc). 🏺

### RunPod Serverless

The queue accepts the same `image_b64` or `prompt` jobs and writes the same
`glb_url` response to R2 when object storage is configured.

On the TRELLIS.2 worker, send `views_b64` to generate one mesh from two or three
views of the same object. The object accepts `front` and at least one of `side`
or `back`. For example, `{"input":{"views_b64":{"front":"<base64>","side":"<base64>"}}}`.
Use PNG, JPEG or WebP and keep the decoded inputs within 7 MiB in total. The
samplers alternate the reference conditions on one latent trajectory. Set
`pbr_bake: true` to request the existing R2 handoff to the CPU baking worker.

- Image generation uses the legacy model by default. Set
  `CLAY_IMAGE_BACKEND=sprint3d` on the CUDA 12.8 image to enable TRELLIS.2
  for image jobs and keep TRELLIS text generation in its original runtime.
- The TRELLIS.2 worker runs with low VRAM enabled and uses Sprint3D's GPU
  mesh path. It preserves the request's triangle target and defaults to a
  1024-pixel texture atlas (`CLAY_TRELLIS2_TEXSIZE`).
- For TRELLIS.2, configure a Hugging Face token with access to
  `facebook/dinov3-vitl16-pretrain-lvd1689m`, or specify an authorized local
  checkpoint with `CLAY_DINOV3_PATH`. Model weights load on the first request.
  RunPod's cached TRELLIS.2-4B snapshot is used when its pinned revision is
  already mounted. `CLAY_TRELLIS2_WEIGHTS` can point to the pinned local
  snapshot instead.
- TRELLIS.2 responses include model-load time, image-to-GLB time, peak
  allocated and reserved CUDA memory, and R2 upload time for URL output.
  RunPod reports queue delay separately.

#### Model residency benchmark

For TRELLIS.2 image jobs, set `keep_models_on_gpu` to `true` to leave the model
weights on a GPU with at least 44 GiB of device memory. Set `false` to use the
low-VRAM path. Requests without this option use the worker default, which can
be enabled with `CLAY_TRELLIS2_KEEP_MODELS_ON_GPU=1`. If the device is below the
memory threshold or the weight transfer runs out of memory, the request uses
the low-VRAM path. The worker can still scale to zero normally.

Compare `output.metrics.model_residency`, `model_cache_hit`,
`model_process_boot_id`, `inference_stages_s`, peak memory, and RunPod execution
time. The first residency request includes a weight transfer. Subsequent
requests in the same mode reuse that placement until the process stops or the
mode changes.

#### Per-request bake source budget

TRELLIS.2 image jobs with `pbr_bake: true` accept an optional integer
`bake_source_tris` from 1,000 to 16,777,216. Omit it to bake from the full source.
With a budget, the worker simplifies a separate bake mesh after material
projection, up to the requested triangle count. `target_tris` continues to
control the delivery mesh. For example:

```json
{"input":{"image_b64":"<base64>","seed":42,"target_tris":20000,"pbr_bake":true,"bake_source_tris":200000}}
```

`output.metrics.bake_source` records `target_tris`, `source_tris`, `triangles`,
`size_bytes`, and `simplify_s`. If the original already fits the budget, it is
used as-is. The CPU worker reads `high.glb` and follows the same bake handoff.

#### Game Ready source capture

Send `game_ready: "auto"`, `"closed"`, or `"open"` with `pbr_bake: true`
on a TRELLIS.2 image request. Use `closed` for an expected closed surface and
`open` for an asset with intentional boundaries. `auto` sends open boundaries
for review.

The worker records geometry checks on the source, rebuilt, decimated, and
repaired meshes. It removes duplicate and degenerate faces, unifies winding,
and tries bounded hole repairs for closed assets before laying out UVs.
Game Ready defaults to a 2048-pixel atlas. Reprojection uses nearby,
similarly oriented source triangles and verifies sparse material support.
Remaining unsupported texels require review. The
`game_ready` result identifies the private R2 objects under
`clay/bake-inputs/<asset_id>/`:

- The original projection surface is stored as `high.glb`, or as
  `projection-source.glb` when `high.glb` is the smaller CPU bake mesh.
- `material-v1.npz` holds the original sparse voxel coordinates, PBR values,
  voxel size, grid bounds, and channel slices. Load it with
  `clay.material_source.MaterialSource.load()`.
- `quality-v1.json` records the stage metrics, findings, and disposition.

The material grid uses TRELLIS.2's native XYZ axes. For a position `(x, y, z)`
read from the projection surface, use `(x, -z, y)` in the voxel frame, then subtract the
lower grid bound and divide by voxel size. Jobs that reach the quality gate
retain these sources when flagged for review, and only a passed job returns
the CPU bake handoff. The gate checks topology and UV data. Engine-level
visual checks and performance budgets are a separate acceptance step.
