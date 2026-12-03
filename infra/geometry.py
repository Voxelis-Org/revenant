"""Depth and wall priors shared by CUDA and Modal runs."""

import time
from pathlib import Path

MODEL = "https://codeload.github.com/microsoft/MoGe/tar.gz/74fbce054ebed49800de42d0ad0e83495065719a"
UTILS = "https://codeload.github.com/EasternJournalist/utils3d-moge/tar.gz/62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
CHECKPOINT = (
    "https://huggingface.co/Ruicheng/moge-2-vitb-normal/resolve/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368/model.pt"
)
CHECKPOINT_SHA256 = "16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6"


def depth_for_scene(root: Path, weights: Path) -> dict:
    import dataclasses
    import math

    import numpy as np
    import torch
    from moge.model.v2 import MoGeModel

    from pipeline.colmap_io import read_model
    from pipeline.priors import fit_depth, image_rgb, observed_depths, resized_intrinsics, write_priors
    from pipeline.scene import scene_from_model
    from pipeline.settings import DepthSettings

    scene_dir = root / "scene"
    sparse = read_model(scene_dir / "sparse" / "0")
    scene = scene_from_model(scene_dir, sparse)
    cfg = DepthSettings()
    start = time.monotonic()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    network = MoGeModel(**checkpoint["model_config"])
    network.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    network.eval().to("cuda")
    print(f"depth: checking {len(scene.names)} solved frames", flush=True)
    priors = {}
    attempted = 0
    # Visit frames at intervals first so partial runs cover the length of the capture.
    indices = sorted(range(len(scene.names)), key=scene.names.__getitem__)
    for i in [index for offset in range(4) for index in indices[offset::4]]:
        if time.monotonic() - start >= cfg.budget_s:
            break
        rgb = image_rgb(scene.image_paths[i], cfg.max_edge)
        k = resized_intrinsics(scene.K[i], scene.sizes[i], rgb.shape[:2])
        observed = observed_depths(sparse, scene, i, k, rgb.shape[:2])
        attempted += 1
        if len(observed[0]) < cfg.min_points:
            continue
        fov = math.degrees(2 * math.atan(rgb.shape[1] / (2 * k[0, 0])))
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).to(device="cuda", dtype=torch.float32) / 255
        out = network.infer(image, fov_x=fov, resolution_level=cfg.model_detail, force_projection=False)
        depth, normal, mask = (out[key].cpu().numpy() for key in ("depth", "normal", "mask"))
        prior = fit_depth(depth, mask.astype(bool), normal, observed, cfg)
        if prior is not None and np.any(prior.depth > 0):
            priors[i] = prior
    if priors:
        write_priors(root / "geometry" / "depth.npz", priors)
    print(f"depth: fitted {len(priors)} of {attempted} checked frames", flush=True)
    return {
        "model": "MoGe-2 ViT-B Normal",
        "settings": dataclasses.asdict(cfg),
        "frames": len(scene.names),
        "attempted_frames": attempted,
        "fitted_frames": len(priors),
        "seconds": round(time.monotonic() - start, 2),
    }


def walls_for_scene(root: Path) -> dict:
    """The patch search of pipeline/walls.py, then the cross-frame stages of
    pipeline/walls_crossframe.py. Writes geometry/walls.npz when any frame changed."""
    import dataclasses

    from pipeline.colmap_io import read_model
    from pipeline.priors import DepthPrior, observed_depths, read_priors, resized_intrinsics, write_priors
    from pipeline.scene import scene_from_model
    from pipeline.settings import WallSettings
    from pipeline.walls import refine_walls
    from pipeline.walls_crossframe import Frame, cross_frame

    model = read_model(root / "scene" / "sparse" / "0")
    scene = scene_from_model(root / "scene", model)
    priors = read_priors(root / "geometry" / "depth.npz", len(scene.names))
    start = time.monotonic()
    cfg = WallSettings()
    refined, report = refine_walls(scene, priors, cfg)
    result = {i: DepthPrior(p.depth) for i, p in refined.items()}
    report["changed_frames"] = report["refined_frames"]
    if cfg.cross_frame:
        order = {i: n for n, i in enumerate(sorted(range(len(scene.names)), key=scene.names.__getitem__))}
        frames = {}
        for i, prior in priors.items():
            k = resized_intrinsics(scene.K[i], scene.sizes[i], prior.depth.shape)
            points = observed_depths(model, scene, i, k, prior.depth.shape)
            frames[i] = Frame(prior, k, scene.world_to_cam[i], order[i], points)
        trusted = [i for i in priors if refined[i] is not priors[i]]
        result, cross = cross_frame(frames, {i: p.depth for i, p in refined.items()}, trusted, cfg)
        report["cross_frame"] = cross
        report["changed_frames"] = cross["changed_frames"]
    if report["changed_frames"]:
        write_priors(root / "geometry" / "walls.npz", result)
    print(
        f"walls: accepted {report['refined_patches']} patches across {report['refined_frames']} frames;"
        f" {report['changed_frames']} frames changed after the cross-frame stages",
        flush=True,
    )
    return {**report, "settings": dataclasses.asdict(cfg), "seconds": round(time.monotonic() - start, 2)}
