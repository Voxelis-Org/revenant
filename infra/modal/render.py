"""gsplat depth renders of a splat for the diff (pipeline/diff.py takes this as its renderer).

torch and gsplat are imported inside the function, so this module imports on a Mac without
them. Rendering runs wherever CUDA is available.
"""

from __future__ import annotations

import numpy as np

from pipeline.splat_ply import GaussianArrays


def gsplat_renderer(g: GaussianArrays, near_plane: float = 0.01):
    """A Render for pipeline.diff: (w2c, K, width, height) -> (rgb, depth, alpha) as numpy, with
    gsplat's "RGB+ED" mode (expected depth: accumulated depth over accumulated opacity)."""
    import setuptools  # noqa: F401  (see below)
    import torch
    from gsplat import rasterization

    # gsplat 1.5.3's CUDA backend imports `packaging`, which the image has only as setuptools'
    # vendored copy; setuptools >= 71 puts that copy on sys.path when imported. Training imports
    # setuptools on the way (torch.utils.cpp_extension); a bare render did not (diff_step failed
    # with "No module named 'packaging'", 2026-11-21).
    if not torch.cuda.is_available():
        raise RuntimeError("the diff renders need a CUDA GPU")
    device = torch.device("cuda")
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)  # noqa: E731
    means = tensor(g.positions)
    quats = tensor(g.rotations)
    scales = torch.exp(tensor(g.scales))
    opacities = torch.sigmoid(tensor(g.opacity))
    sh = torch.cat([tensor(g.f_dc)[:, None, :], tensor(np.transpose(g.f_rest, (0, 2, 1)))], dim=1)

    def render(w2c: np.ndarray, k: np.ndarray, width: int, height: int):
        if len(g.positions) == 0:
            return np.zeros((height, width, 3)), np.zeros((height, width)), np.zeros((height, width))
        with torch.no_grad():
            out, alphas, _ = rasterization(
                means, quats, scales, opacities, sh,
                tensor(w2c)[None], tensor(k)[None], int(width), int(height),
                near_plane=near_plane, sh_degree=g.sh_degree, render_mode="RGB+ED", packed=True,
            )  # fmt: skip
        image = out[0]
        return (
            image[..., :3].clamp(0, 1).cpu().numpy(),
            image[..., 3].cpu().numpy(),
            alphas[0, ..., 0].cpu().numpy(),
        )

    return render
