"""Registration: place a newer commit in the older commit's frame (build order step 2).

Both commits' grey frames (`match/`) go into one COLMAP database, one camera per commit.
Pairs are sequential inside each commit plus a grid of cross pairs between them; the global
mapper solves them together. The joint model then holds cameras of both commits in one frame,
and two similarity fits (joint -> older, joint -> newer) give the similarity newer -> older:

    T_older<-newer = T_older<-joint . (T_newer<-joint)^-1

The fit residuals of the camera centres say how well the two commits line up. Everything
except `register_commits` is pure; COLMAP comes in as a ColmapTool, so tests use fakes.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.colmap_io import read_model
from pipeline.colmap_run import model_counts
from pipeline.errors import ColmapFormatError
from pipeline.scene import camera_centres, quat_to_rotation, scene_extent
from pipeline.settings import CameraSettings, RegisterSettings
from pipeline.tools import ColmapTool

OLDER, NEWER = "a", "b"  # folder prefixes of the two commits inside the joint image folder
# Numerical guard, not a tuned gate: second over first singular value of the cross-covariance
# at or below this (spread off the main line under 0.1 % of the spread along it) is one line.
COLLINEAR_SHARE = 1e-6


@dataclass(frozen=True)
class Sim3:
    scale: float
    rotation: np.ndarray  # (3, 3)
    translation: np.ndarray  # (3,)

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(x, dtype=np.float64) @ self.rotation.T + self.translation

    def inverse(self) -> Sim3:
        r = self.rotation.T
        return Sim3(1.0 / self.scale, r, -(r @ self.translation) / self.scale)

    def compose(self, other: Sim3) -> Sim3:
        """self . other: apply `other` first."""
        return Sim3(
            self.scale * other.scale,
            self.rotation @ other.rotation,
            self.scale * self.rotation @ other.translation + self.translation,
        )

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.scale * self.rotation
        m[:3, 3] = self.translation
        return m

    @staticmethod
    def from_matrix(m: np.ndarray) -> Sim3:
        m = np.asarray(m, dtype=np.float64)
        scale = float(np.cbrt(np.linalg.det(m[:3, :3])))
        return Sim3(scale, m[:3, :3] / scale, m[:3, 3].copy())


def umeyama(src: np.ndarray, dst: np.ndarray) -> Sim3:
    """The similarity minimising sum |dst - (s R src + t)|^2 (Umeyama 1991). Needs >= 3 points
    that are not all on one line."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError("umeyama needs two (N, 3) arrays with N >= 3")
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rot = u @ sign @ vt
    var_s = (xs**2).sum() / len(src)
    if var_s <= 0:
        raise ValueError("umeyama needs points that are not all the same")
    if not d[1] > COLLINEAR_SHARE * d[0]:
        # rank(cov) < 2: the turn about the line is not determined (Umeyama 1991, rank >= m - 1)
        raise ValueError("umeyama needs points that are not all on one line")
    scale = float(np.trace(np.diag(d) @ sign) / var_s)
    return Sim3(scale, rot, mu_d - scale * rot @ mu_s)


def robust_umeyama(src: np.ndarray, dst: np.ndarray, floor: float = 0.0, rounds: int = 12) -> tuple[Sim3, np.ndarray]:
    """Umeyama with outlier trimming: a few rounds on the best half, then rounds that keep the
    points within max(3x the median residual, `floor`) (at least 3 points). Returns the fit and the inlier mask.
    A camera solve can misplace a run of images; those must not drag the fit (found on test2-b)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    t = umeyama(src, dst)
    keep = np.ones(len(src), dtype=bool)
    for i in range(rounds):
        r = np.linalg.norm(t.apply(src) - dst, axis=1)
        if i < rounds // 2:
            new_keep = r <= np.percentile(r, 50)
        else:
            new_keep = r <= max(3.0 * float(np.median(r[keep])), floor, 1e-12)
        if new_keep.sum() < 3:
            break
        try:
            t_kept = umeyama(src[new_keep], dst[new_keep])
        except ValueError:  # the trimmed points lie on one line: keep the last fit
            break
        keep, t = new_keep, t_kept
    r = np.linalg.norm(t.apply(src) - dst, axis=1)
    keep = r <= max(3.0 * float(np.median(r[keep])), floor, 1e-12)
    return t, keep


def model_centres(folder: Path) -> dict[str, np.ndarray]:
    """Image name -> camera centre of the COLMAP model in `folder`."""
    model = read_model(folder)
    im = model.images
    w2c = np.tile(np.eye(4), (len(im.ids), 1, 1))
    if len(im.ids):
        w2c[:, :3, :3] = quat_to_rotation(im.qvec)
        w2c[:, :3, 3] = im.tvec
    centres = camera_centres(w2c)
    return {name: centres[i] for i, name in enumerate(im.names)}


def pairs(older: list[str], newer: list[str], s: RegisterSettings) -> list[tuple[str, str]]:
    """Sequential pairs inside each commit and an evenly spread grid of cross pairs. Pure."""
    out: list[tuple[str, str]] = []
    for prefix, names in ((OLDER, older), (NEWER, newer)):
        for i in range(len(names)):
            for j in range(i + 1, min(i + 1 + s.within_overlap, len(names))):
                out.append((f"{prefix}/{names[i]}", f"{prefix}/{names[j]}"))

    def spread(names: list[str]) -> list[str]:
        if len(names) <= s.cross_per_side:
            return list(names)
        idx = np.linspace(0, len(names) - 1, s.cross_per_side).round().astype(int)
        return [names[i] for i in sorted(set(idx.tolist()))]

    for a in spread(older):
        for b in spread(newer):
            out.append((f"{OLDER}/{a}", f"{NEWER}/{b}"))
    return out


def split_joint(centres: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Joint model centres split by commit, with the prefix taken off the names."""
    older, newer = {}, {}
    for name, c in centres.items():
        prefix, _, rest = name.partition("/")
        if prefix == OLDER:
            older[rest] = c
        elif prefix == NEWER:
            newer[rest] = c
    return older, newer


def _fit(joint: dict[str, np.ndarray], own: dict[str, np.ndarray], floor: float) -> tuple[Sim3, np.ndarray, list[str]]:
    """Robust joint -> own fit; residuals of the inliers only, and the outlier names."""
    names = sorted(set(joint) & set(own))
    src = np.array([joint[n] for n in names]).reshape(-1, 3)
    dst = np.array([own[n] for n in names]).reshape(-1, 3)
    t, keep = robust_umeyama(src, dst, floor)
    res = np.linalg.norm(t.apply(src) - dst, axis=1)
    return t, res[keep], [n for n, k in zip(names, keep, strict=True) if not k]


def solve_registration(
    joint: dict[str, np.ndarray],
    older_own: dict[str, np.ndarray],
    newer_own: dict[str, np.ndarray],
    s: RegisterSettings,
) -> dict:
    """The newer -> older similarity and the gate of "lines up well enough". Pure."""
    j_old, j_new = split_joint(joint)
    out: dict = {
        "ok": False,
        "reason": None,
        "older_images": len(older_own),
        "newer_images": len(newer_own),
        "joint_older": len(set(j_old) & set(older_own)),
        "joint_newer": len(set(j_new) & set(newer_own)),
        "matrix": None,
        "scale": None,
        "rms_older_share": None,
        "rms_newer_share": None,
    }
    if out["joint_older"] < s.min_images_each or out["joint_newer"] < s.min_images_each:
        out["reason"] = (
            f"the joint solve placed {out['joint_older']} older and {out['joint_newer']} newer images "
            f"together; at least {s.min_images_each} of each are needed"
        )
        return out
    centres = np.array(list(older_own.values()))
    older_w2c = np.tile(np.eye(4), (len(centres), 1, 1))
    older_w2c[:, :3, 3] = -centres  # identity rotation: camera_centres(w2c) == centres
    extent = scene_extent(older_w2c, 5.0, 1.0)
    if not extent > 0:
        out["reason"] = "the older commit's cameras do not move apart"
        return out

    try:
        t_old, res_old, out_old = _fit(j_old, older_own, s.outlier_share * extent)
        t_new0, _, _ = _fit(j_new, newer_own, 0.0)
        # the newer floor in newer units: older extent share divided by the newer -> older scale
        t_new, res_new, out_new = _fit(j_new, newer_own, s.outlier_share * extent * t_new0.scale / t_old.scale)
    except ValueError as exc:
        out["reason"] = (
            f"the camera paths cannot be lined up ({exc}); "
            "film a path that also moves sideways or up and down, not one straight line"
        )
        return out
    out["older_outliers"], out["newer_outliers"] = out_old, out_new
    inlier_share = min(len(res_old) / out["joint_older"], len(res_new) / out["joint_newer"])
    out["inlier_share"] = inlier_share
    newer_to_older = t_old.compose(t_new.inverse())
    out["matrix"] = newer_to_older.matrix().tolist()
    out["joint_to_older"] = t_old.matrix().tolist()
    out["scale"] = newer_to_older.scale
    out["rms_older_share"] = float(np.sqrt((res_old**2).mean()) / extent)
    # newer residuals measured in the older frame's units
    out["rms_newer_share"] = float(np.sqrt((res_new**2).mean()) * newer_to_older.scale / extent)
    share = len(res_new) / max(1, len(newer_own))
    if inlier_share < s.min_inlier_share:
        out["reason"] = (
            f"only {inlier_share:.0%} of a commit's cameras agree with the joint solve; "
            f"{s.min_inlier_share:.0%} are needed"
        )
    elif share < s.min_newer_share:
        out["reason"] = (
            f"only {share:.0%} of the newer commit's images were placed with the older commit; "
            f"{s.min_newer_share:.0%} are needed (film more of what stayed the same)"
        )
    elif max(out["rms_older_share"], out["rms_newer_share"]) > s.max_rms_share:
        out["reason"] = (
            f"the camera paths fit with an error of {max(out['rms_older_share'], out['rms_newer_share']):.1%} "
            f"of the scene size; at most {s.max_rms_share:.0%} is allowed"
        )
    else:
        out["ok"] = True
    return out


def register_commits(
    work: Path,
    older_match: Path,
    older_solved: Path,
    newer_match: Path,
    newer_solved: Path,
    colmap: ColmapTool,
    cs: CameraSettings,
    s: RegisterSettings,
) -> dict:
    """Run the joint COLMAP solve in `work` (emptied first) and return the registration dict
    with `commands`, `models` and `mapper_used` added."""
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    images, logs, sparse = work / "images", work / "logs", work / "sparse"
    for d in (images / OLDER, images / NEWER, logs, sparse):
        d.mkdir(parents=True)
    older_own, newer_own = model_centres(older_solved), model_centres(newer_solved)
    # Every newer frame goes in, not only those the newer commit's own solve kept: the joint
    # solve can place more of them (the newer commit is then trained on the joint poses, place.py).
    newer_all = sorted(p.name for p in Path(newer_match).iterdir() if p.is_file()) or sorted(newer_own)
    for prefix, src, names in ((OLDER, older_match, sorted(older_own)), (NEWER, newer_match, newer_all)):
        for name in names:
            shutil.copy2(Path(src) / name, images / prefix / name)
    pair_list = pairs(sorted(older_own), newer_all, s)
    (work / "pairs.txt").write_text("".join(f"{a} {b}\n" for a, b in pair_list))

    db = str((work / "database.db").absolute())
    commands: list[dict] = []

    def run(name: str, options: list[tuple[str, str]], log: str | None = None) -> int:
        result = colmap.run(name, options, timeout_s=s.tool_timeout_s, log_path=logs / f"{log or name}.log")
        commands.append({"command": name, "exit_code": result.exit_code, "seconds": result.seconds})
        if result.timed_out:
            raise RuntimeError(f"{name} ran past the {s.tool_timeout_s:g} s limit")
        return result.exit_code

    found = colmap.version()
    if found != cs.colmap_version:
        raise RuntimeError(f"registration needs COLMAP {cs.colmap_version}, found {found}")
    steps = [
        (
            "feature_extractor",
            [
                ("database_path", db),
                ("image_path", str(images.absolute())),
                ("ImageReader.single_camera_per_folder", "1"),
                ("ImageReader.camera_model", cs.camera_model),
                ("FeatureExtraction.use_gpu", "0"),
            ],
        ),
        (
            "matches_importer",
            [
                ("database_path", db),
                ("match_list_path", str((work / "pairs.txt").absolute())),
                ("match_type", "pairs"),
                ("FeatureMatching.use_gpu", "0"),
            ],
        ),
    ]
    for name, options in steps:
        if run(name, options) != 0:
            raise RuntimeError(f"{name} failed during registration")

    mapper_opts = [("database_path", db), ("image_path", str(images.absolute()))]
    for sub in ("global", "incremental"):
        (sparse / sub).mkdir()  # COLMAP refuses an output_path that is not an existing folder

    def incremental() -> tuple[int, int] | None:
        run("mapper", [*mapper_opts, ("output_path", str((sparse / "incremental").absolute()))])
        return _best_joint(sparse / "incremental")

    def global_() -> tuple[int, int] | None:
        if run("view_graph_calibrator", [("database_path", db)]) != 0:
            return None
        run("global_mapper", [*mapper_opts, ("output_path", str((sparse / "global").absolute()))])
        return _best_joint(sparse / "global")

    order = [("mapper", incremental), ("global_mapper", global_)]
    if s.joint_mapper == "global_mapper":
        order.reverse()
    best: tuple[int, int] | None = None
    mapper_used = order[0][0]
    for name, attempt in order:
        mapper_used, best = name, attempt()
        if best is not None and best[1] >= s.min_images_each:
            break
    if best is None:
        out = solve_registration({}, older_own, newer_own, s)
    else:
        folder = sparse / ("global" if mapper_used == "global_mapper" else "incremental") / str(best[0])
        out = solve_registration(model_centres(folder), older_own, newer_own, s)
        out["model"] = best[0]
        out["model_folder"] = folder.relative_to(sparse).as_posix()
    out.update(commands=commands, mapper_used=mapper_used, pairs=len(pair_list))
    return out


def _best_joint(folder: Path) -> tuple[int, int] | None:
    """(index, min(older, newer) images) of the model holding the most of both commits."""
    best: tuple[int, int, int] | None = None
    for index, _ in model_counts(folder):
        try:
            names = list(model_centres(folder / str(index)))
        except ColmapFormatError:  # unreadable, as model_counts treats it: a model with no image
            continue
        n_old = sum(n.startswith(f"{OLDER}/") for n in names)
        n_new = sum(n.startswith(f"{NEWER}/") for n in names)
        key = (min(n_old, n_new), n_new, -index)
        if best is None or key > best:
            best = key
    return None if best is None else (-best[2], best[0])
