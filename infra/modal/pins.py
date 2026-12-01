"""Every pinned version, digest and hash of the Modal training image (Requirements 10.2, 10.3, 10.7, 10.8).

Plain data: this module imports nothing but `typing`, so CPU tests read it without Modal.
Values were looked up on 2026-11-19 from the public sources named next to each one. The
first approved image build must still confirm the items listed in design.md, Risks 15.
"""

from typing import Final

APP_NAME: Final = "revenant-recon"
VOLUME_NAME: Final = "revenant-recon-runs"
VOLUME_MOUNT: Final = "/vol"
PYTHON: Final = "3.11"

BASE_IMAGE: Final = "nvidia/cuda:12.4.1-devel-ubuntu22.04"
# Manifest list digest of the tag from the Docker Hub API
# (https://hub.docker.com/v2/repositories/nvidia/cuda/tags/12.4.1-devel-ubuntu22.04,
# media type manifest.list.v2, last updated 2024-04-24), looked up 2026-11-19.
# The first approved build must confirm that Modal's from_registry accepts `tag@digest`.
BASE_IMAGE_DIGEST: Final = "sha256:da6791294b0b04d7e65d87b7451d6f2390b4d36225ab0701ee7dfec5769829f5"

# snapshot.ubuntu.com timestamp. Looked up 2026-11-19: dists/jammy/Release exists at
# https://snapshot.ubuntu.com/ubuntu/20261118T000000Z/dists/jammy/Release, and its
# main/binary-amd64/Packages.gz (sha256 712ee19b...c89c69, matching the Release file) lists
# build-essential 12.9ubuntu3. The first approved build must confirm apt can reach it over https.
APT_SNAPSHOT: Final = "20261118T000000Z"
# jammy release pocket, https://packages.ubuntu.com/jammy/build-essential, looked up 2026-11-19.
# Needed because Modal's added Python is built with clang and the base image is assumed to lack
# gcc; the first approved build must confirm that (otherwise this can be dropped).
APT_PACKAGES: Final = ("build-essential=12.9ubuntu3",)

# Camera image: COLMAP built from source on Ubuntu 24.04 (CPU only, no -march=native), the recipe
# Voxelis-Kiroween uses. The conda-forge 4.2.1 build failed its version check on some Modal CPU
# workers on 2026-12-01 (kiosync batch); this source build ran on every camera job of that batch.
CAMERAS_BASE_IMAGE: Final = "ubuntu:24.04"
COLMAP_TAG: Final = "4.2.1"
COLMAP_COMMIT_PREFIX: Final = "bd1fcf6"  # `colmap -h`: "COLMAP 4.2.1 (Commit bd1fcf6 on 2026-09-29 ...)"
CAMERAS_APT_PACKAGES: Final = (
    "ffmpeg",
    "build-essential",
    "git",
    "pkg-config",
    "cmake",
    "ninja-build",
    "libboost-program-options-dev",
    "libboost-graph-dev",
    "libboost-system-dev",
    "libeigen3-dev",
    "libopenimageio-dev",
    "openimageio-tools",
    "libmetis-dev",
    "libgoogle-glog-dev",
    "libgtest-dev",
    "libgmock-dev",
    "libsqlite3-dev",
    "libglew-dev",
    "libceres-dev",
    "libsuitesparse-dev",
    "libcurl4-openssl-dev",
    "libssl-dev",
    "libopenblas-openmp-dev",
)
COLMAP_CMAKE_FLAGS: Final = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCUDA_ENABLED=OFF",
    "-DOPENGL_ENABLED=OFF",
    "-DGUI_ENABLED=OFF",
    "-DCGAL_ENABLED=OFF",
    "-DLSD_ENABLED=OFF",
    "-DONNX_ENABLED=OFF",
    "-DDOWNLOAD_ENABLED=OFF",
    "-DBLA_VENDOR=OpenBLAS",
)

TRAIN_REQUIREMENTS: Final = "infra/modal/requirements-train.txt"  # uv pip compile --generate-hashes
TORCH_VERSION: Final = "2.6.0+cu124"
TORCH_INDEX: Final = "https://download.pytorch.org/whl/cu124"

GSPLAT_VERSION: Final = "1.5.3"
# sha256 of gsplat-1.5.3.tar.gz from the PyPI JSON API (https://pypi.org/pypi/gsplat/1.5.3/json,
# uploaded 2025-07-04), looked up 2026-11-19. pip re-checks it with --require-hashes.
GSPLAT_SDIST_SHA256: Final = "343f080c470e891ba3c697c03bdf0952cb982d1d535fdc24adb23c2cb4fba906"

# A100 (8.0), A10/A40 (8.6), L4/L40S (8.9), H100 (9.0); Requirement 10.3.
CUDA_ARCHS: Final = ("8.0", "8.6", "8.9", "9.0")
BUILD_ENV: Final = {
    "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0",
    "MAX_JOBS": "8",
    "CC": "gcc",  # Modal's added Python is built with clang
    "CXX": "g++",
    "LDSHARED": "gcc -pthread -shared",
    "LDCXXSHARED": "g++ -pthread -shared",
}

# The clean image's SOG viewing copy (T19, pipeline/splat_view.py): Node.js and PlayCanvas's
# splat-transform, both as omnisplat's clean image pins them. Node's sha256 is the
# node-v24.21.0-linux-x64.tar.xz line of https://nodejs.org/dist/v24.21.0/SHASUMS256.txt, looked
# up 2026-12-01. splat-transform and its 7 dependencies come from SPLAT_TRANSFORM_DIR's
# package-lock.json (npm ci, integrity-checked; --ignore-scripts skips webgpu's native install,
# which `--gpu cpu` never uses). Not built on Modal yet.
NODE_VERSION: Final = "24.21.0"
NODE_SHA256: Final = "fd8e59d5a511510f6a298afb548f18c7d2b1be404d8b4a27d94fbe49f56cb2d6"
SPLAT_TRANSFORM_VERSION: Final = "3.8.0"  # = pipeline.splat_view.SPLAT_TRANSFORM_VERSION
SPLAT_TRANSFORM_DIR: Final = "infra/modal/splat-transform"  # package.json and package-lock.json
