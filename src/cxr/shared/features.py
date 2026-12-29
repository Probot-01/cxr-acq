"""From a film to its zone features with a frozen image encoder (T2.B2, S3).

One feature per zone: [mean of the patch vectors, weighted by the share of each patch that the zone covers; CLS].

Everything that changes a number in C08 is in this file, plus ``decode_rle``. The SHA-256 of both is the version of our
code in the header of C08, so nothing else of ours may be imported here. After the real run this file stays as it is
until the test films are added at G-P4 (KNOWN_ISSUES.md, section T2.B2).

torch and transformers are imported only where they are needed. Messages hold no ids and no paths of films.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from cxr.shared.zones import decode_rle

IMAGE_REASONS = ("missing", "unreadable", "more_than_8_bits", "wrong_size")
ENCODER_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
CUBLAS = ":4096:8"                                         # PyTorch needs this value for repeatable products on a GPU
PNG_START = b"\x89PNG\r\n\x1a\n"
JPG_SIZE_MARKERS = {*range(0xC0, 0xD0)} - {0xC4, 0xC8, 0xCC}                         # they hold the bits and the size
JPG_WITHOUT_LENGTH = {0x01, *range(0xD0, 0xD9)}

Sha256 = Annotated[str, StringConstraints(pattern="^[0-9a-f]{64}$")]


# ---------------------------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------------------------

class ProcessorSettings(BaseModel):
    """The settings of preprocessor_config.json, repeated in our config (R4)."""

    model_config = ConfigDict(extra="forbid")
    do_convert_rgb: bool
    do_resize: bool
    size: dict[str, int]
    resample: int                                          # number of the Pillow filter; 3 is bicubic
    do_center_crop: bool
    crop_size: dict[str, int]
    do_rescale: bool
    rescale_factor: float
    do_normalize: bool
    image_mean: list[float]
    image_std: list[float]


class EncoderSpec(BaseModel):
    """The part ``encoder`` of the config: which files, which processing, which calculation."""

    model_config = ConfigDict(extra="forbid")
    id: str
    revision: str = Field(pattern="^[0-9a-f]{40}$")        # a full commit hash, never "main"
    folder: Path
    sha256: dict[Literal["config.json", "preprocessor_config.json", "model.safetensors"], Sha256] = Field(min_length=3)
    processor: ProcessorSettings
    backend: Literal["pil", "torchvision"]
    input_size: int = Field(gt=0)                          # pixels
    patch_size: int = Field(gt=0)                          # pixels
    dim: int = Field(gt=0)                                 # values per token
    attention: Literal["sdpa", "eager"]
    dtype: Literal["float32"]
    device: Literal["cuda", "cpu"]
    batch_size: int = Field(gt=0)

    @model_validator(mode="after")
    def _sizes_fit(self) -> EncoderSpec:
        n = self.input_size
        if n % self.patch_size:
            raise ValueError("input_size is not a whole number of patches")
        if self.processor.size != {"shortest_edge": n} or self.processor.crop_size != {"height": n, "width": n}:
            raise ValueError("size and crop_size of the processor must equal input_size")
        return self


# ---------------------------------------------------------------------------------------------
# reader (R5)
# ---------------------------------------------------------------------------------------------

class ImageProblem(ValueError):
    """An image that cannot be used. ``reason`` is one of IMAGE_REASONS. The message holds no id and no path."""

    def __init__(self, reason: str):
        super().__init__(f"image cannot be used: {reason}")
        self.reason = reason


def _jpg_bits(file) -> int | None:
    """Bits per channel from the header of an open JPG file, or None if the header has no size."""
    file.seek(2)
    while file.read(1) == b"\xff":
        marker = file.read(1)
        while marker == b"\xff":                           # fill bytes
            marker = file.read(1)
        if not marker or marker[0] in (0xD9, 0xDA):        # end of the image, or start of the pixels
            return None
        if marker[0] in JPG_WITHOUT_LENGTH:
            continue
        length = int.from_bytes(file.read(2), "big")
        if marker[0] in JPG_SIZE_MARKERS:
            bits = file.read(1)
            return bits[0] if bits else None
        if length < 2:
            return None
        file.seek(length - 2, 1)
    return None


def bit_depth(path: str | Path) -> int:
    """Bits per colour channel, from the header of a PNG or JPG file.

    Not from Pillow's image mode: Pillow reads 16-bit colour PNGs as 8 bits without a word.
    Raises ImageProblem ("missing" or "unreadable").
    """
    bits, reason = None, "unreadable"
    try:
        with open(path, "rb") as file:
            head = file.read(26)
            if head.startswith(PNG_START) and head[12:16] == b"IHDR" and len(head) > 24:
                bits = head[24]
            elif head.startswith(b"\xff\xd8\xff"):
                bits = _jpg_bits(file)
    except FileNotFoundError:
        reason = "missing"
    except OSError:
        pass
    if bits is None:
        raise ImageProblem(reason)
    return bits


def read_grey(path: str | Path, rows: int, cols: int) -> np.ndarray:
    """An image as grey values 0 to 255, at full size. Nothing is clipped or scaled.

    Inputs: path (JPG or PNG); rows, cols (size in C01, pixels).
    Output: uint8 array (rows, cols), the same pixels as ``zone_checks._grey``.
    Raises ImageProblem with the first reason, in the order: missing, unreadable header, more than 8 bits, other size
    than in C01, pixels that cannot be decoded ("unreadable").
    """
    if bit_depth(path) > 8:
        raise ImageProblem("more_than_8_bits")
    reason = "unreadable"
    try:
        with Image.open(path, formats=("PNG", "JPEG")) as im:
            if im.size == (cols, rows):
                return np.asarray(im.convert("L"))
            reason = "wrong_size"
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        pass
    raise ImageProblem(reason)


# ---------------------------------------------------------------------------------------------
# geometry and mask weights (R6, R7)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Geometry:
    """Where the model's image lies on the film. ``new_rows``, ``new_cols``, ``top`` and ``left`` are pixels of the
    resized film. Rows and columns have their own scale, because the longer side is rounded down."""

    rows: int
    cols: int
    size: int
    patch: int
    new_rows: int
    new_cols: int
    top: int
    left: int

    @property
    def grid(self) -> int:
        """Patches in one direction."""
        return self.size // self.patch


def geometry(rows: int, cols: int, size: int, patch: int) -> Geometry:
    """The resize and crop of the processor: the shorter side becomes ``size``, then a square is cut from the centre.

    Inputs: rows, cols (film, pixels); size (side of the model's image, pixels); patch (side of a patch, pixels).
    """
    short = min(rows, cols)
    new_rows, new_cols = int(size * rows / short), int(size * cols / short)
    return Geometry(rows, cols, size, patch, new_rows, new_cols, (new_rows - size) // 2, (new_cols - size) // 2)


def _sum_per_patch(part: np.ndarray, first: int, edges: np.ndarray) -> np.ndarray:
    """Sums of the rows of ``part`` between neighbouring edges; a row that an edge cuts counts in part.

    Inputs: part (n, m), whose first row is row ``first`` of the film; edges (k + 1, rising, rows of the film).
    Output: (k, m).
    """
    n = len(part)
    total = np.zeros((n + 1, part.shape[1]))
    np.cumsum(part, axis=0, out=total[1:])
    at = np.clip(edges - first, 0, n)
    row = np.minimum(at.astype(np.int64), n - 1)
    return np.diff(total[row] + (at - row)[:, None] * (total[row + 1] - total[row]), axis=0)


def zone_weights(mask_rle: str, bbox, area_px: int, geo: Geometry) -> tuple[np.ndarray, float]:
    """The share of each patch that a zone covers, straight from the mask at full size.

    Inputs: mask_rle, bbox ([x0, y0, x1, y1], last pixel included) and area_px (pixels, above 0) of C07; geometry.
    Outputs: weights (grid, grid), float64, 0 to 1, first the row of the patch, then its column; the visible share of
    the zone, 0 to 1: the part of its area that the crop leaves.
    Raises ValueError if the box lies outside the film or the mask in the box does not have area_px pixels.
    """
    x0, y0, x1, y1 = (int(v) for v in bbox)
    if not (0 <= x0 <= x1 < geo.cols and 0 <= y0 <= y1 < geo.rows):
        raise ValueError("the box of a zone lies outside the film")
    part = decode_rle(mask_rle, (geo.rows, geo.cols))[y0:y1 + 1, x0:x1 + 1]
    if not area_px or np.count_nonzero(part) != area_px:
        raise ValueError("the mask in the box does not have area_px pixels")
    steps = geo.patch * np.arange(geo.grid + 1)
    high, wide = geo.rows / geo.new_rows, geo.cols / geo.new_cols                    # pixels of the film per new pixel
    per_row = _sum_per_patch(part, y0, (geo.top + steps) * geo.rows / geo.new_rows)
    area = _sum_per_patch(per_row.T, x0, (geo.left + steps) * geo.cols / geo.new_cols).T
    weights = np.clip(area / (geo.patch * high * geo.patch * wide), 0, 1)
    return weights, float(min(area.sum() / area_px, 1.0))


# ---------------------------------------------------------------------------------------------
# one film (runs in a worker process)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ZoneMask:
    """One zone of a film, as in C07."""

    zone: str
    area_px: int
    bbox: tuple[int, int, int, int]
    mask_rle: str


@dataclass(frozen=True)
class FilmJob:
    """What a worker needs for one film. Size in pixels, from C01."""

    path: Path
    rows: int
    cols: int
    zones: tuple[ZoneMask, ...]


@dataclass(frozen=True)
class Ready:
    """One film ready for the model."""

    pixels: np.ndarray | None                              # (3, size, size), float32, or None with a reason
    reason: str | None                                     # one of IMAGE_REASONS
    weights: np.ndarray                                    # (zones, patches), float32; zeros for a zone without a part
    visible: np.ndarray                                    # (zones,), 0 to 1; NaN for an empty zone


def blank_image(size: int) -> np.ndarray:
    """The black image that fills gaps in a batch. uint8, (size, size)."""
    return np.zeros((size, size), dtype=np.uint8)


def to_pixels(grey: np.ndarray, spec: EncoderSpec, processor) -> np.ndarray:
    """Resize, crop and normalise a grey image (uint8, any size) with the processor: (3, size, size), float32."""
    pixels = np.asarray(processor(images=Image.fromarray(grey), return_tensors="np")["pixel_values"])
    if pixels.shape != (1, 3, spec.input_size, spec.input_size) or pixels.dtype != np.float32:
        raise ValueError(f"the processor gave {pixels.shape}, {pixels.dtype}")
    return pixels[0]


def prepare(job: FilmJob, spec: EncoderSpec, processor) -> Ready:
    """Read one film and turn its masks into weights. A film that cannot be read still gives its weights."""
    geo = geometry(job.rows, job.cols, spec.input_size, spec.patch_size)
    weights = np.zeros((len(job.zones), geo.grid ** 2), dtype=np.float32)
    visible = np.full(len(job.zones), np.nan)
    for i, zone in enumerate(job.zones):
        if zone.area_px:
            share, visible[i] = zone_weights(zone.mask_rle, zone.bbox, zone.area_px, geo)
            weights[i] = share.reshape(-1)                 # row by row, as the model orders its patches
    try:
        grey = read_grey(job.path, job.rows, job.cols)
    except ImageProblem as problem:
        return Ready(None, problem.reason, weights, visible)
    return Ready(to_pixels(grey, spec, processor), None, weights, visible)


# ---------------------------------------------------------------------------------------------
# encoder (R1, R2, R4, R18)
# ---------------------------------------------------------------------------------------------

def load_processor(spec: EncoderSpec):
    """The model's own processor from the local folder. Raises ValueError if its backend or a setting is not the one in
    the config: transformers changes the backend with only a warning if a package is missing."""
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(spec.folder, backend=spec.backend, local_files_only=True,
                                                   trust_remote_code=False)
    if processor.backend != spec.backend:
        raise ValueError(f"backend: the processor uses {processor.backend}, the config says {spec.backend}")
    for name, want in spec.processor.model_dump().items():
        got: Any = getattr(processor, name, None)
        if got is not None and isinstance(want, (dict, list)):
            got = type(want)(got)
        if got != want:
            raise ValueError(f"{name}: the processor uses {got}, the config says {want}")
    return processor


def check_files(spec: EncoderSpec) -> None:
    """Compare the SHA-256 of the three encoder files with the config. Names the file that is missing or differs."""
    for name in ENCODER_FILES:
        path = spec.folder / name
        if not path.is_file():
            raise FileNotFoundError(f"encoder file {name} is missing")
        with open(path, "rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != spec.sha256[name]:
                raise ValueError(f"encoder file {name} does not have the SHA-256 of the config")


def load_encoder(spec: EncoderSpec):
    """The encoder in float32 on ``spec.device``, ready for use, from the local folder only.

    Raises ValueError if a file or a size differs from the config, and RuntimeError without a GPU if the config asks for
    one. There is no fallback to the CPU.
    """
    check_files(spec)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoModel

    if spec.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("the config asks for a GPU, but PyTorch finds none")
    model = AutoModel.from_pretrained(spec.folder, local_files_only=True, use_safetensors=True, trust_remote_code=False,
                                      dtype=torch.float32, attn_implementation=spec.attention)
    sizes = {"input_size": model.config.image_size, "patch_size": model.config.patch_size,
             "dim": model.config.hidden_size}
    for name, got in sizes.items():
        if got != getattr(spec, name):
            raise ValueError(f"{name}: the model has {got}, the config says {getattr(spec, name)}")
    return model.eval().to(spec.device)


def fix_calculation() -> dict[str, Any]:
    """Switch on PyTorch's deterministic mode and full float32. Call it before the GPU is used first.

    Output: the settings, for the header. A calculation without a repeatable version then stops with an error; the mode
    is never switched off. TF32 is a shorter number type that newer GPUs (RTX 30 series on) use for speed. PyTorch
    allows it for convolutions by default, and the patch embedding of RAD-DINO is one.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"use_deterministic_algorithms": True, "cudnn_benchmark": False, "CUBLAS_WORKSPACE_CONFIG": CUBLAS,
            "cudnn_allow_tf32": False, "matmul_allow_tf32": False}


# ---------------------------------------------------------------------------------------------
# features (R3, R9, R14)
# ---------------------------------------------------------------------------------------------

def embed_batch(model, images: list[np.ndarray | None], blank: np.ndarray, spec: EncoderSpec):
    """Run one batch. It always has ``batch_size`` images: gaps (None) and the end are filled with the blank image.

    Inputs: images (up to batch_size arrays (3, size, size), float32, or None); blank (the blank image, prepared in the
    same way).
    Outputs: CLS (k, dim) and patches (k, patches, dim) of the k real images, in their order, float32, on the device of
    the model. The output of the blank image is dropped.
    """
    import torch

    if len(images) > spec.batch_size:
        raise ValueError(f"{len(images)} images do not fit into a batch of {spec.batch_size}")
    real = [i for i, image in enumerate(images) if image is not None]
    full = np.stack([blank if image is None else image for image in images]
                    + [blank] * (spec.batch_size - len(images)))
    with torch.inference_mode():
        out = model(pixel_values=torch.from_numpy(full).to(spec.device)).last_hidden_state
        want = (spec.batch_size, 1 + (spec.input_size // spec.patch_size) ** 2, spec.dim)
        if tuple(out.shape) != want or out.dtype != torch.float32:
            raise ValueError(f"the model gave {tuple(out.shape)}, {out.dtype}; expected {want}, torch.float32")
        out = out[real]
    return out[:, 0], out[:, 1:]


def zone_pool(patches, cls, weights: np.ndarray):
    """The features of the zones of one film: [weighted mean of the patches; CLS].

    Inputs: patches (patches, dim) and cls (dim), float32 tensors; weights (zones, patches), float32, 0 to 1.
    Output: (zones, 2 x dim), float32, on the device of the patches.
    Raises ValueError for a zone whose weights are all 0: it has no feature.
    """
    import torch

    with torch.inference_mode():
        share = torch.from_numpy(weights).to(patches.device)
        total = share.sum(dim=1, keepdim=True)
        if not bool((total > 0).all()):
            raise ValueError("a zone without any weight has no feature")
        return torch.cat([(share / total) @ patches, cls.expand(len(share), -1)], dim=1)


def to_float16(values: np.ndarray) -> np.ndarray:
    """float32 to float16. Raises ValueError if a value is not finite before or after the rounding."""
    if not np.isfinite(values).all():
        raise ValueError("a feature is not finite")
    with np.errstate(over="ignore"):                       # a value that is too large is reported below
        half = values.astype(np.float16)
    if not np.isfinite(half).all():
        raise ValueError("a feature is too large for float16, so it is not finite")
    return half
