# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.5 Eagle eval image chain on CUDA, bitwise equal to the CPU path.

The CPU reference is `gr00t_n15_preprocess.eagle_frames` followed by
`eagle_pixel_values`: uint8 -> /255 fp32 -> center crop -> torchvision
bilinear antialias resize -> (x*255) truncated to uint8 -> (x-127.5)/127.5.

The truncation turns any 1-ulp difference in the resize into a 1-LSB pixel
difference, because flat regions land on exact integers. So the device path
does not call the CUDA resize kernel; it replays the arithmetic of torch's CPU
kernel (`_upsample_bilinear2d_aa`, AVX2/AVX512 build):
- separable, horizontal pass first, fp32 intermediate, then vertical;
- each output is `t0*w0` followed by `fma(t_k, w_k, acc)` in ascending source
  order (the vectorized CPU build contracts `acc += t*w` into an FMA);
- the per-tap weights are read back from the CPU kernel itself (one-hot
  probes), so they are the CPU weights by construction.
Both uint8 -> fp32 maps (/255 and the Eagle normalize) are 256-entry tables
computed with the CPU expressions, which also sidesteps CUDA lowering a
division by a scalar to a multiply by its reciprocal.
"""

from __future__ import annotations

import functools

import msgspec
import torch
import torch.nn.functional as F

_TABLE_SIZE = 256


class AntialiasTaps(msgspec.Struct, frozen=True):
    """Per-output source taps of one resized axis, ascending, zero-weight padded."""

    index: torch.Tensor  # [out, K] int32
    weight: torch.Tensor  # [out, K] fp32


class EagleImageTables(msgspec.Struct, frozen=True):
    """Device tables for one (input H, W) -> (S, S) Eagle image chain."""

    top: int
    left: int
    rows: AntialiasTaps
    cols: AntialiasTaps
    unit_lut: torch.Tensor  # [256] fp32, u / 255.0 as computed on CPU
    pixel_lut: torch.Tensor  # [256] fp32, (u - 127.5) / 127.5 as computed on CPU


def _taps_from_weights(dense: torch.Tensor) -> AntialiasTaps:
    """[out, in] weights -> ascending nonzero taps; trailing pad taps have weight 0."""
    nonzero = dense != 0
    num_taps = int(nonzero.sum(dim=1).max())
    index = torch.zeros(dense.shape[0], num_taps, dtype=torch.int32)
    weight = torch.zeros(dense.shape[0], num_taps, dtype=torch.float32)
    for row in range(dense.shape[0]):
        cols = nonzero[row].nonzero().flatten()
        index[row, : len(cols)] = cols.to(torch.int32)
        weight[row, : len(cols)] = dense[row, cols]
        # fma(t, 0, acc) == acc, so any in-bounds column works for the padding.
        index[row, len(cols) :] = int(cols[-1])
    return AntialiasTaps(index=index, weight=weight)


@functools.lru_cache(maxsize=16)
def cpu_antialias_taps(in_size: int, out_size: int) -> AntialiasTaps:
    """Tap weights of torch's CPU bilinear antialias resize along one axis."""
    eye = torch.eye(in_size, dtype=torch.float32)
    # The other axis keeps size 2: size-1 axes are ambiguous memory formats.
    probes = eye[:, None, None, :].expand(in_size, 1, 2, in_size).contiguous()
    out = F.interpolate(
        probes,
        size=(2, out_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return _taps_from_weights(out[:, 0, 0, :].T.contiguous())


def cpu_unit_lut() -> torch.Tensor:
    return torch.arange(_TABLE_SIZE, dtype=torch.uint8).to(torch.float32) / 255.0


def cpu_pixel_lut() -> torch.Tensor:
    return (
        torch.arange(_TABLE_SIZE, dtype=torch.uint8).to(torch.float32) - 127.5
    ) / 127.5


def build_eagle_tables(
    height: int,
    width: int,
    *,
    crop_scale: float,
    image_size: int,
    device: torch.device,
) -> EagleImageTables:
    crop_h, crop_w = height, width
    if crop_scale < 1.0:
        crop_h, crop_w = int(height * crop_scale), int(width * crop_scale)
    rows, cols = (
        cpu_antialias_taps(crop_h, image_size),
        cpu_antialias_taps(crop_w, image_size),
    )
    return EagleImageTables(
        # torchvision center_crop offsets.
        top=int(round((height - crop_h) / 2.0)),
        left=int(round((width - crop_w) / 2.0)),
        rows=AntialiasTaps(index=rows.index.to(device), weight=rows.weight.to(device)),
        cols=AntialiasTaps(index=cols.index.to(device), weight=cols.weight.to(device)),
        unit_lut=cpu_unit_lut().to(device),
        pixel_lut=cpu_pixel_lut().to(device),
    )


@functools.cache
def _eagle_frames_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(
        src_ptr,
        out_ptr,
        unit_lut_ptr,
        pixel_lut_ptr,
        row_idx_ptr,
        row_w_ptr,
        col_idx_ptr,
        col_w_ptr,
        stride_n,
        stride_c,
        stride_h,
        stride_w,
        top,
        left,
        num_channels,
        out_size,
        ROW_TAPS: tl.constexpr,
        COL_TAPS: tl.constexpr,
        PIXELS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        plane = tl.program_id(0).to(tl.int64)
        frame = plane // num_channels
        channel = plane % num_channels
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < out_size * out_size
        out_row = offs // out_size
        out_col = offs % out_size
        base = src_ptr + frame * stride_n + channel * stride_c
        for kr in tl.static_range(ROW_TAPS):
            src_row = tl.load(row_idx_ptr + out_row * ROW_TAPS + kr, mask=mask, other=0)
            w_row = tl.load(row_w_ptr + out_row * ROW_TAPS + kr, mask=mask, other=0.0)
            row_base = base + (top + src_row).to(tl.int64) * stride_h
            for kc in tl.static_range(COL_TAPS):
                src_col = tl.load(
                    col_idx_ptr + out_col * COL_TAPS + kc, mask=mask, other=0
                )
                w_col = tl.load(
                    col_w_ptr + out_col * COL_TAPS + kc, mask=mask, other=0.0
                )
                byte = tl.load(
                    row_base + (left + src_col).to(tl.int64) * stride_w,
                    mask=mask,
                    other=0,
                )
                unit = tl.load(unit_lut_ptr + byte.to(tl.int32), mask=mask, other=0.0)
                if kc == 0:
                    horizontal = unit * w_col
                else:
                    horizontal = tl.fma(unit, w_col, horizontal)
            if kr == 0:
                vertical = horizontal * w_row
            else:
                vertical = tl.fma(horizontal, w_row, vertical)
        # (x * 255).to(uint8) truncates toward zero, like the CPU cast.
        pixel = (vertical * 255.0).to(tl.uint8)
        if PIXELS:
            value = tl.load(pixel_lut_ptr + pixel.to(tl.int32), mask=mask, other=0.0)
            tl.store(out_ptr + plane * out_size * out_size + offs, value, mask=mask)
        else:
            tl.store(out_ptr + plane * out_size * out_size + offs, pixel, mask=mask)

    return kernel


def _run_eagle_kernel(
    frames: torch.Tensor,
    tables: EagleImageTables,
    *,
    image_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if frames.dtype != torch.uint8 or frames.device.type != "cuda":
        raise ValueError(
            f"GR00T N1.5 device preprocessing expects CUDA uint8 frames, got "
            f"{frames.dtype} on {frames.device}"
        )
    num_frames, num_channels = frames.shape[:2]
    out = torch.empty(
        num_frames,
        num_channels,
        image_size,
        image_size,
        dtype=out_dtype,
        device=frames.device,
    )
    if num_frames == 0:
        return out
    block = 1024
    grid = (num_frames * num_channels, -(-image_size * image_size // block))
    _eagle_frames_kernel()[grid](
        frames,
        out,
        tables.unit_lut,
        tables.pixel_lut,
        tables.rows.index,
        tables.rows.weight,
        tables.cols.index,
        tables.cols.weight,
        *frames.stride(),
        tables.top,
        tables.left,
        num_channels,
        image_size,
        ROW_TAPS=tables.rows.index.shape[1],
        COL_TAPS=tables.cols.index.shape[1],
        PIXELS=out_dtype == torch.float32,
        BLOCK=block,
    )
    return out


def eagle_frames_cuda(
    frames: torch.Tensor, tables: EagleImageTables, *, image_size: int
) -> torch.Tensor:
    """[N, C, H, W] uint8 on CUDA (any strides) -> [N, C, S, S] uint8 frames."""
    return _run_eagle_kernel(
        frames, tables, image_size=image_size, out_dtype=torch.uint8
    )


def eagle_pixel_values_cuda(
    frames: torch.Tensor, tables: EagleImageTables, *, image_size: int
) -> torch.Tensor:
    """[N, C, H, W] uint8 on CUDA -> [N, C, S, S] fp32 Eagle pixels, in one pass."""
    return _run_eagle_kernel(
        frames, tables, image_size=image_size, out_dtype=torch.float32
    )


__all__ = [
    "AntialiasTaps",
    "EagleImageTables",
    "build_eagle_tables",
    "cpu_antialias_taps",
    "cpu_pixel_lut",
    "cpu_unit_lut",
    "eagle_frames_cuda",
    "eagle_pixel_values_cuda",
]
