# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""
Block-wise mesh extraction from a sparse TSDF.

Marching cubes over the whole fused grid needs ~40-77 bytes of GPU memory per persistent voxel (measured on one scene), which
is what ran out of memory at 353 M voxels. Here the grid is cut into boxes of voxels, each box is read from a *voxel source*
(today the fused grid in GPU memory, tomorrow an out-of-core store with the same interface), meshed on its own and moved to
the CPU, and the pieces are welded by the global key of the grid edge each vertex lies on.

Why the result equals the whole-grid result (``MarchingCubes.cu``): a cell is meshed only if all 8 of its corners are active
voxels, and it belongs to the voxel at its lowest corner. A box that owns the voxels ``[lo, hi]`` and is read with one extra
layer of voxels on the positive side ``[lo, hi + 1]`` therefore meshes exactly the cells whose lowest corner is in the box:
every cell once, none twice. A vertex position depends only on the two voxels of its edge, so a vertex on the boundary between
two boxes comes out identical from both and is merged by its edge key. A vertex colour is the trilinear sample of the 8
voxels around it, which are the corners of an owned cell, so they are inside the read box too.
"""

import abc
import math
import time
from typing import Callable

import numpy as np
import torch
from fvdb import Grid

from ._tsdf_budget import _GIB, _KeyRangeError, _pack, _unpack

_EOFF = 1 << 19  # an edge key packs the lowest voxel as 3 x 20 bits (+ 2 bits for the axis)


class VoxelSource(abc.ABC):
    """What the block extractor needs from the fused volume. Coordinates are integer voxel indices, boxes are inclusive."""

    voxel_size: torch.Tensor
    origin: torch.Tensor
    num_voxels: int

    @abc.abstractmethod
    def bounds(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Inclusive voxel bounding box of the active voxels."""

    @abc.abstractmethod
    def tile_counts(self, tile: int) -> tuple[np.ndarray, np.ndarray]:
        """Active voxels per tile of ``tile`` voxels per side: (tile indices (T, 3) int64, counts (T,) int64)."""

    @abc.abstractmethod
    def read_box(self, lo: tuple[int, int, int], hi: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Active voxels with ``lo <= ijk <= hi`` on the GPU: (ijk (n, 3) int32, tsdf (n, ...), colours (n, C))."""


class GridVoxelSource(VoxelSource):
    """The fused grid and its sidecars, resident in GPU memory."""

    def __init__(self, grid: Grid, tsdf: torch.Tensor, colors: torch.Tensor):
        self.grid, self.tsdf, self.colors = grid, tsdf, colors
        self.voxel_size, self.origin = grid.voxel_size, grid.origin
        self.num_voxels = int(grid.num_voxels)

    def bounds(self):
        b = self.grid.bbox.cpu().tolist()
        return tuple(b[0]), tuple(b[1])

    def tile_counts(self, tile: int):
        lo, hi = self.bounds()
        slab = tile * max(1, 64 // tile)  # slabs along x, aligned to the tiles, so no tile is split between two slabs
        x0 = (lo[0] // tile) * tile
        keys, counts = [], []
        for xs in range(x0, hi[0] + 1, slab):
            sub = self.grid.clipped_grid((xs, lo[1], lo[2]), (xs + slab - 1, hi[1], hi[2]))
            if sub.num_voxels == 0:
                continue
            t = torch.div(sub.ijk.to(torch.int64), tile, rounding_mode="floor")
            u, c = torch.unique(_pack(t), return_counts=True)
            keys.append(u.cpu())
            counts.append(c.cpu())
            del sub, t, u, c
        keys, counts = torch.cat(keys), torch.cat(counts)
        return _unpack(keys).numpy(), counts.numpy()

    def read_box(self, lo, hi):
        sub = self.grid.clipped_grid(lo, hi)
        if sub.num_voxels == 0:
            return sub.ijk, self.tsdf[:0], self.colors[:0]
        return sub.ijk, sub.inject_from(self.grid, self.tsdf), sub.inject_from(self.grid, self.colors)


def _edge_keys(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """One int64 per grid edge from the ijk of its two end voxels: the lowest voxel packed on 3 x 20 bits, times 4, plus the axis."""
    a, b = a.to(torch.int64), b.to(torch.int64)
    d = b - a
    if not bool((d.abs().sum(1) == 1).all()):
        raise RuntimeError("marching cubes returned an edge between voxels that are not neighbours")
    low = torch.where((d.sum(1) < 0)[:, None], b, a)
    if int(low.abs().max()) >= _EOFF - 1:
        raise _KeyRangeError("voxel coordinates exceed the edge-key range")
    axis = (d != 0).to(torch.int64).argmax(1)
    packed = ((low[:, 0] + _EOFF) << 40) | ((low[:, 1] + _EOFF) << 20) | (low[:, 2] + _EOFF)
    return (packed << 2) | axis


def plan_blocks(tiles: np.ndarray, counts: np.ndarray, tile: int, v_max: float, halo: float = 1.25) -> list[tuple[tuple, tuple]]:
    """Cut the occupied tiles into boxes of at most ``v_max / halo`` voxels by bisecting along the axis with most tiles, at the
    count median. The boxes are bounding boxes of subsets separated by planes, so they are disjoint and cover every voxel once."""
    boxes, stack = [], [np.arange(len(counts))]
    while stack:
        rows = stack.pop()
        if not len(rows):
            continue
        t, c = tiles[rows], counts[rows]
        total = float(c.sum())
        part = None
        if total * halo > v_max:
            for ax in np.argsort(-(t.max(0) - t.min(0))):
                u, inv = np.unique(t[:, ax], return_inverse=True)
                if len(u) < 2:
                    continue
                cum = np.cumsum(np.bincount(inv, weights=c))
                k = int(min(max(np.searchsorted(cum, total / 2), 0), len(u) - 2))
                left = t[:, ax] <= u[k]
                part = (rows[left], rows[~left])
                break
        if part is None:
            boxes.append((tuple(int(x) for x in t.min(0) * tile), tuple(int(x) for x in (t.max(0) + 1) * tile - 1)))
        else:
            stack.extend(part)
    return sorted(boxes)


def _split_box(lo, hi, tile):
    ext = [h - l + 1 for l, h in zip(lo, hi)]
    ax = int(np.argmax(ext))
    if ext[ax] <= tile:
        return None
    mid = lo[ax] + max(tile, (ext[ax] // 2 // tile) * tile)
    a_hi, b_lo = list(hi), list(lo)
    a_hi[ax], b_lo[ax] = mid - 1, mid
    return (lo, tuple(a_hi)), (tuple(b_lo), hi)


def extraction_cap(vram_fraction: float, reserve_bytes: float) -> float:
    """Bytes the extraction may use right now: a share of what the device can give this process (free + reserved by it)."""
    free, _ = torch.cuda.mem_get_info()
    return vram_fraction * (free + torch.cuda.memory_reserved()) - reserve_bytes


@torch.no_grad()
def extract_mesh_blocks(
    source: VoxelSource,
    cap_fn: Callable[[], float],
    bytes_per_voxel: float,
    tile: int = 32,
    forced_blocks: int | None = None,
    manifest: dict | None = None,
    fixed_bytes_per_voxel: float = 0.0,
):
    """Mesh the volume box by box. Returns CPU tensors (vertices, faces int64, raw colour samples) in the dtype of the sidecars;
    the vertices are ordered by edge key, not as the whole-grid kernel orders them (same set of vertices and faces).

    ``bytes_per_voxel``: GPU bytes per voxel read (safety factor included). The box size follows from ``cap_fn()`` (read at run time),
    ``fixed_bytes_per_voxel``: GPU bytes per voxel of the WHOLE volume that every block costs regardless of its size (measured: reading a box
    out of the fused grid has a peak that does not depend on the box, ~8 B per voxel of the grid). ``forced_blocks`` asks for at least that many boxes (tests). A box whose real size does not fit is split further."""
    t0 = time.time()
    ext = manifest if manifest is not None else {}
    tiles, counts = source.tile_counts(tile)
    total = int(counts.sum())
    cap = cap_fn()
    v_max = (cap - fixed_bytes_per_voxel * total) / bytes_per_voxel
    if forced_blocks:
        v_max = min(v_max, math.ceil(total / forced_blocks))
    if v_max < 1:
        raise RuntimeError(f"mesh extraction: no GPU memory left for a block (budget {cap / _GIB:.2f} GiB)")
    boxes = plan_blocks(tiles, counts, tile, v_max)
    ext.update(
        mode="blocks", n_voxels=total, tile=tile, bytes_per_voxel=bytes_per_voxel, fixed_bytes_per_voxel=fixed_bytes_per_voxel, budget_gib=cap / _GIB,
        block_voxel_budget=int(v_max), n_blocks_planned=len(boxes), forced_blocks=forced_blocks, blocks=[],
    )
    print(f"[FUSION-BLOCKS] {total:,} voxels, budget {cap / _GIB:.1f} GiB at {bytes_per_voxel:.0f} B/voxel -> up to {int(v_max):,} voxels per block, "
          f"{len(boxes)} blocks planned", flush=True)
    verts, cols, keys, faces, offsets, n_v = [], [], [], [], [], 0
    stack = list(reversed(boxes))
    while stack:
        lo, hi = stack.pop()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        resident = torch.cuda.memory_allocated()
        tb = time.time()
        ijk, ts, co = source.read_box(lo, tuple(h + 1 for h in hi))  # one extra layer on the positive side
        n = int(ijk.shape[0])
        if n == 0:
            continue
        cap_now = cap_fn()
        if n * bytes_per_voxel + fixed_bytes_per_voxel * total > cap_now:
            halves = _split_box(lo, hi, tile)
            if halves is None:
                raise RuntimeError(f"mesh extraction: a block of {n:,} voxels does not fit the budget {cap_now / _GIB:.2f} GiB even at the smallest size")
            del ijk, ts, co
            stack.extend(reversed(halves))
            continue
        bg = Grid.from_ijk(ijk, source.voxel_size, source.origin)
        idx = bg.ijk_to_index(ijk)
        tsdf_b = torch.empty_like(ts)
        tsdf_b[idx] = ts
        col_b = torch.empty_like(co)
        col_b[idx] = co
        del ijk, ts, co, idx
        v, f, k = bg.marching_cubes(tsdf_b, 0.0)
        nv = int(v.shape[0])
        if nv:
            c = bg.sample_trilinear(v, col_b.to(v.dtype))
            gi = bg.ijk
            keys.append(_edge_keys(gi[k[:, 1]], gi[k[:, 2]]).cpu())
            verts.append(v.cpu())
            cols.append(c.cpu())
            faces.append(f.to(torch.int32).cpu())
            offsets.append(n_v)
            n_v += nv
        peak = torch.cuda.max_memory_allocated()
        ext["blocks"].append(dict(lo=lo, hi=hi, n_read=n, n_vertices=nv, peak_gib=peak / _GIB, resident_gib=resident / _GIB,
                                  bytes_per_voxel_measured=(peak - resident) / n, seconds=time.time() - tb))
        del bg, tsdf_b, col_b, v, f, k
    torch.cuda.empty_cache()
    if not verts:
        z = torch.zeros
        ext.update(n_blocks=len(ext["blocks"]), vertices=0, faces=0, seconds=time.time() - t0)
        return z((0, 3)), z((0, 3), dtype=torch.int64), z((0, 3))
    keys_all = torch.cat(keys)
    order = torch.sort(keys_all, stable=True).indices
    ks = keys_all[order]
    first = torch.ones(ks.shape[0], dtype=torch.bool)
    first[1:] = ks[1:] != ks[:-1]
    inverse = torch.empty(ks.shape[0], dtype=torch.int64)
    inverse[order] = torch.cumsum(first, 0) - 1
    uidx = order[first]
    vertices, colors = torch.cat(verts)[uidx], torch.cat(cols)[uidx]
    del verts, cols, keys, keys_all, ks, order, first
    out_faces = torch.cat([inverse[f.long() + off] for f, off in zip(faces, offsets)])
    peaks = [b["bytes_per_voxel_measured"] for b in ext["blocks"] if b["n_read"] > 1_000_000]
    ext.update(
        n_blocks=len(ext["blocks"]), vertices=int(vertices.shape[0]), faces=int(out_faces.shape[0]), vertices_before_weld=n_v,
        max_block_voxels=max(b["n_read"] for b in ext["blocks"]), max_peak_gib=max(b["peak_gib"] for b in ext["blocks"]),
        bytes_per_voxel_measured_max=max(peaks) if peaks else None, seconds=time.time() - t0,
    )
    print(f"[FUSION-BLOCKS] {ext['n_blocks']} blocks, {ext['vertices']:,} vertices, {ext['faces']:,} faces, largest block {ext['max_block_voxels']:,} voxels, "
          f"peak {ext['max_peak_gib']:.1f} GiB, {ext['seconds']:.0f} s", flush=True)
    return vertices, out_faces, colors
