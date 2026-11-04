# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""
TSDF accumulation outside the GPU.

The fused volume (packed voxel key, tsdf, weight, colour of every voxel) lives in CPU memory -- or in memory-mapped files -- and for each view only
the WINDOW goes to the GPU: the stored voxels that the view modifies, i.e. those that satisfy the update predicate of ``integrateTSDFKernel``
(``_tsdf_window.update_mask``; it includes voxels in front of the surface, which receive the free-space vote, not only the voxels the view allocates).
The window is handed to the unchanged kernel as its base grid; the kernel builds the view's allocation itself; voxels that come back with weight > 0
are written back to the deposit by position (existing voxels) or added (new ones). The kernel updates a voxel from its own state and the pixel it
projects on, so integrating the window gives the same bits as integrating the whole grid (checked voxel by voxel on the Muraglione scene).

Layout: two sorted stores. ``base`` is large and only rewritten when the small ``small`` store (voxels added since the last flush) outgrows
a fraction of it; each view scans both. Keys are packed ``(i, j, k)`` in 3 x 21 bits (``_tsdf_budget._pack``), so the order is x-major and a box
of voxels is a few contiguous slices of the key array. The deposit is a ``VoxelSource``: the block-wise mesh extraction reads it like the GPU grid.
"""

import os
import shutil
import time

import numpy as np
import torch
from fvdb import Grid

from ._tsdf_blocks import VoxelSource
from ._tsdf_budget import _GIB, _OFF, _pack, _unpack
from ._tsdf_window import update_mask


def ram_available_bytes() -> int:
    """Memory this process can still use: the smaller of the container limit (cgroup v2 or v1) minus what the container already uses, and the
    host's MemAvailable. Read at run time, never a fixed amount."""
    limits = []
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    limits.append(int(line.split()[1]) * 1024)
    except OSError:
        pass
    for lim, cur in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"), ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            with open(lim) as fh:
                m = fh.read().strip()
            if m != "max" and int(m) < (1 << 60):
                with open(cur) as fh:
                    limits.append(int(m) - int(fh.read().strip()))
        except (OSError, ValueError):
            pass
    return max(0, min(limits)) if limits else 1 << 62


class _Store:
    """Sorted unique packed keys and the state of each voxel."""

    def __init__(self, keys, t, w, c):
        self.keys, self.t, self.w, self.c = keys, t, w, c

    @property
    def n(self) -> int:
        return int(self.keys.shape[0])

    @property
    def nbytes(self) -> int:
        return sum(x.numel() * x.element_size() for x in (self.keys, self.t, self.w, self.c))


class TSDFDeposit(VoxelSource):
    def __init__(self, voxel_size, margin, device, dtype, num_channels, scan_chunk=32_000_000, small_ratio=0.05, small_min=4_000_000, memmap_dir=None, ram_fraction=0.8):
        self.vs, self.margin, self.dev, self.dtype, self.nch = float(voxel_size), float(margin), torch.device(device), dtype, num_channels
        self.chunk, self.small_ratio, self.small_min, self.memmap_dir = scan_chunk, small_ratio, small_min, memmap_dir
        self.ram_fraction = ram_fraction  # share of the available RAM the stores may take before the arrays go to files
        self.memmap_used = False
        self.memmap_min_rows = 20_000_000  # smaller arrays always stay in RAM
        self._store_bytes = 15
        self.voxel_size = torch.full((3,), self.vs, dtype=torch.float64, device=self.dev)
        self.origin = torch.zeros(3, dtype=torch.float64, device=self.dev)
        self.base = self._empty()
        self.small = self._empty()
        self.stats = dict(flushes=0, flush_seconds=0.0, scan_seconds=0.0, transfer_bytes=0)
        self._n_files = 0

    # ----------------------------------------------------------------------------------------------- storage
    def _empty(self) -> _Store:
        return _Store(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=self.dtype), torch.empty(0, dtype=self.dtype), torch.empty((0, self.nch), dtype=torch.uint8))

    def _alloc(self, n, dtype, tail=()):
        """A CPU tensor of n rows: in RAM, or backed by a memory-mapped file in ``memmap_dir`` when the new store (15 B per voxel; the old one is already
        counted in the memory in use, so it is not counted twice) would take more than ``ram_fraction`` of the RAM available right now.
        The first version doubled the size, which sent a deposit of 590 M voxels to disk while 20 GB of RAM were still free; the next one used half of
        the available RAM and still sent 893 M voxels (13.4 GB, with 26 GB free) to a disk with a quota: the share is 0.8."""
        shape = (n, *tail)
        if self.memmap_dir is None or n < self.memmap_min_rows or n * self._store_bytes <= self.ram_fraction * ram_available_bytes():
            return torch.empty(shape, dtype=dtype)
        os.makedirs(self.memmap_dir, exist_ok=True)
        free = shutil.disk_usage(self.memmap_dir).free
        if n * self._store_bytes * 1.1 > free:
            raise RuntimeError(
                f"TSDF deposit: {n:,} voxels need {n * self._store_bytes / (1 << 30):.1f} GiB, more than the RAM available "
                f"({ram_available_bytes() / (1 << 30):.1f} GiB) and more than the free disk space in {self.memmap_dir} ({free / (1 << 30):.1f} GiB)"
            )
        self.memmap_used = True
        self._n_files += 1
        npdt = {torch.int64: np.int64, torch.float16: np.float16, torch.float32: np.float32, torch.uint8: np.uint8}[dtype]
        path = os.path.join(self.memmap_dir, f"deposit_{os.getpid()}_{self._n_files}.bin")
        try:
            return torch.from_numpy(np.memmap(path, dtype=npdt, mode="w+", shape=shape))
        except OSError as e:  # shutil.disk_usage does not see a quota on a network volume, only the write does
            raise RuntimeError(
                f"TSDF deposit: cannot create the {n * self._store_bytes / (1 << 30):.1f} GiB memory-mapped store in {self.memmap_dir} ({e}); "
                f"the RAM available to the process ({ram_available_bytes() / (1 << 30):.1f} GiB) is not enough either"
            ) from e

    def close(self) -> None:
        """Release the stores and delete the memory-mapped files (also called when the job fails)."""
        self.base, self.small = self._empty(), self._empty()
        if self.memmap_dir is not None and self._n_files:
            for f in os.listdir(self.memmap_dir):
                if f.startswith(f"deposit_{os.getpid()}_"):
                    try:
                        os.remove(os.path.join(self.memmap_dir, f))
                    except OSError:
                        pass
            try:
                os.rmdir(self.memmap_dir)
            except OSError:
                pass

    @torch.no_grad()
    def adopt_grid(self, grid: Grid, tsdf: torch.Tensor, weights: torch.Tensor, colors: torch.Tensor) -> None:
        """Take over the state of a GPU accumulation (packed keys sorted, state in the same order). Done in slabs along x so that the GPU needs only a
        few bytes per voxel on top of the state it already holds; slabs follow each other in x, so concatenating them keeps the keys sorted."""
        assert self.num_voxels == 0
        if grid.num_voxels == 0:
            return
        b = grid.bbox.cpu().tolist()
        lo, hi = b[0], b[1]
        slab = 64
        ks, ts, ws, cs = [], [], [], []
        for xs in range(lo[0], hi[0] + 1, slab):
            sub = grid.clipped_grid((xs, lo[1], lo[2]), (xs + slab - 1, hi[1], hi[2]))
            if sub.num_voxels == 0:
                continue
            k = _pack(sub.ijk)
            o = torch.argsort(k)
            ks.append(k[o].cpu())
            ts.append(sub.inject_from(grid, tsdf)[o].cpu())
            ws.append(sub.inject_from(grid, weights)[o].cpu())
            cs.append(sub.inject_from(grid, colors)[o].cpu())
            del sub, k, o
        n = sum(int(k.shape[0]) for k in ks)
        out = []
        for name, parts in (("keys", ks), ("t", ts), ("w", ws), ("c", cs)):
            dst = self._alloc(n, parts[0].dtype, tuple(parts[0].shape[1:]))
            o = 0
            for p in parts:
                dst[o:o + p.shape[0]] = p
                o += p.shape[0]
            out.append(dst)
        self.base = _Store(*out)

    @property
    def num_voxels(self) -> int:  # noqa: D401
        return self.base.n + self.small.n

    @num_voxels.setter
    def num_voxels(self, _):  # VoxelSource declares the attribute; the deposit computes it
        pass

    def nbytes(self) -> int:
        return self.base.nbytes + self.small.nbytes

    # ----------------------------------------------------------------------------------------------- a view
    @torch.no_grad()
    def _scan(self, store: _Store, args) -> torch.Tensor:
        """Positions in ``store`` of the voxels the view modifies (superset: one voxel of slack in depth, one pixel of slack on the projection)."""
        out = []
        for s in range(0, store.n, self.chunk):
            kg = store.keys[s:s + self.chunk].to(self.dev, non_blocking=True)
            m = update_mask(kg, *args, slack=self.vs, pixel_slack=1)
            out.append(m.nonzero().squeeze(1).cpu() + s)
            self.stats["transfer_bytes"] += kg.numel() * 8
        return torch.cat(out) if out else torch.empty(0, dtype=torch.int64)

    @torch.no_grad()
    def window(self, depth, weight, proj, c2w):
        t0 = time.time()
        args = (depth, weight, proj, c2w, self.vs, self.margin)
        ib, is_ = self._scan(self.base, args), self._scan(self.small, args)
        self.stats["scan_seconds"] += time.time() - t0
        return ib, is_

    @torch.no_grad()
    def integrate(self, ib, is_, proj_b, c2w_b, depth, rgb, weight) -> dict:
        """Integrate one view through its window (positions ``ib`` in the base store, ``is_`` in the small one) and write the result back."""
        dev, t0 = self.dev, time.time()
        kw = torch.cat([self.base.keys[ib], self.small.keys[is_]])
        n_w = int(kw.shape[0])
        if n_w:
            ijk = _unpack(kw.to(dev)).to(torch.int32)
            wg = Grid.from_ijk(ijk, voxel_size=self.vs, origin=0.0)
            idx = wg.ijk_to_index(ijk)
            t, w, c = (torch.empty((n_w, *x.shape[1:]), dtype=x.dtype, device=dev) for x in (self.base.t, self.base.w, self.base.c))
            t[idx] = torch.cat([self.base.t[ib], self.small.t[is_]]).to(dev)
            w[idx] = torch.cat([self.base.w[ib], self.small.w[is_]]).to(dev)
            c[idx] = torch.cat([self.base.c[ib], self.small.c[is_]]).to(dev)
            self.stats["transfer_bytes"] += n_w * 15
        else:
            idx = torch.empty(0, dtype=torch.int64, device=dev)
            wg = Grid.from_dense(dense_dims=1, ijk_min=0, voxel_size=self.vs, origin=0.0, device=dev)
            t = torch.zeros(1, dtype=self.dtype, device=dev)
            w = torch.zeros(1, dtype=self.dtype, device=dev)
            c = torch.zeros((1, self.nch), dtype=torch.uint8, device=dev)
        g2, t2, w2, c2 = wg.integrate_tsdf_with_features(self.margin, proj_b, c2w_b, t, c, w, depth.unsqueeze(0), rgb.unsqueeze(0), weight.unsqueeze(0))
        n_union = int(g2.num_voxels)
        # existing voxels: back to where they came from (a voxel in the window already has weight > 0 and keeps it). ``idx`` indexes the window
        # grid; the kernel returns the UNION grid, which has its own order, so the window voxels are looked up in it by coordinates.
        nb = int(ib.shape[0])
        if n_w:
            iu = g2.ijk_to_index(ijk)
            self.base.t[ib], self.base.w[ib], self.base.c[ib] = t2[iu[:nb]].cpu(), w2[iu[:nb]].cpu(), c2[iu[:nb]].cpu()
            self.small.t[is_], self.small.w[is_], self.small.c[is_] = t2[iu[nb:]].cpu(), w2[iu[nb:]].cpu(), c2[iu[nb:]].cpu()
        # new voxels: not in the window and updated by this view
        is_new = w2 > 0
        if n_w:
            is_new[iu] = False
        n_new = int(is_new.sum())
        if n_new:
            self._add_small(_pack(g2.ijk[is_new]), t2[is_new], w2[is_new], c2[is_new])
        return dict(window=n_w, union=n_union, new=n_new, seconds=time.time() - t0)

    @torch.no_grad()
    def _add_small(self, keys, t, w, c):
        s = self.small
        dev = self.dev
        k = torch.cat([s.keys.to(dev), keys])
        o = torch.argsort(k)
        self.small = _Store(
            k[o].cpu(),
            torch.cat([s.t.to(dev), t])[o].cpu(),
            torch.cat([s.w.to(dev), w])[o].cpu(),
            torch.cat([s.c.to(dev), c])[o].cpu(),
        )
        if self.small.n > max(self.small_min, self.small_ratio * self.base.n):
            self.flush()

    @torch.no_grad()
    def flush(self):
        """Merge the small store into the base store (both sorted, disjoint)."""
        s, b = self.small, self.base
        if s.n == 0:
            return
        t0 = time.time()
        pos = torch.searchsorted(b.keys, s.keys) + torch.arange(s.n)
        n = b.n + s.n
        is_s = torch.zeros(n, dtype=torch.bool)
        is_s[pos] = True
        new = []
        for name in ("keys", "t", "w", "c"):
            src_b, src_s = getattr(b, name), getattr(s, name)
            out = self._alloc(n, src_b.dtype, tuple(src_b.shape[1:]))
            out[is_s] = src_s
            out[~is_s] = src_b
            new.append(out)
        self.base, self.small = _Store(*new), self._empty()
        self.stats["flushes"] += 1
        self.stats["flush_seconds"] += time.time() - t0

    @torch.no_grad()
    def finalize(self, min_voxel_weight: float):
        """Merge everything and drop the voxels whose weight does not exceed ``min_voxel_weight`` (the final prune of the GPU path)."""
        self.flush()
        keep = self.base.w > min_voxel_weight
        if not bool(keep.all()):
            b = self.base
            self.base = _Store(b.keys[keep], b.t[keep], b.w[keep], b.c[keep])

    # ----------------------------------------------------------------------------------------------- VoxelSource
    def bounds(self):
        lo = torch.full((3,), 1 << 40, dtype=torch.int64)
        hi = torch.full((3,), -(1 << 40), dtype=torch.int64)
        for s in range(0, self.base.n, self.chunk):
            ijk = _unpack(self.base.keys[s:s + self.chunk].to(self.dev))
            lo, hi = torch.minimum(lo, ijk.min(0).values.cpu()), torch.maximum(hi, ijk.max(0).values.cpu())
        return tuple(int(x) for x in lo), tuple(int(x) for x in hi)

    def tile_counts(self, tile: int):
        us, cs = [], []
        for s in range(0, self.base.n, self.chunk):
            t = torch.div(_unpack(self.base.keys[s:s + self.chunk].to(self.dev)), tile, rounding_mode="floor")
            u, c = torch.unique(_pack(t), return_counts=True)
            us.append(u.cpu())
            cs.append(c.cpu())
        u, c = torch.cat(us), torch.cat(cs)
        uu, inv = torch.unique(u, return_inverse=True)
        cc = torch.zeros(uu.shape[0], dtype=torch.int64).scatter_add_(0, inv, c)
        return _unpack(uu).numpy(), cc.numpy()

    def read_box(self, lo, hi):
        keys = self.base.keys
        a = int(torch.searchsorted(keys, torch.tensor([(lo[0] + _OFF) << 42])))
        b = int(torch.searchsorted(keys, torch.tensor([(hi[0] + 1 + _OFF) << 42])))
        lo_t, hi_t = torch.tensor(lo, device=self.dev), torch.tensor(hi, device=self.dev)
        idxs, ijks = [], []
        for s in range(a, b, self.chunk):
            ijk = _unpack(keys[s:min(b, s + self.chunk)].to(self.dev))
            m = ((ijk >= lo_t) & (ijk <= hi_t)).all(1)
            idxs.append(m.nonzero().squeeze(1).cpu() + s)
            ijks.append(ijk[m].to(torch.int32))
        idx = torch.cat(idxs) if idxs else torch.empty(0, dtype=torch.int64)
        ijk = torch.cat(ijks) if ijks else torch.empty((0, 3), dtype=torch.int32, device=self.dev)
        return ijk, self.base.t[idx].to(self.dev), self.base.c[idx].to(self.dev)
