# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""
Per-view voxel-allocation estimate and VRAM budget for streaming TSDF fusion.

Step 1 of the memory-robust fusion. Before a view is integrated, count the voxels it would allocate and skip it
if the predicted GPU memory would exceed a fraction of what the device can give this process *right now*
(``torch.cuda.mem_get_info()`` at run time, never a fixed capacity). Skipped views and the surface they would have
covered are recorded in a manifest (and printed), never hidden. The fusion never fails because of lost coverage.

The estimate follows ``buildPointGrid`` in fvdb-core ``IntegrateTSDF.cu``: the voxel of every valid pixel's
unprojected point, dilated by ``pad = ceil(truncation_margin / voxel_size)`` passes of the 26-neighbourhood
(a Chebyshev cube of radius ``pad``). Measured on the Muraglione scene it matches the real integration within
0.2% (37.60 M against 37.66 M voxels for the first view).
"""

import dataclasses
import math
import time

import numpy as np
import torch
from fvdb import Grid

_OFF = 1 << 20  # voxel coordinates are packed as 3 x 21 bits after adding this offset
_MASK = (1 << 21) - 1
_PAD_MARGIN = 64  # extra room so that +-pad never leaves the 21-bit range
_GIB = float(1 << 30)


class _KeyRangeError(RuntimeError):
    """Voxel coordinates do not fit the 21-bit packing (scene far larger than 2**20 voxels across)."""


def _pack(ijk: torch.Tensor) -> torch.Tensor:
    ijk = ijk.to(torch.int64)
    if ijk.numel() and (int(ijk.abs().max()) >= _OFF - _PAD_MARGIN):
        raise _KeyRangeError("voxel coordinates exceed the packing range")
    return ((ijk[:, 0] + _OFF) << 42) | ((ijk[:, 1] + _OFF) << 21) | (ijk[:, 2] + _OFF)


def _unpack(keys: torch.Tensor) -> torch.Tensor:
    return torch.stack([(keys >> 42) - _OFF, ((keys >> 21) & _MASK) - _OFF, (keys & _MASK) - _OFF], dim=1)


def _dilate_keys(keys: torch.Tensor, pad: int) -> torch.Tensor:
    """Chebyshev-cube dilation of a set of packed voxel keys (separable: z, then y, then x), unique after each pass.
    Chunked so the transient memory stays a small multiple of the result."""
    offsets = torch.arange(-pad, pad + 1, device=keys.device, dtype=torch.int64)
    for shift in (1, 1 << 21, 1 << 42):
        outs = []
        for chunk in torch.split(keys, 4_000_000):
            outs.append(torch.unique((chunk[:, None] + offsets[None, :] * shift).reshape(-1)))
            if len(outs) >= 8:
                outs = [torch.unique(torch.cat(outs))]
        keys = torch.unique(torch.cat(outs)) if len(outs) > 1 else outs[0]
    return keys


@dataclasses.dataclass
class FusionBudgetConfig:
    """Constants of the budget model. Initial values come from measurements on one scene (Muraglione, 103 views, NVIDIA L4)
    and are documented in docs/ricerca-fusione of the builder repo; ``int_bytes_per_voxel`` is re-calibrated online
    (only ever raised), the others are conservative bounds that must be validated per scene scale."""

    vram_fraction: float = 0.8  # share of (free + already reserved by this process) that fusion may use
    int_bytes_per_voxel: float = 20.0  # integration peak ALLOCATED memory above the baseline, per voxel of the union grid (measured 14-20 B, 87-717 M voxels)
    int_safety: float = 1.5  # covers the allocator's fragmentation: reserved memory reaches ~1.5x the allocated peak near the limit (measured)
    ext_bytes_per_voxel: float = 70.0  # extraction (marching cubes + colour sampling) peak above the baseline, per persistent voxel (measured 40-77)
    ext_safety: float = 1.2
    ext_fixed_bytes_per_voxel: float = 10.0  # blocked extraction: per voxel of the whole volume, paid by every block (measured ~8.3 B: 1.1 GiB at 132.7 M voxels)
    union_ratio: float = 0.25  # persistent voxels / sum of the per-view allocations (measured 0.23); only used to decide the order
    order: str = "auto"  # "index" = as given; "cost" = cheapest views first; "auto" = "cost" only if the scene does not fit the budget
    reserve_bytes: int = int(1.5 * _GIB)  # headroom for the estimate itself and the per-view tensors
    persist_ratio: float = 0.5  # persistent / allocated voxels of a view after pruning (measured 0.52); raised online
    top_zones: int = 25
    blocked_extraction: bool = False  # the mesh is extracted in blocks: persistent voxels are limited by the accumulation, not by marching cubes
    persist_bytes_per_voxel: float = 12.0  # GPU bytes per persistent voxel (grid + tsdf + weight + colour) kept between views (measured 11.2 B at 651 M voxels)
    persist_safety: float = 1.2
    min_block_bytes: int = int(2 * _GIB)  # room that one extraction block needs on top of the accumulated volume
    enforce: bool = True  # False: record the memory of every view but never skip one (measurements)


class TSDFMemoryBudget:
    """Estimate-before-integrate policy for one fusion run. One instance per call of ``tsdf_from_splats_dlnr``."""

    def __init__(
        self,
        config: FusionBudgetConfig,
        voxel_size: float,
        truncation_margin: float,
        state_bytes_per_voxel: float,
        device: torch.device,
        manifest: dict | None = None,
    ):
        self.cfg = config
        self.voxel_size = float(voxel_size)
        self.margin = float(truncation_margin)
        self.pad = int(math.ceil(self.margin / self.voxel_size - 1e-9))
        self.state_bytes_per_voxel = float(state_bytes_per_voxel)
        self.device = device
        self.manifest = manifest if manifest is not None else {}
        self.int_bpv = config.int_bytes_per_voxel
        self.rho = config.persist_ratio
        self.enabled = True
        self._skipped_points: dict[int, np.ndarray] = {}
        self._last: dict | None = None
        self._est_seconds = 0.0
        self._peak_reserved = 0
        self._cal_prev: tuple[int, int] | None = None
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        self.base_reserved = torch.cuda.memory_reserved(device)
        free, _ = torch.cuda.mem_get_info(device)
        self.manifest.update(
            version=1,
            params=dict(
                vram_fraction=config.vram_fraction,
                int_bytes_per_voxel=config.int_bytes_per_voxel,
                int_safety=config.int_safety,
                ext_bytes_per_voxel=config.ext_bytes_per_voxel,
                ext_safety=config.ext_safety,
                reserve_gib=config.reserve_bytes / _GIB,
                persist_ratio=config.persist_ratio,
                voxel_size=self.voxel_size,
                truncation_margin=self.margin,
                pad=self.pad,
                state_bytes_per_voxel=self.state_bytes_per_voxel,
            ),
            start=dict(free_gib=free / _GIB, base_reserved_gib=self.base_reserved / _GIB, cap_gib=self._cap() / _GIB),
            views=[],
            warnings=[],
        )
        print(
            f"[FUSION-BUDGET] voxel {self.voxel_size:.6g}, pad {self.pad}; budget {config.vram_fraction:.0%} of the GPU memory "
            f"available to this process = {self._cap() / _GIB:.1f} GiB (free {free / _GIB:.1f} GiB, "
            f"baseline {self.base_reserved / _GIB:.1f} GiB)",
            flush=True,
        )

    # ----------------------------------------------------------------------------------------------- budget terms

    def _cap(self) -> float:
        free, _ = torch.cuda.mem_get_info(self.device)
        avail = free + torch.cuda.memory_reserved(self.device)
        return self.cfg.vram_fraction * avail - self.cfg.reserve_bytes

    def _v_cap_ext(self, cap: float) -> float:
        """Persistent voxels the final extraction can handle: the whole grid at once, or (blocked extraction) the accumulated volume plus one block."""
        if self.cfg.blocked_extraction:
            return max(0.0, (cap - self.base_reserved - self.cfg.min_block_bytes) / (self.cfg.persist_bytes_per_voxel * self.cfg.persist_safety))
        return max(0.0, (cap - self.base_reserved) / (self.cfg.ext_bytes_per_voxel * self.cfg.ext_safety))

    # ----------------------------------------------------------------------------------------------- estimate

    @torch.no_grad()
    def _points(self, depth: torch.Tensor, weight: torch.Tensor, proj: torch.Tensor, c2w: torch.Tensor):
        dev = self.device
        d = depth.to(dev).float()
        w = weight.to(dev).float()
        valid = (w > 0) & (d > 0)
        v, u = torch.nonzero(valid, as_tuple=True)
        z = d[v, u]
        pix = torch.stack([u.float(), v.float(), torch.ones_like(z)], 0)
        cam = (torch.linalg.inv(proj.to(dev).float()) @ pix) * z
        c2w = c2w.to(dev).float()
        pts = (c2w[:3, :3] @ cam + c2w[:3, 3:4]).T
        if not bool(valid.all()):
            # the integrator unprojects pixels with zero depth to the camera centre: one extra (tiny) cube
            pts = torch.cat([pts, c2w[:3, 3][None, :]], 0)
        return pts, int(valid.sum())

    @torch.no_grad()
    def view_cost(self, depth: torch.Tensor, weight: torch.Tensor, proj: torch.Tensor, c2w: torch.Tensor) -> int:
        """Voxels the view would allocate on its own (independent of the grid state)."""
        pts, _ = self._points(depth, weight, proj, c2w)
        point_ijk = Grid.from_points(pts, voxel_size=self.voxel_size, origin=0.0).ijk
        n = int(_dilate_keys(torch.unique(_pack(point_ijk)), self.pad).numel())
        torch.cuda.empty_cache()
        return n

    @torch.no_grad()
    def _estimate(self, accum_grid: Grid, depth: torch.Tensor, weight: torch.Tensor, proj: torch.Tensor, c2w: torch.Tensor):
        pts, n_valid = self._points(depth, weight, proj, c2w)
        point_ijk = Grid.from_points(pts, voxel_size=self.voxel_size, origin=0.0).ijk
        n_point = int(point_ijk.shape[0])
        keys = _dilate_keys(torch.unique(_pack(point_ijk)), self.pad)
        n_alloc = int(keys.numel())
        n_new = 0
        for chunk in torch.split(keys, 16_000_000):
            n_new += int((~accum_grid.coords_in_grid(_unpack(chunk).to(torch.int32))).sum())
        return dict(n_valid_px=n_valid, n_point_voxels=n_point, n_alloc=n_alloc, n_new=n_new), point_ijk

    # ----------------------------------------------------------------------------------------------- order

    @torch.no_grad()
    def plan_order(self, dataset, camera_to_world_matrices: torch.Tensor, projection_matrices: torch.Tensor, depth_dtype: torch.dtype) -> list[int]:
        """Order in which to integrate the views. Views are cheap or expensive in voxels (a distant view of a wall allocates 10-50x more than a
        close one) and every view that does not fit is lost, so when the scene does not fit the budget the CHEAPEST views go first: the surface
        that ends up without coverage is then the one that only the most expensive views see. If everything fits (or ``order == "index"``) the
        given order is kept, so a scene that fits is integrated exactly as before."""
        n = len(dataset)
        order = list(range(n))
        mode = self.cfg.order
        if mode == "index":
            self.manifest["order"] = dict(mode="index", requested=mode)
            return order
        costs = []
        t0 = time.time()
        for i in range(n):
            _, depth, weight = dataset[i]
            depth = depth.to(depth_dtype)
            weight = weight.to(depth_dtype)
            depth = torch.where(weight > 0, depth, torch.zeros_like(depth))
            try:
                costs.append(self.view_cost(depth, weight, projection_matrices[i], camera_to_world_matrices[i]))
            except (_KeyRangeError, torch.OutOfMemoryError):
                torch.cuda.empty_cache()
                costs.append(-1)
        self._est_seconds += time.time() - t0
        known = [c for c in costs if c >= 0]
        cap = self._cap()
        persist_est = self.cfg.union_ratio * float(sum(known))
        v_cap = self._v_cap_ext(cap)
        fits = persist_est <= 0.9 * v_cap or len(known) < n
        if mode == "cost" or (mode == "auto" and not fits):
            order = sorted(range(n), key=lambda i: (costs[i] if costs[i] >= 0 else 1 << 60, i))
        self.manifest["order"] = dict(
            mode="cost" if order != list(range(n)) else "index",
            requested=mode,
            sum_alloc=int(sum(known)),
            persistent_voxels_estimate=int(persist_est),
            extraction_budget_voxels=int(v_cap),
            scene_fits_budget=bool(fits),
            view_alloc=[int(c) for c in costs],
        )
        if order != list(range(n)):
            print(
                f"[FUSION-BUDGET] the scene does not fit the budget (~{persist_est / 1e6:.0f} M persistent voxels against {v_cap / 1e6:.0f} M): "
                f"integrating the cheapest views first",
                flush=True,
            )
        return order

    # ----------------------------------------------------------------------------------------------- decision

    def admit(self, view: int, accum_grid: Grid, depth: torch.Tensor, weight: torch.Tensor, proj: torch.Tensor, c2w: torch.Tensor) -> bool:
        """Return True if the view should be integrated. Records the decision either way."""
        t0 = time.time()
        v_state = int(accum_grid.num_voxels)
        rec: dict = dict(view=int(view), v_state_before=v_state)
        self._last = rec
        try:
            est, point_ijk = self._estimate(accum_grid, depth, weight, proj, c2w)
        except _KeyRangeError:
            rec.update(decision="integrated", reason="estimate unavailable (coordinates outside the packing range)")
            self._warn_once("estimate unavailable for this scene scale: views are integrated without a budget check")
            self.manifest["views"].append(rec)
            return True
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            rec.update(decision="skipped", reason="the estimate itself did not fit in memory: the view allocates far more than the budget")
            self._finish_skip(view, rec, None, t0)
            return False
        rec.update(est)
        u_est = v_state + est["n_new"]
        cap = self._cap()
        pred_int = self.base_reserved + self.int_bpv * u_est * self.cfg.int_safety
        v_cap = self._v_cap_ext(cap)
        v_after = v_state + self.rho * est["n_new"]
        rec.update(
            v_union_est=u_est,
            pred_peak_gib=pred_int / _GIB,
            cap_gib=cap / _GIB,
            v_after_est=v_after,
            v_cap_extraction=v_cap,
        )
        if pred_int > cap and self.cfg.enforce:
            rec.update(
                decision="skipped",
                reason=f"integration peak {pred_int / _GIB:.1f} GiB (union {u_est / 1e6:.0f} M voxels) exceeds the budget {cap / _GIB:.1f} GiB",
            )
        elif v_after > v_cap and self.cfg.enforce:
            rec.update(
                decision="skipped",
                reason=f"persistent voxels after this view ~{v_after / 1e6:.0f} M exceed the extraction budget {v_cap / 1e6:.0f} M voxels",
            )
        else:
            rec["decision"] = "integrated"
        rec["est_seconds"] = time.time() - t0
        self._est_seconds += rec["est_seconds"]
        if rec["decision"] == "skipped":
            self._finish_skip(view, rec, point_ijk, t0)
            return False
        self.manifest["views"].append(rec)
        # free what the estimate left in the caching allocator, so that the peak measured during the integration is the integration's own
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        return True

    def _finish_skip(self, view: int, rec: dict, point_ijk: torch.Tensor | None, t0: float) -> None:
        rec["est_seconds"] = time.time() - t0
        if point_ijk is not None:
            self._skipped_points[int(view)] = point_ijk.to(torch.int32).cpu().numpy()
        self.manifest["views"].append(rec)
        msg = f"view {view} SKIPPED: {rec['reason']}"
        self.manifest["warnings"].append(msg)
        print(f"[FUSION-BUDGET] {msg}", flush=True)

    def _warn_once(self, msg: str) -> None:
        if msg not in self.manifest["warnings"]:
            self.manifest["warnings"].append(msg)
            print(f"[FUSION-BUDGET] {msg}", flush=True)

    # ----------------------------------------------------------------------------------------------- calibration

    def record_integrated(self, v_union: int, v_state_after: int) -> None:
        """Called after a view was integrated and the grid pruned: calibrates the model online (only ever raised)."""
        rec = self._last
        if rec is None or rec.get("decision") != "integrated":
            return
        peak = torch.cuda.max_memory_reserved(self.device)
        self._peak_reserved = max(self._peak_reserved, peak)
        rec.update(
            v_union=int(v_union), v_state_after=int(v_state_after), peak_reserved_gib=peak / _GIB,
            peak_alloc_gib=torch.cuda.max_memory_allocated(self.device) / _GIB, alloc_after_gib=torch.cuda.memory_allocated(self.device) / _GIB,
        )
        if not self.cfg.enforce:
            print(
                f"[FUSION-TRACE] view {rec['view']}: union {v_union:,} persistent {v_state_after:,} peak_alloc {rec['peak_alloc_gib']:.2f} GiB "
                f"peak_reserved {peak / _GIB:.2f} GiB alloc_after {rec['alloc_after_gib']:.2f} GiB predicted {rec.get('pred_peak_gib', 0):.2f} GiB",
                flush=True,
            )
        # Calibrate the per-voxel integration cost from the GROWTH of the peak between two large unions: at small unions a fixed
        # per-view overhead (tens of MB to ~1 GiB) would be mistaken for a per-voxel cost. Only ever raised.
        # Calibrated on the ALLOCATED peak: the reserved peak jumps with the caching allocator's fragmentation and once inflated the estimate to
        # 49 B/voxel, which skipped 15 views of a run whose real peak was 9 GiB against a 15.9 GiB budget.
        peak_a = torch.cuda.max_memory_allocated(self.device)
        if v_union >= 20_000_000:
            prev = self._cal_prev
            if prev is not None and v_union > prev[0] * 1.2:
                observed = (peak_a - prev[1]) / (v_union - prev[0])
                if observed > self.int_bpv:
                    rec["calibration"] = f"int_bytes_per_voxel raised {self.int_bpv:.1f} -> {observed * 1.1:.1f}"
                    self.int_bpv = observed * 1.1
            if prev is None or v_union > prev[0]:
                self._cal_prev = (v_union, peak_a)
        n_new = rec.get("n_new", 0)
        if n_new > 100_000:
            ratio = (v_state_after - rec["v_state_before"]) / n_new
            if ratio > self.rho:
                self.rho = min(1.0, ratio)

    # ----------------------------------------------------------------------------------------------- end of run

    @torch.no_grad()
    def finalize(self, grid: Grid, tsdf: torch.Tensor) -> None:
        """Summarise the run and compute which surface of the skipped views is not covered by any integrated view."""
        views = self.manifest["views"]
        skipped = [r for r in views if r.get("decision") == "skipped"]
        cov_views, zones_cells = [], {}
        n_uncov_total = 0
        tsdf_f = tsdf.reshape(-1)
        for vid, pts in self._skipped_points.items():
            ijk = torch.from_numpy(pts).to(self.device)
            idx = grid.ijk_to_index(ijk)
            present = idx >= 0
            covered = torch.zeros(ijk.shape[0], dtype=torch.bool, device=self.device)
            if bool(present.any()):
                # inside the band of an integrated surface = not saturated at +1
                covered[present] = tsdf_f[idx[present]].float() < 0.999
            unc = ijk[~covered].cpu().numpy()
            cov_views.append(dict(view=vid, n_point_voxels=int(ijk.shape[0]), n_uncovered=int(unc.shape[0]),
                                  fraction_uncovered=float(unc.shape[0] / max(1, ijk.shape[0]))))
            n_uncov_total += int(unc.shape[0])
            if unc.shape[0]:
                # group the uncovered point voxels in cells of 64 voxels and keep count and bounding box per cell
                keys, inv = np.unique(np.floor_divide(unc, 64), axis=0, return_inverse=True)
                order = np.argsort(inv.reshape(-1), kind="stable")
                inv_s, pts_s = inv.reshape(-1)[order], unc[order]
                starts = np.r_[0, np.flatnonzero(np.diff(inv_s)) + 1]
                lo, hi = np.minimum.reduceat(pts_s, starts, axis=0), np.maximum.reduceat(pts_s, starts, axis=0)
                cnt = np.diff(np.r_[starts, len(pts_s)])
                for k in range(len(starts)):
                    key = tuple(int(x) for x in keys[inv_s[starts[k]]])
                    z = zones_cells.setdefault(key, dict(n=0, lo=lo[k], hi=hi[k], views=set()))
                    z["n"] += int(cnt[k]); z["lo"] = np.minimum(z["lo"], lo[k]); z["hi"] = np.maximum(z["hi"], hi[k]); z["views"].add(vid)
        zones = sorted(zones_cells.values(), key=lambda z: -z["n"])[: self.cfg.top_zones]
        vs = self.voxel_size
        cov = dict(
            n_uncovered_point_voxels=n_uncov_total,
            views=cov_views,
            zones=[dict(n_voxels=z["n"], world_min=(z["lo"] * vs).tolist(), world_max=(z["hi"] * vs).tolist(), skipped_views=sorted(z["views"])) for z in zones],
            note="point voxels = voxels of the unprojected surface points of a skipped view that no integrated view covers (tsdf not saturated at +1); "
                 "world boxes are approximate (voxel index * voxel size); holes in the mesh correspond to these zones",
        )
        integrated = [r for r in views if r.get("decision") == "integrated"]
        self.manifest["coverage_lost"] = cov
        self.manifest["summary"] = dict(
            n_views=len(views),
            n_integrated=len(integrated),
            n_skipped=len(skipped),
            skipped_views=[r["view"] for r in skipped],
            voxels_final=int(grid.num_voxels),
            peak_reserved_gib=self._peak_reserved / _GIB,
            int_bytes_per_voxel_final=self.int_bpv,
            persist_ratio_final=self.rho,
            estimate_seconds=self._est_seconds,
        )
        s = self.manifest["summary"]
        print(
            f"[FUSION-BUDGET] done: {s['n_integrated']} integrated, {s['n_skipped']} skipped {s['skipped_views']}; "
            f"{s['voxels_final']:,} voxels; peak reserved {s['peak_reserved_gib']:.1f} GiB; estimates took {s['estimate_seconds']:.0f} s",
            flush=True,
        )
        if skipped:
            print(f"[FUSION-BUDGET] WARNING: {n_uncov_total:,} surface point voxels of skipped views are not covered by any integrated view "
                  f"(zones listed in the fusion manifest)", flush=True)
