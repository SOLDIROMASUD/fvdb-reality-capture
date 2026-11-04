# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import math
import unittest

import torch

from fvdb_reality_capture.tools._tsdf_blocks import extract_mesh_blocks
from fvdb_reality_capture.tools._tsdf_budget import _pack


def _camera(position, dev):
    p = torch.tensor(position, dtype=torch.float32, device=dev)
    z = -p / p.norm()
    x = torch.cross(torch.tensor([0.0, 0.0, 1.0], device=dev), z, dim=0)
    x = x / x.norm()
    y = torch.cross(z, x, dim=0)
    c2w = torch.eye(4, device=dev)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, p
    return c2w


def _views(dev, n=10, size=64, radius=1.0):
    """Depth, weight and colour images of a sphere seen from n directions at two distances."""
    K = torch.tensor([[60.0, 0, 32.0], [0, 60.0, 32.0], [0, 0, 1.0]], device=dev)
    out = []
    gen = torch.Generator().manual_seed(3)
    for k in range(n):
        a, e = 2 * math.pi * k / n, 0.5 * math.sin(1.3 * k)
        r = 3.0 if k % 2 == 0 else 1.9
        c2w = _camera([r * math.cos(a) * math.cos(e), r * math.sin(a) * math.cos(e), r * math.sin(e)], dev)
        v, u = torch.meshgrid(torch.arange(size, device=dev).float(), torch.arange(size, device=dev).float(), indexing="ij")
        d_cam = torch.stack([(u - 32.0) / 60.0, (v - 32.0) / 60.0, torch.ones_like(u)], -1)
        d_w = d_cam @ c2w[:3, :3].T
        o = c2w[:3, 3]
        b = (d_w * o).sum(-1)
        disc = b * b - (d_w * d_w).sum(-1) * ((o * o).sum() - radius**2)
        hit = disc > 0
        s = torch.where(hit, (-b - torch.sqrt(disc.clamp(min=0))) / (d_w * d_w).sum(-1), torch.zeros_like(b))
        depth = torch.where(hit, s, torch.zeros_like(s))  # d_cam has z = 1: s is the z-depth
        weight = hit.float() * 0.8 + 0.2 * hit.float() * torch.rand(size, size, generator=gen).to(dev)
        rgb = torch.randint(0, 256, (size, size, 3), generator=gen, dtype=torch.uint8).to(dev)
        out.append((K, c2w, depth.half(), weight.half(), rgb))
    return out


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class DepositTest(unittest.TestCase):
    vs, margin = 0.05, 0.2

    @classmethod
    def setUpClass(cls):
        from fvdb import Grid

        from fvdb_reality_capture.tools._tsdf_deposit import TSDFDeposit

        cls.dev = dev = torch.device("cuda")
        cls.views = _views(dev)
        grid = Grid.from_dense(dense_dims=1, ijk_min=0, voxel_size=cls.vs, origin=0.0, device=dev)
        tsdf = torch.zeros(1, device=dev, dtype=torch.float16)
        w = torch.zeros(1, device=dev, dtype=torch.float16)
        col = torch.zeros((1, 3), device=dev, dtype=torch.uint8)
        # a tiny small-store limit, so that the deposit flushes many times
        dep = TSDFDeposit(cls.vs, cls.margin, dev, torch.float16, 3, scan_chunk=3000, small_ratio=0.0, small_min=500)
        for K, c2w, depth, weight, rgb in cls.views:
            grid, tsdf, w, col = grid.integrate_tsdf_with_features(
                cls.margin, K.half().unsqueeze(0), c2w.half().unsqueeze(0), tsdf, col, w, depth.unsqueeze(0), rgb.unsqueeze(0), weight.unsqueeze(0)
            )
            g2 = grid.pruned_grid(w > 0)
            tsdf, col, w, grid = g2.inject_from(grid, tsdf), g2.inject_from(grid, col), g2.inject_from(grid, w), g2
            ib, is_ = dep.window(depth, weight, K, c2w)
            dep.integrate(ib, is_, K.half().unsqueeze(0), c2w.half().unsqueeze(0), depth, rgb, weight)
        dep.finalize(0.0)
        cls.grid, cls.tsdf, cls.w, cls.col, cls.dep = grid, tsdf, w, col, dep

    def test_the_deposit_holds_exactly_the_voxels_and_states_of_the_gpu_path(self):
        fk = _pack(self.grid.ijk)
        o = torch.argsort(fk)
        d = self.dep.base
        self.assertGreater(self.dep.stats["flushes"], 3)
        self.assertEqual(int(fk.numel()), d.n)
        self.assertTrue(bool((fk[o].cpu() == d.keys).all()))
        self.assertTrue(bool((self.tsdf[o].cpu().view(torch.int16) == d.t.view(torch.int16)).all()))
        self.assertTrue(bool((self.w[o].cpu().view(torch.int16) == d.w.view(torch.int16)).all()))
        self.assertTrue(bool((self.col[o].cpu() == d.c).all()))

    def test_the_mesh_extracted_from_the_deposit_has_the_size_of_the_whole_grid_mesh(self):
        v0, f0, _ = self.grid.marching_cubes(self.tsdf, 0.0)
        v, f, _ = extract_mesh_blocks(self.dep, lambda: 1e12, 1.0, tile=8, forced_blocks=5, manifest={})
        self.assertEqual(v.shape[0], v0.shape[0])
        self.assertEqual(f.shape[0], f0.shape[0])

    def test_bounds_and_tile_counts(self):
        lo, hi = self.dep.bounds()
        b = self.grid.bbox.cpu().tolist()
        self.assertEqual((lo, hi), (tuple(b[0]), tuple(b[1])))
        _, counts = self.dep.tile_counts(8)
        self.assertEqual(int(counts.sum()), self.dep.num_voxels)


if __name__ == "__main__":
    unittest.main()
