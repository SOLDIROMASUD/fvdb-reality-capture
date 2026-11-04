# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import unittest

import numpy as np
import torch

from fvdb_reality_capture.tools._tsdf_blocks import (
    GridVoxelSource,
    _edge_keys,
    _split_box,
    extract_mesh_blocks,
    plan_blocks,
)


def _scene(device):
    """A sparse band (|distance| <= 4 voxels) around a sphere and a tilted plane, with negative coordinates and two separate parts."""
    from fvdb import Grid

    r = torch.arange(-70, 71, device=device)
    g = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    p = g.float()
    d_sphere = (p - torch.tensor([3.0, -5.0, 7.0], device=device)).norm(dim=1) - 40.0
    d_plane = (p @ torch.tensor([0.3, 0.9, 0.31], device=device)) / 1.0 + 12.3
    d = torch.minimum(d_sphere, d_plane)
    keep = d.abs() <= 4.0
    ijk = g[keep].to(torch.int32)
    grid = Grid.from_ijk(ijk, voxel_size=0.01, origin=0.0)
    ijk_order = grid.ijk
    pos = ijk_order.float()
    dd = torch.minimum(
        (pos - torch.tensor([3.0, -5.0, 7.0], device=device)).norm(dim=1) - 40.0,
        (pos @ torch.tensor([0.3, 0.9, 0.31], device=device)) + 12.3,
    )
    tsdf = (dd / 4.0).clamp(-1, 1).to(torch.float16)
    gen = torch.Generator(device="cpu").manual_seed(1)
    colors = torch.randint(0, 256, (grid.num_voxels, 3), generator=gen, dtype=torch.uint8).to(device)
    return grid, tsdf, colors


def _nearest(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance from every row of ``a`` to its nearest row of ``b``, and that row's index (chunked, on the GPU)."""
    d, idx = [], []
    for chunk in torch.split(a, 2048):
        m, i = torch.cdist(chunk, b).min(1)
        d.append(m)
        idx.append(i)
    return torch.cat(d), torch.cat(idx)


def _open_edges(f: torch.Tensor) -> int:
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).long().sort(1).values
    _, counts = torch.unique(e[:, 0] * (1 << 32) + e[:, 1], return_counts=True)
    return int((counts == 1).sum())


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class BlockExtractionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = torch.device("cuda")
        cls.grid, cls.tsdf, cls.colors = _scene(cls.dev)
        cls.v, cls.f, _ = cls.grid.marching_cubes(cls.tsdf, 0.0)
        cls.c = cls.grid.sample_trilinear(cls.v, cls.colors.to(cls.tsdf.dtype))
        cls.voxel = 0.01

    def _blocks(self, n, tile=8):
        man = {}
        src = GridVoxelSource(self.grid, self.tsdf, self.colors)
        v, f, c = extract_mesh_blocks(src, lambda: 1e12, 1.0, tile=tile, forced_blocks=n, manifest=man)
        return man, v, f, c

    def _assert_same_mesh(self, v, f, c, label):
        # The whole-grid kernel itself is not bit-exact between runs: a vertex shared by up to 4 cells is written by whichever cell comes last, and
        # the interpolation of the same edge from either end differs in the last fp16 bit. So compare with a tolerance of 2 fp16 ulps (~0.2 voxel
        # on this scene), and require the same number of vertices, faces and open edges.
        tol = 2.5e-3
        self.assertEqual(v.shape[0], self.v.shape[0], label)
        self.assertEqual(f.shape[0], self.f.shape[0], label)
        self.assertEqual(_open_edges(f.to(self.dev)), _open_edges(self.f), label)
        a, b = v.float().to(self.dev), self.v.float()
        d_ab, idx_ab = _nearest(a, b)
        d_ba, _ = _nearest(b, a)
        self.assertLessEqual(float(d_ab.max()), tol, label)
        self.assertLessEqual(float(d_ba.max()), tol, label)
        fa = v.float().to(self.dev)[f.long().to(self.dev)].mean(1)
        fb = self.v.float()[self.f.long()].mean(1)
        self.assertLessEqual(float(_nearest(fa, fb)[0].max()), tol, label)
        self.assertLessEqual(float(_nearest(fb, fa)[0].max()), tol, label)
        dc = (c.float().to(self.dev) - self.c.float()[idx_ab]).abs().max(1).values
        self.assertLessEqual(float(dc.median()), 1.0, label)  # raw 0..255 samples of a random colour field

    def test_blocks_give_the_same_mesh_as_the_whole_grid(self):
        for n in (1, 7, 25, 60):
            man, v, f, c = self._blocks(n)
            self.assertGreaterEqual(man["n_blocks"], min(n, 7), n)
            self._assert_same_mesh(v, f, c, f"{n} blocks")

    def test_the_block_budget_follows_the_memory_cap(self):
        src = GridVoxelSource(self.grid, self.tsdf, self.colors)
        total = self.grid.num_voxels
        man = {}
        v, f, c = extract_mesh_blocks(src, lambda: total / 10.0, 1.0, tile=8, manifest=man)
        self.assertGreater(man["n_blocks"], 10)
        self.assertLessEqual(man["max_block_voxels"], total / 10.0)
        self.assertEqual(v.shape[0], self.v.shape[0])

    def test_a_cap_too_small_for_one_tile_is_an_error(self):
        src = GridVoxelSource(self.grid, self.tsdf, self.colors)
        with self.assertRaises(RuntimeError):
            extract_mesh_blocks(src, lambda: 50.0, 1.0, tile=8)

    def test_tile_counts_cover_every_voxel_once(self):
        src = GridVoxelSource(self.grid, self.tsdf, self.colors)
        tiles, counts = src.tile_counts(8)
        self.assertEqual(int(counts.sum()), self.grid.num_voxels)
        self.assertEqual(len({tuple(t) for t in tiles.tolist()}), len(tiles))

    def test_planned_boxes_are_disjoint(self):
        src = GridVoxelSource(self.grid, self.tsdf, self.colors)
        tiles, counts = src.tile_counts(8)
        boxes = plan_blocks(tiles, counts, 8, counts.sum() / 9.0)
        self.assertGreater(len(boxes), 9)
        ijk = self.grid.ijk.cpu().numpy()
        owner = np.full(len(ijk), -1)
        for b, (lo, hi) in enumerate(boxes):
            inside = np.all((ijk >= np.array(lo)) & (ijk <= np.array(hi)), axis=1)
            self.assertFalse(np.any(owner[inside] >= 0))
            owner[inside] = b
        self.assertTrue(np.all(owner >= 0))

    def test_edge_keys_identify_edges_regardless_of_direction(self):
        a = torch.tensor([[1, 2, 3], [-4, 0, 9], [5, 5, 5]])
        b = torch.tensor([[1, 2, 4], [-4, 1, 9], [4, 5, 5]])
        self.assertTrue(torch.equal(_edge_keys(a, b), _edge_keys(b, a)))
        self.assertEqual(len(set(_edge_keys(a, b).tolist())), 3)
        with self.assertRaises(RuntimeError):
            _edge_keys(a, a + 2)

    def test_split_box_halves_the_longest_axis_on_a_tile_boundary(self):
        (a_lo, a_hi), (b_lo, b_hi) = _split_box((0, 0, 0), (63, 7, 7), 8)
        self.assertEqual((a_hi[0] + 1, b_lo[0]), (32, 32))
        self.assertIsNone(_split_box((0, 0, 0), (7, 7, 7), 8))


if __name__ == "__main__":
    unittest.main()
