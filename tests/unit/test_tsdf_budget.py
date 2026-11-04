# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import itertools
import unittest

import torch

from fvdb_reality_capture.tools._tsdf_budget import (
    FusionBudgetConfig,
    TSDFMemoryBudget,
    _dilate_keys,
    _KeyRangeError,
    _pack,
    _unpack,
)


class PackedKeysTest(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        ijk = torch.tensor([[0, 0, 0], [-5, 7, 123456], [900000, -900000, 3], [-1, -1, -1]], dtype=torch.int32)
        self.assertTrue(torch.equal(_unpack(_pack(ijk)).to(torch.int64), ijk.to(torch.int64)))

    def test_pack_rejects_out_of_range(self):
        with self.assertRaises(_KeyRangeError):
            _pack(torch.tensor([[1 << 20, 0, 0]], dtype=torch.int64))

    def test_keys_are_unique_per_voxel(self):
        ijk = torch.tensor(list(itertools.product(range(-3, 4), repeat=3)), dtype=torch.int64)
        self.assertEqual(int(torch.unique(_pack(ijk)).numel()), ijk.shape[0])


class DilationTest(unittest.TestCase):
    def _brute_force(self, ijk: torch.Tensor, pad: int) -> set:
        out = set()
        for v in ijk.tolist():
            for d in itertools.product(range(-pad, pad + 1), repeat=3):
                out.add((v[0] + d[0], v[1] + d[1], v[2] + d[2]))
        return out

    def test_dilation_is_a_chebyshev_cube(self):
        ijk = torch.tensor([[0, 0, 0], [5, 0, 0], [5, 1, 0], [-20, 30, 7]], dtype=torch.int64)
        for pad in (1, 2, 3):
            got = {tuple(r) for r in _unpack(_dilate_keys(torch.unique(_pack(ijk)), pad)).tolist()}
            self.assertEqual(got, self._brute_force(ijk, pad))

    def test_dilation_of_a_plane_matches_closed_form(self):
        # an n x n plane of voxels dilated by pad becomes a (n + 2 pad)^2 x (2 pad + 1) slab
        n, pad = 10, 4
        ijk = torch.tensor([[i, j, 0] for i in range(n) for j in range(n)], dtype=torch.int64)
        self.assertEqual(int(_dilate_keys(torch.unique(_pack(ijk)), pad).numel()), (n + 2 * pad) ** 2 * (2 * pad + 1))

    def test_chunking_does_not_change_the_result(self):
        g = torch.Generator().manual_seed(0)
        ijk = torch.randint(-50, 50, (6000, 3), generator=g, dtype=torch.int64)
        keys = torch.unique(_pack(ijk))
        a = _dilate_keys(keys, 2)
        self.assertEqual(int(a.numel()), len({tuple(r) for r in _unpack(a).tolist()}))


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class BudgetPolicyTest(unittest.TestCase):
    def _budget(self, fraction: float, order: str = "auto"):
        return TSDFMemoryBudget(
            FusionBudgetConfig(vram_fraction=fraction, order=order),
            voxel_size=0.01,
            truncation_margin=0.04,
            state_bytes_per_voxel=7.0,
            device=torch.device("cuda"),
            manifest={},
        )

    def test_pad_follows_the_margin_over_the_voxel(self):
        self.assertEqual(self._budget(0.8).pad, 4)

    def test_extraction_cap_is_zero_when_the_budget_is_negative(self):
        b = self._budget(0.0001)
        self.assertEqual(b._v_cap_ext(b._cap()), 0.0)

    def test_manifest_has_the_budget_parameters(self):
        b = self._budget(0.8)
        self.assertEqual(b.manifest["params"]["pad"], 4)
        self.assertIn("start", b.manifest)

    def test_a_view_that_fits_is_integrated_and_one_that_does_not_is_skipped(self):
        from fvdb import Grid

        dev = torch.device("cuda")
        grid = Grid.from_dense(dense_dims=1, ijk_min=0, voxel_size=0.01, origin=0.0, device=dev)
        proj = torch.tensor([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]], device=dev)
        c2w = torch.eye(4, device=dev)
        depth = torch.full((100, 100), 2.0, device=dev)
        weight = torch.ones((100, 100), device=dev)
        ok = self._budget(0.8)
        self.assertTrue(ok.admit(0, grid, depth, weight, proj, c2w))
        self.assertEqual(ok.manifest["views"][0]["decision"], "integrated")
        self.assertGreater(ok.manifest["views"][0]["n_alloc"], ok.manifest["views"][0]["n_point_voxels"])
        tiny = self._budget(0.0001)
        self.assertFalse(tiny.admit(0, grid, depth, weight, proj, c2w))
        self.assertEqual(tiny.manifest["views"][0]["decision"], "skipped")
        self.assertTrue(tiny.manifest["warnings"])


if __name__ == "__main__":
    unittest.main()
