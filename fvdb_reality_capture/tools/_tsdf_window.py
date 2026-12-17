# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""
Which voxels does a view modify? The update predicate of ``integrateTSDFKernel`` (fvdb-core ``IntegrateTSDF.cu``), evaluated on the GPU for a set
of packed voxel keys.

The kernel updates a voxel only from its own state and the pixel it projects on: the voxel centre is projected, truncated to a pixel
(``int64_t(x)``, so x in (-1, 0) still counts as inside), and the voxel is modified if it is in front of the camera, inside the image, the pixel
weight is > 0 and ``pixel_depth - voxel_z > -margin``. A voxel already in the volume that satisfies this is modified by the view *even if the view
does not allocate it* (a voxel in front of the surface gets tsdf = +1: the free-space vote). The "window" of a view is therefore the set of stored
voxels that satisfy the predicate, not the set the view allocates.

The kernel computes in float32 on matrices that were cast to the dtype of the tsdf (fp16) first; the same casts are applied here, and ``slack``
widens the depth test so the window is a superset of what the kernel modifies (the kernel repeats its exact test on every voxel it is given). ``pixel_slack`` also accepts a voxel when a pixel up to that many
pixels away satisfies the test: the kernel places the voxel centre in double precision and truncates to a pixel, so a centre that falls
right on a pixel edge can land one pixel away from where float32 puts it (seen in the first bit-for-bit check: 2-5 voxels in 4 M).
"""

import torch

from ._tsdf_budget import _unpack


@torch.no_grad()
def update_mask(
    keys: torch.Tensor,
    depth: torch.Tensor,
    weight: torch.Tensor,
    projection: torch.Tensor,
    cam_to_world: torch.Tensor,
    voxel_size: float,
    margin: float,
    slack: float = 0.0,
    pixel_slack: int = 0,
    dtype: torch.dtype = torch.float16,
    chunk: int = 16_000_000,
) -> torch.Tensor:
    """Boolean mask over packed voxel ``keys`` (see ``_tsdf_budget._pack``; voxel centre = ijk * voxel_size, origin 0): True where the kernel would
    modify the voxel when integrating this view. ``depth`` and ``weight`` are the (H, W) images given to the integrator."""
    dev = keys.device
    P = projection.to(dev).to(dtype).float()
    C = cam_to_world.to(dev).to(dtype).float()
    W2C = torch.linalg.inv(C).to(dtype).float()
    m = float(torch.tensor(margin).to(dtype).float()) + slack
    d_img = depth.to(dev).to(dtype).float()
    w_img = weight.to(dev).to(dtype).float()
    H, W = d_img.shape
    out = torch.empty(keys.shape[0], dtype=torch.bool, device=dev)
    for s in range(0, keys.shape[0], chunk):
        ijk = _unpack(keys[s:s + chunk]).float()
        pos = ijk * voxel_size
        cam = pos @ W2C[:3, :3].T + W2C[:3, 3]
        z = cam[:, 2]
        uvw = cam @ P.T
        den = uvw[:, 2]
        px = torch.trunc(uvw[:, 0] / den).long()
        py = torch.trunc(uvw[:, 1] / den).long()
        vis = (z > 0) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        ok = torch.zeros_like(vis)
        for dy in range(-pixel_slack, pixel_slack + 1):
            for dx in range(-pixel_slack, pixel_slack + 1):
                qx, qy = px + dx, py + dy
                inside = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
                qxc, qyc = qx.clamp(0, W - 1), qy.clamp(0, H - 1)
                ok |= inside & (d_img[qyc, qxc] - z > -m) & (w_img[qyc, qxc] > 0)
        out[s:s + chunk] = (z > 0) & ok if pixel_slack else vis & ok
    return out
