# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import unittest

import numpy as np

from fvdb_reality_capture.transforms.crop_scene import _pixels_whose_ray_hits_box


def _camera_to_world(position, look_at=None) -> np.ndarray:
    """Camera at ``position`` looking along +z, or towards ``look_at`` (OpenCV convention: x right, y down, z forward)."""
    position = np.asarray(position, float)
    forward = np.array([0.0, 0.0, 1.0]) if look_at is None else np.asarray(look_at, float) - position
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, -1.0, 0.0])  # world -y is "up"
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, down, forward], axis=1)
    c2w[:3, 3] = position
    return c2w


class CropSceneRayBoxMaskTests(unittest.TestCase):
    width, height = 64, 48
    projection = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]])
    bbox = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])

    def _mask(self, camera_to_world):
        return _pixels_whose_ray_hits_box(camera_to_world, self.projection, self.width, self.height, self.bbox)

    def test_camera_inside_box_keeps_every_pixel(self):
        # The corners project mirrored when they lie behind the camera: the old corner hull cut most of the image here.
        for position in ([0.0, 0.0, 0.0], [0.7, -0.5, 0.3]):
            self.assertTrue(self._mask(_camera_to_world(position)).all())

    def test_box_behind_the_camera_masks_every_pixel(self):
        self.assertFalse(self._mask(_camera_to_world([0.0, 0.0, 5.0])).any())

    def test_box_in_front_masks_the_pixels_around_it(self):
        mask = self._mask(_camera_to_world([0.0, 0.0, -6.0]))
        self.assertTrue(mask[self.height // 2, self.width // 2])
        self.assertFalse(mask[0, 0])
        self.assertFalse(mask[-1, -1])
        # a 2-unit box at distance 6 with focal 50 px spans about 2 * 50 / 5 = 20 px
        self.assertAlmostEqual(mask[self.height // 2].sum(), 20, delta=3)

    def test_rotated_camera_follows_the_box(self):
        mask = self._mask(_camera_to_world([5.0, 0.0, -5.0], look_at=[0.0, 0.0, 0.0]))
        self.assertTrue(mask[self.height // 2, self.width // 2])
        self.assertFalse(mask[0, 0])


if __name__ == "__main__":
    unittest.main()
