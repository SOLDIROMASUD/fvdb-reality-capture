# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import torch
from fvdb.types import NumericMaxRank2, NumericMaxRank3

from fvdb_reality_capture.radiance_fields.gaussian_splatting import GaussianSplat3d

from ._common import validate_camera_matrices_and_image_sizes
from ._tsdf_blocks import GridVoxelSource, extract_mesh_blocks, extraction_cap
from ._tsdf_budget import FusionBudgetConfig
from ._tsdf_from_splats_dlnr import tsdf_from_splats_dlnr


@torch.no_grad()
def mesh_from_splats_dlnr(
    model: GaussianSplat3d,
    camera_to_world_matrices: NumericMaxRank3,
    projection_matrices: NumericMaxRank3,
    image_sizes: NumericMaxRank2,
    truncation_margin: float,
    camera_models: torch.Tensor | None = None,
    distortion_coeffs: torch.Tensor | None = None,
    grid_shell_thickness: float = 3.0,
    baseline: float = 0.07,
    near: float = 4.0,
    far: float = 20.0,
    disparity_reprojection_threshold: float = 3.0,
    alpha_threshold: float = 0.1,
    image_downsample_factor: int = 1,
    dtype: torch.dtype = torch.float16,
    feature_dtype: torch.dtype = torch.uint8,
    dlnr_backbone: str = "middleburry",
    use_absolute_baseline: bool = False,
    show_progress: bool = True,
    num_workers: int = 8,
    dlnr_cache_path: str | None = None,
    fusion_foreground_mask_paths: list[str | None] | None = None,
    fusion_reference_depths=None,
    fusion_near_ratios=None,
    max_disparity_px: float = 0.0,
    rendered_depth_fallback: float = 0.0,
    warm_start_from_render: bool = False,
    dlnr_iters: int = 10,
    vpp_density: float = 0.0,
    vpp_alpha: float = 0.4,
    vpp_texture_quantile: float = 0.5,
    precision_weight: float = 4.0,
    min_voxel_weight: float = 0.0,
    vram_fraction: float = 0.8,
    fusion_manifest: dict | None = None,
    extract_blocks: str | int = "auto",
    budget_enforce: bool = True,
    accumulate: str = "auto",
    view_names: list[str] | None = None,
    images_info: dict | None = None,
    work_dir: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract a triangle mesh from a :class:`fvdb_reality_capture.GaussianSplat3d` using TSDF fusion from depth maps predicted from the Gaussian splat radiance field and the
    `DLNR foundation model <https://openaccess.thecvf.com/content/CVPR2023/papers/Zhao_High-Frequency_Stereo_Matching_Network_CVPR_2023_paper.pdf>`_.
    DLNR is a high-frequency stereo matching network that computes optical flow and disparity maps between two images, which can be used to compute depth.

    This algorithm proceeds in three steps:

    1. First, it renders stereo pairs of images from the Gaussian splat radiance field, and uses
       DLNR to compute depth maps from these stereo pairs in the frame of the first image in the pair.
       The result is a set of depth maps aligned with the rendered images.

    2. Second, it integrates the depths and colors/features into a sparse :class:`fvdb.Grid` in a narrow band
       around the surface using sparse truncated signed distance field (TSDF) fusion.
       The result is a sparse voxel grid representation of the scene where each voxel stores a signed distance
       value and color (or other features).

    3. Third, it extracts a mesh using the sparse marching cubes algorithm implemented in :class:`fvdb.Grid.marching_cubes`
       over the Grid and TSDF values. This step produces a triangle mesh with vertex colors sampled from the
       colors/features stored in the Grid.

    .. note::

        If you want to extract the TSDF grid and colors/features without extracting a mesh,
        you can use :func:`fvdb_reality_capture.tools.tsdf_from_splats_dlnr` directly.

    .. note::

        If you want to extract a point cloud from a Gaussian splat model instead of a mesh,
        consider using :func:`fvdb_reality_capture.tools.point_cloud_from_splats` which
        extracts a point cloud directly from depth images rendered from the Gaussian splat model.

    .. note::

        This algorithm implemented is based on the paper
        `"GS2Mesh: Surface Reconstruction from Gaussian Splatting via Novel Stereo Views" <https://arxiv.org/abs/2404.01810>`_.
        We make key improvements to the method by using a more robust stereo baseline estimation method and by using a much
        more efficient sparse TSDF fusion implementation built on `fVDB <https://fvdb-core.readthedocs.io>`_.

    .. note::

        The TSDF fusion algorithm is a method for integrating multiple depth maps into a single volumetric representation of a scene encoded a
        truncated signed distance field (*i.e.* a signed distance field in a narrow band around the surface).
        TSDF fusion was first described in the paper
        `"KinectFusion: Real-Time Dense Surface Mapping and Tracking" <https://www.microsoft.com/en-us/research/publication/kinectfusion-real-time-3d-reconstruction-and-interaction-using-a-moving-depth-camera/>`_.
        We use a modified version of this algorithm which only allocates voxels in a narrow band around the surface of the model
        to reduce memory usage and speed up computation.

    .. note::

        The DLNR model is a high-frequency stereo matching network that computes optical flow and disparity maps
        between two images. The DLNR model is described in the paper
        `"High-Frequency Stereo Matching Network" <https://openaccess.thecvf.com/content/CVPR2023/papers/Zhao_High-Frequency_Stereo_Matching_Network_CVPR_2023_paper.pdf>`_.

    Args:
        model (GaussianSplat3d): The Gaussian splat radiance field to extract a mesh from.
        camera_to_world_matrices (NumericMaxRank3): A ``(C, 4, 4)``-shaped Tensor containing the camera to world
            matrices to render depth images from for mesh extraction where ``C`` is the number of camera views.
        projection_matrices (NumericMaxRank3): A ``(C, 3, 3)``-shaped Tensor containing the perspective projection matrices
            used to render images for mesh extraction where ``C`` is the number of camera views.
        image_sizes (NumericMaxRank2): A ``(C, 2)``-shaped Tensor containing the height and width of each image to extract
            from the Gaussian splat where ``C`` is the number of camera views. *i.e.*, ``image_sizes[c] = (height_c, width_c)``.
        truncation_margin (float): Margin for truncating the TSDF, in world units. This defines the half-width of the band around the surface
            where the TSDF is defined in world units.
        grid_shell_thickness (float): The number of voxels along each axis to include in the TSDF volume.
            This defines the resolution of the Grid around narrow band around the surface.
            Default is 3.0.
        baseline (float): Baseline distance for stereo depth estimation.
            If ``use_absolute_baseline`` is ``False``, this is interpreted as a fraction of
            the mean depth of each image. Otherwise, it is interpreted as an absolute distance in world units.
            Default is 0.07.
        near (float): Near plane distance below which to ignore depth samples, as a multiple of the baseline.
        far (float): Far plane distance above which to ignore depth samples, as a multiple of the baseline.
        disparity_reprojection_threshold (float): Reprojection error threshold for occlusion
            masking (in pixels units). Default is 3.0.
        alpha_threshold (float): Alpha threshold to mask pixels where the Gaussian splat model is transparent
            (usually indicating the background). Default is 0.1.
        image_downsample_factor (int): Factor by which to downsample the rendered images for depth estimation.
            Default is 1, *i.e.* no downsampling.
        dtype (torch.dtype): Data type for the TSDF grid values. Default is ``torch.float16``.
        feature_dtype (torch.dtype): Data type for the color features. Default is ``torch.uint8``.
        dlnr_backbone (str): Backbone to use for the DLNR model, either ``"middleburry"`` or ``"sceneflow"``.
            Default is ``"middleburry"``.
        use_absolute_baseline (bool): If ``True``, treat the provided baseline as an absolute distance in world units.
            If ``False``, treat the baseline as a fraction of the mean depth of each image estimated using the
            Gaussian splat radiance field. Default is ``False``.
        show_progress (bool): Whether to show a progress bar during processing. Default is ``True``.
        num_workers (int): Number of workers to use for loading data generated by DLNR. Default is 8.
        dlnr_cache_path (str | None): Optional cache directory for intermediate DLNR TSDF inputs
            (depth, RGB, weights). If ``None``, the default path configured by
            :func:`fvdb_reality_capture.tools.tsdf_from_splats_dlnr` is used. Reusing a populated
            cache skips DLNR inference entirely; use a per-dataset path, since a cache from one
            scene is silently reused for another if the path is shared.
        rendered_depth_fallback (float): Relative tolerance for preferring DLNR's depth over the
            splat's own rendered depth. Where the two differ by more than this fraction, the
            rendered depth is fused instead of dropping the pixel, which fills the holes stereo
            matching leaves on untextured surfaces. 0 disables the fallback.
        precision_weight (float): Power p of the per-pixel precision weight (Zref / Z)^p, clamped to
            [0, 1], where Zref is the view's reference depth: farther pixels, whose stereo depth is less
            precise, count less in the fusion. Default 4.0; 0 disables it (binary weights).
        fusion_foreground_mask_paths (list[str | None] | None): Optional per-view mask paths for
            streaming TSDF fusion gating. Each entry is either a filesystem path to a mask image or
            ``None`` (no gating for that view). When provided, masks are loaded per view during TSDF
            input generation to avoid allocating a large ``(C,1,H,W)`` tensor in memory.

        vram_fraction (float): Share of the GPU memory available to the process that TSDF fusion may use; a view whose
            integration would not fit is skipped (and reported) instead of running out of memory. ``0`` disables the check.
        extract_blocks (str | int): ``"auto"`` (default): mesh the whole grid at once if that fits the memory budget (exactly as before) and in
            blocks of voxels otherwise; ``"off"``: never in blocks; an integer N: always in blocks, at least N of them (tests). The block
            size follows from the GPU memory available at run time. The mesh is the same set of vertices and faces either way.
        budget_enforce (bool): ``False`` records the memory use of every view but never skips one (measurements).
        accumulate (str): ``"auto"`` (default: GPU memory until a view does not fit, then the deposit in CPU memory / memory-mapped files in ``work_dir``),
            ``"gpu"`` or ``"deposit"``. With the deposit the mesh is extracted in blocks.
        view_names, images_info, work_dir: image names, analysed / not considered images and the job's working folder; see ``tsdf_from_splats_dlnr``.
        fusion_manifest (dict | None): Filled in place with the per-view fusion decisions and the surface lost to skipped
            views (see :func:`tsdf_from_splats_dlnr`).

    Returns:
        mesh_vertices (torch.Tensor): A ``(V, 3)``-shaped tensor of mesh vertices of the extracted mesh.
        mesh_faces (torch.Tensor): A ``(F, 3)``-shaped tensor of faces of the extracted mesh.
        mesh_colors (torch.Tensor): A ``(V, D)``-shaped tensor of colors of the extracted mesh vertices
            where ``D`` is the number of channels encoded by the Gaussian Splat model (usually 3 for RGB colors).
    """

    camera_to_world_matrices, projection_matrices, image_sizes = validate_camera_matrices_and_image_sizes(
        camera_to_world_matrices, projection_matrices, image_sizes
    )
    accum_grid, tsdf, colors = tsdf_from_splats_dlnr(
        model=model,
        camera_to_world_matrices=camera_to_world_matrices,
        projection_matrices=projection_matrices,
        image_sizes=image_sizes,
        camera_models=camera_models,
        distortion_coeffs=distortion_coeffs,
        truncation_margin=truncation_margin,
        grid_shell_thickness=grid_shell_thickness,
        baseline=baseline,
        near=near,
        far=far,
        disparity_reprojection_threshold=disparity_reprojection_threshold,
        alpha_threshold=alpha_threshold,
        image_downsample_factor=image_downsample_factor,
        dtype=dtype,
        feature_dtype=feature_dtype,
        dlnr_backbone=dlnr_backbone,
        dlnr_cache_path=dlnr_cache_path,
        fusion_foreground_mask_paths=fusion_foreground_mask_paths,
        fusion_reference_depths=fusion_reference_depths,
        fusion_near_ratios=fusion_near_ratios,
        max_disparity_px=max_disparity_px,
        rendered_depth_fallback=rendered_depth_fallback,
        warm_start_from_render=warm_start_from_render,
        dlnr_iters=dlnr_iters,
        vpp_density=vpp_density,
        vpp_alpha=vpp_alpha,
        vpp_texture_quantile=vpp_texture_quantile,
        precision_weight=precision_weight,
        min_voxel_weight=min_voxel_weight,
        use_absolute_baseline=use_absolute_baseline,
        show_progress=show_progress,
        num_workers=num_workers,
        vram_fraction=vram_fraction,
        fusion_manifest=fusion_manifest,
        blocked_extraction=str(extract_blocks) != "off",
        budget_enforce=budget_enforce,
        accumulate=accumulate,
        view_names=view_names,
        images_info=images_info,
        work_dir=work_dir,
    )

    if fusion_manifest is None:
        fusion_manifest = {}
    from ._tsdf_blocks import VoxelSource

    from_deposit = isinstance(accum_grid, VoxelSource)
    n_vox = int(accum_grid.num_voxels)
    cfg = FusionBudgetConfig(vram_fraction=vram_fraction)
    bytes_per_voxel = cfg.ext_bytes_per_voxel * cfg.ext_safety
    forced = int(extract_blocks) if str(extract_blocks).isdigit() else None

    def cap_fn() -> float:
        return extraction_cap(vram_fraction, cfg.reserve_bytes)

    # A grid whose whole-grid extraction fits the budget is meshed exactly as before; only a larger one is cut into blocks.
    use_blocks = from_deposit or forced is not None or (str(extract_blocks) == "auto" and vram_fraction > 0 and n_vox * bytes_per_voxel > cap_fn())
    if use_blocks:
        print("Running marching cubes from TSDF in blocks...", flush=True)
        try:
            mesh_vertices, mesh_faces, raw_colors = extract_mesh_blocks(
                accum_grid if from_deposit else GridVoxelSource(accum_grid, tsdf, colors),
                cap_fn,
                bytes_per_voxel,
                forced_blocks=forced,
                fixed_bytes_per_voxel=0.0 if from_deposit else cfg.ext_fixed_bytes_per_voxel,
                manifest=fusion_manifest.setdefault("extraction", {}),
            )
        finally:
            if from_deposit:
                accum_grid.close()  # deletes the memory-mapped files of the deposit, also when the extraction fails
        mesh_colors = raw_colors / 255.0
        mesh_colors.clip_(min=0.0, max=1.0)
        return mesh_vertices, mesh_faces, mesh_colors

    fusion_manifest["extraction"] = dict(
        mode="whole", n_voxels=n_vox, bytes_per_voxel=bytes_per_voxel, estimate_gib=n_vox * bytes_per_voxel / (1 << 30),
        budget_gib=(cap_fn() / (1 << 30)) if vram_fraction > 0 else None,
    )
    print("Running marching cubes from TSDF...", flush=True)
    mesh_vertices, mesh_faces, _ = accum_grid.marching_cubes(tsdf, 0.0)
    print("Sampling mesh vertex colors...", flush=True)
    mesh_colors = accum_grid.sample_trilinear(mesh_vertices, colors.to(dtype)) / 255.0
    mesh_colors.clip_(min=0.0, max=1.0)

    return mesh_vertices, mesh_faces, mesh_colors
