use crate::camera::{calculate_jacobian_clamp_limits, max_render_theta};
use crate::{
    RenderAuxInner, SplatOps, SplatRasterizerOps,
    camera::Camera,
    dim_check::DimCheck,
    gaussian_splats::{RasterPass, Rasterizer, SplatRenderMode},
    get_tile_offset::{CHECKS_PER_ITER, get_tile_offsets},
    kernels,
    render_aux::RenderOutput,
    sh::sh_degree_from_coeffs,
    shaders,
};
use brush_cube::create_tensor;
use brush_scan::prefix_sum;
use brush_sort::radix_argsort;
use burn::backend::TensorMetadata;
use burn::backend::ops::TransactionPrimitive;
use burn::backend::ops::{FloatTensorOps, IntTensorOps, TransactionOps};
use burn::backend::tensor::FloatTensor;
use burn::cubecl::CubeCount;
use burn::cubecl::CubeDim;
use burn::cubecl::calculate_cube_count_elemwise;
use burn::tensor::{DType, FloatDType, IntDType};
use burn_cubecl::CubeBackend;
use glam::{Vec3, uvec2};
use kernels::types::RasterizeUniformsLaunch;
use std::f32::consts::PI;

#[doc(hidden)]
pub fn calc_tile_bounds(img_size: glam::UVec2) -> glam::UVec2 {
    calc_tile_bounds_for_dims(
        img_size,
        shaders::helpers::TILE_WIDTH,
        shaders::helpers::TILE_WIDTH,
    )
}

fn calc_tile_bounds_for_dims(
    img_size: glam::UVec2,
    tile_width: u32,
    tile_height: u32,
) -> glam::UVec2 {
    uvec2(
        img_size.x.div_ceil(tile_width),
        img_size.y.div_ceil(tile_height),
    )
}

impl SplatOps for CubeBackend {
    #[allow(clippy::too_many_arguments)]
    async fn render(
        camera: &Camera,
        img_size: glam::UVec2,
        transforms: FloatTensor<Self>,
        sh_coeffs: FloatTensor<Self>,
        raw_opacities: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        has_min_scale: bool,
        _refine_weight: FloatTensor<Self>,
        render_mode: SplatRenderMode,
        background: Vec3,
        pass: RasterPass,
    ) -> RenderOutput<Self> {
        <Self as SplatRasterizerOps>::render_with_rasterizer(
            camera,
            img_size,
            transforms,
            sh_coeffs,
            raw_opacities,
            min_scale,
            has_min_scale,
            1.0,
            render_mode,
            background,
            pass,
            Rasterizer::Legacy,
        )
        .await
    }
}

impl SplatRasterizerOps for CubeBackend {
    #[allow(clippy::too_many_arguments)]
    async fn render_with_rasterizer(
        camera: &Camera,
        img_size: glam::UVec2,
        transforms: FloatTensor<Self>,
        sh_coeffs: FloatTensor<Self>,
        raw_opacities: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        has_min_scale: bool,
        splat_scale: f32,
        render_mode: SplatRenderMode,
        background: Vec3,
        pass: RasterPass,
        rasterizer: Rasterizer,
    ) -> RenderOutput<Self> {
        assert!(
            img_size[0] > 0 && img_size[1] > 0,
            "Can't render images with 0 size."
        );
        let bwd_info = pass.bwd_info();
        let smooth_cutoff = pass.smooth_cutoff();
        let tile_width = rasterizer.tile_width();
        let tile_height = rasterizer.tile_height();
        let tile_size = rasterizer.tile_size();

        let dims = DimCheck::new()
            .check_dims("transforms", &transforms, &["D".into(), 10.into()])
            .check_dims("sh_coeffs", &sh_coeffs, &["D".into(), "C".into(), 3.into()])
            .check_dims("raw_opacities", &raw_opacities, &["D".into()]);
        if has_min_scale {
            dims.check_dims("min_scale", &min_scale, &["D".into()]);
        }

        let total_splats = u32::try_from(transforms.shape()[0]).expect("Too many splats");
        let sh_coeffs_per_channel = u32::try_from(sh_coeffs.shape()[1]).expect("Too many SH bases");
        let sh_degree = sh_degree_from_coeffs(sh_coeffs_per_channel);
        // All kernel offsets are u32, including the backward's extra zero row
        // and the forward rasterizer's padded edge tiles.
        let tile_bounds = calc_tile_bounds_for_dims(img_size, tile_width, tile_height);
        assert!(
            total_splats < u32::MAX / 10u32.max(sh_coeffs_per_channel * 3),
            "Too many splats for 32-bit projection offsets"
        );
        assert!(
            u64::from(tile_bounds.x) * u64::from(tile_bounds.y) <= u64::from(u32::MAX / tile_size)
                && u64::from(img_size.x) * u64::from(img_size.y) <= u64::from(u32::MAX / 4),
            "Image too large for 32-bit raster offsets"
        );
        let mip_splat = matches!(render_mode, SplatRenderMode::Mip);

        // Cull splats beyond the lens' diagonal fov with some margin, but never
        // past the angle where the distortion polynomial folds back on itself:
        // those would project mirrored into the image with huge radii.
        let half_max_render_fov =
            (((camera.fov_x as f32).hypot(camera.fov_y as f32) * 1.05).min(2.0 * PI - 1e-6) * 0.5)
                .min(max_render_theta(&camera.camera_model) as f32);
        let pinhole_params = camera.build_pinhole_params(img_size);

        let mut project_uniforms = shaders::helpers::ProjectUniforms {
            viewmat: glam::Mat4::from(camera.world_to_local()).to_cols_array_2d(),
            camera_model: camera.camera_model,
            half_max_render_fov,
            pinhole_params,
            camera_position: [camera.position.x, camera.position.y, camera.position.z, 0.0],
            img_size: img_size.into(),
            tile_bounds: tile_bounds.into(),
            sh_degree,
            total_splats,
            num_visible: 0, // num_visible — not yet known.
            log_scale_offset: splat_scale.ln(),
            splat_scale,
            jacobian_clamp_limits: calculate_jacobian_clamp_limits(
                img_size,
                pinhole_params,
                camera.camera_model,
            ),
        };

        let device = transforms.device.clone();
        let client = transforms.client.clone();

        // No projection buffer can be sliced or dispatched for an empty
        // scene. Rasterizing zero tile ranges still gives both output modes
        // their normal contracts: RGBA f32 for backward-enabled renders and
        // packed RGBA8 bits for forward-only renders.
        if total_splats == 0 {
            #[cfg(feature = "raster-census")]
            let num_tiles = tile_bounds.x * tile_bounds.y;
            let tile_offsets = Self::int_zeros(
                [tile_bounds.y as usize, tile_bounds.x as usize, 2].into(),
                &device,
                IntDType::U32,
            );
            let projected_splats = Self::float_zeros(
                [1, kernels::helpers::PROJECTED_LANES_USIZE].into(),
                &device,
                FloatDType::F32,
            );
            let compact_gid_from_isect = Self::int_zeros([1].into(), &device, IntDType::U32);
            let global_from_compact_gid = Self::int_zeros([1].into(), &device, IntDType::U32);

            // Reuse the already-resolved empty input allocation for true
            // zero-length aux tensors. Calling `float_zeros([0])` would itself
            // attempt a zero-sized fill dispatch on some CubeCL backends.
            let max_radius = Self::float_reshape(transforms.clone(), [0].into());
            let visible = if bwd_info {
                Self::float_reshape(transforms.clone(), [0].into())
            } else {
                Self::float_zeros([1].into(), &device, FloatDType::F32)
            };

            let out_dim = if bwd_info { 4 } else { 1 };
            let out_img = create_tensor(
                [img_size.y as usize, img_size.x as usize, out_dim],
                &device,
                DType::F32,
            );
            let (out_packed_arg, out_f32_arg) = if bwd_info {
                (create_tensor([1], &device, DType::U32), out_img.clone())
            } else {
                (out_img.clone(), create_tensor([1], &device, DType::F32))
            };

            tracing::trace_span!("RasterizeEmpty").in_scope(|| {
                let uniforms = RasterizeUniformsLaunch::new(
                    project_uniforms.tile_bounds[0],
                    project_uniforms.img_size[0],
                    project_uniforms.img_size[1],
                    background.x,
                    background.y,
                    background.z,
                );
                // SAFETY: every tile has an empty range, so no splat buffers
                // are read. Only in-bounds pixels write to the output.
                unsafe {
                    kernels::rasterize::rasterize_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(tile_bounds.x, tile_bounds.y, 1),
                        CubeDim::new_1d(tile_size),
                        compact_gid_from_isect.clone().into_tensor_arg(),
                        tile_offsets.clone().into_linear_view(),
                        projected_splats.clone().into_tensor_arg(),
                        out_packed_arg.into_tensor_arg(),
                        out_f32_arg.into_tensor_arg(),
                        global_from_compact_gid.clone().into_tensor_arg(),
                        visible.clone().into_tensor_arg(),
                        uniforms,
                        // Precomputed divisor for the tiles-per-row split in the
                        // per-pixel index math, including the empty-scene path.
                        project_uniforms.tile_bounds[0],
                        bwd_info,
                        smooth_cutoff,
                        tile_width,
                        tile_height,
                    );
                }
            });

            #[cfg(feature = "raster-census")]
            if bwd_info && let Some(request) = crate::raster_census::take_request() {
                let offsets = vec![0; num_tiles as usize * 2];
                let report =
                    crate::raster_census::analyze(&crate::raster_census::RasterCensusInput {
                        request,
                        img_size,
                        tile_bounds,
                        tile_width,
                        tile_height,
                        num_visible: 0,
                        num_intersections: 0,
                        smooth_cutoff,
                        pre_offsets: &offsets,
                        post_offsets: &offsets,
                        compact_gid_from_isect: &[],
                        projected_splats: &[],
                    })
                    .expect("empty raster census analysis failed");
                crate::raster_census::emit(&report);
            }

            return RenderOutput {
                out_img,
                aux: RenderAuxInner {
                    num_visible: 0,
                    num_intersections: 0,
                    visible,
                    opacities: max_radius.clone(),
                    max_radius,
                    tile_offsets,
                    img_size,
                },
                projected_splats,
                compact_gid_from_isect,
                project_uniforms,
                compact_from_global: brush_cube::create_tensor_from_slice::<u32>(
                    &[],
                    &device,
                    DType::U32,
                ),
                global_from_compact_gid,
            };
        }

        let (
            global_from_presort_gid,
            compact_from_global,
            opacities,
            depths,
            intersect_counts,
            max_radius,
            num_visible_buf,
            num_intersections_buf,
        ) = {
            let project_uniforms: &shaders::helpers::ProjectUniforms = &project_uniforms;
            let _span = tracing::trace_span!("ProjectSplats").entered();

            let total_splats = project_uniforms.total_splats as usize;
            let num_visible_buf = Self::int_zeros([1].into(), &device, IntDType::U32);
            // Count plus a sticky overflow flag, read back together below.
            let num_intersections_buf = Self::int_zeros([2].into(), &device, IntDType::U32);
            let intersect_counts = Self::int_zeros([total_splats].into(), &device, IntDType::U32);
            let max_radius = Self::float_zeros([total_splats].into(), &device, FloatDType::F32);

            let global_from_presort_gid = create_tensor([total_splats], &device, DType::U32);
            // Forward projection never accesses the inverse-map placeholder.
            // Backward writes every entry, so its full map needs no zero-fill.
            let inverse_map_len = if bwd_info { total_splats } else { 1 };
            let compact_from_global = create_tensor([inverse_map_len], &device, DType::U32);
            let opacities = create_tensor([total_splats], &device, DType::F32);
            let depths = create_tensor([total_splats], &device, DType::F32);

            let uniforms = project_uniforms.to_launch_object();
            let cube_dim = CubeDim::new_1d(kernels::project_forward::WG_SIZE);

            // SAFETY: splats index up to `total_splats`, the length `DimCheck` checked
            // and the outputs are created with; `write_id` counts the same splats.
            unsafe {
                kernels::project_forward::project_forward_kernel::launch_unchecked(
                    &client,
                    calculate_cube_count_elemwise(&client, total_splats, cube_dim),
                    cube_dim,
                    transforms.clone().into_linear_view(),
                    raw_opacities.clone().into_linear_view(),
                    min_scale.clone().into_linear_view(),
                    global_from_presort_gid.clone().into_tensor_arg(),
                    compact_from_global.clone().into_tensor_arg(),
                    opacities.clone().into_tensor_arg(),
                    depths.clone().into_tensor_arg(),
                    num_visible_buf.clone().into_tensor_arg(),
                    intersect_counts.clone().into_tensor_arg(),
                    num_intersections_buf.clone().into_tensor_arg(),
                    max_radius.clone().into_tensor_arg(),
                    uniforms,
                    mip_splat,
                    has_min_scale,
                    bwd_info,
                    camera.camera_model,
                    tile_width,
                    tile_height,
                );
            }
            (
                global_from_presort_gid,
                compact_from_global,
                opacities,
                depths,
                intersect_counts,
                max_radius,
                num_visible_buf,
                num_intersections_buf,
            )
        };

        // Read both atomic counts in one transaction BEFORE the sort.
        let (num_visible, num_intersections) = {
            let tp = TransactionPrimitive::<Self>::new(
                vec![],
                vec![],
                vec![num_visible_buf, num_intersections_buf],
                vec![],
            );
            let data = <Self as TransactionOps<Self>>::tr_execute(tp)
                .await
                .expect("Failed to read counts");
            let num_visible = data.read_ints[0]
                .clone()
                .try_into_vec::<u32>()
                .expect("num_visible")[0];
            let counts = data.read_ints[1]
                .clone()
                .try_into_vec::<u32>()
                .expect("num_intersections");
            assert_eq!(
                counts[1], 0,
                "Too many splat-tile intersections for 32-bit offsets"
            );
            (num_visible, counts[0])
        };

        project_uniforms.num_visible = num_visible;

        let num_visible_sz = (num_visible as usize).max(1);

        let global_from_compact_gid = if num_visible == 0 {
            // The one padding slot was never written, and CUDA doesn't zero
            // new buffers, so the gather below would use garbage as an index.
            Self::int_zeros([1].into(), &device, IntDType::U32)
        } else {
            let depths = Self::float_slice(depths, &[(0..num_visible_sz).into()]);
            let global_from_presort_gid =
                Self::int_slice(global_from_presort_gid, &[(0..num_visible_sz).into()]);
            let (_, global_from_compact_gid) = tracing::trace_span!("DepthSort")
                .in_scope(|| radix_argsort(depths, global_from_presort_gid, 32));
            global_from_compact_gid
        };
        let compact_counts = Self::int_gather(0, intersect_counts, global_from_compact_gid.clone());
        let cum_tiles_hit =
            tracing::trace_span!("PrefixSumGaussHits").in_scope(|| prefix_sum(compact_counts));
        let projected_splats = create_tensor(
            [num_visible_sz, kernels::helpers::PROJECTED_LANES_USIZE],
            &device,
            DType::F32,
        );
        tracing::trace_span!("ProjectVisible").in_scope(|| {
            let uniforms = project_uniforms.to_launch_object();
            let cube_dim = CubeDim::new_1d(kernels::project_visible::WG_SIZE);
            // SAFETY: `global_from_compact_gid` holds `num_visible` valid splat ids, and
            // the outputs have one row per id.
            unsafe {
                kernels::project_visible::project_visible_kernel::launch_unchecked(
                    &client,
                    calculate_cube_count_elemwise(&client, num_visible as usize, cube_dim),
                    cube_dim,
                    transforms.into_linear_view(),
                    sh_coeffs.into_linear_view(),
                    raw_opacities.into_linear_view(),
                    min_scale.into_linear_view(),
                    global_from_compact_gid.clone().into_tensor_arg(),
                    compact_from_global.clone().into_tensor_arg(),
                    projected_splats.clone().into_tensor_arg(),
                    uniforms,
                    mip_splat,
                    has_min_scale,
                    bwd_info,
                    sh_degree,
                    camera.camera_model,
                );
            }
        });
        let num_tiles = tile_bounds.x * tile_bounds.y;
        let buffer_size = (num_intersections as usize).max(1);
        let tile_id_from_isect = create_tensor([buffer_size], &device, DType::U32);
        let compact_gid_from_isect = create_tensor([buffer_size], &device, DType::U32);
        tracing::trace_span!("MapGaussiansToIntersect").in_scope(|| {
            let cube_dim = CubeDim::new_1d(kernels::map_gaussians::WG_SIZE);
            // SAFETY: each splat stays inside its slots from the prefix sum, which add
            // up to `num_intersections`.
            unsafe {
                kernels::map_gaussians::map_gaussians_to_intersect_kernel::launch_unchecked(
                    &client,
                    calculate_cube_count_elemwise(&client, num_visible as usize, cube_dim),
                    cube_dim,
                    projected_splats.clone().into_tensor_arg(),
                    cum_tiles_hit.clone().into_tensor_arg(),
                    tile_id_from_isect.clone().into_tensor_arg(),
                    compact_gid_from_isect.clone().into_tensor_arg(),
                    project_uniforms.tile_bounds[0],
                    project_uniforms.tile_bounds[1],
                    num_visible,
                    tile_width,
                    tile_height,
                );
            }
        });
        let bits = u32::BITS - num_tiles.leading_zeros();
        let (tile_id_from_isect, compact_gid_from_isect) = tracing::trace_span!("Tile sort")
            .in_scope(|| radix_argsort(tile_id_from_isect, compact_gid_from_isect, bits));
        let cube_dim = CubeDim::new_1d(256);
        let tile_offsets = Self::int_zeros(
            [tile_bounds.y as usize, tile_bounds.x as usize, 2].into(),
            &device,
            IntDType::U32,
        );
        tracing::trace_span!("GetTileOffsets").in_scope(|| {
            // SAFETY: reads are gated on `num_intersections`, writes on `num_tiles`.
            unsafe {
                get_tile_offsets::launch_unchecked(
                    &client,
                    calculate_cube_count_elemwise(
                        &client,
                        num_intersections as usize,
                        CubeDim::new_1d(cube_dim.x * CHECKS_PER_ITER),
                    ),
                    cube_dim,
                    num_intersections,
                    num_tiles,
                    tile_id_from_isect.into_tensor_arg(),
                    tile_offsets.clone().into_linear_view(),
                );
            }
        });
        #[cfg(feature = "raster-census")]
        let raster_census_capture = if bwd_info {
            if let Some(request) = crate::raster_census::take_request() {
                let tp = TransactionPrimitive::<Self>::new(
                    vec![],
                    vec![],
                    vec![tile_offsets.clone()],
                    vec![],
                );
                let data = <Self as TransactionOps<Self>>::tr_execute(tp)
                    .await
                    .expect("failed to read pre-raster tile offsets for raster census");
                let pre_offsets = data.read_ints[0]
                    .clone()
                    .try_into_vec::<u32>()
                    .expect("raster census tile offsets must be u32");
                Some((request, pre_offsets))
            } else {
                None
            }
        } else {
            None
        };
        let out_dim = if bwd_info { 4 } else { 1 };
        let out_img = create_tensor(
            [img_size.y as usize, img_size.x as usize, out_dim],
            &device,
            DType::F32,
        );
        let (out_packed_arg, out_f32_arg) = if bwd_info {
            (create_tensor([1], &device, DType::U32), out_img.clone())
        } else {
            (out_img.clone(), create_tensor([1], &device, DType::F32))
        };
        let total_splats = project_uniforms.total_splats as usize;
        let visible = if bwd_info {
            Self::float_zeros([total_splats].into(), &device, FloatDType::F32)
        } else {
            // Zero-init the dummy — `create_tensor` doesn't initialise, and
            // validate() may read this tensor to check its invariants.
            // Using `float_zeros` makes that read a well-defined no-op.
            Self::float_zeros([1].into(), &device, FloatDType::F32)
        };
        tracing::trace_span!("Rasterize").in_scope(|| {
            let uniforms = RasterizeUniformsLaunch::new(
                project_uniforms.tile_bounds[0],
                project_uniforms.img_size[0],
                project_uniforms.img_size[1],
                background.x,
                background.y,
                background.z,
            );
            // One cube per tile, one thread per pixel in it.
            let cube_dim = CubeDim::new_1d(tile_size);
            // SAFETY: exactly one cube per tile, `tile_offsets` ranges lie inside the
            // intersections, and pixel writes are gated on the image size.
            unsafe {
                kernels::rasterize::rasterize_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(tile_bounds.x, tile_bounds.y, 1),
                    cube_dim,
                    compact_gid_from_isect.clone().into_tensor_arg(),
                    tile_offsets.clone().into_linear_view(),
                    projected_splats.clone().into_tensor_arg(),
                    out_packed_arg.into_tensor_arg(),
                    out_f32_arg.into_tensor_arg(),
                    global_from_compact_gid.clone().into_tensor_arg(),
                    visible.clone().into_tensor_arg(),
                    uniforms,
                    // Precomputed divisor for the tiles-per-row split in the
                    // per-pixel index math.
                    project_uniforms.tile_bounds[0],
                    bwd_info,
                    smooth_cutoff,
                    tile_width,
                    tile_height,
                );
            }
        });
        #[cfg(feature = "raster-census")]
        if let Some((request, pre_offsets)) = raster_census_capture {
            let tp = TransactionPrimitive::<Self>::new(
                vec![projected_splats.clone()],
                vec![],
                vec![compact_gid_from_isect.clone(), tile_offsets.clone()],
                vec![],
            );
            let data = <Self as TransactionOps<Self>>::tr_execute(tp)
                .await
                .expect("failed to read raster census inputs");
            let projected_splats_host = data.read_floats[0]
                .clone()
                .try_into_vec::<f32>()
                .expect("raster census projected splats must be f32");
            let compact_gid_from_isect_host = data.read_ints[0]
                .clone()
                .try_into_vec::<u32>()
                .expect("raster census compact IDs must be u32");
            let post_offsets = data.read_ints[1]
                .clone()
                .try_into_vec::<u32>()
                .expect("raster census tile offsets must be u32");
            let report = crate::raster_census::analyze(&crate::raster_census::RasterCensusInput {
                request,
                img_size,
                tile_bounds,
                tile_width,
                tile_height,
                num_visible,
                num_intersections,
                smooth_cutoff,
                pre_offsets: &pre_offsets,
                post_offsets: &post_offsets,
                compact_gid_from_isect: &compact_gid_from_isect_host,
                projected_splats: &projected_splats_host,
            })
            .expect("raster census analysis failed");
            crate::raster_census::emit(&report);
        }
        RenderOutput {
            out_img,
            aux: RenderAuxInner {
                num_visible,
                num_intersections,
                visible,
                max_radius,
                opacities,
                tile_offsets,
                img_size,
            },
            projected_splats,
            compact_gid_from_isect,
            project_uniforms,
            global_from_compact_gid,
            compact_from_global,
        }
    }
}
