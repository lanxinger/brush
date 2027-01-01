use crate::gaussian_splats::{Rasterizer, SplatRenderMode};
use crate::kernels::types::RasterizeUniformsLaunch;
use crate::sh::sh_coeffs_for_degree;
use brush_cube::create_tensor;
use burn::backend::TensorMetadata;
use burn::backend::ops::FloatTensorOps;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::cubecl::CubeCount;
use burn::cubecl::features::{AtomicUsage, Plane};
use burn::cubecl::ir::{ElemType, FloatKind, Type};
use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
use burn::tensor::{DType, FloatDType};
use burn_cubecl::CubeBackend;
use glam::{Vec3, uvec2};

use crate::bwd::burn_glue::{
    DeferredSplatGrads, ForwardRasterBackward, InternalSplatBwdOps, RasterizeGrads, SplatBwdOps,
    SplatGrads,
};
use crate::bwd::kernels;
use crate::shaders::helpers::ProjectUniforms;

#[cfg(all(
    feature = "native-msl",
    target_os = "macos",
    target_arch = "aarch64",
    not(target_family = "wasm")
))]
fn use_unchecked_raster_bwd() -> bool {
    use std::sync::OnceLock;

    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = crate::native_msl::option_requested(
            crate::native_msl::UNCHECKED_RASTER_BWD_ENV,
        );
        if enabled {
            tracing::warn!(
                "experimental unchecked native-MSL raster backward requested; devices without native float atomics retain bounds checks"
            );
        }
        enabled
    })
}

#[cfg(not(all(
    feature = "native-msl",
    target_os = "macos",
    target_arch = "aarch64",
    not(target_family = "wasm")
)))]
fn use_unchecked_raster_bwd() -> bool {
    // Outside native MSL builds, use upstream's default for trusted launches.
    true
}

#[cfg(all(
    feature = "native-msl",
    target_os = "macos",
    target_arch = "aarch64",
    not(target_family = "wasm")
))]
fn use_coalesced_sh_grad() -> bool {
    use std::sync::OnceLock;

    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::native_msl::option_requested(crate::native_msl::COALESCED_SH_GRAD_ENV)
    })
}

#[cfg(not(all(
    feature = "native-msl",
    target_os = "macos",
    target_arch = "aarch64",
    not(target_family = "wasm")
)))]
fn use_coalesced_sh_grad() -> bool {
    false
}

fn should_launch_unchecked(
    hard_floats: bool,
    unchecked_requested: bool,
    trusted_forward: bool,
) -> bool {
    hard_floats && unchecked_requested && trusted_forward
}

#[allow(clippy::too_many_arguments)]
fn rasterize_bwd_impl(
    out_img: FloatTensor<CubeBackend>,
    projected_splats: FloatTensor<CubeBackend>,
    compact_gid_from_isect: IntTensor<CubeBackend>,
    tile_offsets: IntTensor<CubeBackend>,
    background: Vec3,
    img_size: glam::UVec2,
    v_output: FloatTensor<CubeBackend>,
    rasterizer: Rasterizer,
    smooth_cutoff: bool,
    compute_refine_weight: bool,
    trusted_forward: bool,
) -> RasterizeGrads<CubeBackend> {
    let _span = tracing::trace_span!("rasterize_bwd").entered();

    let device = out_img.device.clone();
    let num_visible = projected_splats.shape()[0].max(1);
    let client = projected_splats.client.clone();

    // Sparse [num_visible, 10] indexed by compact_gid.
    let v_combined = CubeBackend::float_zeros([num_visible, 10].into(), &device, FloatDType::F32);

    let tile_width = rasterizer.tile_width();
    let tile_height = rasterizer.tile_height();
    let tile_bounds = uvec2(
        img_size.x.div_ceil(tile_width),
        img_size.y.div_ceil(tile_height),
    );
    let tile_offset_shape = tile_offsets.shape();
    assert_eq!(tile_offset_shape.rank(), 3, "tile offsets must be rank 3");
    assert_eq!(
        tile_offset_shape[0], tile_bounds.y as usize,
        "tile-offset height must match the selected rasterizer"
    );
    assert_eq!(
        tile_offset_shape[1], tile_bounds.x as usize,
        "tile-offset width must match the selected rasterizer"
    );
    assert_eq!(
        tile_offset_shape[2], 2,
        "tile offsets must store one start/end pair per tile"
    );

    let hard_floats = client
        .properties()
        .atomic_type_usage(Type::atomic(Type::new(ElemType::Float(FloatKind::F32))))
        .contains(AtomicUsage::Add);

    let cube_count = CubeCount::Static(tile_bounds.x, tile_bounds.y, 1);
    let cube_dim = CubeDim::new_1d(kernels::rasterize_backwards::SPLAT_BATCH);
    let uniforms = RasterizeUniformsLaunch::new(
        tile_bounds.x,
        img_size.x,
        img_size.y,
        background.x,
        background.y,
        background.z,
    );
    let unchecked_requested = trusted_forward && use_unchecked_raster_bwd();
    let use_unchecked = should_launch_unchecked(hard_floats, unchecked_requested, trusted_forward);
    if use_unchecked {
        let rgba = [img_size.y as usize, img_size.x as usize, 4];
        assert_eq!(
            out_img.shape().as_slice(),
            rgba,
            "Expected an RGBA forward image"
        );
        assert_eq!(
            v_output.shape().as_slice(),
            rgba,
            "Expected an RGBA gradient"
        );
        assert_eq!(v_output.dtype, DType::F32, "Expected an f32 image gradient");
    }

    tracing::trace_span!("RasterizeBackwards").in_scope(|| {
        use kernels::rasterize_backwards::{CasAtomicAdd, HfAtomicAdd, rasterize_backwards_kernel};
        if use_unchecked {
            // SAFETY: `trusted_forward` is only reachable through the opaque
            // `ForwardRasterBackward` produced by this crate's private autodiff bridge. The
            // selected rasterizer's tile-offset shape is asserted above, and the forward pass
            // guarantees ordered offsets bounded by the intersection buffer, valid compact IDs,
            // fixed projected rows, and matching image and gradient sizes. Image and partial
            // batch accesses remain guarded in the kernel. This path uses native float atomics,
            // not the CAS retry loop.
            unsafe {
                rasterize_backwards_kernel::launch_unchecked::<HfAtomicAdd>(
                    &client,
                    cube_count,
                    cube_dim,
                    compact_gid_from_isect.into_tensor_arg(),
                    tile_offsets.into_linear_view(),
                    projected_splats.into_tensor_arg(),
                    out_img.into_tensor_arg(),
                    v_output.into_linear_view(),
                    v_combined.clone().into_tensor_arg(),
                    uniforms,
                    smooth_cutoff,
                    compute_refine_weight,
                    tile_width,
                    tile_height,
                );
            }
        } else if hard_floats {
            rasterize_backwards_kernel::launch::<HfAtomicAdd>(
                &client,
                cube_count,
                cube_dim,
                compact_gid_from_isect.into_tensor_arg(),
                tile_offsets.into_linear_view(),
                projected_splats.into_tensor_arg(),
                out_img.into_tensor_arg(),
                v_output.into_linear_view(),
                v_combined.clone().into_tensor_arg(),
                uniforms,
                smooth_cutoff,
                compute_refine_weight,
                tile_width,
                tile_height,
            );
        } else {
            // Keep bounds checks for the CAS fallback: its weak-CAS retry loop does not meet
            // CubeCL's unchecked-launch termination contract on every target.
            rasterize_backwards_kernel::launch::<CasAtomicAdd>(
                &client,
                cube_count,
                cube_dim,
                compact_gid_from_isect.into_tensor_arg(),
                tile_offsets.into_linear_view(),
                projected_splats.into_tensor_arg(),
                out_img.into_tensor_arg(),
                v_output.into_linear_view(),
                v_combined.clone().into_tensor_arg(),
                uniforms,
                smooth_cutoff,
                compute_refine_weight,
                tile_width,
                tile_height,
            );
        }
    });

    RasterizeGrads { v_combined }
}

impl SplatBwdOps for CubeBackend {
    #[allow(clippy::too_many_arguments)]
    fn rasterize_bwd(
        out_img: FloatTensor<Self>,
        projected_splats: FloatTensor<Self>,
        compact_gid_from_isect: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        background: Vec3,
        img_size: glam::UVec2,
        v_output: FloatTensor<Self>,
        smooth_cutoff: bool,
    ) -> RasterizeGrads<Self> {
        rasterize_bwd_impl(
            out_img,
            projected_splats,
            compact_gid_from_isect,
            tile_offsets,
            background,
            img_size,
            v_output,
            Rasterizer::Legacy,
            smooth_cutoff,
            true,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_bwd_with_refine_weight(
        out_img: FloatTensor<Self>,
        projected_splats: FloatTensor<Self>,
        compact_gid_from_isect: IntTensor<Self>,
        tile_offsets: IntTensor<Self>,
        background: Vec3,
        img_size: glam::UVec2,
        v_output: FloatTensor<Self>,
        smooth_cutoff: bool,
        compute_refine_weight: bool,
    ) -> RasterizeGrads<Self> {
        rasterize_bwd_impl(
            out_img,
            projected_splats,
            compact_gid_from_isect,
            tile_offsets,
            background,
            img_size,
            v_output,
            Rasterizer::Legacy,
            smooth_cutoff,
            compute_refine_weight,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_bwd(
        transforms: FloatTensor<Self>,
        sh_coeffs: FloatTensor<Self>,
        raw_opac: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        has_min_scale: bool,
        global_from_compact_gid: IntTensor<Self>,
        project_uniforms: ProjectUniforms,
        render_mode: SplatRenderMode,
        v_combined: FloatTensor<Self>,
    ) -> SplatGrads<Self> {
        let _span = tracing::trace_span!("project_bwd").entered();

        // The screen-area regulariser only acts in this backward kernel, so we
        // stamp the weight onto the uniforms here rather than in the forward.
        let device = transforms.device.clone();
        let client = transforms.client.clone();

        let num_points = transforms.shape()[0];
        let use_materialized_sh_grad = use_coalesced_sh_grad()
            && num_points > 0
            && project_uniforms.total_splats as usize == num_points
            && project_uniforms.sh_degree <= 4
            && {
                let features = client.features();
                let properties = client.properties();
                features.plane.contains(Plane::Ops)
                    && features.plane.contains(Plane::NonUniformControlFlow)
                    && properties.hardware.plane_size_min
                        == kernels::sh_grad_materialize::PLANE_SIZE
                    && properties.hardware.plane_size_max
                        == kernels::sh_grad_materialize::PLANE_SIZE
                    && properties.hardware.max_units_per_cube
                        >= kernels::sh_grad_materialize::WG_SIZE
                    && properties.hardware.max_cube_dim.0 >= kernels::sh_grad_materialize::WG_SIZE
            };
        let mip_splat = matches!(render_mode, SplatRenderMode::Mip);

        // Compact outputs with the zero row in front (see the kernel); the
        // kernel writes every row, so no fill.
        let rows = project_uniforms.num_visible as usize + 1;
        let coeffs = sh_coeffs_for_degree(project_uniforms.sh_degree) as usize;
        let v_transforms = create_tensor([rows, 10], &device, DType::F32);
        let v_coeffs = create_tensor([rows, coeffs, 3], &device, DType::F32);
        let v_raw_opac = create_tensor([rows], &device, DType::F32);
        let v_refine_weight = create_tensor([rows], &device, DType::F32);

        let uniforms = project_uniforms.to_launch_object();
        let sh_grad_inputs = use_materialized_sh_grad.then(|| {
            (
                transforms.clone(),
                global_from_compact_gid.clone(),
                v_combined.clone(),
            )
        });
        let cube_dim = CubeDim::new_1d(kernels::project_backwards::WG_SIZE);

        tracing::trace_span!("ProjectBackwards").in_scope(|| {
            // SAFETY: rows are gated on `num_visible`, and every output has one more row
            // than that.
            unsafe {
                kernels::project_backwards::project_backwards_kernel::launch_unchecked(
                    &client,
                    calculate_cube_count_elemwise(&client, rows, cube_dim),
                    cube_dim,
                    transforms.into_linear_view(),
                    sh_coeffs.into_linear_view(),
                    raw_opac.into_linear_view(),
                    min_scale.into_linear_view(),
                    global_from_compact_gid.into_tensor_arg(),
                    v_combined.into_linear_view(),
                    v_transforms.clone().into_tensor_arg(),
                    v_coeffs.clone().into_tensor_arg(),
                    v_raw_opac.clone().into_tensor_arg(),
                    v_refine_weight.clone().into_tensor_arg(),
                    uniforms,
                    mip_splat,
                    has_min_scale,
                    project_uniforms.sh_degree,
                    project_uniforms.camera_model,
                    use_materialized_sh_grad,
                );
            }
        });

        if let Some((transforms, global_from_compact_gid, v_combined)) = sh_grad_inputs {
            // One SIMD plane writes each compact row, including row zero.
            kernels::sh_grad_materialize::materialize_sh_grad_kernel::launch(
                &client,
                calculate_cube_count_elemwise(
                    &client,
                    rows,
                    CubeDim::new_1d(kernels::sh_grad_materialize::SPLATS_PER_WG),
                ),
                CubeDim::new_1d(kernels::sh_grad_materialize::WG_SIZE),
                transforms.into_linear_view(),
                global_from_compact_gid.into_tensor_arg(),
                v_combined.into_linear_view(),
                v_coeffs.clone().into_tensor_arg(),
                project_uniforms.to_launch_object(),
                project_uniforms.sh_degree,
            );
        }

        SplatGrads {
            v_transforms,
            v_coeffs,
            v_raw_opac,
            v_refine_weight,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_bwd_deferred_sh(
        transforms: FloatTensor<Self>,
        sh_coeffs: FloatTensor<Self>,
        raw_opac: FloatTensor<Self>,
        min_scale: FloatTensor<Self>,
        has_min_scale: bool,
        global_from_compact_gid: IntTensor<Self>,
        project_uniforms: ProjectUniforms,
        render_mode: SplatRenderMode,
        v_combined: FloatTensor<Self>,
    ) -> DeferredSplatGrads<Self> {
        let _span = tracing::trace_span!("project_bwd_deferred_sh").entered();
        let device = transforms.device.clone();
        let rows = project_uniforms.num_visible as usize + 1;
        let client = transforms.client.clone();

        let v_transforms = create_tensor([rows, 10], &device, DType::F32);
        // ProjectBackwards takes the coefficient output as a storage binding,
        // but the final comptime flag removes every access on this path.
        let unused_v_coeffs = Self::float_zeros([1].into(), &device, FloatDType::F32);
        let v_raw_opac = create_tensor([rows], &device, DType::F32);
        let v_refine_weight = create_tensor([rows], &device, DType::F32);

        tracing::trace_span!("ProjectBackwardsDeferredSh").in_scope(|| {
            // SAFETY: the forward map and raster gradients have one entry per
            // visible splat. Row zero is reserved and the compile-time flag
            // excludes all reads and writes to the placeholder SH buffer.
            unsafe {
                kernels::project_backwards::project_backwards_kernel::launch_unchecked(
                    &client,
                    calculate_cube_count_elemwise(
                        &client,
                        rows,
                        CubeDim::new_1d(kernels::project_backwards::WG_SIZE),
                    ),
                    CubeDim::new_1d(kernels::project_backwards::WG_SIZE),
                    transforms.into_linear_view(),
                    sh_coeffs.into_linear_view(),
                    raw_opac.into_linear_view(),
                    min_scale.into_linear_view(),
                    global_from_compact_gid.into_tensor_arg(),
                    v_combined.into_linear_view(),
                    v_transforms.clone().into_tensor_arg(),
                    unused_v_coeffs.into_tensor_arg(),
                    v_raw_opac.clone().into_tensor_arg(),
                    v_refine_weight.clone().into_tensor_arg(),
                    project_uniforms.to_launch_object(),
                    matches!(render_mode, SplatRenderMode::Mip),
                    has_min_scale,
                    project_uniforms.sh_degree,
                    project_uniforms.camera_model,
                    true,
                );
            }
        });

        DeferredSplatGrads {
            v_transforms,
            v_raw_opac,
            v_refine_weight,
        }
    }
}

impl InternalSplatBwdOps for CubeBackend {
    fn rasterize_bwd_from_forward(input: ForwardRasterBackward<Self>) -> RasterizeGrads<Self> {
        let (
            out_img,
            projected_splats,
            compact_gid_from_isect,
            tile_offsets,
            background,
            img_size,
            v_output,
            rasterizer,
            smooth_cutoff,
            compute_refine_weight,
        ) = input.into_parts();
        rasterize_bwd_impl(
            out_img,
            projected_splats,
            compact_gid_from_isect,
            tile_offsets,
            background,
            img_size,
            v_output,
            rasterizer,
            smooth_cutoff,
            compute_refine_weight,
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::should_launch_unchecked;

    #[test]
    fn unchecked_launch_requires_forward_provenance_and_device_support() {
        assert!(!should_launch_unchecked(true, true, false));
        assert!(!should_launch_unchecked(true, false, true));
        assert!(!should_launch_unchecked(false, true, true));
        assert!(should_launch_unchecked(true, true, true));
    }
}
