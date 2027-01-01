//! Map per-splat tile counts to per-intersection (tile_id, compact_gid)
//! pairs.

use burn::cubecl;
use burn::cubecl::cube;
use burn::cubecl::prelude::*;

use super::helpers::{compute_bbox_extent, get_tile_bbox, read_main_splat, tile_row_span};

pub const WG_SIZE: u32 = 256;

#[cube(launch_unchecked)]
pub fn map_gaussians_to_intersect_kernel(
    projected: &Tensor<f32>,
    splat_cum_hit_counts: &Tensor<u32>,
    tile_id_from_isect: &mut Tensor<u32>,
    compact_gid_from_isect: &mut Tensor<u32>,
    tile_bw: u32,
    tile_bh: u32,
    num_visible: u32,
    #[comptime] tile_width: u32,
    #[comptime] tile_height: u32,
) {
    let compact_gid = ABSOLUTE_POS as u32;
    if compact_gid >= num_visible {
        terminate!();
    }

    let (xy_x, xy_y, conic, opac) = read_main_splat(projected, compact_gid);

    let power_threshold = f32::ln(opac * 255.0f32);
    let (ex, ey) = compute_bbox_extent(conic, power_threshold);
    let bb = get_tile_bbox(
        xy_x,
        xy_y,
        ex,
        ey,
        tile_bw,
        tile_bh,
        tile_width,
        tile_height,
    );

    // Inclusive prefix sum: use cum[compact_gid - 1] as base (or 0 for first).
    // Index with `max(compact_gid, 1) - 1` so the read is always in-bounds.
    let prev_idx = max(compact_gid, 1u32) - 1u32;
    let base_isect_id = select(
        compact_gid == 0u32,
        0u32,
        splat_cum_hit_counts[prev_idx as usize],
    );
    // Slot budget reserved for this splat in PF. PF ran the same
    // `tile_row_span` walk, so the emission loop below should count the same
    // tiles. But the two dispatches go through separate shader optimisation
    // passes, so cap emission at `pf_count` and pad any leftover budget (belt
    // and suspenders).
    let pf_count = splat_cum_hit_counts[compact_gid as usize] - base_isect_id;

    // Tile id past the valid range — radix-sorts after every real tile
    // and lives outside `tile_offsets`, so the rasterize pass never
    // visits these padded slots.
    let sentinel_tile_id = tile_bw * tile_bh;

    // Match PF's row-by-row walk. Stop as soon as the reserved output budget
    // is full (including a zero budget).
    let mut num_tiles_hit = 0u32;
    let mut ty = bb.min_y;
    while ty < bb.max_y && num_tiles_hit < pf_count {
        let (lo, hi) = tile_row_span(bb, ty, xy_x, xy_y, conic, ex, ey, tile_width, tile_height);
        let mut tx = lo;
        while tx < hi && num_tiles_hit < pf_count {
            let isect_id = base_isect_id + num_tiles_hit;
            tile_id_from_isect[isect_id as usize] = tx + ty * tile_bw;
            compact_gid_from_isect[isect_id as usize] = compact_gid;
            num_tiles_hit += 1u32;
            tx += 1u32;
        }
        ty += 1u32;
    }

    // Pad the leftover budget with sentinel rows so no slot in
    // `[base_isect_id, base_isect_id + pf_count)` is left uninitialised.
    // Usually `num_tiles_hit == pf_count`; the fallback covers any difference
    // between the separately optimised project and map shaders without a
    // second full tile traversal.
    for pad_idx in num_tiles_hit..pf_count {
        let isect_id = base_isect_id + pad_idx;
        tile_id_from_isect[isect_id as usize] = sentinel_tile_id;
        compact_gid_from_isect[isect_id as usize] = compact_gid;
    }
}
