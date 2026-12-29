import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::{
    render::{
        mesh_view_bindings::{
            view,
            depth_prepass_texture,
            deferred_prepass_texture,
        },
        pbr_functions,
        pbr_types,
        view_transformations::{
            frag_coord_to_ndc,
            frag_coord_to_uv,
            position_ndc_to_world,
        },
    },
    deferred::{
        functions::pbr_input_from_deferred_gbuffer,
        types as pbr_deferred_types,
    },
    prepass::utils as prepass_utils,
};
import bevy_render::{
    maths::orthonormalize,
    utils::{octahedral_decode, octahedral_encode},
};
import package::common::{
    color_sampler,
    color_texture,
    ssr_brightness_weight,
    ssr_clamp_to_viewport,
    ssr_fade,
    ssr_has_gbuffer,
    ssr_plane_depth,
    ssr_settings,
    ssr_trace_texel_to_pixel,
    ssr_trace_texture,
    ssr_uv_to_depth_texel,
    ssr_view_z,
    ssr_world_position,
    MAX_HALF_FLOAT,
    SSR_DEPTH_PRECISION,
    SSR_MIN_DEPTH,
};
import package::lobe::{
    ssr_flat_lobe,
    ssr_lobe_reach,
    ssr_lobe_sigma,
    ssr_long_axis,
    ssr_pack_surface,
    ssr_rays_match,
    SsrLobe,
    SSR_BLUR_PER_SIGMA,
};
import package::ray::{
    ssr_clamp_history_position,
    ssr_history,
    ssr_history_position,
    ssr_history_texture,
    ssr_raymarch,
    ssr_sample_ray,
};
import package::raymarch::{is_orthographic, DepthRayMarchResult};

/// Each texel stores the ray rather than the reflected color, so that nearby
/// pixels can reweight it by their own BRDF:
///
/// * X is the ray's direction, octahedral-encoded as two 16-bit unorms.
///
/// * Y is the world-space distance to the hit, or -1 for a miss.
///
/// * Z is the PDF of the ray's direction, or zero for a mirror ray. In
///   approximate mode, it's the output of `ssr_pack_surface` instead.
///
/// * W is the traced pixel's NDC depth, or zero if it wasn't traced.
///
/// Y, Z, and W are the bits of an `f32`, except for Z in approximate mode.
@if(!SSR_APPROXIMATE)
@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<u32> {
    return ssr_trace(in).ray;
}

struct ApproximateTraceOutput {
    @location(0) ray: vec4<u32>,
    @location(1) reflection_level_0: vec4<f32>,
    @location(2) distance_level_0: vec4<f32>,
}

/// Like above, except that Y is the texture coordinates of the hit, or 0 for a miss.
@if(SSR_TRACE_ROUGH)
@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<u32> {
    let traced = ssr_trace(in);
    return vec4(traced.ray.x, select(0u, pack2x16unorm(traced.hit_uv), traced.hit), traced.ray.zw);
}

@if(SSR_APPROXIMATE && !SSR_TRACE_ROUGH)
@fragment
fn fragment(in: FullscreenVertexOutput) -> ApproximateTraceOutput {
    let traced = ssr_trace(in);
    var output: ApproximateTraceOutput;
    output.ray = traced.ray;
    if (traced.hit) {
        var last = vec4(0.0);
        @if(SSR_HISTORY) { last = ssr_history_color(traced.hit_uv); }
        if (last.a > 0.0) {
            output.reflection_level_0 = vec4(last.rgb, 1.0);
        } else {
            // Bilinear filtering would blend in the background at silhouettes.
            output.reflection_level_0 = vec4(ssr_hit_color(ssr_uv_to_depth_texel(traced.hit_uv)), 1.0);
        }
        output.distance_level_0.x = traced.contact_distance;
        output.distance_level_0.z = traced.blur_log2;
    }
    if (traced.ray.w != 0u) {
        output.distance_level_0.y = 1.0;
        output.distance_level_0.w = ssr_plane_depth(bitcast<f32>(traced.ray.w));
    }
    return output;
}

struct SsrTraceResult {
    ray: vec4<u32>,
    hit: bool,
    hit_uv: vec2<f32>,
    blur_log2: f32,
    /// Where the hit object touches the surface, in trace texels.
    contact_distance: f32,
}

fn ssr_trace(in: FullscreenVertexOutput) -> SsrTraceResult {
    let not_traced = SsrTraceResult();

    var texel = vec2<i32>(in.position.xy);
    @if(SSR_TRACE_ROUGH) { texel *= 2; }
    let pixel = vec2<f32>(ssr_trace_texel_to_pixel(texel)) + 0.5;
    if any(pixel < view.main_pass_viewport.xy) ||
        any(pixel >= view.main_pass_viewport.xy + view.main_pass_viewport.zw) {
        return not_traced;
    }

    var frag_coord = vec4(pixel, 0.0, 1.0);
    frag_coord.z = prepass_utils::prepass_depth(frag_coord, 0u);
    if (frag_coord.z <= 0.0) {
        return not_traced;
    }

    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    if (!ssr_has_gbuffer(gbuffer)) {
        return not_traced;
    }
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);
    if ((pbr_input.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT) != 0u) {
        return not_traced;
    }

    let fade = ssr_fade(pbr_input.material.perceptual_roughness, frag_coord_to_uv(frag_coord.xy));
    if (fade == 0.0) {
        return not_traced;
    }

    @if(SSR_TRACE_ROUGH) {
        if (!ssr_traces_fewer_rays(pbr_input.material.perceptual_roughness)) {
            return not_traced;
        }
    }

    // Index the noise by trace texel rather than by pixel, so that neighboring
    // rays form a blue noise pattern.
    let ray = ssr_sample_ray(pbr_input, in.position.xy);
    var result: DepthRayMarchResult;
    var reused = false;
    @if(SSR_APPROXIMATE && !SSR_TRACE_ROUGH) {
        if (ssr_traces_fewer_rays(pbr_input.material.perceptual_roughness)) {
            reused = ssr_reuse_rough_rays(texel, pbr_input, &result);
        }
    }
    if (!reused) {
        result = ssr_raymarch(ray.R, pbr_input.world_position.xyz, pbr_input.N, ray.jitter, 0.0);
    }
    var hit_distance = -1.0;
    if (result.hit) {
        hit_distance = distance(ssr_world_position(result.hit_uv), pbr_input.world_position.xyz);
    }
    var traced: SsrTraceResult;
    traced.hit = result.hit;
    traced.hit_uv = result.hit_uv;
    traced.ray = vec4(
        pack2x16unorm(octahedral_encode(ray.R)),
        bitcast<u32>(hit_distance),
        bitcast<u32>(ray.pdf),
        bitcast<u32>(max(frag_coord.z, SSR_MIN_DEPTH)),
    );
    @if(SSR_APPROXIMATE) {
        var lobe = ssr_flat_lobe(ssr_long_axis(pbr_input.N, pbr_input.V));
        @if(!SSR_TRACE_ROUGH)
        if (result.hit) {
            lobe = ssr_curved_lobe(lobe, vec2<i32>(pixel), pbr_input, frag_coord.z, ray.R, hit_distance);
            // Excludes roughness, since each pixel applies its own.
            let reach = lobe.width_scale * ssr_lobe_reach(hit_distance, ssr_view_z(frag_coord.z));
            traced.blur_log2 = log2(max(SSR_BLUR_PER_SIGMA * reach, 1e-3));
            // An upright object and its reflection are mirror images about where
            // they touch, so on screen that's about halfway to the hit.
            let ray_length = length(result.hit_uv * vec2<f32>(textureDimensions(depth_prepass_texture)) - pixel)
                / f32(ssr_settings.trace_block_size);
            traced.contact_distance = max(0.5 * ray_length, 1.0);
        }
        traced.ray.z = ssr_pack_surface(pbr_input.material.perceptual_roughness, lobe);
    }
    return traced;
}

/// Rougher surfaces blur their reflections enough to hide the lower resolution.
const SSR_ROUGH_TRACE_START: f32 = 0.25;

/// At quarter resolution, tracing even fewer rays made reflections less accurate.
@if(SSR_APPROXIMATE)
fn ssr_traces_fewer_rays(perceptual_roughness: f32) -> bool {
    return perceptual_roughness >= SSR_ROUGH_TRACE_START && ssr_settings.trace_block_size <= 2u;
}

/// Returns false if the rays around this texel are too different to interpolate.
///
/// Interpolating the distances to the hits instead left bright specks around objects.
@if(SSR_APPROXIMATE && !SSR_TRACE_ROUGH)
fn ssr_reuse_rough_rays(
    texel: vec2<i32>,
    pbr_input: pbr_types::PbrInput,
    result: ptr<function, DepthRayMarchResult>,
) -> bool {
    let first = texel / 2;
    let between = texel & vec2(1);
    if (any(first + between >= vec2<i32>(textureDimensions(ssr_trace_texture)))) {
        return false;
    }
    var hit_uv = vec2(0.0);
    var depth = 0.0;
    var nearest = 0.0;
    var furthest = 1e9;
    var hits = 0;
    for (var y = 0; y <= between.y; y += 1) {
        for (var x = 0; x <= between.x; x += 1) {
            let rough_texel = first + vec2(x, y);
            let ray = textureLoad(ssr_trace_texture, rough_texel, 0);
            if (!ssr_rays_match(2 * rough_texel, ray, pbr_input)) {
                return false;
            }
            if (ray.y != 0u) {
                let ray_hit_uv = unpack2x16unorm(ray.y);
                let ray_depth = textureLoad(depth_prepass_texture, ssr_uv_to_depth_texel(ray_hit_uv), 0);
                hit_uv += ray_hit_uv;
                depth += ray_depth;
                nearest = max(nearest, ray_depth);
                furthest = min(furthest, ray_depth);
                hits += 1;
            }
        }
    }
    if (hits == 0) {
        return true;
    }
    let count = (1 + between.x) * (1 + between.y);
    if (hits < count) {
        return false;
    }
    hit_uv /= f32(count);
    depth /= f32(count);
    // Depth is linear across a plane, so a different one belongs to another object.
    let hit_depth = textureLoad(depth_prepass_texture, ssr_uv_to_depth_texel(hit_uv), 0);
    if (abs(hit_depth - depth) > 0.25 * (nearest - furthest) + SSR_DEPTH_PRECISION * depth) {
        return false;
    }
    (*result).hit = true;
    (*result).hit_uv = hit_uv;
    return true;
}

/// Relative to level 0's own blur.
const SSR_MIN_CURVED_BLUR: f32 = 4.0;

struct SsrNeighbor {
    pixel: vec2<i32>,
    depth: f32,
    /// 1 after the traced pixel, or -1 before it.
    side: f32,
}

/// A fixed neighbor could be across a depth edge.
fn ssr_closest_neighbor(pixel: vec2<i32>, depth: f32, axis: vec2<i32>) -> SsrNeighbor {
    let offset = axis * i32(ssr_settings.trace_block_size);
    let before = ssr_clamp_to_viewport(pixel - offset);
    let after = ssr_clamp_to_viewport(pixel + offset);
    let depth_before = textureLoad(depth_prepass_texture, before, 0);
    let depth_after = textureLoad(depth_prepass_texture, after, 0);
    if (all(after == pixel) ||
        (any(before != pixel) && abs(depth_before - depth) < abs(depth_after - depth))) {
        return SsrNeighbor(before, depth_before, -1.0);
    }
    return SsrNeighbor(after, depth_after, 1.0);
}

struct SsrEllipse {
    length: f32,
    width: f32,
    angle: f32,
}

/// `a` and `b` are conjugate radii.
fn ssr_spanned_ellipse(a: vec2<f32>, b: vec2<f32>) -> SsrEllipse {
    let xx = a.x * a.x + b.x * b.x;
    let yy = a.y * a.y + b.y * b.y;
    let xy = a.x * a.y + b.x * b.y;
    let longest = sqrt(0.5 * (xx + yy) + length(vec2(0.5 * (xx - yy), xy)));
    let area = abs(a.x * b.y - a.y * b.x);
    return SsrEllipse(longest, area / longest, 0.5 * atan2(2.0 * xy, xx - yy));
}

/// A convex mirror minifies its reflection, and a cylinder only does so around its axis.
/// Without this, lights reflected in a car's fender turn into wide blobs.
fn ssr_curved_lobe(
    flat_lobe: SsrLobe,
    pixel: vec2<i32>,
    pbr_input: pbr_types::PbrInput,
    depth: f32,
    R: vec3<f32>,
    hit_distance: f32,
) -> SsrLobe {
    let landing = orthonormalize(R);
    var curved_jacobian: mat2x2<f32>;
    var flat_jacobian: mat2x2<f32>;
    for (var axis = 0; axis < 2; axis += 1) {
        let neighbor = ssr_closest_neighbor(pixel, depth, select(vec2(0, 1), vec2(1, 0), axis == 0));
        if (neighbor.depth <= 0.0) {
            return flat_lobe;
        }
        let gbuffer = textureLoad(deferred_prepass_texture, neighbor.pixel, 0);
        if (!ssr_has_gbuffer(gbuffer)) {
            return flat_lobe;
        }
        let neighbor_P = position_ndc_to_world(
            frag_coord_to_ndc(vec4(vec2<f32>(neighbor.pixel) + 0.5, neighbor.depth, 1.0)));
        let neighbor_N = octahedral_decode(pbr_deferred_types::unpack_24bit_normal(gbuffer.a));
        let neighbor_V = pbr_functions::calculate_view(vec4(neighbor_P, 1.0), is_orthographic());
        let moved = neighbor_P - pbr_input.world_position.xyz;
        curved_jacobian[axis] = neighbor.side
            * ((moved + hit_distance * (reflect(-neighbor_V, neighbor_N) - R)) * landing).xy;
        flat_jacobian[axis] = neighbor.side
            * ((moved + hit_distance * (reflect(-neighbor_V, pbr_input.N) - R)) * landing).xy;
    }
    let area = determinant(curved_jacobian);
    // Negated so that NaN also takes this branch.
    if !(abs(area) > 1e-6 * abs(determinant(flat_jacobian))) {
        return flat_lobe;
    }
    let to_screen = mat2x2(curved_jacobian[1].y, -curved_jacobian[0].y, -curved_jacobian[1].x, curved_jacobian[0].x) * flat_jacobian;
    let ellipse = ssr_spanned_ellipse(
        to_screen * flat_lobe.axis / area,
        to_screen * vec2(-flat_lobe.axis.y, flat_lobe.axis.x) * flat_lobe.aspect / area,
    );
    // Rays are too sparse to resolve a narrower lobe, and thin curved parts would flicker.
    let flat_width = SSR_BLUR_PER_SIGMA * flat_lobe.aspect
        * ssr_lobe_sigma(hit_distance, ssr_view_z(depth), pbr_input.material.perceptual_roughness);
    let min_width = min(flat_lobe.aspect / max(flat_width / SSR_MIN_CURVED_BLUR, 1.0), ellipse.length);
    let lobe_width = clamp(ellipse.width, min_width, max(flat_lobe.aspect, min_width));
    // The number of samples grows with the anisotropy, so limit it to 4:1, or to the flat
    // surface's if that's higher.
    let lobe_length = max(min(min(ellipse.length, 1.0), lobe_width / min(flat_lobe.aspect, 0.25)), lobe_width);
    // Flat surfaces keep their exact axis, which `ssr_pack_surface` would round.
    if (abs(lobe_length - 1.0) < 0.02 && abs(lobe_width - flat_lobe.aspect) < 0.02 * flat_lobe.aspect) {
        return flat_lobe;
    }
    return SsrLobe(
        min(lobe_width / flat_lobe.aspect, 1.0),
        min(lobe_width / lobe_length, 1.0),
        vec2(cos(ellipse.angle), sin(ellipse.angle)),
        lobe_width >= flat_lobe.aspect && lobe_length >= 1.0,
    );
}

/// This runs before antialiasing, so many rays can hit the same bright, aliased pixel
/// and spread it over a large area.
fn ssr_hit_color(texel: vec2<i32>) -> vec3<f32> {
    let hit_z = ssr_view_z(textureLoad(depth_prepass_texture, texel, 0));
    var color = vec3(0.0);
    var total = 0.0;
    for (var i = 0; i < 9; i += 1) {
        let other = ssr_clamp_to_viewport(texel + vec2(i % 3, i / 3) - 1);
        let z = ssr_view_z(textureLoad(depth_prepass_texture, other, 0));
        if (abs(z - hit_z) > ssr_settings.thickness) {
            continue;
        }
        let c = min(textureLoad(color_texture, other, 0).rgb, vec3(MAX_HALF_FLOAT));
        let weight = ssr_brightness_weight(c);
        color += weight * c;
        total += weight;
    }
    return color / total;
}

/// With fewer samples than pixels per ray, or with unequal weights, small lights flicker as
/// they move between rays.
fn ssr_history_color(hit_uv: vec2<f32>) -> vec4<f32> {
    // The history is at half resolution, where bilinear filtering covers a block
    // of 2x2 pixels.
    if (ssr_settings.trace_block_size <= 2u) {
        return ssr_history(hit_uv);
    }
    // 4 samples a history texel apart cover one of 4x4.
    let position = ssr_history_position(hit_uv);
    let size = vec2<f32>(textureDimensions(ssr_history_texture));
    let hit_pixel = hit_uv * vec2<f32>(textureDimensions(depth_prepass_texture));
    let hit_z = ssr_view_z(textureLoad(depth_prepass_texture, ssr_uv_to_depth_texel(hit_uv), 0));
    var sum = vec4(0.0);
    var fallback = vec4(0.0);
    for (var i = 0; i < 4; i += 1) {
        // In history texels.
        let offset = vec2<f32>(vec2(i & 1, i >> 1u)) - 0.5;
        let uv = ssr_clamp_history_position(position + offset) / size;
        let color = textureSampleLevel(ssr_history_texture, color_sampler, uv, 0.0);
        if (color.a == 0.0) {
            return vec4(0.0);
        }
        // Leave out samples that reach past the edge of what the ray hit. A light
        // behind it can be bright enough to outshine it even from a corner.
        let first_pixel = vec2<i32>(floor(hit_pixel + 2.0 * offset - 0.5));
        var is_same_surface = true;
        for (var j = 0; j < 4; j += 1) {
            let pixel = ssr_clamp_to_viewport(first_pixel + vec2(j & 1, j >> 1u));
            let z = ssr_view_z(textureLoad(depth_prepass_texture, pixel, 0));
            is_same_surface = is_same_surface && abs(z - hit_z) <= ssr_settings.thickness;
        }
        if (is_same_surface) {
            sum += vec4(color.rgb, 1.0);
        }
        fallback += ssr_brightness_weight(color.rgb) * vec4(color.rgb, 1.0);
    }
    if (sum.a == 0.0) {
        sum = fallback;
    }
    return vec4(sum.rgb / sum.a, 1.0);
}
