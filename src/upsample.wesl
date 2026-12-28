//! Reconstructs full-resolution reflections from rays traced at reduced
//! resolution.

import bevy_pbr::render::{
    mesh_view_bindings::{depth_prepass_texture, view},
    pbr_lighting as lighting,
    pbr_types,
    utils,
    view_transformations::{
        depth_ndc_to_view_z,
        frag_coord_to_ndc,
        position_ndc_to_world,
        position_world_to_ndc,
    },
};
import bevy_render::utils::octahedral_decode;
import package::common::{
    ssr_sample_color,
    ssr_blue_noise,
    ssr_has_blue_noise,
    ssr_noise_seed,
    ssr_ray_roughness,
    ssr_settings,
    ssr_trace_coord,
    ssr_trace_texture,
    ssr_traced_frag_coord,
    ssr_uv_to_depth_texel,
    ssr_view_z,
};
import package::ray::{
    ssr_history,
    ssr_is_self_intersection,
    ssr_raymarch,
};
import package::raymarch::{is_orthographic, ndc_to_depth_uv};

/// Above this, 4 rays leave blotches, but always considering all 16 costs too much.
const SSR_REUSE_ALL_ROUGHNESS: f32 = 0.35;

/// Relative to the distance: a weight of 1/e for each 2% of difference.
const SSR_DEPTH_REJECTION: f32 = 50.0;

/// Weights nearby rays by this pixel's BRDF over the ray's PDF [1], and picks one.
/// Blending them would turn the noise into blotches, which temporal antialiasing keeps.
///
/// [1]: https://www.ea.com/frostbite/news/stochastic-screen-space-reflections
fn ssr_upsample_stochastic(frag_coord: vec4<f32>, pbr_input: pbr_types::PbrInput) -> vec4<f32> {
    let trace_size = vec2<i32>(textureDimensions(ssr_trace_texture));
    let base = vec2<i32>(floor(ssr_trace_coord(frag_coord.xy)));
    let view_z = ssr_view_z(frag_coord.z);

    let N = pbr_input.N;
    let V = pbr_input.V;
    let P = pbr_input.world_position.xyz;
    let perceptual_roughness = pbr_input.material.perceptual_roughness;
    let roughness = ssr_ray_roughness(perceptual_roughness);
    let NdotV = max(dot(N, V), 1e-4);

    var rng = ssr_noise_seed(frag_coord.xy);

    // 1 in W for a hit.
    var hits: array<vec4<f32>, 16>;
    var depth_weights: array<f32, 16>;
    var brdf_weights: array<f32, 16>;
    var total_depth_weight = 0.0;
    var total_brdf_weight = 0.0;
    var count = 0;

    let one_ray_per_quadrant = perceptual_roughness <= SSR_REUSE_ALL_ROUGHNESS;
    let candidates = select(16, 4, one_ray_per_quadrant);
    for (var i = 0; i < candidates; i += 1) {
        var offset = vec2(i % 4 - 1, i / 4 - 1);
        if (one_ray_per_quadrant) {
            let r = u32(utils::rand_f(&rng) * 4.0);
            offset = 2 * vec2(i & 1, i >> 1u) - 1 + vec2(i32(r & 1u), i32(r >> 1u));
        }
        let texel = clamp(base + offset, vec2(0), trace_size - 1);
        let traced = textureLoad(ssr_trace_texture, texel, 0);
        if (traced.w == 0u) {
            continue;
        }
        let hit_distance = bitcast<f32>(traced.y);
        let pdf = bitcast<f32>(traced.z);
        let origin_depth = bitcast<f32>(traced.w);
        let hit = hit_distance >= 0.0;

        let R = octahedral_decode(unpack2x16unorm(traced.x));
        var hit_world = vec3(0.0);
        if (hit) {
            let origin = position_ndc_to_world(frag_coord_to_ndc(ssr_traced_frag_coord(texel, origin_depth)));
            hit_world = origin + R * hit_distance;
        }

        // If the nearest rays were favored, neighboring pixels would often pick the same one.
        let depth_weight = ssr_depth_weight(origin_depth, view_z);

        let L = select(R, normalize(hit_world - P), hit);
        let NdotL = dot(N, L);
        var brdf_over_pdf = 0.0;
        if (NdotL > 0.0 && pdf > 0.0) {
            let NdotH = saturate(dot(N, normalize(L + V)));
            brdf_over_pdf = lighting::D_GGX(roughness, NdotH)
                * lighting::V_SmithGGXCorrelated(roughness, NdotV, NdotL) * NdotL / pdf;
        }

        hits[count] = vec4(hit_world, select(0.0, 1.0, hit));
        depth_weights[count] = depth_weight;
        brdf_weights[count] = depth_weight * brdf_over_pdf;
        total_depth_weight += depth_weights[count];
        total_brdf_weight += brdf_weights[count];
        count += 1;
    }

    let use_brdf = total_brdf_weight > 0.0;
    var random = utils::rand_f(&rng);
    if (ssr_has_blue_noise()) {
        random = ssr_blue_noise(frag_coord.xy).w;
    }
    random *= select(total_depth_weight, total_brdf_weight, use_brdf);
    var pick = vec4(0.0);
    var sum = 0.0;
    for (var i = 0; i < count; i += 1) {
        pick = hits[i];
        sum += select(depth_weights[i], brdf_weights[i], use_brdf);
        if (random < sum) {
            break;
        }
    }
    if (pick.w == 0.0) {
        return vec4(0.0);
    }
    return vec4(ssr_sample_color(ndc_to_depth_uv(position_world_to_ndc(pick.xyz).xy)), 1.0);
}

/// Interpolating the rays' colors instead of their hit distances would blur the reflection.
fn ssr_upsample_mirror(frag_coord: vec4<f32>, pbr_input: pbr_types::PbrInput) -> vec4<f32> {
    let trace_size = vec2<i32>(textureDimensions(ssr_trace_texture));
    let trace_coord = ssr_trace_coord(frag_coord.xy);
    let base = vec2<i32>(floor(trace_coord));
    let bilinear = fract(trace_coord);
    let view_z = ssr_view_z(frag_coord.z);

    var hit_distance_sum = 0.0;
    var hit_weight = 0.0;
    var total_weight = 0.0;
    for (var i = 0; i < 4; i += 1) {
        let offset = vec2(i & 1, i >> 1u);
        let texel = clamp(base + offset, vec2(0), trace_size - 1);
        let traced = textureLoad(ssr_trace_texture, texel, 0);
        if (traced.w == 0u) {
            continue;
        }
        let blend = mix(1.0 - bilinear, bilinear, vec2<f32>(offset));
        let weight = (blend.x * blend.y + 1e-4) * ssr_depth_weight(bitcast<f32>(traced.w), view_z);
        let hit_distance = bitcast<f32>(traced.y);
        if (hit_distance >= 0.0) {
            hit_distance_sum += weight * hit_distance;
            hit_weight += weight;
        }
        total_weight += weight;
    }

    if (hit_weight <= 1e-6) {
        return vec4(0.0);
    }
    @if(SSR_APPROXIMATE) {
        return ssr_resolve_mirror(pbr_input, hit_distance_sum / hit_weight, hit_weight / total_weight);
    }
    let radiance = ssr_sample_mirror(pbr_input, hit_distance_sum / hit_weight);
    if (radiance.a == 0.0) {
        return vec4(0.0);
    }
    return radiance * (hit_weight / total_weight);
}

fn ssr_depth_weight(origin_depth: f32, view_z: f32) -> f32 {
    var scale = max(abs(view_z), 1e-4);
    if (is_orthographic()) {
        scale = 2.0 / view.clip_from_view[1][1];
    }
    return exp(-SSR_DEPTH_REJECTION * abs(depth_ndc_to_view_z(origin_depth) - view_z) / scale);
}

/// Relative to the hits nearby. Rays that miss would otherwise cross the whole view.
const SSR_EDGE_RAY_LENGTH: f32 = 1.5;

/// A clearcoat usually has the base layer's normal, so this saves tracing its ray again.
@if(SSR_APPROXIMATE) var<private> ssr_last_normal: vec3<f32>;
@if(SSR_APPROXIMATE) var<private> ssr_last_reflection: vec4<f32>;

/// At the edge of a reflected object, the nearest rays disagree, and interpolating them
/// would show their grid as stair steps.
@if(SSR_APPROXIMATE)
fn ssr_resolve_mirror(pbr_input: pbr_types::PbrInput, hit_distance: f32, hit_fraction: f32) -> vec4<f32> {
    if (hit_fraction >= 0.999) {
        return ssr_sample_mirror(pbr_input, hit_distance);
    }
    if (any(ssr_last_normal != pbr_input.N)) {
        ssr_last_normal = pbr_input.N;
        ssr_last_reflection = vec4(0.0);
        let result = ssr_raymarch(
            reflect(-pbr_input.V, pbr_input.N),
            pbr_input.world_position.xyz,
            pbr_input.N,
            1.0,
            SSR_EDGE_RAY_LENGTH * hit_distance,
        );
        if (result.hit) {
            ssr_last_reflection = ssr_hit_radiance(result.hit_uv);
        }
    }
    return ssr_last_reflection;
}

fn ssr_sample_mirror(pbr_input: pbr_types::PbrInput, hit_distance: f32) -> vec4<f32> {
    let N = pbr_input.N;
    let V = pbr_input.V;
    let P = pbr_input.world_position.xyz;
    let hit_ndc = position_world_to_ndc(P + reflect(-V, N) * hit_distance);
    let hit_uv = ndc_to_depth_uv(hit_ndc.xy);
    let scene_depth = textureLoad(depth_prepass_texture, ssr_uv_to_depth_texel(hit_uv), 0);
    let scene_view_z = ssr_view_z(scene_depth);
    let hit_view_z = ssr_view_z(hit_ndc.z);
    if (hit_ndc.z <= 0.0 || any(abs(hit_ndc.xy) > vec2(1.0)) ||
        abs(scene_view_z - hit_view_z) > ssr_settings.thickness) {
        return vec4(0.0);
    }
    // The interpolated distance can fall short near the base of a rounded object.
    if (ssr_is_self_intersection(hit_uv, reflect(-V, N), P, N)) {
        return vec4(0.0);
    }
    return ssr_hit_radiance(hit_uv);
}

fn ssr_hit_radiance(hit_uv: vec2<f32>) -> vec4<f32> {
    @if(SSR_HISTORY) {
        let last = ssr_history(hit_uv);
        if (last.a > 0.0) { return vec4(last.rgb, 1.0); }
    }
    return vec4(ssr_sample_color(hit_uv), 1.0);
}

