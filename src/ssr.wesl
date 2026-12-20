//! A postprocessing pass that performs screen-space reflections.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::{
    render::{
        clustered_forward,
        pbr_lighting as lighting,
        pbr_lighting::{LAYER_BASE, LAYER_CLEARCOAT},
        mesh_view_bindings::{
            view,
            globals,
            depth_prepass_texture,
            deferred_prepass_texture,
        },
        pbr_functions,
        pbr_types,
        utils,
        view_transformations::{
            depth_ndc_to_view_z,
            frag_coord_to_ndc,
            frag_coord_to_uv,
            ndc_to_frag_coord,
            ndc_to_uv,
            position_view_to_ndc,
            position_world_to_ndc,
            position_world_to_view,
            position_ndc_to_world,
            uv_to_ndc,
        },
    },
    deferred::{
        functions::pbr_input_from_deferred_gbuffer,
        types as pbr_deferred_types,
    },
    prepass::utils as prepass_utils,
};
import package::raymarch::{
    depth_ray_march_from_cs,
    depth_ray_march_march,
    depth_ray_march_new_from_depth,
    depth_ray_march_to_ws_dir,
    DepthRayMarchResult,
};
@if(SSR_PROF_HEATMAP)
import package::raymarch::{
    ssr_debug_candidates, ssr_debug_depth_checks, ssr_debug_pyramid_steps,
};
import bevy_render::{
    view::View,
    maths::orthonormalize,
    utils::{octahedral_decode, octahedral_encode},
};

@if(ENVIRONMENT_MAP) import bevy_pbr::light_probe::environment_map;
@if(SCREEN_SPACE_AMBIENT_OCCLUSION)
import bevy_pbr::render::mesh_view_bindings::screen_space_ambient_occlusion_texture;

/// See the `ScreenSpaceReflections` Rust struct.
struct ScreenSpaceReflectionsSettings {
    min_perceptual_roughness: f32,
    min_perceptual_roughness_fully_active: f32,
    max_perceptual_roughness_starts_to_fade: f32,
    max_perceptual_roughness: f32,
    edge_fadeout_fully_active: f32,
    edge_fadeout_no_longer_active: f32,
    thickness: f32,
    linear_steps: u32,
    linear_march_exponent: f32,
    bisection_steps: u32,
    use_secant: u32,
    depth_pyramid_max_steps: u32,
    resolution_scale: u32,
    /// A boolean converted to a `u32`.
    approximate: u32,
};

/// The texture representing the color framebuffer.
@group(2) @binding(0) var color_texture: texture_2d<f32>;

/// The sampler that lets us sample from the color framebuffer.
@group(2) @binding(1) var color_sampler: sampler;

// Group 2, bindings 2, 3, and 5 are in `raymarch.wesl`.

@group(2) @binding(4) var stbn_texture: texture_2d_array<f32>;


/// The reflections traced at reduced resolution by the `SSR_TRACE` pass.
///
/// See the `SSR_TRACE` fragment shader for its layout.
@if(SSR_RESOLVE)
@group(2) @binding(6) var ssr_trace_texture: texture_2d<u32>;

/// In approximate mode, the color that each traced ray found, in RGB, and
/// whether it hit, in alpha, at the trace texture's resolution, with mip levels
/// that blur it further. See `approximate_ssr`.
@if(SSR_RESOLVE)
@group(2) @binding(7) var ssr_reflection_pyramid: texture_2d<f32>;

/// In approximate mode, how far each traced ray went if it hit, times whether
/// it hit, in red, and whether it hit, in green, at the trace texture's
/// resolution, with mip levels that blur it further. See `approximate_ssr`.
@if(SSR_RESOLVE)
@group(2) @binding(8) var ssr_distance_pyramid: texture_2d<f32>;

@group(2) @binding(9) var<uniform> ssr_settings: ScreenSpaceReflectionsSettings;

struct BrdfSample {
    wi: vec3<f32>,
    value_over_pdf: vec3<f32>,
}

fn sample_specular_brdf(wo: vec3<f32>, roughness: f32, F0: vec3<f32>, urand: vec2<f32>, N: vec3<f32>) -> BrdfSample {
    var brdf_sample: BrdfSample;

    // Use VNDF sampling for the half-vector.
    let wi = lighting::sample_visible_ggx(urand, roughness, N, wo);
    let H = normalize(wo + wi);
    let NdotL = clamp(dot(N, wi), 0.0001, 1.0);
    let NdotV = clamp(dot(N, wo), 0.0001, 1.0);
    let VdotH = clamp(dot(wo, H), 0.0001, 1.0);

    let F = lighting::F_Schlick_vec(F0, 1.0, VdotH);

    // Height-correlated Smith G2 / G1(V)
    let a2 = roughness * roughness;
    let lambdaV = NdotL * sqrt((NdotV - a2 * NdotV) * NdotV + a2);
    let lambdaL = NdotV * sqrt((NdotL - a2 * NdotL) * NdotL + a2);

    brdf_sample.wi = wi;
    brdf_sample.value_over_pdf = F * (NdotV * NdotL + lambdaV) / (lambdaV + lambdaL);

    return brdf_sample;
}

/// Returns the reflected color in the RGB channel and the specular occlusion in
/// the alpha channel.
///
/// The general approach here is similar to [1]. We first project the reflection
/// ray into screen space. Then we perform uniform steps along that screen-space
/// reflected ray, converting each step to view space.
///
/// The arguments are:
///
/// * `R_world`: The reflection vector in world space.
///
/// * `P_world`: The current position in world space.
///
/// * `jitter`: Jitter to apply to the first step of the linear search; 0..=1
///   range.
///
/// [1]: https://lettier.github.io/3d-game-shaders-for-beginners/screen-space-reflection.html
fn evaluate_ssr(R_world: vec3<f32>, P_world: vec3<f32>, jitter: f32) -> vec4<f32> {
    // TEMP-SSR-PROF
    @if(SSR_PROF_NO_MARCH) { if (true) { return vec4(0.0, 0.0, 0.0, 1.0); } }
    let raymarch_result = ssr_raymarch(R_world, P_world, jitter);
    if (raymarch_result.hit) {
        return vec4(
            textureSampleLevel(color_texture, color_sampler, raymarch_result.hit_uv, 0.0).rgb,
            0.0
        );
    }

    return vec4(0.0, 0.0, 0.0, 1.0);
}

/// Marches a reflection ray through the depth buffer.
fn ssr_raymarch(R_world: vec3<f32>, P_world: vec3<f32>, jitter: f32) -> DepthRayMarchResult {
    let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));

    var raymarch = depth_ray_march_new_from_depth(depth_size);
    depth_ray_march_from_cs(&raymarch, position_world_to_ndc(P_world));
    depth_ray_march_to_ws_dir(&raymarch, normalize(R_world));
    raymarch.linear_steps = ssr_settings.linear_steps;
    raymarch.bisection_steps = ssr_settings.bisection_steps;
    raymarch.use_secant = ssr_settings.use_secant != 0u;
    raymarch.depth_thickness_linear_z = ssr_settings.thickness;
    raymarch.jitter = jitter;
    raymarch.march_behind_surfaces = false;
    @if(DEPTH_PYRAMID_RAYMARCH)
    raymarch.depth_pyramid_max_steps = ssr_settings.depth_pyramid_max_steps;

    return depth_ray_march_march(&raymarch);
}

/// Returns how strongly SSR applies to a surface with the given roughness, at
/// the given UV within the viewport, from 0 (not at all) to 1 (fully).
fn ssr_fade(perceptual_roughness: f32, uv: vec2<f32>) -> f32 {
    // Don't do anything if the surface is too rough or too smooth.
    if (perceptual_roughness > ssr_settings.max_perceptual_roughness
        || perceptual_roughness < ssr_settings.min_perceptual_roughness) {
        return 0.0;
    }

    var min_fade: f32;
    if (ssr_settings.min_perceptual_roughness >= ssr_settings.min_perceptual_roughness_fully_active) {
        min_fade = step(ssr_settings.min_perceptual_roughness, perceptual_roughness);
    } else {
        min_fade = smoothstep(
            ssr_settings.min_perceptual_roughness,
            ssr_settings.min_perceptual_roughness_fully_active,
            perceptual_roughness
        );
    }

    var max_fade: f32;
    if (ssr_settings.max_perceptual_roughness_starts_to_fade >= ssr_settings.max_perceptual_roughness) {
        max_fade = step(perceptual_roughness, ssr_settings.max_perceptual_roughness);
    } else {
        max_fade = 1.0 - smoothstep(
            ssr_settings.max_perceptual_roughness_starts_to_fade,
            ssr_settings.max_perceptual_roughness,
            perceptual_roughness
        );
    }

    var fade = saturate(min_fade) * saturate(max_fade);

    // Fade out towards the edges of the screen.
    let dist = min(uv, vec2(1.0) - uv);
    var fade_xy: vec2<f32>;
    if (ssr_settings.edge_fadeout_no_longer_active >= ssr_settings.edge_fadeout_fully_active) {
        fade_xy = step(vec2(ssr_settings.edge_fadeout_no_longer_active), dist);
    } else {
        fade_xy = smoothstep(
            vec2(ssr_settings.edge_fadeout_no_longer_active),
            vec2(ssr_settings.edge_fadeout_fully_active),
            dist
        );
    }
    return fade * fade_xy.x * fade_xy.y;
}

// Surfaces smoother than `SSR_MIRROR_START` are traced as perfect mirrors,
// in the mirror direction every frame, which avoids noise entirely. Real
// reflections at that roughness are blurred too little to see the difference.
// Up to `SSR_MIRROR_END`, the spread of rays then grows smoothly to that of the
// surface's actual roughness, so that there's no visible boundary.
const SSR_MIRROR_START: f32 = 0.1;

// Above this roughness, reflections at reduced resolution reuse all of the 4x4
// nearest rays rather than 4 of them; see `upsample_ssr`.
const SSR_REUSE_ALL_ROUGHNESS: f32 = 0.35;
// In approximate mode, the level of the distance pyramid that pixels whose
// nearest rays missed take the distance of the rays around from; see
// `approximate_ssr`.
const SSR_DISTANCE_LEVEL: f32 = 4.0;
const SSR_MIRROR_END: f32 = 0.2;

fn ssr_is_mirror(perceptual_roughness: f32) -> bool {
    return perceptual_roughness < SSR_MIRROR_START;
}

/// Returns the roughness, squared perceptual roughness, that reflection rays
/// are sampled with; see `SSR_MIRROR_START`.
fn ssr_ray_roughness(perceptual_roughness: f32) -> f32 {
    let ramped = saturate(perceptual_roughness) *
        smoothstep(SSR_MIRROR_START, SSR_MIRROR_END, perceptual_roughness);
    // In approximate mode, every ray is a mirror ray, and the roughness is
    // approximated by blurring afterwards; see `approximate_ssr`.
    @if(SSR_APPROXIMATE)
    { return 1e-3; }
    // Keep the GGX distribution finite.
    return max(ramped * ramped, 1e-3);
}

/// A reflection ray sampled from a surface's BRDF.
struct SsrRay {
    /// The direction, in world space.
    R: vec3<f32>,
    /// The BRDF over the PDF of the direction.
    value_over_pdf: vec3<f32>,
    /// The PDF of the direction, or zero for a mirror reflection.
    pdf: f32,
    /// Jitter for the first step of the raymarch.
    jitter: f32,
}

/// Returns the probability density of sampling `L` from the visible normals
/// of a GGX surface, per unit solid angle.
fn ggx_vndf_pdf(roughness: f32, NdotV: f32, NdotH: f32) -> f32 {
    let a2 = roughness * roughness;
    // D * G1(V) / (4 NdotV), with G1(V) = 2 NdotV / (NdotV + sqrt(a2 + (1 - a2) NdotV²)).
    return lighting::D_GGX(roughness, NdotH) / (2.0 * (NdotV + sqrt(a2 + (1.0 - a2) * NdotV * NdotV)));
}

/// Traces one stochastic reflection ray for the given surface.
///
/// Returns the reflected color, weighted by the BRDF over the PDF of the
/// sampled direction, in RGB, and 1 for a hit or 0 for a miss in alpha.
fn trace_ssr(pbr_input: pbr_types::PbrInput, pixel: vec2<f32>) -> vec4<f32> {
    let ray = ssr_sample_ray(pbr_input, pixel);
    let ssr_specular = evaluate_ssr(ray.R, pbr_input.world_position.xyz, ray.jitter);
    return vec4(ssr_specular.rgb * ray.value_over_pdf, 1.0 - ssr_specular.a);
}

/// Samples a reflection ray from the BRDF of the given surface.
fn ssr_sample_ray(pbr_input: pbr_types::PbrInput, pixel: vec2<f32>) -> SsrRay {
    let N = pbr_input.N;
    let V = pbr_input.V;

    // Build a basis for sampling the BRDF.
    let tangent_to_world = orthonormalize(N);

    let roughness = ssr_ray_roughness(pbr_input.material.perceptual_roughness);
    let F0 = pbr_functions::calculate_F0(pbr_input.material.base_color.rgb, pbr_input.material.metallic, pbr_input.material.reflectance);

    // Get some random numbers. If the spatio-temporal blue noise (STBN) texture
    // is available (i.e. not the 1x1 placeholder), we use it. Otherwise, we
    // fall back to procedural noise.
    let stbn_dims = textureDimensions(stbn_texture);
    var urand: vec2<f32>;
    var raymarch_jitter: f32;
    if (all(stbn_dims > vec2(1u))) {
        let stbn_layers = textureNumLayers(stbn_texture);
        let stbn_noise = textureLoad(
            stbn_texture,
            vec2<u32>(pixel) % stbn_dims,
            i32(globals.frame_count % u32(stbn_layers)),
            0
        );
        urand = stbn_noise.xy;
        // Use the third channel for jitter to avoid correlation with BRDF sampling.
        raymarch_jitter = stbn_noise.z;
    } else {
        // Fallback to PCG-based procedural noise.
        // We use a XOR-sum of products with large primes to decorrelate the
        // seed from the screen-space coordinates and frame count, avoiding
        // visible "crawling" artifacts.
        var state = (u32(pixel.x) * 2131358057u) ^
                    (u32(pixel.y) * 3416869721u) ^
                    (globals.frame_count * 1199786941u);
        urand = utils::rand_vec2f(&state);
        raymarch_jitter = utils::rand_f(&state);
    }

    // Sample the BRDF.
    let N_tangent = vec3(0.0, 0.0, 1.0);
    let V_tangent = V * tangent_to_world;

    var brdf_sample = sample_specular_brdf(V_tangent, roughness, F0, urand, N_tangent);
    let H_tangent = normalize(V_tangent + brdf_sample.wi);
    var pdf = ggx_vndf_pdf(roughness, max(V_tangent.z, 1e-4), H_tangent.z);
    if (ssr_is_mirror(pbr_input.material.perceptual_roughness)) {
        pdf = 0.0;
        // See `SSR_MIRROR_START`.
        let NdotV = max(V_tangent.z, 1e-4);
        brdf_sample.wi = reflect(-V_tangent, N_tangent);
        brdf_sample.value_over_pdf = lighting::F_Schlick_vec(F0, 1.0, NdotV);
        @if(!SSR_PROF_MIRROR_JITTER)
        raymarch_jitter = 1.0;
    }
    return SsrRay(tangent_to_world * brdf_sample.wi, brdf_sample.value_over_pdf, pdf, raymarch_jitter);
}

/// Returns which pixel of each block traces reflections this frame, relative
/// to the block's corner.
///
/// This cycles through every pixel of the block over `scale²` frames, so that
/// temporal antialiasing accumulates a full-resolution result.
fn ssr_trace_offset() -> vec2<i32> {
    let scale = i32(ssr_settings.resolution_scale);
    let index = i32(globals.frame_count % u32(scale * scale));
    // Step diagonally, so that consecutive frames trace far-apart pixels.
    let x = index % scale;
    return vec2(x, (index / scale + x) % scale);
}

/// Returns the full-resolution pixel that traces the reflection for the given
/// texel of the reduced-resolution trace texture this frame.
fn ssr_trace_texel_to_pixel(texel: vec2<i32>) -> vec2<i32> {
    return texel * i32(ssr_settings.resolution_scale) + ssr_trace_offset();
}

/// Traces reflections at reduced resolution, for one representative pixel of
/// each block.
///
/// Each texel stores where the ray went rather than the reflected color, so
/// that every full-resolution pixel nearby can reweigh it by its own BRDF:
///
/// * X is the ray's direction, octahedral-encoded as two 16-bit unorms.
///
/// * Y is the world-space distance to the hit, or -1 for a miss.
///
/// * Z is the PDF of the ray's direction, or zero for a mirror reflection.
///
/// * W is the traced pixel's NDC depth, or zero if it wasn't traced.
///
/// Y, Z, and W are the bits of an `f32`.
@if(SSR_TRACE && !SSR_APPROXIMATE)
@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<u32> {
    return ssr_trace(in).ray;
}

/// In approximate mode, the trace pass also stores the color each ray found,
/// and how far it went, in the base levels of the reflection and distance
/// pyramids.
struct ApproximateTraceOutput {
    @location(0) ray: vec4<u32>,
    @location(1) reflection: vec4<f32>,
    @location(2) distance: vec4<f32>,
}

@if(SSR_TRACE && SSR_APPROXIMATE)
@fragment
fn fragment(in: FullscreenVertexOutput) -> ApproximateTraceOutput {
    let traced = ssr_trace(in);
    var output: ApproximateTraceOutput;
    output.ray = traced.ray;
    output.reflection = vec4(0.0);
    output.distance = vec4(0.0);
    // TEMP-SSR-PROF `hitpoint`: the pyramid holds the scene's color at each
    // texel instead of the color each ray found, so that its levels are the
    // scene blurred, to read around where each pixel's own ray lands.
    @if(SSR_PROF_HITPOINT) {
        let pixel = vec2<f32>(ssr_trace_texel_to_pixel(vec2<i32>(in.position.xy))) + 0.5;
        output.reflection = vec4(textureSampleLevel(
            color_texture, color_sampler, frag_coord_to_uv(pixel), 0.0).rgb, 1.0);
    }
    if (traced.hit) {
        @if(!SSR_PROF_HITPOINT) {
        output.reflection = vec4(
            textureSampleLevel(color_texture, color_sampler, traced.hit_uv, 0.0).rgb, 1.0);
        }
        let distance = bitcast<f32>(traced.ray.y);
        output.distance = vec4(distance, 1.0, distance * distance, 0.0);
    }
    // Whether this texel's surface was traced at all, hit or miss, so that the
    // blur can leave out surfaces that SSR doesn't reflect in; see
    // `approximate_ssr`.
    output.distance.w = select(0.0, 1.0, traced.ray.w != 0u);
    return output;
}

struct SsrTraceResult {
    /// The texel of the trace texture.
    ray: vec4<u32>,
    hit: bool,
    hit_uv: vec2<f32>,
}

@if(SSR_TRACE)
fn ssr_trace(in: FullscreenVertexOutput) -> SsrTraceResult {
    var not_traced: SsrTraceResult;
    not_traced.ray = vec4(0u);
    not_traced.hit = false;

    let pixel = vec2<f32>(ssr_trace_texel_to_pixel(vec2<i32>(in.position.xy))) + 0.5;
    if any(pixel < view.main_pass_viewport.xy) ||
        any(pixel >= view.main_pass_viewport.xy + view.main_pass_viewport.zw) {
        return not_traced;
    }

    var frag_coord = vec4(pixel, 0.0, 1.0);
    frag_coord.z = prepass_utils::prepass_depth(frag_coord, 0u);

    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);

    let ndc_position = frag_coord_to_ndc(frag_coord);
    let fade = ssr_fade(pbr_input.material.perceptual_roughness, ndc_to_uv(ndc_position.xy));
    if (fade == 0.0) {
        return not_traced;
    }

    // Index the noise by trace texel rather than by pixel, so that the rays
    // traced form a blue noise pattern among themselves.
    let ray = ssr_sample_ray(pbr_input, in.position.xy);
    var result = ssr_raymarch(ray.R, pbr_input.world_position.xyz, ray.jitter);
    var distance = -1.0;
    if (result.hit) {
        let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));
        let hit_depth = textureLoad(depth_prepass_texture, vec2<i32>(result.hit_uv * depth_size), 0);
        let hit_world = position_ndc_to_world(vec3(uv_to_ndc(result.hit_uv), hit_depth));
        distance = length(hit_world - pbr_input.world_position.xyz);
        // A ray can't hit the surface it left, but the march can find that
        // surface a few texels on, where the ray skims it at a glancing angle.
        // A real hit lies about as far off that surface as the ray had got by
        // then; one on the surface itself doesn't, so it counts as a miss.
        let height = dot(hit_world - pbr_input.world_position.xyz, pbr_input.N);
        @if(!SSR_PROF_KEEP_SELF_HITS)
        if (height < 0.25 * distance * dot(ray.R, pbr_input.N)) {
            result.hit = false;
            distance = -1.0;
        }
    }
    var traced: SsrTraceResult;
    traced.ray = vec4(
        pack2x16unorm(octahedral_encode(ray.R)),
        bitcast<u32>(distance),
        bitcast<u32>(ray.pdf),
        bitcast<u32>(max(frag_coord.z, 1e-7)),
    );
    traced.hit = result.hit;
    traced.hit_uv = result.hit_uv;
    return traced;
}

/// Reconstructs the reflection at a full-resolution pixel from the rays traced
/// at reduced resolution around it.
///
/// This reuses 4 of the 4x4 nearest rays, one at random from each 2x2 quarter,
/// ignoring those traced from a different depth so that reflections don't
/// bleed across edges. Each ray is reweighed by how likely this pixel's own
/// BRDF was to send it, over how likely the pixel that traced it was to [1], so
/// that rays suit this pixel's normal and roughness, and then one is picked at
/// random in proportion to its weight.
/// Picking one rather than blending keeps the noise pixel-sized, which
/// temporal antialiasing averages out; blended, each ray's noise would cover a
/// block of pixels, which temporal antialiasing would keep as detail.
///
/// Mirror reflections aren't noisy, so the hit distances of the 2x2 nearest are
/// interpolated instead.
///
/// Returns the color reflected, weighted by the fraction of rays that hit, in
/// RGB, and that fraction in alpha. The caller weights it by how much of that
/// light the surface reflects.
///
/// [1]: https://www.ea.com/frostbite/news/stochastic-screen-space-reflections
@if(SSR_RESOLVE)
fn upsample_ssr(
    frag_coord: vec4<f32>,
    pbr_input: pbr_types::PbrInput,
    force_mirror: bool,
) -> vec4<f32> {
    let scale = f32(ssr_settings.resolution_scale);
    let trace_size = vec2<i32>(textureDimensions(ssr_trace_texture));

    // Position in the trace texture, relative to the pixels that were traced.
    let trace_coord = (frag_coord.xy - 0.5 - vec2<f32>(ssr_trace_offset())) / scale;
    let base = vec2<i32>(floor(trace_coord));

    let view_z = depth_ndc_to_view_z(max(frag_coord.z, 1e-7));

    let N = pbr_input.N;
    let V = pbr_input.V;
    let P = pbr_input.world_position.xyz;
    let perceptual_roughness = pbr_input.material.perceptual_roughness;
    let roughness = ssr_ray_roughness(perceptual_roughness);
    let NdotV = max(dot(N, V), 1e-4);
    let mirror = force_mirror || ssr_is_mirror(perceptual_roughness);

    var rng = (u32(frag_coord.x) * 2131358057u) ^ (u32(frag_coord.y) * 3416869721u) ^
        (globals.frame_count * 1199786941u);

    // For mirrors: the weighted sum of hit distances, and the total weight of
    // hits and of all rays.
    var hit_distance_sum = 0.0;
    var hit_weight = 0.0;
    var blended_weight = 0.0;

    // Weighted reservoir sampling: each candidate replaces the pick so far
    // with probability equal to its share of the total weight. Rays that this
    // pixel's BRDF can't send fall back to a pick by position alone.
    var reuse_weight = 0.0;
    var reuse_pick = vec3(0.0);
    var plain_weight = 0.0;
    var plain_pick = vec3(0.0);
    // With blue noise, the pick is made after the loop instead, from these.
    var candidate_data: array<vec3<f32>, 16>;
    var candidate_weight: array<f32, 16>;
    var candidate_count = 0;

    let bilinear = trace_coord - floor(trace_coord);
    // Mirrors blend the 2x2 nearest rays. Smooth pixels take one ray at random
    // from each 2x2 quarter of the 4x4 nearest. Rough pixels scatter their rays
    // too widely for 4 to average out, so they consider all 16.
    var candidates = select(4, 16, !mirror && perceptual_roughness > SSR_REUSE_ALL_ROUGHNESS);
    // TEMP-SSR-PROF `all16`: rough pixels always consider all 16.
    @if(SSR_PROF_ALL16)
    { candidates = select(4, 16, !mirror); }

    // TEMP-SSR-PROF `reuse_mean`: average the reweighed rays rather than pick one.
    @if(SSR_PROF_REUSE_MEAN)
    var mean_sum = vec4(0.0);
    for (var i = 0; i < candidates; i += 1) {
        var offset = vec2(i & 1, i >> 1u);
        if (candidates == 16) {
            offset = vec2(i % 4 - 1, i / 4 - 1);
        } else if (!mirror) {
            let r = u32(utils::rand_f(&rng) * 4.0);
            offset = 2 * offset - 1 + vec2(i32(r & 1u), i32(r >> 1u));
        }
        let texel = clamp(base + offset, vec2(0), trace_size - 1);
        let traced = textureLoad(ssr_trace_texture, texel, 0);
        if (traced.w == 0u) {
            continue;
        }
        let distance = bitcast<f32>(traced.y);
        let pdf = bitcast<f32>(traced.z);
        let origin_depth = bitcast<f32>(traced.w);
        let hit = distance >= 0.0;

        let sample_view_z = depth_ndc_to_view_z(origin_depth);
        let relative_depth_difference = abs(sample_view_z - view_z) / max(abs(view_z), 1e-4);
        let depth_weight = exp(-50.0 * relative_depth_difference);

        if (mirror) {
            let bilinear_weight = select(1.0 - bilinear.x, bilinear.x, offset.x == 1) *
                select(1.0 - bilinear.y, bilinear.y, offset.y == 1);
            let weight = (bilinear_weight + 1e-4) * depth_weight;
            if (hit) {
                hit_distance_sum += weight * distance;
                hit_weight += weight;
            }
            blended_weight += weight;
            continue;
        }

        // Where the ray went.
        let R = octahedral_decode(unpack2x16unorm(traced.x));
        var hit_world = vec3(0.0);
        var hit_uv = vec2(0.0);
        if (hit) {
            let origin_pixel = vec2<f32>(ssr_trace_texel_to_pixel(texel)) + 0.5;
            let origin = position_ndc_to_world(frag_coord_to_ndc(vec4(origin_pixel, origin_depth, 1.0)));
            hit_world = origin + R * distance;
            hit_uv = ndc_to_uv(position_world_to_ndc(hit_world).xy);
        }

        // Rough pixels borrow from all nearby rays alike, rather than favoring
        // the nearest, so that neighboring pixels rarely pick the same ray.
        // Temporal antialiasing compares each pixel with its neighbors to
        // reject stale history, and neighbors that agree because they share a
        // ray would make it keep blotches of that ray's color. Since each ray
        // carries its own hit point, borrowing from further away doesn't blur
        // the reflection.
        let weight = depth_weight;

        // `x` is 1 for a hit, and `yz` the UV of the hit.
        let candidate = vec3(select(0.0, 1.0, hit), hit_uv);
        plain_weight += weight;
        if (utils::rand_f(&rng) * plain_weight < weight) {
            plain_pick = candidate;
        }

        // The direction from this pixel to where the ray went.
        let L = select(R, normalize(hit_world - P), hit);
        let NdotL = dot(N, L);
        if (NdotL <= 0.0 || pdf <= 0.0) {
            continue;
        }
        let NdotH = saturate(dot(N, normalize(L + V)));
        let brdf = lighting::D_GGX(roughness, NdotH) *
            lighting::V_SmithGGXCorrelated(roughness, NdotV, NdotL) * NdotL;
        let reuse = weight * brdf / pdf;

        reuse_weight += reuse;
        if (utils::rand_f(&rng) * reuse_weight < reuse) {
            reuse_pick = candidate;
        }
        candidate_data[candidate_count] = candidate;
        candidate_weight[candidate_count] = reuse;
        candidate_count += 1;
        @if(SSR_PROF_REUSE_MEAN) {
            if (hit) {
                mean_sum += reuse * vec4(textureSampleLevel(color_texture, color_sampler, hit_uv, 0.0).rgb, 1.0);
            }
        }
    }

    if (mirror) {
        if (hit_weight <= 1e-6) {
            return vec4(0.0);
        }
        // A mirror reflects in one exact direction, and the distance its ray
        // travels changes smoothly from pixel to pixel across a surface, so
        // interpolate the distance of the nearby rays and follow this pixel's
        // own reflection that far. Blending the colors the nearby rays found
        // instead would blend slightly offset copies of the reflection.
        let distance = hit_distance_sum / hit_weight;
        let hit_ndc = position_world_to_ndc(P + reflect(-V, N) * distance);
        let hit_uv = ndc_to_uv(hit_ndc.xy);
        // The nearby rays were traced from a coarser grid, so near the edge of
        // what they hit, this pixel's own ray may pass it by. Check the depth
        // buffer where it would land, at full resolution, so that the edges of
        // reflections are as sharp as the objects reflected.
        let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));
        let scene_depth = textureLoad(
            depth_prepass_texture,
            clamp(vec2<i32>(hit_uv * depth_size), vec2(0), vec2<i32>(depth_size) - 1),
            0,
        );
        let scene_view_z = depth_ndc_to_view_z(max(scene_depth, 1e-7));
        let hit_view_z = depth_ndc_to_view_z(max(hit_ndc.z, 1e-7));
        if (any(hit_uv < vec2(0.0)) || any(hit_uv > vec2(1.0)) ||
            abs(scene_view_z - hit_view_z) > ssr_settings.thickness) {
            return vec4(0.0);
        }
        let radiance = textureSampleLevel(color_texture, color_sampler, hit_uv, 0.0).rgb;
        // Where only some of the rays nearby hit, the environment map fills in
        // the rest, so this reflection only counts that much.
        let hit_fraction = hit_weight / blended_weight;
        return vec4(radiance * hit_fraction, hit_fraction);
    }

    @if(SSR_PROF_REUSE_MEAN) {
        if (reuse_weight > 0.0) {
            if (mean_sum.a <= 0.0) {
                return vec4(0.0);
            }
            return vec4(mean_sum.rgb / mean_sum.a, mean_sum.a / reuse_weight);
        }
    }
    var pick = select(plain_pick, reuse_pick, reuse_weight > 0.0);
    // With the spatio-temporal blue noise texture, pick with one blue noise
    // value over the running total of the weights instead, so that the picks
    // of neighboring pixels and frames are evenly spread. Temporal
    // antialiasing averages that noise out faster than white noise.
    let stbn_dims = textureDimensions(stbn_texture);
    if (reuse_weight > 0.0 && all(stbn_dims > vec2(1u))) {
        let u = textureLoad(
            stbn_texture,
            vec2<u32>(frag_coord.xy) % stbn_dims,
            i32(globals.frame_count % textureNumLayers(stbn_texture)),
            0
        ).w * reuse_weight;
        var total = 0.0;
        for (var k = 0; k < candidate_count; k += 1) {
            total += candidate_weight[k];
            pick = candidate_data[k];
            if (u < total) {
                break;
            }
        }
    }
    if (pick.x == 0.0) {
        return vec4(0.0);
    }
    let radiance = textureSampleLevel(color_texture, color_sampler, pick.yz, 0.0).rgb;
    return vec4(radiance, 1.0);
}

/// The fraction of the light from the reflected direction that the base layer
/// of a surface reflects, over its whole lobe.
fn ssr_specular_albedo(pbr_input: pbr_types::PbrInput) -> vec3<f32> {
    let F0 = pbr_functions::calculate_F0(
        pbr_input.material.base_color.rgb, pbr_input.material.metallic, pbr_input.material.reflectance);
    let NdotV = max(dot(pbr_input.N, pbr_input.V), 1e-4);
    let F_ab = lighting::F_AB(pbr_input.material.perceptual_roughness, NdotV);
    return F0 * F_ab.x + F_ab.y;
}

/// Approximates the reflection at a full-resolution pixel in approximate mode.
///
/// Every traced ray is a mirror ray, so the reflections aren't noisy. A rough
/// surface reflects light from a cone of directions rather than one, which
/// spreads its reflection out. This blurs the reflections that the rays nearby
/// found, colors and edges alike, over the width of that cone where they end,
/// by sampling a level of the reflection pyramid as wide [1].
///
/// The cone's half-angle is twice the angle within which half the microfacet
/// normals of a GGX surface lie, which is `atan(α)` for roughness `α`, as
/// reflecting off a microfacet doubles its angle to the normal. Its width
/// grows with the distance the rays went, so reflections are sharp where
/// objects touch the surface, and blurrier further away.
///
/// This is cheap and has no noise, but it can't find what lies off the mirror
/// rays, it blurs alike in all directions, where the reflections of rough
/// surfaces seen at a glancing angle stretch along the view, and it can blur
/// together the reflections of neighboring surfaces.
///
/// [1]: Yasin Uludag, "Hi-Z Screen-Space Cone-Traced Reflections", GPU Pro 5.
// TEMP-SSR-PROF `radius`: R: blur radius in trace texels / 8, G: this
// pixel's own rays' mean distance / 1 m (0 where they missed), B: the
// distance the blur used / 1 m.
@if(SSR_PROF_RADIUS)
var<private> ssr_debug_radius: vec3<f32>;

@if(SSR_RESOLVE)
fn approximate_ssr(frag_coord: vec4<f32>, pbr_input: pbr_types::PbrInput) -> vec4<f32> {
    let perceptual_roughness = pbr_input.material.perceptual_roughness;
    // Mirrors interpolate the hit distance at full resolution instead, which
    // keeps them sharp; see `upsample_ssr`.
    let mirror_blend = smoothstep(SSR_MIRROR_START, SSR_MIRROR_END, perceptual_roughness);
    var mirror = vec4(0.0);
    if (mirror_blend < 1.0) {
        mirror = upsample_ssr(frag_coord, pbr_input, true);
        if (mirror_blend == 0.0) {
            return mirror;
        }
    }

    let scale = f32(ssr_settings.resolution_scale);
    let trace_size = vec2<f32>(textureDimensions(ssr_trace_texture));
    let trace_coord = (frag_coord.xy - 0.5 - vec2<f32>(ssr_trace_offset())) / scale;
    let view_z = depth_ndc_to_view_z(max(frag_coord.z, 1e-7));

    // How far the rays went decides how wide the cone is at their end, and so
    // how much to blur. Each pixel takes it from the rays whose blur reaches
    // it, rather than from its own nearest rays, which would make the blur
    // width jump at the edge of a reflection and cut its tail short. So it
    // first finds how far the rays close by went on average, then averages
    // again over the area as wide as the blur that gives. Each average is of
    // the rays that hit, weighted by how far they went, since further hits
    // blur wider and so reach further. Where the rays nearby all missed, the
    // whole screen's average fills in.
    let uv = (trace_coord + 0.5) / trace_size;
    let coarsest = f32(textureNumLevels(ssr_distance_pyramid) - 1u);
    let everywhere = textureSampleLevel(ssr_distance_pyramid, color_sampler, uv, coarsest);
    var close_by = sample_pyramid(ssr_distance_pyramid, uv, 1.0);
    // TEMP-SSR-PROF `cheapdist`: bilinear distance samples.
    @if(SSR_PROF_CHEAPDIST) { close_by = textureSampleLevel(ssr_distance_pyramid, color_sampler, uv, 1.0); }
    let close_by_distance = ssr_weighted_distance(close_by, everywhere);
    let blur_level = log2(max(ssr_blur_texels(
        close_by_distance, view_z, perceptual_roughness, trace_size.y), 1.0));
    var in_blur = sample_pyramid_lod(ssr_distance_pyramid, uv, blur_level);
    @if(SSR_PROF_CHEAPDIST) { in_blur = textureSampleLevel(ssr_distance_pyramid, color_sampler, uv, blur_level); }
    if (in_blur.y + close_by.y + 1e-4 * everywhere.y <= 1e-6) {
        return mix(mirror, vec4(0.0), mirror_blend);
    }
    let distance = ssr_weighted_distance(in_blur, everywhere);

    // The radius of the cone at the end of the rays, in world space, and then
    // on screen, as a level of the reflection pyramid whose texels are as
    // wide as that radius, which matched a path-traced reference best. The
    // reflection in a flat surface appears as far away as the surface plus
    // the rays.
    let radius_texels = ssr_blur_texels(distance, view_z, perceptual_roughness, trace_size.y);
    @if(SSR_PROF_RADIUS) {
        let own = textureSampleLevel(ssr_distance_pyramid, color_sampler, uv, 0.0);
        ssr_debug_radius = vec3(radius_texels / 8.0, select(0.0, own.x / own.y, own.y > 1e-3), distance);
    }

    // The lobe of directions reflected off a rough surface is narrower across
    // the plane of incidence than within it, by `N·V` [1], which on screen
    // stretches reflections along the projection of the normal: the streaks
    // of lights on a wet road. The two radii keep the area of the round cone
    // above, which was fit to a path-traced reference. The sampler's
    // anisotropic filtering blurs over that ellipse in one sample, from the
    // level of the pyramid as wide as its narrow radius.
    //
    // [1]: Tilting the half vector by δ within the plane of incidence turns
    // the reflected direction by 2δ, but across it by only 2δ (N·V).
    let stretch = sqrt(clamp(dot(pbr_input.N, pbr_input.V), 0.05, 1.0));
    let view_normal = (view.view_from_world * vec4(pbr_input.N, 0.0)).xyz;
    var along = vec2(view_normal.x, -view_normal.y);
    along = select(vec2(0.0, 1.0), normalize(along), length(along) > 1e-4);
    let across = vec2(-along.y, along.x);
    // TEMP-SSR-PROF: scales of the ellipse to compare.
    var grad_scale = 1.5;
    @if(SSR_PROF_G1) { grad_scale = 1.0; }
    @if(SSR_PROF_G2) { grad_scale = 2.0; }
    @if(SSR_PROF_G3) { grad_scale = 3.0; }
    let wide = along * (grad_scale * radius_texels / stretch) / trace_size;
    let narrow = across * (grad_scale * radius_texels * stretch) / trace_size;
    // TEMP-SSR-PROF: the distance the blur's width comes from, / 4.
    @if(SSR_PROF_SHOWDIST) { if (true) { return vec4(vec3(distance / 4.0), 1.0); } }

    // TEMP-SSR-PROF `hitpoint`: follow this pixel's own mirror ray as far as
    // the rays right here went, and read the scene around where it lands,
    // blurred as wide as the cone is there. Where the rays here missed, the
    // distance falls back to that of the rays around, and the fraction of the
    // rays around that hit says how much of the reflection that is.
    @if(SSR_PROF_HITPOINT) {
        let own = textureSampleLevel(ssr_distance_pyramid, color_sampler, uv, 0.0);
        var hit_distance = distance;
        if (own.y > 1e-3) {
            hit_distance = mix(distance, own.x / own.y, saturate(own.y));
        }
        let P = pbr_input.world_position.xyz;
        let R = reflect(-pbr_input.V, pbr_input.N);
        let hit_ndc = position_world_to_ndc(P + R * hit_distance);
        let hit_trace_coord =
            (ndc_to_frag_coord(hit_ndc.xy) - 0.5 - vec2<f32>(ssr_trace_offset())) / scale;
        let hit_uv = (hit_trace_coord + 0.5) / trace_size;
        // The cone's radius at the hit, on screen there.
        let alpha = min(perceptual_roughness * perceptual_roughness, 0.99);
        let cone = hit_distance * 2.0 * alpha / (1.0 - alpha * alpha);
        let hit_view_z = depth_ndc_to_view_z(max(hit_ndc.z, 1e-7));
        let hit_radius = cone * view.clip_from_view[1][1] * 0.5 / max(-hit_view_z, 1e-3) * trace_size.y;
        let hit_wide = along * (grad_scale * hit_radius / stretch) / trace_size;
        let hit_narrow = across * (grad_scale * hit_radius * stretch) / trace_size;
        let coverage = textureSampleGrad(ssr_distance_pyramid, color_sampler, uv, narrow, wide).y;
        var color = vec3(0.0);
        let sizes = array<f32, 3>(0.7, 2.0, 5.0);
        let weights = array<f32, 3>(0.78, 0.16, 0.06);
        for (var i = 0; i < 3; i += 1) {
            let n = hit_narrow * sizes[i];
            let w = hit_wide * sizes[i];
            for (var j = 0; j < 4; j += 1) {
                let offset = (f32(j & 1) - 0.5) * n + (f32(j >> 1u) - 0.5) * w;
                color += 0.25 * weights[i] * textureSampleGrad(
                    ssr_reflection_pyramid, color_sampler, hit_uv + 0.5 * offset, 0.5 * n, 0.5 * w).rgb;
            }
        }
        var outside = any(hit_uv < vec2(0.0)) || any(hit_uv > vec2(1.0));
        let hit_coverage = select(coverage, 0.0, outside);
        if (true) { return mix(mirror, vec4(color * hit_coverage, hit_coverage), mirror_blend); }
    }

    // GGX has long tails, which make the edges of rough reflections feather
    // out gradually. Its kernel, `1 / (1 + r^2)^2`, is a sum of gaussians of
    // every width [2], so this sums ellipses whose sizes double from one to
    // the next, each weighted by how much of the kernel the gaussians of
    // about its size make up.
    //
    // [2]: `1 / (1 + r^2)^2 = ∫ t exp(-t (1 + r^2)) dt`
    // Three sizes cover it closely enough: the core, the weights of the
    // gaussians half to twice as wide, and the tail, those wider still.
    let tail_sizes = array<f32, 3>(0.7, 2.0, 5.0);
    let tail_weights = array<f32, 3>(0.78, 0.16, 0.06);
    var reflection = vec4(0.0);
    var tail_count = 3;
    var tap_total = 0.0;
    var traced = 0.0;
    // TEMP-SSR-PROF `tails1`: the core alone, reweighted.
    @if(SSR_PROF_TAILS1) { tail_count = 0; reflection = textureSampleGrad(ssr_reflection_pyramid, color_sampler, uv, narrow * 1.0, wide * 1.0); }
    // TEMP-SSR-PROF `tails2`: core and one wide tail.
    @if(SSR_PROF_TAILS2) { tail_count = 0;
        reflection = 0.85 * textureSampleGrad(ssr_reflection_pyramid, color_sampler, uv, narrow * 0.8, wide * 0.8)
            + 0.15 * textureSampleGrad(ssr_reflection_pyramid, color_sampler, uv, narrow * 3.0, wide * 3.0); }
    for (var i = 0; i < tail_count; i += 1) {
        let size = tail_sizes[i];
        // TEMP-SSR-PROF `blocky`: one sample, as before.
        @if(SSR_PROF_BLOCKY) {
        reflection += tail_weights[i] *
            textureSampleGrad(ssr_reflection_pyramid, color_sampler, uv, narrow * size, wide * size);
        }
        // Bilinear filtering of a level as coarse as the blur creases the
        // blur along that level's texel edges, which shows as blocks the size
        // of the blur, at any resolution. So this samples the level twice as
        // fine, at four points spread over the ellipse, which smooths the
        // creases out while blurring about as wide.
        @if(!SSR_PROF_BLOCKY) {
        let n = narrow * size;
        let w = wide * size;
        for (var j = 0; j < 4; j += 1) {
            let offset = (f32(j & 1) - 0.5) * n + (f32(j >> 1u) - 0.5) * w;
            let tap_uv = uv + 0.5 * offset;
            var tap_weight = 0.25 * tail_weights[i];
            // TEMP-SSR-PROF `bilateral`: skip taps centered on another
            // surface, such as a tyre above the floor it stands on.
            @if(SSR_PROF_BILATERAL) {
                let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));
                let tap_depth = textureLoad(depth_prepass_texture,
                    clamp(vec2<i32>(tap_uv * depth_size), vec2(0), vec2<i32>(depth_size) - 1), 0);
                let tap_world = position_ndc_to_world(vec3(uv_to_ndc(tap_uv), tap_depth));
                // Only surfaces above this one's plane: curved surfaces bend
                // away below it.
                let off_plane = dot(tap_world - pbr_input.world_position.xyz, pbr_input.N);
                let tolerance = 0.01 * -view_z + 0.01;
                tap_weight *= select(0.0, 1.0, off_plane < tolerance);
                tap_total += tap_weight;
            }
            reflection += tap_weight * textureSampleGrad(
                ssr_reflection_pyramid, color_sampler, tap_uv, 0.5 * n, 0.5 * w);
            traced += tap_weight * textureSampleGrad(
                ssr_distance_pyramid, color_sampler, tap_uv, 0.5 * n, 0.5 * w).w;
        }
        }
    }

    @if(SSR_PROF_BILATERAL) { reflection /= max(tap_total, 1e-4); }
    // The blur reaches surfaces that SSR doesn't trace, such as a rough tyre
    // standing on a glossy floor. Those have no reflection to give, rather
    // than one that missed, so this averages over the surfaces traced only,
    // by dividing by the fraction of the blur they cover. That fraction is
    // blurred like the reflection, so the result stays continuous.
    @if(!SSR_PROF_UNNORM) {
        reflection /= max(traced, 1e-3);
    }
    // The pyramid stores the color of hits weighted by the fraction of rays
    // that hit, which is how much they count here: the environment map fills
    // in the rest.
    return mix(mirror, reflection, mirror_blend);
}

/// Blurs a pyramid like a GGX lobe whose core is about as wide as a texel of
/// level `lod`. Unlike a single blur, GGX has long tails, which make the edges
/// of rough reflections feather out gradually.
///
/// The GGX kernel, `1 / (1 + r^2)^2`, is a sum of gaussians of every width
/// [1], so this sums the pyramid's levels, which are close to gaussians whose
/// widths double from one to the next, each weighted by how much of the
/// kernel the gaussians of about its width make up.
///
/// [1]: `1 / (1 + r^2)^2 = ∫ t exp(-t (1 + r^2)) dt`
@if(SSR_RESOLVE)
fn sample_ggx_lobe(pyramid: texture_2d<f32>, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    // The weights of the levels from one below the core to three above.
    let weights = array<f32, 5>(0.368, 0.411, 0.161, 0.045, 0.015);
    let base = floor(lod);
    let t = lod - base;
    var sum = vec4(0.0);
    var previous = sample_pyramid_level(pyramid, uv, base - 1.0);
    for (var i = 0; i < 5; i += 1) {
        let next = sample_pyramid_level(pyramid, uv, base + f32(i));
        sum += weights[i] * mix(previous, next, t);
        previous = next;
    }
    return sum;
}

/// Samples a level of a pyramid with a cubic B-spline, or bilinearly at level
/// 0 or below, to keep mirror reflections sharp.
@if(SSR_RESOLVE)
fn sample_pyramid_level(pyramid: texture_2d<f32>, uv: vec2<f32>, level: f32) -> vec4<f32> {
    if (level <= 0.0) {
        return textureSampleLevel(pyramid, color_sampler, uv, 0.0);
    }
    return sample_pyramid(pyramid, uv, level);
}

/// The average distance of the rays a sample of the distance pyramid covers
/// that hit, weighted by the distance; see `approximate_ssr`.
@if(SSR_RESOLVE)
fn ssr_weighted_distance(sample: vec4<f32>, everywhere: vec4<f32>) -> f32 {
    // TEMP-SSR-PROF `meandist`: the plain mean distance of the hits.
    @if(SSR_PROF_MEANDIST) {
        if (true) { return (sample.x + 1e-4 * everywhere.x) / max(sample.y + 1e-4 * everywhere.y, 1e-6); }
    }
    return (sample.z + 1e-4 * everywhere.z) / max(sample.x + 1e-4 * everywhere.x, 1e-6);
}

/// How wide the blur of a reflection `distance` away from a surface at
/// `view_z` is, in texels of the base of the reflection pyramid; see
/// `approximate_ssr`.
@if(SSR_RESOLVE)
fn ssr_blur_texels(distance: f32, view_z: f32, perceptual_roughness: f32, trace_height: f32) -> f32 {
    let alpha = min(perceptual_roughness * perceptual_roughness, 0.99);
    let tan_half_angle = 2.0 * alpha / (1.0 - alpha * alpha);
    let radius = distance * tan_half_angle;
    return radius * view.clip_from_view[1][1] * 0.5 / (-view_z + distance) * trace_height;
}

/// Samples a pyramid between two levels, each with a cubic B-spline, except
/// level 0, which is sampled bilinearly to keep mirror reflections sharp.
@if(SSR_RESOLVE)
fn sample_pyramid_lod(pyramid: texture_2d<f32>, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    let lower = floor(lod);
    var lower_sample = textureSampleLevel(pyramid, color_sampler, uv, 0.0);
    if (lower > 0.0) {
        lower_sample = sample_pyramid(pyramid, uv, lower);
    }
    return mix(lower_sample, sample_pyramid(pyramid, uv, lower + 1.0), lod - lower);
}

/// Samples a level of a pyramid with a cubic B-spline rather than bilinearly,
/// from four bilinear samples, so that blurry levels don't show the texels
/// they're made of [1].
///
/// [1]: Sigg and Hadwiger, "Fast Third-Order Texture Filtering", GPU Gems 2.
@if(SSR_RESOLVE)
fn sample_pyramid(pyramid: texture_2d<f32>, uv: vec2<f32>, level: f32) -> vec4<f32> {
    let level_count = f32(textureNumLevels(pyramid));
    let clamped_level = min(level, level_count - 1.0);
    let size = vec2<f32>(textureDimensions(pyramid, i32(clamped_level)));
    let coord = uv * size - 0.5;
    let f = fract(coord);
    let f2 = f * f;
    let f3 = f2 * f;
    // The B-spline weights of the four texels in each axis, paired up.
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let base = floor(coord) + 0.5;
    let p0 = (base - 1.0 + w1 / g0) / size;
    let p1 = (base + 1.0 + w3 / g1) / size;
    let s00 = textureSampleLevel(pyramid, color_sampler, vec2(p0.x, p0.y), clamped_level);
    let s10 = textureSampleLevel(pyramid, color_sampler, vec2(p1.x, p0.y), clamped_level);
    let s01 = textureSampleLevel(pyramid, color_sampler, vec2(p0.x, p1.y), clamped_level);
    let s11 = textureSampleLevel(pyramid, color_sampler, vec2(p1.x, p1.y), clamped_level);
    return g0.y * (g0.x * s00 + g1.x * s10) + g1.y * (g0.x * s01 + g1.x * s11);
}

@if(!SSR_TRACE)
@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    // Copy pixels outside this viewport because the texture swap replaces the full target.
    let fragment = textureLoad(color_texture, vec2<i32>(in.position.xy), 0);
    if any(in.position.xy < view.main_pass_viewport.xy) ||
        any(in.position.xy >= view.main_pass_viewport.xy + view.main_pass_viewport.zw) {
        return fragment;
    }
    // TEMP-SSR-PROF
    @if(SSR_PROF_PASSTHROUGH) { if (true) { return fragment; } }

    // Sample the depth.
    var frag_coord = in.position;
    frag_coord.z = prepass_utils::prepass_depth(in.position, 0u);

    // Load the G-buffer data.
    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);
    // TEMP-SSR-PROF
    @if(SSR_PROF_GBUFFER_ONLY) { if (true) { return fragment + vec4(pbr_input.N * 1e-6, 0.0); } }

    // Don't do anything if the surface is too rough or too smooth: the
    // environment map's specular light that the deferred lighting pass added
    // stays.
    let perceptual_roughness = pbr_input.material.perceptual_roughness;
    if (perceptual_roughness > ssr_settings.max_perceptual_roughness
        || perceptual_roughness < ssr_settings.min_perceptual_roughness) {
        @if(SSR_PROF_HEATMAP) { if (true) { return vec4(0.0, 0.0, 0.0, 1.0); } }
        return fragment;
    }

    // Edge fade-out depends only on the current pixel, so skip ray marching
    // when this pixel cannot contribute an SSR hit.
    let ndc_position = frag_coord_to_ndc(vec4(in.position.xy, frag_coord.z, 1.0));
    let fade = ssr_fade(perceptual_roughness, ndc_to_uv(ndc_position.xy));

    // Unpack the PBR input.
    var specular_occlusion = pbr_input.specular_occlusion;
    // As the deferred lighting pass occludes the environment map's specular
    // light, so that this pass takes out what it added.
    @if(SCREEN_SPACE_AMBIENT_OCCLUSION) {
        let ssao = textureLoad(
            screen_space_ambient_occlusion_texture,
            vec2<i32>(in.position.xy - view.main_pass_viewport.xy),
            0i
        ).r;
        let ssao_NdotV = clamp(dot(pbr_input.N, pbr_input.V), 0.0001, 1.0);
        let ssao_roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
        // Lagarde and Rousiers 2014, "Moving Frostbite to Physically Based Rendering"
        specular_occlusion = saturate(
            pow(ssao_NdotV + ssao, exp2(-16.0 * ssao_roughness - 1.0)) - 1.0 + ssao
        );
    }
    let world_position = pbr_input.world_position.xyz;
    let N = pbr_input.N;
    let V = pbr_input.V;

    // The reflected light, and the fraction of rays that hit something.
    var indirect_light = vec3(0.0);
    var ssr_hit = 0.0;
    @if(SSR_RESOLVE) {
        // Upsample the reflections traced at reduced resolution.
        var upsampled: vec4<f32>;
        @if(SSR_APPROXIMATE)
        { upsampled = approximate_ssr(frag_coord, pbr_input); }
        @if(!SSR_APPROXIMATE)
        { upsampled = upsample_ssr(frag_coord, pbr_input, false); }
        indirect_light = upsampled.rgb * ssr_specular_albedo(pbr_input) * fade;
        ssr_hit = upsampled.a;
        @if(SSR_PROF_RADIUS && SSR_APPROXIMATE) { if (true) { return vec4(ssr_debug_radius, 1.0); } }
    }
    @if(!SSR_RESOLVE) {
        if (fade != 0.0) {
            let traced = trace_ssr(pbr_input, in.position.xy);
            indirect_light = traced.rgb * fade;
            ssr_hit = traced.a;
        }
    }

    // TEMP-SSR-PROF: the raw rays of the trace pass under each pixel. MIP0:
    // the color each hit, magenta where it missed, black where untraced. DIST:
    // how far each hit went, / 4, in red; misses blue; untraced black.
    @if(SSR_RESOLVE && (SSR_PROF_MIP0 || SSR_PROF_DIST)) {
        let dbg_scale = f32(ssr_settings.resolution_scale);
        let dbg_coord = vec2<i32>(floor((frag_coord.xy - 0.5 - vec2<f32>(ssr_trace_offset())) / dbg_scale + 0.5));
        let dbg_ray = textureLoad(ssr_trace_texture, dbg_coord, 0);
        let dbg_distance = bitcast<f32>(dbg_ray.y);
        var dbg = vec3(0.0);
        if (dbg_ray.w != 0u) {
            if (dbg_distance < 0.0) {
                dbg = vec3(1.0, 0.0, 1.0);
                @if(SSR_PROF_DIST) { dbg = vec3(0.0, 0.0, 1.0); }
            } else {
                @if(SSR_PROF_MIP0) { dbg = textureLoad(ssr_reflection_pyramid, dbg_coord, 0).rgb; }
                @if(SSR_PROF_DIST) { dbg = vec3(dbg_distance / 4.0, 0.0, 0.0); }
            }
        }
        if (true) { return vec4(dbg, 1.0); }
    }

    // TEMP-SSR-PROF: raw counters, R: pyramid steps / 64, G: depth checks / 64,
    // B: 0.5 + candidates / 16. Pixels SSR skips are black.
    @if(SSR_PROF_HEATMAP) {
        if (true) {
            return vec4(
                f32(ssr_debug_pyramid_steps) / 64.0,
                f32(ssr_debug_depth_checks) / 64.0,
                0.5 + f32(ssr_debug_candidates) / 16.0,
                1.0,
            );
        }
    }

    // TEMP-SSR-PROF: every ray misses.
    @if(SSR_PROF_ALLMISS) { indirect_light = vec3(0.0); ssr_hit = 0.0; }
    // TEMP-SSR-PROF
    @if(SSR_PROF_NO_ENV) { if (true) { return vec4(fragment.rgb + indirect_light, fragment.a); } }

    // Sample the environment map if necessary.
    //
    // This will take the specular part of the environment map into account.
    //
    // TODO: Merge this with the duplicated code in `apply_pbr_lighting`.
@if(ENVIRONMENT_MAP) {
    // Unpack values required for environment mapping.
    let base_color = pbr_input.material.base_color.rgb;
    let metallic = pbr_input.material.metallic;
    let reflectance = pbr_input.material.reflectance;
    let specular_transmission = pbr_input.material.specular_transmission;
    let diffuse_transmission = pbr_input.material.diffuse_transmission;

    // Do the above calculations again for the clearcoat layer. Remember that
    // the clearcoat can have its own roughness and its own normal.
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat = pbr_input.material.clearcoat;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_perceptual_roughness = pbr_input.material.clearcoat_perceptual_roughness;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_roughness = lighting::perceptualRoughnessToRoughness(clearcoat_perceptual_roughness);
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_N = pbr_input.clearcoat_N;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_NdotV = clamp(dot(clearcoat_N, pbr_input.V), 0.0001, 1.0);
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_R = reflect(-pbr_input.V, clearcoat_N);

    // Calculate various other values needed for environment mapping.
    let env_roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    let diffuse_color = pbr_functions::calculate_diffuse_color(
        base_color,
        metallic,
        specular_transmission,
        diffuse_transmission
    );
    let NdotV = clamp(dot(N, V), 0.0001, 1.0);
    let F_ab = lighting::F_AB(perceptual_roughness, NdotV);
    let F0_dielectric = pbr_functions::calculate_F0_dielectric(reflectance);

    // Don't add stochastic noise to hits that sample the prefiltered env map.
    // The prefiltered env map already accounts for roughness.
    let R = reflect(-V, N);

    // Pack all the values into a structure.
    var lighting_input: lighting::LightingInput;
    lighting_input.layers[LAYER_BASE].NdotV = NdotV;
    lighting_input.layers[LAYER_BASE].N = N;
    lighting_input.layers[LAYER_BASE].R = R;
    lighting_input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    lighting_input.layers[LAYER_BASE].roughness = env_roughness;
    lighting_input.P = world_position.xyz;
    lighting_input.V = V;
    lighting_input.diffuse_color = diffuse_color;
    lighting_input.metallic = metallic;
    lighting_input.F0_dielectric = F0_dielectric;
    lighting_input.F0_metallic = base_color;
    lighting_input.F_ab = F_ab;
    @if(STANDARD_MATERIAL_CLEARCOAT) {
    lighting_input.layers[LAYER_CLEARCOAT].NdotV = clearcoat_NdotV;
    lighting_input.layers[LAYER_CLEARCOAT].N = clearcoat_N;
    lighting_input.layers[LAYER_CLEARCOAT].R = clearcoat_R;
    lighting_input.layers[LAYER_CLEARCOAT].perceptual_roughness = clearcoat_perceptual_roughness;
    lighting_input.layers[LAYER_CLEARCOAT].roughness = clearcoat_roughness;
    lighting_input.clearcoat_strength = clearcoat;
    }

    // Determine which cluster we're in. We'll need this to find the right
    // reflection probe.
    let cluster_index = clustered_forward::view_fragment_cluster_index(
        frag_coord.xy, frag_coord.z, false);
    var clusterable_object_index_ranges =
        clustered_forward::unpack_clusterable_object_index_ranges(cluster_index);

    // Sample the environment map.
    //
    // We pass `true` for `found_diffuse_indirect` here because we only want
    // the specular part; the diffuse part was already accumulated in the
    // main PBR pass.
    let environment_light = environment_map::environment_map_light(
        &lighting_input, &clusterable_object_index_ranges, true);

    // Accumulate the environment map light.
    // Note that we multiply by (1.0 - ssr_hit * fade) to occlude the
    // environment map where SSR hits.
    let environment_scale = view.exposure * specular_occlusion;
    var base_light = indirect_light +
        environment_scale * environment_light.specular * (1.0 - ssr_hit * fade);

    // A clearcoat reflects the same scene over the base layer, and on glossy
    // paint, most of what reflects. Its normal is the base layer's unless it
    // has a normal map of its own, so its mirror reflection follows the rays
    // already traced. The environment map above holds both layers,
    // `base * (1 - Fc)^2 + clearcoat * Fc` [1], so this takes the base layer's
    // own part out and replaces the clearcoat's with the reflection the rays
    // found, and the environment map's where they missed.
    //
    // [1]: https://google.github.io/filament/Filament.md.html#lighting/imagebasedlights/clearcoat
    @if(STANDARD_MATERIAL_CLEARCOAT && SSR_RESOLVE) {
    if (clearcoat > 0.0) {
        let Fc = (0.04 + 0.96 * pow(1.0 - clearcoat_NdotV, 5.0)) * clearcoat;
        var base_only_input = lighting_input;
        base_only_input.clearcoat_strength = 0.0;
        let base_environment = environment_map::environment_map_light(
            &base_only_input, &clusterable_object_index_ranges, true).specular;
        let inv_Fc = (1.0 - Fc) * (1.0 - Fc);
        let clearcoat_environment = environment_light.specular - base_environment * inv_Fc;
        var clearcoat_input = pbr_input;
        clearcoat_input.N = clearcoat_N;
        let clearcoat_ssr = upsample_ssr(frag_coord, clearcoat_input, true);
        base_light = (indirect_light + environment_scale * base_environment * (1.0 - ssr_hit * fade)) * inv_Fc
            + clearcoat_ssr.rgb * Fc * fade
            + environment_scale * clearcoat_environment * (1.0 - clearcoat_ssr.a * fade);
    }
    }
    // Bevy's deferred lighting pass already added the environment map's
    // specular light, not knowing that this pass replaces it, so take that
    // out.
    indirect_light = base_light - environment_scale * environment_light.specular;
}

    // Write the results. Taking out the environment map's light can leave a
    // little below zero where the two passes' estimates of it differ.
    return vec4(max(fragment.rgb + indirect_light, vec3(0.0)), fragment.a);
}
