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
    DepthRayMarch,
    DepthRayMarchResult,
    is_orthographic,
};
import bevy_render::{
    view::View,
    maths::{orthonormalize, PI},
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

/// In approximate mode, the distance pyramid; see
/// `reflection_pyramid.wesl`.
@if(SSR_RESOLVE)
@group(2) @binding(8) var ssr_distance_pyramid: texture_2d<f32>;

@group(2) @binding(9) var<uniform> ssr_settings: ScreenSpaceReflectionsSettings;

/// In approximate mode, how far into each tile of the trace texture the blur
/// of the hits reaches, in its texels, squared; see `ssr_tiles.wesl`.
@if(SSR_RESOLVE)
@group(2) @binding(10) var ssr_tile_reach: texture_2d<f32>;

/// In approximate mode, the blurred reflections of the pixels that were
/// traced, from the `SSR_BLUR` pass, at the trace texture's resolution. See
/// `SsrBlur`.
@if(SSR_RESOLVE)
@group(2) @binding(11) var ssr_blur_near: texture_2d<f32>;
@if(SSR_RESOLVE)
@group(2) @binding(12) var ssr_blur_far: texture_2d<f32>;
@if(SSR_RESOLVE)
@group(2) @binding(13) var ssr_blur_width: texture_2d<f32>;

/// The last frame, antialiased.
@if(SSR_HISTORY)
@group(2) @binding(14) var ssr_history_texture: texture_2d<f32>;

/// What was at a UV of this frame, in the last, or 0 in alpha if there wasn't
/// one.
///
/// The last frame isn't jittered, so this frame's jitter is taken out first.
@if(SSR_HISTORY)
fn ssr_history(hit_uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(depth_prepass_texture));
    let texel = clamp(floor(hit_uv * size), vec2(0.0), size - 1.0);
    let depth = max(textureLoad(depth_prepass_texture, vec2<i32>(texel), 0), 1e-7);
    let world = position_ndc_to_world(vec3(ssr_depth_uv_to_ndc(hit_uv), depth));
    let clip = view.unjittered_clip_from_world * vec4(world, 1.0);
    var uv = ssr_ndc_to_depth_uv(clip.xy / clip.w);
    @if(MOTION_VECTOR_PREPASS)
    { uv -= prepass_utils::prepass_motion_vector(vec4(texel + 0.5, 0.0, 1.0), 0u); }
    // What just came into view is read from the edge nearest to it: this frame
    // has no reflections of its own yet, so it's darker, and switching between
    // the two would flicker along the edges of the screen.
    let edge = 0.5 / vec2<f32>(textureDimensions(ssr_history_texture));
    return textureSampleLevel(ssr_history_texture, color_sampler, clamp(uv, edge, 1.0 - edge), 0.0);
}

/// The position in NDC of a UV of the depth texture, which can be larger than
/// the viewport, and the other way around.
fn ssr_depth_uv_to_ndc(uv: vec2<f32>) -> vec2<f32> {
    let pixel = uv * vec2<f32>(textureDimensions(depth_prepass_texture));
    return uv_to_ndc((pixel - view.main_pass_viewport.xy) / view.main_pass_viewport.zw);
}
fn ssr_ndc_to_depth_uv(ndc: vec2<f32>) -> vec2<f32> {
    let pixel = ndc_to_uv(ndc) * view.main_pass_viewport.zw + view.main_pass_viewport.xy;
    return pixel / vec2<f32>(textureDimensions(depth_prepass_texture));
}

/// The height of the viewport in texels of the trace texture.
fn ssr_trace_height() -> f32 {
    return view.main_pass_viewport.w / f32(ssr_settings.resolution_scale);
}

/// How many texels of the trace texture a world unit covers, `distance` away
/// from the camera.
fn ssr_texels_per_unit(distance: f32) -> f32 {
    let at_1 = view.clip_from_view[1][1] * 0.5 * ssr_trace_height();
    if (is_orthographic()) {
        return at_1;
    }
    return at_1 / distance;
}

/// The depth of a surface as the distance pyramid holds it, in half floats.
///
/// A plane's changes evenly across the screen, and it's larger the closer to
/// the camera. NDC depth is both, but in an orthographic view it's close to 1
/// near the camera, where half floats are coarse, so there it's counted from
/// the camera instead.
fn ssr_plane_depth(ndc_depth: f32) -> f32 {
    if (is_orthographic()) {
        return ndc_depth - view.clip_from_view[3][2];
    }
    return ndc_depth;
}

/// How far the blur of the hits reaches into the tile of a point of the trace
/// texture.
@if(SSR_RESOLVE)
fn ssr_tile_reach_at(trace_coord: vec2<f32>) -> f32 {
    let tiles = vec2<i32>(textureDimensions(ssr_tile_reach));
    // `TILE_SIZE` in `ssr_tiles.wesl`.
    let tile = clamp(vec2<i32>(floor(trace_coord / 16.0)), vec2(0), tiles - 1);
    return sqrt(textureLoad(ssr_tile_reach, tile, 0).x);
}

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
    var raymarch = ssr_raymarch_setup(R_world, P_world, jitter);
    return depth_ray_march_march(&raymarch);
}

/// Like [`ssr_raymarch`], but a ray that hits the surface it left, of normal
/// `N_world`, carries on past it.
///
/// The march compares the ray with one depth per texel, taken at its center, so
/// a ray that recedes from the camera can fall behind the far half of the very
/// texel it starts in. The filtered depth normally tells that apart, but not
/// next to a silhouette, where it blends in the nearer object.
fn ssr_raymarch_in_front(
    R_world: vec3<f32>,
    P_world: vec3<f32>,
    N_world: vec3<f32>,
    jitter: f32,
) -> DepthRayMarchResult {
    var raymarch = ssr_raymarch_setup(R_world, P_world, jitter);
    var result = depth_ray_march_march(&raymarch);
    if (result.hit && ssr_hit_own_surface(result.hit_uv, R_world, P_world, N_world)) {
        let delta_cs = raymarch.ray_end_cs - raymarch.ray_start_cs;
        let delta_px = abs(delta_cs.xy) * 0.5 * view.main_pass_viewport.zw;
        let one_texel_t = 1.0 / max(max(delta_px.x, delta_px.y), 1.0);
        raymarch.ray_start_cs += delta_cs * min(result.hit_t + one_texel_t, 1.0);
        result = depth_ray_march_march(&raymarch);
        if (result.hit && ssr_hit_own_surface(result.hit_uv, R_world, P_world, N_world)) {
            result.hit = false;
        }
    }
    return result;
}

/// Whether what a ray hit is the surface it left.
///
/// A real hit lies about as far off that surface as the ray had got by then;
/// one on the surface itself doesn't. The depth buffer holds the depth at the
/// center of a texel, so that's where the surface lies: with the position of
/// the hit within the texel instead, the depth would put it off the surface.
fn ssr_hit_own_surface(hit_uv: vec2<f32>, R: vec3<f32>, P: vec3<f32>, N: vec3<f32>) -> bool {
    let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));
    let texel = clamp(floor(hit_uv * depth_size), vec2(0.0), depth_size - 1.0);
    let depth = textureLoad(depth_prepass_texture, vec2<i32>(texel), 0);
    let at_hit = position_ndc_to_world(vec3(ssr_depth_uv_to_ndc(hit_uv), depth)) - P;
    let at_center = position_ndc_to_world(vec3(ssr_depth_uv_to_ndc((texel + 0.5) / depth_size), depth)) - P;
    return dot(at_center, N) < 0.25 * length(at_hit) * dot(R, N);
}

fn ssr_raymarch_setup(R_world: vec3<f32>, P_world: vec3<f32>, jitter: f32) -> DepthRayMarch {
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

    return raymarch;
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
        raymarch_jitter = 1.0;
    }
    // Even the narrowest lobe has a tail: one sample in a few hundred would leave
    // it far from the mirror direction, and hit something else.
    @if(SSR_APPROXIMATE)
    {
        brdf_sample.wi = reflect(-V_tangent, N_tangent);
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
    // Approximate mode doesn't rely on accumulation over time: tracing other
    // pixels each frame would only make the reflections flicker.
    @if(SSR_APPROXIMATE)
    { return vec2(scale / 2); }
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
///   In approximate mode, what `ssr_pack_surface` packs.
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

/// Returns the color of what a ray hit, antialiased.
///
/// The scene isn't antialiased yet, and a surface that the camera sees edge on
/// may face the reflecting one: a whole patch of rays then reads the same few
/// pixels, and a glint that comes and goes in one of them would light up all of
/// the patch. This averages the pixels around the hit that show the same
/// surface, each weighed down by how bright it is, as when resolving
/// multisampled HDR, or a single glint would still outshine the rest.
@if(SSR_TRACE && SSR_APPROXIMATE)
fn ssr_hit_color(texel: vec2<i32>, size: vec2<f32>) -> vec3<f32> {
    let last = vec2<i32>(size) - 1;
    let hit_z = depth_ndc_to_view_z(max(textureLoad(depth_prepass_texture, texel, 0), 1e-7));
    var color = vec3(0.0);
    var total = 0.0;
    for (var i = 0; i < 9; i += 1) {
        let other = clamp(texel + vec2(i % 3, i / 3) - 1, vec2(0), last);
        let z = depth_ndc_to_view_z(max(textureLoad(depth_prepass_texture, other, 0), 1e-7));
        if (abs(z - hit_z) > ssr_settings.thickness) {
            continue;
        }
        let c = textureLoad(color_texture, other, 0).rgb;
        let weight = 1.0 / (1.0 + max(max(c.r, c.g), c.b));
        color += weight * c;
        total += weight;
    }
    return color / total;
}

@if(SSR_TRACE && SSR_APPROXIMATE)
@fragment
fn fragment(in: FullscreenVertexOutput) -> ApproximateTraceOutput {
    let traced = ssr_trace(in);
    var output: ApproximateTraceOutput;
    output.ray = traced.ray;
    output.reflection = vec4(0.0);
    output.distance = vec4(0.0);
    if (traced.hit) {
        // The color of the texel whose depth the hit was placed on. Rays that
        // pass under an object, behind the part of it hidden from the camera,
        // first go behind the depth buffer at its silhouette, and a filtered
        // read there would blend in whatever lies just past the edge.
        let color_size = vec2<f32>(textureDimensions(color_texture));
        let color_texel = clamp(vec2<i32>(traced.hit_uv * color_size), vec2(0), vec2<i32>(color_size) - 1);
        var last = vec4(0.0);
        @if(SSR_HISTORY) { last = ssr_history(traced.hit_uv); }
        if (last.a > 0.0) {
            output.reflection = vec4(last.rgb, 1.0);
        } else {
            output.reflection = vec4(ssr_hit_color(color_texel, color_size), 1.0);
        }
        output.distance = vec4(traced.foot, 0.0, traced.blur_log2, 0.0);
    }
    // Whether this texel's surface was traced at all, hit or miss, so that the
    // blur can leave out surfaces that SSR doesn't reflect in; see
    // `approximate_ssr`.
    output.distance.y = select(0.0, 1.0, traced.ray.w != 0u);
    // Which surface it's on, for the same reason; see `ssr_blur_level`.
    output.distance.w = select(0.0, ssr_plane_depth(bitcast<f32>(traced.ray.w)), traced.ray.w != 0u);
    return output;
}

struct SsrTraceResult {
    /// The texel of the trace texture.
    ray: vec4<u32>,
    hit: bool,
    hit_uv: vec2<f32>,
    /// The log2 of how wide the blur of this ray's reflection is, in trace
    /// texels, over how rough the surface is; see `ssr_lobe_spread`.
    blur_log2: f32,
    foot: f32,
}

/// How the blur of a reflection looks on screen, against that of a flat surface
/// like it.
struct SsrLobe {
    /// How wide it is across its narrow axis, and along its long one, of the
    /// flat surface's.
    narrow: f32,
    long: f32,
    /// How wide it is across, of how long it is.
    aspect: f32,
    /// The direction of its long axis.
    axis: vec2<f32>,
}

/// The blur of a flat surface, whose long axis is `ssr_long_axis`.
fn ssr_flat_lobe(long_axis: vec2<f32>) -> SsrLobe {
    let stretch = length(long_axis);
    return SsrLobe(1.0, 1.0, 1.0 / stretch, long_axis / stretch);
}

/// How a curved surface blurs what it reflects, `distance` away.
///
/// A curved mirror shrinks what it reflects: from one pixel to the next, the
/// point its ray lands on moves further than from a flat one, so the lobe,
/// which is as wide there either way, covers fewer pixels. A pipe does so only
/// around it, not along it. So this takes the ellipse that a flat surface blurs
/// over on screen to where the rays land, and back through this surface.
@if(SSR_TRACE && SSR_APPROXIMATE)
fn ssr_curved_lobe(
    pixel: vec2<i32>,
    pbr_input: pbr_types::PbrInput,
    depth: f32,
    R: vec3<f32>,
    distance: f32,
) -> SsrLobe {
    let first = vec2<i32>(view.main_pass_viewport.xy);
    let last = first + vec2<i32>(view.main_pass_viewport.zw) - 1;
    let landing = orthonormalize(R);
    // How far the landing point moves, on this surface and on a flat one.
    var curved: mat2x2<f32>;
    var plane: mat2x2<f32>;
    for (var axis = 0; axis < 2; axis += 1) {
        // To the side where the depth changes the least, as the other may be
        // past the surface's edge.
        let step = select(vec2(0, 1), vec2(1, 0), axis == 0) * i32(ssr_settings.resolution_scale);
        let before = clamp(pixel - step, first, last);
        let after = clamp(pixel + step, first, last);
        let depth_before = textureLoad(depth_prepass_texture, before, 0);
        let depth_after = textureLoad(depth_prepass_texture, after, 0);
        let use_before = all(after == pixel) ||
            (any(before != pixel) && abs(depth_before - depth) < abs(depth_after - depth));
        let neighbor = select(after, before, use_before);
        let neighbor_depth = select(depth_after, depth_before, use_before);
        let P = position_ndc_to_world(frag_coord_to_ndc(vec4(vec2<f32>(neighbor) + 0.5, neighbor_depth, 1.0)));
        let gbuffer = textureLoad(deferred_prepass_texture, neighbor, 0);
        let N = octahedral_decode(pbr_deferred_types::unpack_24bit_normal(gbuffer.a));
        let V = pbr_functions::calculate_view(vec4(P, 1.0), is_orthographic());
        let moved = P - pbr_input.world_position.xyz;
        let side = select(1.0, -1.0, use_before);
        curved[axis] = side * ((moved + distance * (reflect(-V, N) - R)) * landing).xy;
        plane[axis] = side * ((moved + distance * (reflect(-V, pbr_input.N) - R)) * landing).xy;
    }
    let long_axis = ssr_long_axis(pbr_input.N, pbr_input.V);
    var lobe = ssr_flat_lobe(long_axis);
    let area = determinant(curved);
    // All the rays land on one point.
    if (abs(area) <= 1e-6 * abs(determinant(plane))) {
        return lobe;
    }
    let to_screen = mat2x2(curved[1].y, -curved[0].y, -curved[1].x, curved[0].x) * plane;
    let along = to_screen * lobe.axis / area;
    let across = to_screen * vec2(-lobe.axis.y, lobe.axis.x) * lobe.aspect / area;
    // The axes of the ellipse that these two span.
    let xx = along.x * along.x + across.x * across.x;
    let yy = along.y * along.y + across.y * across.y;
    let xy = along.x * along.y + across.x * across.y;
    let middle = 0.5 * (xx + yy);
    let apart = length(vec2(0.5 * (xx - yy), xy));
    // One that focuses instead blurs like a flat one, at most.
    let longest = sqrt(middle + apart);
    // Rays this far apart can't tell a blur narrower than level 0's from it:
    // where the reflection shrinks to less, each would show as a dot.
    let flat_width = 1.294 / 0.82 * lobe.aspect
        * ssr_lobe_sigma(distance, depth_ndc_to_view_z(max(depth, 1e-7)), pbr_input.material.perceptual_roughness);
    let least = min(lobe.aspect / max(flat_width, 1.0), longest);
    let narrow = clamp(abs(along.x * across.y - along.y * across.x) / longest, least, max(lobe.aspect, least));
    // Nor longer than 4 times its width, unless a flat one's is: each sample
    // along it costs as much, and the further ones are of rays that say less
    // of this surface.
    let long = max(min(min(longest, 1.0), narrow / min(lobe.aspect, 0.25)), narrow);
    if (abs(long - 1.0) < 0.02 && abs(narrow - lobe.aspect) < 0.02 * lobe.aspect) {
        return lobe;
    }
    let angle = 0.5 * atan2(2.0 * xy, xx - yy);
    return SsrLobe(min(narrow / lobe.aspect, 1.0), long, min(narrow / long, 1.0), vec2(cos(angle), sin(angle)));
}

/// Packs what the trace stores of a surface: its roughness and its lobe.
@if(SSR_TRACE && SSR_APPROXIMATE)
fn ssr_pack_surface(perceptual_roughness: f32, lobe: SsrLobe) -> u32 {
    // The last angle stands for flat surfaces.
    var angle = 1.0;
    if (lobe.narrow < 1.0 || lobe.long < 1.0) {
        angle = fract(atan2(lobe.axis.y, lobe.axis.x) / PI + 1.0) * 254.0 / 255.0;
    }
    return pack4x8unorm(vec4(perceptual_roughness, sqrt(lobe.narrow), lobe.aspect, angle));
}

/// The lobe that `ssr_pack_surface` packed, of a surface whose `ssr_long_axis`
/// is `long_axis`.
@if(SSR_RESOLVE)
fn ssr_unpack_lobe(packed: u32, long_axis: vec2<f32>) -> SsrLobe {
    var lobe = ssr_flat_lobe(long_axis);
    let surface = unpack4x8unorm(packed);
    if (surface.w < 1.0) {
        let angle = surface.w * 255.0 / 254.0 * PI;
        let axis = vec2(cos(angle), sin(angle));
        lobe.narrow = surface.y * surface.y;
        lobe.long = min(lobe.narrow * lobe.aspect / max(surface.z, 0.05), 1.0);
        lobe.aspect = max(surface.z, 0.05);
        // Away from the foot of what it reflects.
        lobe.axis = select(-axis, axis, dot(axis, long_axis) >= 0.0);
    }
    return lobe;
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
    // Nothing was drawn here.
    if (frag_coord.z <= 0.0) {
        return not_traced;
    }

    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    // Drawn in the forward pass, so there's no G-buffer to reflect with, only
    // what it's cleared to: 1 in alpha, and 0 in the rest, which no surface is,
    // as they include its occlusion.
    if (all(gbuffer.rgb == vec3(0u))) {
        return not_traced;
    }
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);

    let ndc_position = frag_coord_to_ndc(frag_coord);
    let fade = ssr_fade(pbr_input.material.perceptual_roughness, ndc_to_uv(ndc_position.xy));
    if (fade == 0.0) {
        return not_traced;
    }

    // Index the noise by trace texel rather than by pixel, so that the rays
    // traced form a blue noise pattern among themselves.
    let ray = ssr_sample_ray(pbr_input, in.position.xy);
    let result = ssr_raymarch_in_front(ray.R, pbr_input.world_position.xyz, pbr_input.N, ray.jitter);
    var distance = -1.0;
    if (result.hit) {
        let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));
        let hit_depth = textureLoad(depth_prepass_texture, vec2<i32>(result.hit_uv * depth_size), 0);
        let hit_world = position_ndc_to_world(vec3(ssr_depth_uv_to_ndc(result.hit_uv), hit_depth));
        distance = length(hit_world - pbr_input.world_position.xyz);
    }
    var blur_scale = 1.0;
    var traced: SsrTraceResult;
    traced.ray = vec4(
        pack2x16unorm(octahedral_encode(ray.R)),
        bitcast<u32>(distance),
        bitcast<u32>(ray.pdf),
        bitcast<u32>(max(frag_coord.z, 1e-7)),
    );
    // Mirror rays have no PDF to weigh them by, but their blur depends on how
    // rough the surface is, and how curved.
    @if(SSR_APPROXIMATE)
    {
        var lobe = ssr_flat_lobe(ssr_long_axis(pbr_input.N, pbr_input.V));
        if (result.hit) {
            lobe = ssr_curved_lobe(vec2<i32>(pixel), pbr_input, frag_coord.z, ray.R, distance);
        }
        traced.ray.z = ssr_pack_surface(pbr_input.material.perceptual_roughness, lobe);
        blur_scale = lobe.narrow;
    }
    traced.hit = result.hit;
    traced.hit_uv = result.hit_uv;
    traced.blur_log2 = 0.0;
    traced.foot = 0.0;
    if (result.hit) {
        // How wide a lobe would blur over that distance, but for how rough the
        // surface is: each pixel that this reflection blurs into goes by its
        // own roughness. In units of a level's own blur, which across is 0.82
        // of its texels, from the pyramid's tents, the bilinear tap and the
        // pair of taps; see `ssr_blur_level`.
        let reach = blur_scale * ssr_lobe_reach(distance, depth_ndc_to_view_z(max(frag_coord.z, 1e-7)));
        // The blur is a Student-t of scale √2 α, 1.294 times the σ of
        // `ssr_lobe_sigma`; see `lobe_share`.
        traced.blur_log2 = log2(max(1.294 * reach / 0.82, 1e-3));
        // How far on screen the foot of what was hit is, where it stands on the
        // surface: about halfway from the pixel to the hit.
        let ray_length = length(result.hit_uv * vec2<f32>(textureDimensions(depth_prepass_texture)) - pixel)
            / f32(ssr_settings.resolution_scale);
        traced.foot = max(0.5 * ray_length, 1.0);
    }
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
    let candidates = select(4, 16, !mirror && perceptual_roughness > SSR_REUSE_ALL_ROUGHNESS);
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
            hit_uv = ssr_ndc_to_depth_uv(position_world_to_ndc(hit_world).xy);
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
    }

    if (mirror) {
        if (hit_weight <= 1e-6) {
            return vec4(0.0);
        }
        let radiance = ssr_follow_mirror(pbr_input, hit_distance_sum / hit_weight);
        if (radiance.a == 0.0) {
            return vec4(0.0);
        }
        // Where only some of the rays nearby hit, the environment map fills in
        // the rest, so this reflection only counts that much.
        let hit_fraction = hit_weight / blended_weight;
        return radiance * hit_fraction;
    }

    var pick = select(plain_pick, reuse_pick, reuse_weight > 0.0);
    // With the spatio-temporal blue noise texture, pick with one blue noise
    // value over the running total of the weights instead, so that the picks
    // of neighboring pixels and frames are evenly spread. Temporal
    // antialiasing averages that noise out faster than white noise.
    @if(!SSR_APPROXIMATE) {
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
    }
    if (pick.x == 0.0) {
        return vec4(0.0);
    }
    let radiance = textureSampleLevel(color_texture, color_sampler, pick.yz, 0.0).rgb;
    return vec4(radiance, 1.0);
}

/// The light a pixel reflects like a mirror, from what's `distance` away, with
/// 1 in alpha, or 0 where nothing is there.
@if(SSR_RESOLVE)
fn ssr_follow_mirror(pbr_input: pbr_types::PbrInput, distance: f32) -> vec4<f32> {
    let N = pbr_input.N;
    let V = pbr_input.V;
    let P = pbr_input.world_position.xyz;
    // A mirror reflects in one exact direction, and the distance its ray
    // travels changes smoothly from pixel to pixel across a surface, so
    // interpolate the distance of the nearby rays and follow this pixel's
    // own reflection that far. Blending the colors the nearby rays found
    // instead would blend slightly offset copies of the reflection.
    let hit_ndc = position_world_to_ndc(P + reflect(-V, N) * distance);
    let hit_uv = ssr_ndc_to_depth_uv(hit_ndc.xy);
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
    if (any(abs(hit_ndc.xy) > vec2(1.0)) ||
        abs(scene_view_z - hit_view_z) > ssr_settings.thickness) {
        return vec4(0.0);
    }
    // Near the foot of a rounded object, the rays nearby went less far on
    // average than this one would, and that far it lands on the surface it
    // left, just in front of the object, which isn't a reflection.
    if (ssr_hit_own_surface(hit_uv, reflect(-V, N), P, N)) {
        return vec4(0.0);
    }
    @if(SSR_HISTORY) {
        let last = ssr_history(hit_uv);
        if (last.a > 0.0) { return vec4(last.rgb, 1.0); }
    }
    return vec4(textureSampleLevel(color_texture, color_sampler, hit_uv, 0.0).rgb, 1.0);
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

/// How a pixel's reflected lobe looks on screen, for `ssr_blur_level`.
struct SsrCone {
    /// The pixel's position in the trace texture and the pyramids.
    band_uv: vec2<f32>,
    trace_size: vec2<f32>,
    /// The directions on screen of the lobe's long and narrow axes.
    along_axis: vec2<f32>,
    across_axis: vec2<f32>,
    nv: f32,
    /// How wide the lobe is across, of how long.
    aspect: f32,
    /// The cosine between its long axis and the plane of incidence on screen.
    incidence: f32,
    /// The elevation of the mirror ray over the surface, its tangent, and the
    /// square of its cosine.
    elevation: f32,
    slope: f32,
    cos2: f32,
    /// How wide the blur of this pixel's own rays is, of level 0's.
    own_scale: f32,
    /// The same along the lobe, where a flat surface's is `own_scale` too.
    own_length: f32,
    /// How much of this pixel its own rays hit in, and how far they went.
    own_part: f32,
    own_distance: f32,
    /// The log2 of how wide the lobe is across, at a distance of 1.
    spread_log2: f32,
    /// How many levels of the pyramids the lobe takes in.
    count: u32,
    /// How much the surface's depth changes per texel of the trace texture.
    depth_gradient: vec2<f32>,
}

/// What a pixel's lobe takes in of one level of the pyramids, or of several.
struct SsrBlurLevel {
    /// The color of the hits, premultiplied by their share of the lobe, and
    /// that share in alpha.
    hit: vec4<f32>,
    /// The log2 of the scale of the blur of the hits, premultiplied.
    blur: f32,
    /// The fraction of the rays that missed, out of those traced.
    miss: f32,
}

/// The reflection in a pixel, split between level 0 of the pyramids and the
/// levels after it.
struct SsrBlur {
    near: SsrBlurLevel,
    far: SsrBlurLevel,
}

/// What each target of the `SSR_BLUR` pass holds.
struct SsrBlurOutput {
    @location(0) near: vec4<f32>,
    @location(1) far: vec4<f32>,
    /// `blur` and `miss` of the near level, then of the far levels.
    @location(2) width: vec4<f32>,
}

/// What each target of the `SSR_BLUR_WIDE` pass holds.
struct SsrBlurWideOutput {
    @location(0) hit: vec4<f32>,
    /// `blur` and `miss`.
    @location(1) width: vec4<f32>,
}

/// Blurs levels 2 and up of the pyramids, for every other pixel that was traced
/// along each axis. Those levels are at least twice as wide as level 1, so
/// interpolating between pixels this far apart is as close as it is for level 1
/// between all of them; see `approximate_ssr`.
@if(SSR_BLUR_WIDE)
@fragment
fn fragment(in: FullscreenVertexOutput) -> SsrBlurWideOutput {
    let texel = 2 * vec2<i32>(in.position.xy);
    let ray = textureLoad(ssr_trace_texture, texel, 0);
    var output: SsrBlurWideOutput;
    output.width = vec4(0.0, 1.0, 0.0, 0.0);
    if (ray.w == 0u || ssr_tile_reach_at(vec2<f32>(texel)) <= 0.0) {
        return output;
    }
    let frag_coord = vec4(vec2<f32>(ssr_trace_texel_to_pixel(texel)) + 0.5, bitcast<f32>(ray.w), 1.0);
    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);
    let wide = ssr_blur_wide(frag_coord, pbr_input, ssr_cone(frag_coord, pbr_input, 0.0, 0.0,
        ssr_unpack_lobe(ray.z, ssr_long_axis(pbr_input.N, pbr_input.V))));
    output.hit = wide.hit;
    output.width = vec4(wide.blur, wide.miss, 0.0, 0.0);
    return output;
}

/// Blurs the reflections of the pixels that were traced.
@if(SSR_BLUR && !SSR_BLUR_WIDE)
@fragment
fn fragment(in: FullscreenVertexOutput) -> SsrBlurOutput {
    let texel = vec2<i32>(in.position.xy);
    let ray = textureLoad(ssr_trace_texture, texel, 0);
    var output: SsrBlurOutput;
    // Nothing hit, all missed.
    output.width = vec4(0.0, 1.0, 0.0, 1.0);
    if (ray.w == 0u || ssr_tile_reach_at(vec2<f32>(texel)) <= 0.0) {
        return output;
    }
    let frag_coord = vec4(vec2<f32>(ssr_trace_texel_to_pixel(texel)) + 0.5, bitcast<f32>(ray.w), 1.0);
    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);
    let distance = bitcast<f32>(ray.y);
    let blur = ssr_blur(frag_coord, pbr_input,
        ssr_cone(frag_coord, pbr_input, max(distance, 0.0), select(0.0, 1.0, distance >= 0.0),
            ssr_unpack_lobe(ray.z, ssr_long_axis(pbr_input.N, pbr_input.V))));
    output.near = blur.near.hit;
    output.far = blur.far.hit;
    output.width = vec4(blur.near.blur, blur.near.miss, blur.far.blur, blur.far.miss);
    return output;
}

/// Approximates the reflection at a full-resolution pixel in approximate mode.
///
/// Every traced ray is a mirror ray, so the reflections aren't noisy. A rough
/// surface reflects light from a lobe of directions rather than one, which
/// spreads its reflection out, the more the further the rays went; `ssr_blur`
/// finds how much, from the pyramids of the rays.
///
/// The blur of level 1 of the pyramids and up is wide enough that the
/// `SSR_BLUR` pass finds it only once per traced pixel, for this to interpolate
/// between. Across an edge, a gaussian blur of standard deviation σ curves by
/// at most 0.242 / σ² of the edge's height, so interpolating linearly between
/// pixels a trace texel apart is off by at most an eighth of that: about 2% for
/// level 1, whose σ is about 1.3 texels across the lobe, and as much for level 2,
/// found between pixels twice as far apart. Level 0 is further off, but only as
/// much of it as is wider
/// than a texel: the rest is the pixel's own reflection, which `ssr_sharpen`
/// finds per pixel, unless level 0 makes up less than a quarter of the whole.
///
/// That holds within a surface that turns smoothly. Pixels on another one, or
/// that blur differently, count only where there are no others.
@if(SSR_RESOLVE)
fn approximate_ssr(frag_coord: vec4<f32>, pbr_input: pbr_types::PbrInput) -> vec4<f32> {
    let trace_size = vec2<f32>(textureDimensions(ssr_trace_texture));
    let trace_coord = (frag_coord.xy - 0.5 - vec2<f32>(ssr_trace_offset())) / f32(ssr_settings.resolution_scale);

    // Nothing blurs this far: no hit's reach takes in this pixel's tile.
    if (ssr_tile_reach_at(trace_coord) <= 0.0) {
        return vec4(0.0);
    }

    // How many of this pixel's own rays were traced and hit, and how far,
    // from the four nearest of the trace, by bilinear weight, and their blur.
    let own_base = vec2<i32>(floor(trace_coord));
    let own_frac = fract(trace_coord);
    var own_traced = 0.0;
    var own_rays = 0.0;
    var own_hit = 0.0;
    var own_distance = 0.0;
    let long_axis = ssr_long_axis(pbr_input.N, pbr_input.V);
    var own_lobe = ssr_flat_lobe(long_axis);
    var own_narrow = 0.0;
    var own_long = 0.0;
    var near = vec4(0.0);
    var far = vec4(0.0);
    var width = vec4(0.0);
    var alike = 0.0;
    var weights = vec4(0.0);
    for (var i = 0; i < 4; i += 1) {
        let offset = vec2(i & 1, i >> 1u);
        let texel = clamp(own_base + offset, vec2(0), vec2<i32>(trace_size) - 1);
        let ray = textureLoad(ssr_trace_texture, texel, 0);
        let w = mix(1.0 - own_frac.x, own_frac.x, f32(offset.x)) * mix(1.0 - own_frac.y, own_frac.y, f32(offset.y));
        if (w == 0.0) {
            continue;
        }
        let on_surface = ssr_on_same_surface(texel, ray, pbr_input);
        if (ray.w != 0u) {
            own_traced += w;
            // Those of another surface tell only where there are no others.
            let own_weight = w * select(1e-4, 1.0, on_surface);
            own_rays += own_weight;
            // And the blurs of those that blur differently, only where none
            // are alike.
            weights[i] = own_weight * select(1e-2, 1.0, ssr_blurs_alike(ray, pbr_input));
            alike += weights[i];
            if (bitcast<f32>(ray.y) >= 0.0) {
                own_hit += own_weight;
                own_distance += own_weight * bitcast<f32>(ray.y);
                let lobe = ssr_unpack_lobe(ray.z, long_axis);
                own_narrow += own_weight * lobe.narrow;
                own_long += own_weight * lobe.long;
            }
        }
    }
    if (own_traced <= 1e-4) {
        return vec4(0.0);
    }

    if (alike >= 0.999) {
        let uv = (trace_coord + 0.5) / trace_size;
        near = textureSampleLevel(ssr_blur_near, color_sampler, uv, 0.0);
        far = textureSampleLevel(ssr_blur_far, color_sampler, uv, 0.0);
        width = textureSampleLevel(ssr_blur_width, color_sampler, uv, 0.0);
    } else {
        for (var i = 0; i < 4; i += 1) {
            let w = weights[i] / alike;
            if (w > 0.0) {
                let texel = clamp(own_base + vec2(i & 1, i >> 1u), vec2(0), vec2<i32>(trace_size) - 1);
                near += w * textureLoad(ssr_blur_near, texel, 0);
                far += w * textureLoad(ssr_blur_far, texel, 0);
                width += w * textureLoad(ssr_blur_width, texel, 0);
            }
        }
    }
    var blur = SsrBlur(SsrBlurLevel(near, width.x, width.y), SsrBlurLevel(far, width.z, width.w));
    let parts = ssr_blur_parts(blur);
    if (parts.x > 0.25 * (parts.x + parts.y)) {
        own_lobe.narrow = own_narrow / max(own_hit, 1e-9);
        own_lobe.long = own_long / max(own_hit, 1e-9);
        let cone = ssr_cone(frag_coord, pbr_input, own_distance / max(own_hit, 1e-9), own_hit / own_rays, own_lobe);
        blur.near = ssr_sharpen(pbr_input, cone, blur.near, saturate(4.0 * parts.x / (parts.x + parts.y) - 1.0));
    }
    let hit = blur.near.hit + blur.far.hit;
    if (hit.a <= 1e-6) {
        return vec4(0.0);
    }
    let total = ssr_blur_parts(blur);
    return hit / (total.x + total.y);
}

/// How many levels the pyramids have; `SSR_REFLECTION_PYRAMID_MIPS` in `lib.rs`
/// is the most.
@if(SSR_RESOLVE)
fn ssr_pyramid_levels() -> u32 {
    let size = textureDimensions(ssr_trace_texture);
    return min(firstLeadingBit(max(size.x, size.y)) + 1u, 8u);
}

/// How much of the lobe the near and the far levels make up, hits and misses.
///
/// The misses count over the same lobe as what was hit, so the levels' shares
/// of it add up to 1.
@if(SSR_RESOLVE)
fn ssr_blur_parts(blur: SsrBlur) -> vec2<f32> {
    let hits = blur.near.hit.a + blur.far.hit.a;
    let count = ssr_pyramid_levels();
    let near_share = lobe_share((blur.near.blur + blur.far.blur) / max(hits, 1e-6), 0u, count);
    return vec2(
        blur.near.hit.a + near_share * blur.near.miss,
        blur.far.hit.a + (1.0 - near_share) * blur.far.miss,
    );
}

/// The long axis on screen of the lobe that a surface reflects, whose narrow
/// one is 1 long.
@if(SSR_RESOLVE || (SSR_TRACE && SSR_APPROXIMATE))
fn ssr_long_axis(N: vec3<f32>, V: vec3<f32>) -> vec2<f32> {
    // Where on screen the pixel moves to as its surface point moves along N.
    let view_normal = (view.view_from_world * vec4(N, 0.0)).xyz;
    let to_eye = (view.view_from_world * vec4(V, 0.0)).xyz;
    let moved = view_normal.xy - to_eye.xy / max(to_eye.z, 1e-3) * view_normal.z;
    let axis = vec2(moved.x, -moved.y);
    return select(vec2(0.0, 1.0), normalize(axis), length(axis) > 1e-4) / clamp(dot(N, V), 0.05, 1.0);
}

/// Whether the pixel that traced a ray is on the same surface as another one,
/// which is next to it in the trace texture.
@if(SSR_RESOLVE)
fn ssr_on_same_surface(
    texel: vec2<i32>,
    ray: vec4<u32>,
    pbr_input: pbr_types::PbrInput,
) -> bool {
    if (ray.w == 0u) {
        return false;
    }
    // It lies in the other one's plane, to within the width of a texel of the
    // trace texture there.
    let pixel = vec2<f32>(ssr_trace_texel_to_pixel(texel)) + 0.5;
    let depth = bitcast<f32>(ray.w);
    let position = position_ndc_to_world(frag_coord_to_ndc(vec4(pixel, depth, 1.0)));
    let texel_width = 1.0 / ssr_texels_per_unit(-depth_ndc_to_view_z(depth));
    return abs(dot(position - pbr_input.world_position.xyz, pbr_input.N)) <= texel_width;
}

/// Whether the blur of the pixel that traced a ray is like that of another one
/// next to it on the same surface.
@if(SSR_RESOLVE)
fn ssr_blurs_alike(ray: vec4<u32>, pbr_input: pbr_types::PbrInput) -> bool {
    // Its blur has the same footprint on screen, to within the half octave
    // that the pyramids' levels tell widths apart by. The mirror directions
    // don't have to agree: the levels are sampled around the pixel, wherever
    // its own ray went.
    let normal = normalize(octahedral_decode(unpack2x16unorm(ray.x)) + pbr_input.V);
    let axis = ssr_long_axis(pbr_input.N, pbr_input.V);
    let other_axis = ssr_long_axis(normal, pbr_input.V);
    // And so is how rough it is, which the trace pass stores in z.
    let spread = ssr_lobe_spread(pbr_input.material.perceptual_roughness);
    let other_spread = ssr_lobe_spread(unpack4x8unorm(ray.z).x);
    return distance(axis, other_axis) <= 0.41421356 * min(length(axis), length(other_axis))
        && abs(spread - other_spread) <= 0.41421356 * min(spread, other_spread) + 1e-3;
}

/// How much the depth of the surface at a pixel changes per texel of the trace
/// texture, along each axis: to the side where it changes the least, as the
/// other may be past the surface's edge.
@if(SSR_BLUR)
fn ssr_depth_gradient(pixel: vec2<i32>, depth: f32) -> vec2<f32> {
    let first = vec2<i32>(view.main_pass_viewport.xy);
    let last = first + vec2<i32>(view.main_pass_viewport.zw) - 1;
    var gradient: vec2<f32>;
    for (var axis = 0; axis < 2; axis += 1) {
        let step = select(vec2(0, 1), vec2(1, 0), axis == 0);
        // Out of the viewport, there's nothing to compare with.
        var before = 1e9;
        var after = 1e9;
        if (all(pixel - step >= first)) {
            before = depth - textureLoad(depth_prepass_texture, pixel - step, 0);
        }
        if (all(pixel + step <= last)) {
            after = textureLoad(depth_prepass_texture, pixel + step, 0) - depth;
        }
        let least = select(after, before, abs(before) < abs(after));
        gradient[axis] = select(least, 0.0, least == 1e9) * f32(ssr_settings.resolution_scale);
    }
    return gradient;
}

/// How the lobe of a pixel looks on screen, whose own rays went `own_distance`
/// far on average where they hit, which they did in `own_part` of it, and whose
/// surface is as curved as `lobe` says.
@if(SSR_RESOLVE)
fn ssr_cone(
    frag_coord: vec4<f32>,
    pbr_input: pbr_types::PbrInput,
    own_distance: f32,
    own_part: f32,
    lobe: SsrLobe,
) -> SsrCone {
    var cone: SsrCone;
    let trace_coord = (frag_coord.xy - 0.5 - vec2<f32>(ssr_trace_offset())) / f32(ssr_settings.resolution_scale);
    cone.trace_size = vec2<f32>(textureDimensions(ssr_trace_texture));
    cone.band_uv = (trace_coord + 0.5) / cone.trace_size;

    // Each level blurs over an ellipse whose narrow axis is its own blur, 0.82
    // texels, and whose long axis is longer by 1 / N·V, the aspect of the
    // reflected lobe [1]. Along the long axis it adds a gaussian to make up the
    // difference, sampled with bilinear taps two texels apart: the level's
    // content is already blurred by about a texel, so taps that far apart
    // ripple by about 1%. Pairs of taps lie either side of one here, half a
    // texel to either side across it, which smooths the creases a level shows
    // along its texel edges. The wide levels, whose ripples would show, take
    // taps in line, one texel apart.
    //
    // [1]: Tilting the half vector by δ within the plane of incidence turns
    // the reflected direction by 2δ, but across it by only 2δ (N·V).
    cone.nv = clamp(dot(pbr_input.N, pbr_input.V), 0.05, 1.0);
    cone.along_axis = lobe.axis;
    cone.aspect = lobe.aspect;
    cone.incidence = dot(lobe.axis, normalize(ssr_long_axis(pbr_input.N, pbr_input.V)));
    cone.across_axis = vec2(-cone.along_axis.y, cone.along_axis.x);

    let sine = min(cone.nv, 0.9999);
    cone.elevation = asin(sine);
    cone.slope = tan(cone.elevation);
    cone.cos2 = 1.0 - sine * sine;

    // How wide this pixel's own hits blur, from how far they went. Level 0
    // holds everything narrower than itself too, so where this pixel's own
    // blur is says how far to stretch it. Rays that missed may blur as wide as
    // the lobe ever does.
    let view_z = depth_ndc_to_view_z(max(frag_coord.z, 1e-7));
    let sigma = ssr_lobe_sigma(own_distance, view_z, pbr_input.material.perceptual_roughness);

    // However far away what it hits is, a lobe this rough blurs no wider than
    // this. The last level stands for all blurs wider than its own, so leaving
    // out those after it moves only the lobe's tail there: at most 1.1% of it,
    // less than the interpolation is off by; see `approximate_ssr`.
    cone.spread_log2 = log2(max(ssr_lobe_spread(pbr_input.material.perceptual_roughness) * cone.nv, 1e-6));
    let widest_level = cone.spread_log2 + log2(1.294 / 0.82 * ssr_lobe_reach(1e7, view_z));
    cone.count = u32(clamp(ceil(widest_level + 3.75), 2.0, f32(ssr_pyramid_levels())));

    @if(SSR_BLUR)
    { cone.depth_gradient = ssr_depth_gradient(vec2<i32>(frag_coord.xy), frag_coord.z); }
    cone.own_part = own_part;
    cone.own_distance = own_distance;
    let own_blur = 1.294 * sigma * cone.nv / 0.82;
    cone.own_scale = mix(min(exp2(widest_level), 1.0), clamp(lobe.narrow * own_blur, 1e-3, 1.4142135), own_part);
    cone.own_length = mix(min(exp2(widest_level), 1.0), clamp(lobe.long * own_blur, 1e-3, 1.4142135), own_part);
    return cone;
}

/// Blurs the reflections around a pixel by its lobe.
///
/// A lobe is as wide as the distance to what it hits, so each level of the
/// pyramids gives the part of the lobe that is about as wide as the level's
/// own blur.
@if(SSR_BLUR && !SSR_BLUR_WIDE)
fn ssr_blur(frag_coord: vec4<f32>, pbr_input: pbr_types::PbrInput, cone: SsrCone) -> SsrBlur {
    let near = ssr_blur_level(frag_coord, pbr_input, cone, 0u);
    var far = ssr_blur_level(frag_coord, pbr_input, cone, 1u);
    if (cone.count > 2u) {
        let wide = ssr_interpolate_wide(pbr_input, cone);
        far.hit += wide.hit;
        far.blur += wide.blur;
        // The misses, by the levels' shares of the lobe that what was hit takes
        // in; of the first level where it takes in none.
        let blur = (near.blur + far.blur) / max(near.hit.a + far.hit.a, 1e-6);
        let far_share = 1.0 - lobe_share(blur, 0u, cone.count);
        if (far_share > 1e-4) {
            far.miss = mix(wide.miss, far.miss, saturate(lobe_share(blur, 1u, cone.count) / far_share));
        }
    }
    return SsrBlur(near, far);
}

/// Blurs levels 2 and up of the pyramids around a pixel by its lobe.
@if(SSR_BLUR_WIDE)
fn ssr_blur_wide(frag_coord: vec4<f32>, pbr_input: pbr_types::PbrInput, cone: SsrCone) -> SsrBlurLevel {
    var wide: SsrBlurLevel;
    var missed: array<f32, 16>;
    for (var k = 2u; k < cone.count; k += 1u) {
        let level = ssr_blur_level(frag_coord, pbr_input, cone, k);
        wide.hit += level.hit;
        wide.blur += level.blur;
        missed[k] = level.miss;
    }
    // As in `ssr_blur`, by the levels' shares.
    let blur = wide.blur / max(wide.hit.a, 1e-6);
    var share = 0.0;
    for (var k = 2u; k < cone.count; k += 1u) {
        let level_share = max(lobe_share(blur, k, cone.count), 1e-6);
        share += level_share;
        wide.miss += level_share * missed[k];
    }
    wide.miss /= max(share, 1e-6);
    return wide;
}

/// Finds levels 2 and up of a traced pixel's blur between the pixels that the
/// `SSR_BLUR_WIDE` pass found them for.
@if(SSR_BLUR && !SSR_BLUR_WIDE)
fn ssr_interpolate_wide(pbr_input: pbr_types::PbrInput, cone: SsrCone) -> SsrBlurLevel {
    let trace_texel = vec2<i32>(cone.band_uv * cone.trace_size);
    let between = trace_texel & vec2(1);
    let last = (vec2<i32>(cone.trace_size) - 1) / 2;
    var hit = vec4(0.0);
    var width = vec2(0.0);
    var alike = 0.0;
    for (var y = 0; y <= between.y; y += 1) {
        for (var x = 0; x <= between.x; x += 1) {
            let texel = min(trace_texel / 2 + vec2(x, y), last);
            let ray = textureLoad(ssr_trace_texture, 2 * texel, 0);
            if (ray.w != 0u) {
                // As in `approximate_ssr`.
                let w = select(1e-4, 1.0, ssr_on_same_surface(2 * texel, ray, pbr_input))
                    * select(1e-2, 1.0, ssr_blurs_alike(ray, pbr_input));
                alike += w;
                hit += w * textureLoad(ssr_blur_far, texel, 0);
                width += w * textureLoad(ssr_blur_width, texel, 0).xy;
            }
        }
    }
    if (alike == 0.0) {
        return SsrBlurLevel(vec4(0.0), 0.0, 1.0);
    }
    return SsrBlurLevel(hit / alike, width.x / alike, width.y / alike);
}

/// Blurs one level of the pyramids around a pixel by its lobe.
@if(SSR_BLUR)
fn ssr_blur_level(
    frag_coord: vec4<f32>,
    pbr_input: pbr_types::PbrInput,
    cone: SsrCone,
    k: u32,
) -> SsrBlurLevel {
    let texel_uv = exp2(f32(k)) / cone.trace_size;
    // And no less than the pyramid's half floats can tell apart.
    let own_depth = ssr_plane_depth(frag_coord.z);
    let depth_change = max(exp2(f32(k)) * length(cone.depth_gradient), 2e-3 * abs(own_depth));
    let own_scale = select(1.0, cone.own_scale, k == 0u);
    let width = 0.82 * own_scale / cone.aspect;
    let along_variance = max(width * width - 0.42, 1e-6);
    let along_sigma = sqrt(along_variance);
    var spacing = 2.0;
    @if(SSR_BLUR_WIDE) { spacing = 1.0; }
    let tap_spacing = clamp(2.0 * along_sigma, 1e-3, spacing);
    let tap_pairs = clamp(i32(round(2.5 / spacing * along_sigma)), 1, i32(32.0 / spacing));
    var hit = vec4(0.0);
    var hit_blur = 0.0;
    var miss = 0.0;
    var traced = 0.0;
    for (var j = 0; j <= tap_pairs; j += 1) {
        let t = f32(j) * tap_spacing;
        var across = select(select(-0.5, 0.5, (j & 1) == 1), 0.0, j == 0) * cone.across_axis;
        // Every texel along the axis, so in a line: to either side in turn,
        // each side would skip every other one, and a slanted line would ripple.
        @if(SSR_BLUR_WIDE) { across = vec2(0.0); }
        let span = gaussian_cdf((vec2(t) + vec2(-0.5, 0.5) * tap_spacing) / along_sigma);
        let weight = span.y - span.x;
        for (var side = select(-1.0, 1.0, j == 0); side <= 1.0; side += 2.0) {
            let uv = cone.band_uv + side * (t * cone.along_axis + across) * texel_uv;
            var reflection = textureSampleLevel(ssr_reflection_pyramid, color_sampler, uv, f32(k));
            var distance = textureSampleLevel(ssr_distance_pyramid, color_sampler, uv, f32(k));
            // Rays that left an object standing on this surface, past its
            // foot, say nothing of this one's lobe. The object is in front of
            // the plane of this surface, whose depth changes evenly across the
            // screen, by more than that changes over a texel of the level. A
            // rounded surface falls behind its plane instead.
            let depth = distance.w / max(distance.y, 1e-6);
            let offset = (uv - cone.band_uv) * cone.trace_size;
            let in_front = depth - own_depth - dot(cone.depth_gradient, offset);
            let on_surface = saturate(1.0 - in_front / depth_change);
            reflection *= on_surface;
            distance *= on_surface;
            traced += weight * distance.y;
            miss += weight * max(distance.y - reflection.a, 0.0);
            if (reflection.a > 1e-5) {
                // What the rays there hit stands over its foot, `foot` from
                // there and `near` from here. From behind the foot, none of
                // it is in front of the lobe.
                let foot = distance.x / reflection.a / exp2(f32(k));
                let near = foot + side * t * cone.incidence;
                if (near <= 0.0) {
                    continue;
                }
                // The lobe is this pixel's, so it's as wide there as this
                // surface is rough, and as that is far from here.
                let blur = distance.z / reflection.a + cone.spread_log2 + log2(near / foot);
                // Rays landing `d` before the foot meet it at a height of
                // d tan e, which from here is at an elevation of
                // atan(d tan e / near), not their own e. Their share of the
                // lobe is what lies between the elevations of the two ends
                // of the stretch the tap covers.
                let ends = max(vec2(foot) + vec2(-0.5, 0.5) * tap_spacing, vec2(0.0));
                let seen = near / (cone.slope * cone.cos2 * along_sigma)
                    * (atan2(ends * cone.slope, vec2(near)) - cone.elevation)
                    - side * t * (1.0 - cone.incidence) / along_sigma;
                let covered = gaussian_cdf(seen);
                let seen_weight = (covered.y - covered.x) * lobe_share(blur, k, cone.count);
                hit += seen_weight * reflection;
                hit_blur += seen_weight * reflection.a * blur;
            }
        }
    }
    if (traced <= 1e-6) {
        return SsrBlurLevel(vec4(0.0), 0.0, 0.0);
    }
    return SsrBlurLevel(hit / traced, hit_blur / traced, miss / traced);
}

/// Replaces as much of level 0 of a pixel's blur as is narrower than a texel
/// of the trace texture with the pixel's own reflection, as far as `fade`, which
/// brings that in gradually where level 0 starts to matter.
@if(SSR_RESOLVE)
fn ssr_sharpen(
    pbr_input: pbr_types::PbrInput,
    cone: SsrCone,
    level: SsrBlurLevel,
    fade: f32,
) -> SsrBlurLevel {
    let sharp = fade * exp(-1.5 * cone.own_length * cone.own_length);
    var own = vec4(0.0);
    if (cone.own_part > 0.0) {
        own = ssr_follow_mirror(pbr_input, cone.own_distance);
    }
    var color = level.hit.rgb / max(level.hit.a, 1e-5);
    if (own.a > 0.0) {
        color = mix(color, own.rgb, select(sharp, 1.0, level.hit.a <= 1e-5));
    }
    let own_blur = log2(max(cone.own_scale, 1e-3));
    let blur = select(own_blur, level.blur / max(level.hit.a, 1e-5), level.hit.a > 1e-5);
    var part = mix(level.hit.a, cone.own_part * lobe_share(own_blur, 0u, cone.count), sharp);
    if (own.a == 0.0 && level.hit.a <= 1e-5) {
        part = 0.0;
    }
    return SsrBlurLevel(vec4(color * part, part), blur * part, mix(level.miss, 1.0 - cone.own_part, sharp));
}

/// The fraction of a gaussian of unit standard deviation below `x`, to within
/// 5e-4 (Abramowitz and Stegun, 7.1.27).
fn gaussian_cdf(x: vec2<f32>) -> vec2<f32> {
    let z = min(abs(x) * 0.70710678, vec2(6.0));
    let p = 1.0 + z * (0.278393 + z * (0.230389 + z * (0.000972 + z * 0.078108)));
    let tail = 0.5 / (p * p * p * p);
    return select(tail, 1.0 - tail, x >= vec2(0.0));
}

/// The share of a lobe of scale `2^log2_scale` texels that level `k` of the
/// pyramids stands for.
///
/// The rays a GGX surface reflects spread out with the heavy tail of a 2D
/// Student-t with 2 degrees of freedom of that scale `s`: a sum of gaussians,
/// of which a share `exp(-(s / σ)²)` has a standard deviation below `σ`. Level
/// `k` stands for those from `2^(k - 1/2)` to `2^(k + 1/2)`, the first for all
/// those below as well, and the last for all those above.
fn lobe_share(log2_scale: f32, k: u32, count: u32) -> f32 {
    var share = 1.0;
    if (k + 1u < count) { share = exp(-exp2(2.0 * (log2_scale - f32(k) - 0.5))); }
    if (k > 0u) { share -= exp(-exp2(2.0 * (log2_scale - f32(k) + 0.5))); }
    return share;
}

/// The standard deviation, in texels of the base of the reflection pyramid,
/// of the gaussian with the same half-maximum width as the GGX lobe of a
/// reflection `distance` away from a surface at `view_z`.
///
/// At normal incidence, the reflected rays of a GGX surface of roughness α
/// cross a plane 1 away at a density that falls to half at a radius of 1.1774
/// times this σ: from the distribution of normals D(h), the turn of the
/// reflected direction by twice the half vector's, and the cos³ of the
/// projection onto the plane. That has no closed form; the rational fit here is
/// within 0.2% of it for α in (0, 1), tending to 1.093 α (when smooth, where
/// D halves at tan θh = α √(√2 − 1)).
fn ssr_lobe_sigma(distance: f32, view_z: f32, perceptual_roughness: f32) -> f32 {
    return ssr_lobe_spread(perceptual_roughness) * ssr_lobe_reach(distance, view_z);
}

/// How wide the lobe of `ssr_lobe_sigma` is at a distance of 1.
fn ssr_lobe_spread(perceptual_roughness: f32) -> f32 {
    let alpha = min(perceptual_roughness * perceptual_roughness, 0.99);
    let alpha2 = alpha * alpha;
    return 1.093 * alpha / (1.0 + 1.02 * alpha2 - 0.34 * alpha2 * alpha);
}

/// How wide a lobe with a spread of 1 looks, as `ssr_lobe_sigma`.
fn ssr_lobe_reach(distance: f32, view_z: f32) -> f32 {
    return distance * ssr_texels_per_unit(-view_z + distance);
}


/// The specular light of the environment map that the rays of `trace_ssr`
/// replace: both layers' of a material with a clearcoat.
@if(ENVIRONMENT_MAP && !SSR_TRACE && !SSR_BLUR && !SSR_RESOLVE)
fn ssr_environment_specular(
    input: ptr<function, lighting::LightingInput>,
    ranges: ptr<function, clustered_forward::ClusterableObjectIndexRanges>,
) -> vec3<f32> {
    // `true` leaves out the diffuse light.
    return environment_map::environment_map_light(input, ranges, true).specular;
}

/// The specular light of the environment map from the base layer of a surface:
/// `environment_map_light`, without the clearcoat, which that looks up even for
/// materials that have none.
@if(ENVIRONMENT_MAP && SSR_RESOLVE)
fn ssr_environment_specular(
    input: ptr<function, lighting::LightingInput>,
    ranges: ptr<function, clustered_forward::ClusterableObjectIndexRanges>,
) -> vec3<f32> {
    // `true` leaves out the diffuse light.
    let radiance = environment_map::compute_radiances(
        (*input).layers[LAYER_BASE], ranges, (*input).P, true).radiance;
    let F_ab = (*input).F_ab;
    let Ems = 1.0 - (F_ab.x + F_ab.y);
    let F0 = mix((*input).F0_dielectric, (*input).F0_metallic, (*input).metallic);
    let occlusion = saturate(dot(F0, vec3(50.0 * 0.33)));
    let dielectric = environment_map::compute_multiscatter((*input).F0_dielectric, F_ab, Ems, occlusion);
    let metallic = environment_map::compute_multiscatter((*input).F0_metallic, F_ab, Ems, occlusion);
    return mix(dielectric.FssEss, metallic.FssEss, (*input).metallic) * radiance;
}

@if(!SSR_TRACE && !SSR_BLUR)
@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    // Copy pixels outside this viewport because the texture swap replaces the full target.
    let fragment = textureLoad(color_texture, vec2<i32>(in.position.xy), 0);
    if any(in.position.xy < view.main_pass_viewport.xy) ||
        any(in.position.xy >= view.main_pass_viewport.xy + view.main_pass_viewport.zw) {
        return fragment;
    }

    // Sample the depth.
    var frag_coord = in.position;
    frag_coord.z = prepass_utils::prepass_depth(in.position, 0u);
    // Nothing was drawn here, so there's no surface to reflect in.
    if (frag_coord.z <= 0.0) {
        return fragment;
    }

    // Load the G-buffer data.
    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    // Drawn in the forward pass, so there's no G-buffer to reflect with, only
    // what it's cleared to: 1 in alpha, and 0 in the rest, which no surface is,
    // as they include its occlusion.
    if (all(gbuffer.rgb == vec3(0u))) {
        return fragment;
    }
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);

    // Don't do anything if the surface is too rough or too smooth: the
    // environment map's specular light that the deferred lighting pass added
    // stays.
    let perceptual_roughness = pbr_input.material.perceptual_roughness;
    if (perceptual_roughness > ssr_settings.max_perceptual_roughness
        || perceptual_roughness < ssr_settings.min_perceptual_roughness) {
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
    }
    @if(!SSR_RESOLVE) {
        if (fade != 0.0) {
            let traced = trace_ssr(pbr_input, in.position.xy);
            indirect_light = traced.rgb * fade;
            ssr_hit = traced.a;
        }
    }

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

    // Bevy's deferred lighting pass already added the environment map's
    // specular light, not knowing that this pass replaces it. So take out as
    // much of it as the rays that hit something replace, and where none did,
    // there's no need to look it up.
    let hit = ssr_hit * fade;
    var replaced = vec3(0.0);
    if (hit > 0.0) {
        replaced = hit * ssr_environment_specular(&lighting_input, &clusterable_object_index_ranges);
    }

    // A clearcoat reflects the same scene over the base layer, and on glossy
    // paint, most of what reflects. Its normal is the base layer's unless it
    // has a normal map of its own, so its mirror reflection follows the rays
    // already traced. The environment map's light holds both layers,
    // `base * (1 - Fc)^2 + clearcoat * Fc` [1], so this replaces each layer's
    // part by what its own rays hit.
    //
    // [1]: https://google.github.io/filament/Filament.md.html#lighting/imagebasedlights/clearcoat
    @if(STANDARD_MATERIAL_CLEARCOAT && SSR_RESOLVE) {
    if (clearcoat > 0.0) {
        let Fc = (0.04 + 0.96 * pow(1.0 - clearcoat_NdotV, 5.0)) * clearcoat;
        let inv_Fc = (1.0 - Fc) * (1.0 - Fc);
        indirect_light *= inv_Fc;
        replaced *= inv_Fc;
        var clearcoat_input = pbr_input;
        clearcoat_input.N = clearcoat_N;
        let clearcoat_ssr = upsample_ssr(frag_coord, clearcoat_input, true);
        let clearcoat_hit = clearcoat_ssr.a * fade;
        if (clearcoat_hit > 0.0) {
            // `true` leaves out the diffuse light.
            let radiance = environment_map::compute_radiances(lighting_input.layers[LAYER_CLEARCOAT],
                &clusterable_object_index_ranges, world_position, true).radiance;
            indirect_light += clearcoat_ssr.rgb * Fc * fade;
            replaced += radiance * Fc * clearcoat_hit;
        }
    }
    }
    indirect_light -= view.exposure * specular_occlusion * replaced;
}

    // Write the results. Taking out the environment map's light can leave a
    // little below zero where the two passes' estimates of it differ.
    return vec4(max(fragment.rgb + indirect_light, vec3(0.0)), fragment.a);
}
