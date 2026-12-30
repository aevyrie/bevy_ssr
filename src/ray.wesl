//! Samples and marches reflection rays, for the trace and composite passes.

import bevy_pbr::{
    render::{
        pbr_functions,
        pbr_lighting as lighting,
        pbr_types,
        mesh_view_bindings::{
            view,
            depth_prepass_texture,
        },
        utils,
        view_transformations::position_world_to_ndc,
    },
    prepass::{bindings::PreviousViewUniforms, utils as prepass_utils},
};
import bevy_render::maths::orthonormalize;
import package::common::{
    color_sampler,
    ssr_blue_noise,
    ssr_clamp_to_viewport,
    ssr_has_blue_noise,
    ssr_is_mirror,
    ssr_noise_seed,
    ssr_ray_roughness,
    ssr_settings,
    ssr_uv_to_depth_texel,
    ssr_view_z,
    ssr_world_position,
};
import package::raymarch::{
    depth_ray_march_from_cs,
    depth_ray_march_march,
    depth_ray_march_new_from_depth,
    depth_ray_march_to_ws_dir,
    DepthRayMarch,
    DepthRayMarchResult,
    ndc_to_depth_uv,
};

/// Alpha is 0 where there's no history, or nothing was drawn.
@group(2) @binding(14) var ssr_history_texture: texture_2d<f32>;

/// The depth prepass that the history was drawn with.
@group(2) @binding(16) var ssr_previous_depth_texture: texture_depth_2d;
@group(2) @binding(17) var<uniform> ssr_previous_view: PreviousViewUniforms;

/// The history isn't jittered, so this removes the current frame's jitter.
fn ssr_history_position(hit_uv: vec2<f32>) -> vec2<f32> {
    let size = vec2<f32>(textureDimensions(depth_prepass_texture));
    let texel = ssr_uv_to_depth_texel(hit_uv);
    let clip = view.unjittered_clip_from_world * vec4(ssr_world_position(hit_uv), 1.0);
    var position = ndc_to_depth_uv(clip.xy / clip.w) * size;
    // Motion vectors are relative to the viewport, not the texture.
    @if(MOTION_VECTOR_PREPASS) {
        position -= prepass_utils::prepass_motion_vector(vec4(vec2<f32>(texel) + 0.5, 0.0, 1.0), 0u)
            * view.main_pass_viewport.zw;
    }
    // Each history texel covers 2x2 pixels.
    return 0.5 * position;
}

/// The view-space depth that the hit point had in the previous frame.
fn ssr_previous_view_z(hit_uv: vec2<f32>) -> f32 {
    let clip = ssr_previous_view.clip_from_world * vec4(ssr_world_position(hit_uv), 1.0);
    return ssr_view_z(clip.z / clip.w);
}

struct SsrHistoryCoverage {
    /// Whether the history shows the hit surface at all.
    any: bool,
    /// Whether it shows nothing else.
    all: bool,
}

/// Compares depths, because the history can show an object that has since moved away from
/// in front of the hit.
fn ssr_history_coverage(position: vec2<f32>, view_z: f32) -> SsrHistoryCoverage {
    // The nearest 2x2 pixels.
    let first_pixel = vec2<i32>(floor(2.0 * position - 0.5));
    var nearest = -1e30;
    var farthest = 1e30;
    for (var i = 0; i < 4; i += 1) {
        let pixel = ssr_clamp_to_viewport(first_pixel + vec2(i & 1, i >> 1u));
        let z = ssr_view_z(textureLoad(ssr_previous_depth_texture, pixel, 0));
        nearest = max(nearest, z);
        farthest = min(farthest, z);
    }
    let thickness = ssr_settings.thickness;
    // On a slope, depths between the pixels are on the surface too.
    return SsrHistoryCoverage(
        farthest - thickness <= view_z && view_z <= nearest + thickness,
        nearest - view_z <= thickness && view_z - farthest <= thickness,
    );
}

fn ssr_is_in_history(position: vec2<f32>) -> bool {
    return all(position == ssr_clamp_history_position(position));
}

/// The current frame has no reflections yet, so switching to it off screen would flicker.
fn ssr_clamp_history_position(position: vec2<f32>) -> vec2<f32> {
    let first = 0.5 * view.main_pass_viewport.xy + 0.5;
    let last = max(0.5 * (view.main_pass_viewport.xy + view.main_pass_viewport.zw) - 0.5, first);
    return clamp(position, first, last);
}

fn ssr_history(hit_uv: vec2<f32>) -> vec4<f32> {
    let position = ssr_history_position(hit_uv);
    if (ssr_is_in_history(position) &&
        !ssr_history_coverage(position, ssr_previous_view_z(hit_uv)).any) {
        return vec4(0.0);
    }
    let uv = ssr_clamp_history_position(position) / vec2<f32>(textureDimensions(ssr_history_texture));
    return textureSampleLevel(ssr_history_texture, color_sampler, uv, 0.0);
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

    // Height-correlated Smith G2 / G1(V), except that the sampler leaves out
    // directions below the surface, which scales N·V by `k` in the PDF; see
    // `ggx_vndf_pdf`.
    let a2 = roughness * roughness;
    let s = 1.0 + length(wo - N * dot(wo, N));
    let k = (1.0 - a2) * s * s / (s * s + a2 * NdotV * NdotV);
    let lambdaV = NdotL * sqrt((NdotV - a2 * NdotV) * NdotV + a2);
    let lambdaL = NdotV * sqrt((NdotL - a2 * NdotL) * NdotL + a2);

    brdf_sample.wi = wi;
    brdf_sample.value_over_pdf = F * (k * NdotV * NdotL + lambdaV) / (lambdaV + lambdaL);

    return brdf_sample;
}

struct SsrRay {
    R: vec3<f32>,
    value_over_pdf: vec3<f32>,
    /// Zero for a mirror reflection.
    pdf: f32,
    jitter: f32,
}

fn ssr_sample_ray(pbr_input: pbr_types::PbrInput, pixel: vec2<f32>) -> SsrRay {
    let N = pbr_input.N;
    let V = pbr_input.V;
    let F0 = pbr_functions::calculate_F0(pbr_input.material.base_color.rgb, pbr_input.material.metallic, pbr_input.material.reflectance);

    var is_mirror = ssr_is_mirror(pbr_input.material.perceptual_roughness);
    @if(SSR_APPROXIMATE) { is_mirror = true; }
    if (is_mirror) {
        let NdotV = max(dot(N, V), 1e-4);
        return SsrRay(reflect(-V, N), lighting::F_Schlick_vec(F0, 1.0, NdotV), 0.0, 1.0);
    }

    // Build a basis for sampling the BRDF.
    let tangent_to_world = orthonormalize(N);

    let roughness = ssr_ray_roughness(pbr_input.material.perceptual_roughness);

    // Get some random numbers. If the spatio-temporal blue noise (STBN) texture
    // is available (i.e. not the 1x1 placeholder), we use it. Otherwise, we
    // fall back to procedural noise.
    var urand: vec2<f32>;
    var raymarch_jitter: f32;
    if (ssr_has_blue_noise()) {
        let stbn_noise = ssr_blue_noise(pixel);
        urand = stbn_noise.xy;
        // Use the third channel for jitter to avoid correlation with BRDF sampling.
        raymarch_jitter = stbn_noise.z;
    } else {
        var state = ssr_noise_seed(pixel);
        urand = utils::rand_vec2f(&state);
        raymarch_jitter = utils::rand_f(&state);
    }

    // Sample the BRDF.
    let N_tangent = vec3(0.0, 0.0, 1.0);
    let V_tangent = V * tangent_to_world;

    let brdf_sample = sample_specular_brdf(V_tangent, roughness, F0, urand, N_tangent);
    let H_tangent = normalize(V_tangent + brdf_sample.wi);
    let pdf = lighting::ggx_vndf_pdf(V_tangent, H_tangent.z, roughness);
    return SsrRay(tangent_to_world * brdf_sample.wi, brdf_sample.value_over_pdf, pdf, raymarch_jitter);
}

/// Next to a silhouette, bilinear depth blends in the nearer object, and rays can hit
/// the texel they start in.
///
/// A `max_distance` of 0 is unlimited.
fn ssr_raymarch(
    R_world: vec3<f32>,
    P_world: vec3<f32>,
    N_world: vec3<f32>,
    jitter: f32,
    max_distance: f32,
) -> DepthRayMarchResult {
    var raymarch = ssr_raymarch_setup(R_world, P_world, jitter);
    if (max_distance > 0.0) {
        let end_cs = position_world_to_ndc(P_world + R_world * max_distance);
        // Behind the camera, the depth is negative, and the ray leaves the view
        // first.
        if (end_cs.z > 0.0) {
            let delta_cs = raymarch.ray_end_cs - raymarch.ray_start_cs;
            let end_t = dot(end_cs.xy - raymarch.ray_start_cs.xy, delta_cs.xy)
                / max(dot(delta_cs.xy, delta_cs.xy), 1e-12);
            raymarch.ray_end_cs = raymarch.ray_start_cs + delta_cs * saturate(end_t);
        }
    }
    var result = depth_ray_march_march(&raymarch);
    if (result.hit && ssr_is_self_intersection(result.hit_uv, R_world, P_world, N_world)) {
        // Counting this as a miss would show the environment map along the edges of objects.
        let delta_cs = raymarch.ray_end_cs - raymarch.ray_start_cs;
        let delta_px = abs(delta_cs.xy) * 0.5 * view.main_pass_viewport.zw;
        let one_texel_t = 1.0 / max(max(delta_px.x, delta_px.y), 1.0);
        raymarch.ray_start_cs += delta_cs * min(result.hit_t + one_texel_t, 1.0);
        result = depth_ray_march_march(&raymarch);
        if (result.hit && ssr_is_self_intersection(result.hit_uv, R_world, P_world, N_world)) {
            result.hit = false;
        }
    }
    return result;
}

fn ssr_is_self_intersection(hit_uv: vec2<f32>, R: vec3<f32>, P: vec3<f32>, N: vec3<f32>) -> bool {
    let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));
    let center_uv = (vec2<f32>(ssr_uv_to_depth_texel(hit_uv)) + 0.5) / depth_size;
    let ray_height = distance(ssr_world_position(hit_uv), P) * dot(R, N);
    // The depth is only exact at the texel's center.
    let surface_height = dot(ssr_world_position(center_uv) - P, N);
    return surface_height < 0.25 * ray_height;
}

fn ssr_raymarch_setup(R_world: vec3<f32>, P_world: vec3<f32>, jitter: f32) -> DepthRayMarch {
    let depth_size = vec2<f32>(textureDimensions(depth_prepass_texture));

    var raymarch = depth_ray_march_new_from_depth(depth_size);
    depth_ray_march_from_cs(&raymarch, position_world_to_ndc(P_world));
    depth_ray_march_to_ws_dir(&raymarch, normalize(R_world));
    raymarch.linear_steps = ssr_settings.linear_steps;
    raymarch.linear_march_exponent = ssr_settings.linear_march_exponent;
    raymarch.bisection_steps = ssr_settings.bisection_steps;
    raymarch.use_secant = ssr_settings.use_secant != 0u;
    raymarch.depth_thickness_linear_z = ssr_settings.thickness;
    raymarch.jitter = jitter;
    raymarch.march_behind_surfaces = false;
    @if(DEPTH_PYRAMID_RAYMARCH)
    raymarch.depth_pyramid_max_steps = ssr_settings.depth_pyramid_max_steps;

    return raymarch;
}
