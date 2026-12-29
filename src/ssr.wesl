//! The composite pass of screen space reflections, which replaces the environment
//! map's specular light with what rays hit.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::{
    render::{
        pbr_lighting as lighting,
        mesh_view_bindings::{
            view,
            deferred_prepass_texture,
        },
        pbr_functions,
        pbr_types,
        view_transformations::{
            frag_coord_to_ndc,
            ndc_to_uv,
        },
    },
    deferred::functions::pbr_input_from_deferred_gbuffer,
    prepass::utils as prepass_utils,
};
import package::common::{
    color_sampler,
    color_texture,
    ssr_fade,
    ssr_has_gbuffer,
    ssr_is_mirror,
    ssr_sample_color,
    ssr_trace_coord,
    ssr_trace_texture,
    SSR_MIRROR_END,
};
import package::lobe::{
    SSR_DETAIL_MIN_PART,
    ssr_reflects_alike,
    lobe_share,
    ssr_faces_same_way,
    ssr_flat_lobe,
    ssr_footprint,
    ssr_footprints_match,
    ssr_long_axis,
    ssr_on_same_surface,
    ssr_unpack_lobe,
    SsrBlurLevel,
    SsrFootprint,
    SsrLobe,
    SSR_OTHER_FOOTPRINT_WEIGHT,
    SSR_OTHER_SURFACE_WEIGHT,
};
import package::ray::{ssr_raymarch, ssr_sample_ray};
import package::upsample::{
    ssr_resolve_mirror,
    ssr_upsample_mirror,
    ssr_upsample_stochastic,
};
@if(ENVIRONMENT_MAP) import package::common::ssr_environment_radiance;
@if(SCREEN_SPACE_AMBIENT_OCCLUSION)
import bevy_pbr::render::mesh_view_bindings::screen_space_ambient_occlusion_texture;

/// See `SsrBlurOutput` in `blur.wesl`.
@group(2) @binding(11) var ssr_blur_near: texture_2d<f32>;
@group(2) @binding(12) var ssr_blur_all: texture_2d<f32>;
@group(2) @binding(13) var ssr_blur_width: texture_2d<f32>;
@group(2) @binding(15) var ssr_blur_environment: texture_2d<f32>;

/// Where hits reach most of the screen, the tiles can't rule out faint pixels.
const SSR_FAINT_HIT: f32 = 0.001;
const SSR_FAINT_LIGHT: f32 = 0.002;

/// Restoring the detail is one of the composite pass's most expensive steps.
const SSR_DETAIL_MIN_VISIBLE: f32 = 0.1;

/// Tracing rays for rubber and plastic too costs more, and flickers just as much.
const SSR_OWN_RAY_MIN_ALBEDO: f32 = 0.1;

/// A single ray is too sharp for rougher surfaces, and draws lines along their edges.
const SSR_EDGE_RAY_MAX_ROUGHNESS: f32 = 0.3;

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    // Copy pixels outside this viewport because the texture swap replaces the full target.
    let fragment = textureLoad(color_texture, vec2<i32>(in.position.xy), 0);
    if any(in.position.xy < view.main_pass_viewport.xy) ||
        any(in.position.xy >= view.main_pass_viewport.xy + view.main_pass_viewport.zw) {
        return fragment;
    }

    @if(SSR_READ_TRACE && SSR_APPROXIMATE)
    let blur_uv = (ssr_trace_coord(in.position.xy) + 0.5) / vec2<f32>(textureDimensions(ssr_blur_all));
    @if(SSR_READ_TRACE && SSR_APPROXIMATE)
    let blurred = textureSampleLevel(ssr_blur_all, color_sampler, blur_uv, 0.0);
    @if(SSR_READ_TRACE && SSR_APPROXIMATE) {
        if (blurred.a < SSR_FAINT_HIT && all(blurred.rgb <= SSR_FAINT_LIGHT * fragment.rgb)
            && all(textureGather(3, ssr_blur_all, color_sampler, blur_uv) < vec4(SSR_FAINT_HIT))) {
            return fragment;
        }
    }

    // Sample the depth.
    var frag_coord = in.position;
    frag_coord.z = prepass_utils::prepass_depth(in.position, 0u);
    if (frag_coord.z <= 0.0) {
        return fragment;
    }

    // Load the G-buffer data.
    let gbuffer = textureLoad(deferred_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    if (!ssr_has_gbuffer(gbuffer)) {
        return fragment;
    }
    let pbr_input = pbr_input_from_deferred_gbuffer(frag_coord, gbuffer);

    if ((pbr_input.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT) != 0u) {
        return fragment;
    }

    let perceptual_roughness = pbr_input.material.perceptual_roughness;
    let ndc_position = frag_coord_to_ndc(vec4(in.position.xy, frag_coord.z, 1.0));
    let fade = ssr_fade(perceptual_roughness, ndc_to_uv(ndc_position.xy));
    if (fade == 0.0) {
        return fragment;
    }

    var specular_occlusion = pbr_input.specular_occlusion;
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

    let material = pbr_input.material;
    let F0 = pbr_functions::calculate_F0(material.base_color.rgb, material.metallic, material.reflectance);
    let F_ab = lighting::F_AB(perceptual_roughness, clamp(dot(pbr_input.N, pbr_input.V), 0.0001, 1.0));
    let albedo = lighting::EnvBRDFApprox(F0, F_ab);

    var reflection: vec4<f32>;
    var environment = vec3(0.0);
    var has_environment = false;
    @if(!SSR_READ_TRACE) {
        let ray = ssr_sample_ray(pbr_input, in.position.xy);
        reflection = trace_ssr(ray.R, pbr_input.world_position.xyz, pbr_input.N, ray.jitter);
        reflection = vec4(reflection.rgb * ray.value_over_pdf, reflection.a);
    }
    @if(SSR_READ_TRACE && !SSR_APPROXIMATE) {
        if (ssr_is_mirror(perceptual_roughness)) {
            reflection = ssr_upsample_mirror(frag_coord, pbr_input);
        } else {
            reflection = ssr_upsample_stochastic(frag_coord, pbr_input);
        }
    }
    @if(SSR_READ_TRACE && SSR_APPROXIMATE) {
        let signed_near_parts = textureGather(3, ssr_blur_environment, color_sampler, blur_uv);
        let is_smooth = signed_near_parts.w > 0.0 && ssr_first_ray_matches(frag_coord, pbr_input);
        let is_reflective = any(albedo >= vec3(SSR_OWN_RAY_MIN_ALBEDO));
        reflection = approximate_ssr(
            frag_coord, pbr_input, blur_uv, blurred, signed_near_parts, is_smooth, is_reflective);
        // Small lights are too sharp to interpolate on nearly mirror-like surfaces.
        @if(ENVIRONMENT_MAP) {
            if (is_smooth && perceptual_roughness >= SSR_MIRROR_END) {
                environment = textureSampleLevel(ssr_blur_environment, color_sampler, blur_uv, 0.0).rgb;
                has_environment = true;
            }
        }
    }
    @if(SSR_READ_TRACE) { reflection = vec4(albedo * reflection.rgb, reflection.a); }
    @if(ENVIRONMENT_MAP) {
        if (!has_environment && reflection.a > 0.0) {
            environment = ssr_environment_radiance(frag_coord, pbr_input);
        }
    }

    // Keep in sync with `environment_map_light`.
    let occlusion = specular_occlusion * saturate(dot(F0, vec3(50.0 * 0.33)));
    // The deferred lighting pass already added this.
    var light = reflection.rgb - reflection.a * occlusion * albedo * environment;
    @if(STANDARD_MATERIAL_CLEARCOAT) {
        if (material.clearcoat > 0.0) {
            light = ssr_add_clearcoat(light, frag_coord, pbr_input, specular_occlusion);
        }
    }
    // The light removed can slightly exceed what was added.
    return vec4(max(fragment.rgb + fade * light, vec3(0.0)), fragment.a);
}

@if(!SSR_READ_TRACE)
fn trace_ssr(R: vec3<f32>, P: vec3<f32>, N: vec3<f32>, jitter: f32) -> vec4<f32> {
    let result = ssr_raymarch(R, P, N, jitter, 0.0);
    if (!result.hit) {
        return vec4(0.0);
    }
    return vec4(ssr_sample_color(result.hit_uv), 1.0);
}

/// Too few of the rays near edges and thin parts start on the same surface as the pixel, so
/// interpolating them flickers.
@if(SSR_READ_TRACE && SSR_APPROXIMATE)
fn ssr_needs_own_ray(first: vec2<i32>, pbr_input: pbr_types::PbrInput) -> bool {
    let last = vec2<i32>(textureDimensions(ssr_trace_texture)) - 1;
    // The corners of the 4x4 texels around the pixel.
    var is_other: vec4<bool>;
    for (var i = 0; i < 4; i += 1) {
        let texel = clamp(first + 3 * vec2(i & 1, i >> 1u) - 1, vec2(0), last);
        let ray = textureLoad(ssr_trace_texture, texel, 0);
        is_other[i] = ray.w == 0u
            || !ssr_on_same_surface(texel, ray, pbr_input)
            || !ssr_footprints_match(ray, pbr_input)
            || !ssr_faces_same_way(ray, pbr_input);
    }
    if (pbr_input.material.perceptual_roughness <= SSR_EDGE_RAY_MAX_ROUGHNESS) {
        return any(is_other);
    }
    let is_thin = (is_other.x && is_other.w) || (is_other.y && is_other.z);
    return is_thin;
}

struct SsrInterpolatedRays {
    hit_distance: f32,
    hit_fraction: f32,
    lobe: SsrLobe,
    /// The sum is 1 if all of the texels match the pixel.
    weights: vec4<f32>,
    total_weight: f32,
}

@if(SSR_READ_TRACE && SSR_APPROXIMATE)
fn ssr_interpolate_rays(
    first: vec2<i32>,
    blend: vec2<f32>,
    pbr_input: pbr_types::PbrInput,
    is_smooth: bool,
) -> SsrInterpolatedRays {
    let last = vec2<i32>(textureDimensions(ssr_trace_texture)) - 1;
    let long_axis = ssr_long_axis(pbr_input.N, pbr_input.V);
    var rays: SsrInterpolatedRays;
    rays.lobe = ssr_flat_lobe(long_axis);
    var traced_weight = 0.0;
    var hit_weight = 0.0;
    var width_scale = 0.0;
    for (var i = 0; i < 4; i += 1) {
        let offset = vec2(i & 1, i >> 1u);
        let texel = clamp(first + offset, vec2(0), last);
        let ray = textureLoad(ssr_trace_texture, texel, 0);
        let bilinear = mix(1.0 - blend, blend, vec2<f32>(offset));
        var weight = bilinear.x * bilinear.y;
        if (weight == 0.0 || ray.w == 0u) {
            continue;
        }
        weight *= select(SSR_OTHER_SURFACE_WEIGHT, 1.0, is_smooth || ssr_on_same_surface(texel, ray, pbr_input));
        traced_weight += weight;
        let hit_distance = bitcast<f32>(ray.y);
        if (hit_distance >= 0.0) {
            hit_weight += weight;
            rays.hit_distance += weight * hit_distance;
            width_scale += weight * ssr_unpack_lobe(ray.z, long_axis).width_scale;
        }
        rays.weights[i] = weight
            * select(SSR_OTHER_FOOTPRINT_WEIGHT, 1.0, is_smooth || ssr_footprints_match(ray, pbr_input));
        rays.total_weight += rays.weights[i];
    }
    if (hit_weight > 0.0) {
        rays.hit_distance /= hit_weight;
        rays.hit_fraction = hit_weight / traced_weight;
        rays.lobe.width_scale = width_scale / hit_weight;
    }
    return rays;
}

@if(SSR_READ_TRACE && SSR_APPROXIMATE)
fn approximate_ssr(
    frag_coord: vec4<f32>,
    pbr_input: pbr_types::PbrInput,
    blur_uv: vec2<f32>,
    blurred: vec4<f32>,
    signed_near_parts: vec4<f32>,
    is_smooth: bool,
    is_reflective: bool,
) -> vec4<f32> {
    let trace_coord = ssr_trace_coord(frag_coord.xy);
    let first = vec2<i32>(floor(trace_coord));
    let blend = fract(trace_coord);
    if (is_smooth) {
        let parts = abs(signed_near_parts);
        let near_part = mix(mix(parts.w, parts.z, blend.x), mix(parts.x, parts.y, blend.x), blend.y);
        if (near_part <= SSR_DETAIL_MIN_PART) {
            return blurred;
        }
    }

    let rays = ssr_interpolate_rays(first, blend, pbr_input, is_smooth);
    if (rays.total_weight == 0.0) {
        return vec4(0.0);
    }
    if (is_reflective && ssr_needs_own_ray(first, pbr_input)) {
        return ssr_resolve_mirror(pbr_input, 0.0, 0.0);
    }
    var near = vec4(0.0);
    var all = vec4(0.0);
    var width = vec4(0.0);
    if (rays.total_weight >= 0.999) {
        near = textureSampleLevel(ssr_blur_near, color_sampler, blur_uv, 0.0);
        all = blurred;
        width = textureSampleLevel(ssr_blur_width, color_sampler, blur_uv, 0.0);
    } else {
        let last = vec2<i32>(textureDimensions(ssr_trace_texture)) - 1;
        for (var i = 0; i < 4; i += 1) {
            let weight = rays.weights[i] / rays.total_weight;
            if (weight > 0.0) {
                let texel = clamp(first + vec2(i & 1, i >> 1u), vec2(0), last);
                near += weight * textureLoad(ssr_blur_near, texel, 0);
                all += weight * textureLoad(ssr_blur_all, texel, 0);
                width += weight * textureLoad(ssr_blur_width, texel, 0);
            }
        }
    }
    let total = width.w;
    let near_part = near.a + width.z * width.y;
    if (near_part <= SSR_DETAIL_MIN_PART * total) {
        return all;
    }
    let footprint = ssr_footprint(frag_coord, pbr_input, rays.hit_distance, rays.hit_fraction, rays.lobe);
    // Without this, more pixels would have to restore detail that is hardly visible.
    let fade = saturate(near_part / (SSR_DETAIL_MIN_PART * total) - 1.0);
    let sharp = ssr_restore_detail(pbr_input, footprint, SsrBlurLevel(near, width.x, width.y, 1.0), fade);
    let hit = max(all * total - near, vec4(0.0)) + sharp.hit;
    if (hit.a <= 1e-6) {
        return vec4(0.0);
    }
    // The hits can slightly exceed the total, because they're interpolated separately.
    return hit / max(total - near_part + sharp.hit.a + width.z * sharp.miss, hit.a);
}

@if(SSR_READ_TRACE && SSR_APPROXIMATE)
fn ssr_restore_detail(
    pbr_input: pbr_types::PbrInput,
    footprint: SsrFootprint,
    level: SsrBlurLevel,
    fade: f32,
) -> SsrBlurLevel {
    let visible = fade * exp(-1.5 * footprint.own_width_scale * footprint.own_width_scale);
    let sharp = saturate((visible - SSR_DETAIL_MIN_VISIBLE) / (1.0 - SSR_DETAIL_MIN_VISIBLE));
    var own = vec4(0.0);
    var own_hit_fraction = footprint.own_hit_fraction;
    if (own_hit_fraction > 0.0 && sharp > 0.0) {
        own = ssr_resolve_mirror(pbr_input, footprint.own_distance, own_hit_fraction);
        if (own_hit_fraction < 0.999) {
            own_hit_fraction = own.a;
        }
    }
    var color = level.hit.rgb / max(level.hit.a, 1e-5);
    if (own.a > 0.0) {
        color = mix(color, own.rgb, select(sharp, 1.0, level.hit.a <= 1e-5));
    }
    let own_blur = log2(max(footprint.own_width_scale, 1e-3));
    let blur = select(own_blur, level.blur / max(level.hit.a, 1e-5), level.hit.a > 1e-5);
    var part = mix(level.hit.a, own_hit_fraction * lobe_share(own_blur, 0u, footprint.level_count), sharp);
    if (own.a == 0.0 && level.hit.a <= 1e-5) {
        part = 0.0;
    }
    return SsrBlurLevel(vec4(color * part, part), blur * part, mix(level.miss, 1.0 - own_hit_fraction, sharp), 1.0);
}

@if(SSR_READ_TRACE && SSR_APPROXIMATE)
fn ssr_first_ray_matches(frag_coord: vec4<f32>, pbr_input: pbr_types::PbrInput) -> bool {
    let last = vec2<i32>(textureDimensions(ssr_trace_texture)) - 1;
    let texel = clamp(vec2<i32>(floor(ssr_trace_coord(frag_coord.xy))), vec2(0), last);
    return ssr_reflects_alike(texel, textureLoad(ssr_trace_texture, texel, 0), pbr_input);
}

/// https://google.github.io/filament/Filament.md.html#lighting/imagebasedlights/clearcoat
@if(STANDARD_MATERIAL_CLEARCOAT)
fn ssr_add_clearcoat(
    base: vec3<f32>,
    frag_coord: vec4<f32>,
    pbr_input: pbr_types::PbrInput,
    specular_occlusion: f32,
) -> vec3<f32> {
    var clearcoat = pbr_input;
    clearcoat.N = pbr_input.clearcoat_N;
    clearcoat.material.perceptual_roughness = pbr_input.material.clearcoat_perceptual_roughness;
    let NdotV = clamp(dot(clearcoat.N, clearcoat.V), 0.0001, 1.0);
    let Fc = lighting::F_Schlick(0.04, 1.0, NdotV) * pbr_input.material.clearcoat;
    var reflection: vec4<f32>;
    @if(SSR_READ_TRACE) { reflection = ssr_upsample_mirror(frag_coord, clearcoat); }
    @if(!SSR_READ_TRACE) {
        reflection = trace_ssr(reflect(-clearcoat.V, clearcoat.N), clearcoat.world_position.xyz, clearcoat.N, 1.0);
    }
    var light = reflection.rgb;
    @if(ENVIRONMENT_MAP) {
        if (reflection.a > 0.0) {
            light -= specular_occlusion * reflection.a * ssr_environment_radiance(frag_coord, clearcoat);
        }
    }
    return base * (1.0 - Fc) * (1.0 - Fc) + light * Fc;
}
