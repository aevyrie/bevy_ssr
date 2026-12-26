//! Downsamples the output of temporal antialiasing, for the next frame's
//! reflections.
//!
//! TAA's sharpening overshoots next to bright pixels, and inverting its
//! tonemapping amplifies that into flickering highlights. This clamps each
//! pixel to the range of its neighborhood in TAA's input.

import package::common::{MAX_HALF_FLOAT, ssr_brightness_weight};

@group(0) @binding(0) var taa_output: texture_2d<f32>;
@group(0) @binding(1) var taa_input: texture_2d<f32>;

@fragment
fn fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let first = 2 * vec2<i32>(position.xy);
    let last = vec2<i32>(textureDimensions(taa_input)) - 1;
    // The 4x4 neighborhood of the 2x2 block.
    var least = vec3(1e9);
    var most = vec3(0.0);
    for (var i = 0; i < 16; i += 1) {
        // Single pixels, since averages would lift the least value of a thin, dark
        // object in front of a bright light, which would then turn as bright.
        let texel = clamp(first + vec2(i % 4, i / 4) - 1, vec2(0), last);
        // Rendering can overflow half floats to infinity.
        let color = min(textureLoad(taa_input, texel, 0).rgb, vec3(MAX_HALF_FLOAT));
        least = min(least, color);
        most = max(most, color);
    }
    // Weight by inverse brightness, like antialiasing does. Otherwise, a bright light
    // behind an object would outshine the object in every block along its edge.
    var sum = vec4(0.0);
    for (var i = 0; i < 4; i += 1) {
        let texel = min(first + vec2(i & 1, i >> 1u), last);
        let color = clamp(textureLoad(taa_output, texel, 0).rgb, least, most);
        sum += ssr_brightness_weight(color) * vec4(color, 1.0);
    }
    return vec4(sum.rgb / sum.a, 1.0);
}
