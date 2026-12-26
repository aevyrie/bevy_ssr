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
    //
    // This averages the 9 blocks at offsets of up to one pixel. With the block alone, the edges of a light would lose more light
    // where they fall inside of a block than between two, which shows as a grid.
    var weighted: array<vec4<f32>, 16>;
    for (var i = 0; i < 16; i += 1) {
        let texel = clamp(first + vec2(i % 4, i / 4) - 1, vec2(0), last);
        let color = clamp(textureLoad(taa_output, texel, 0).rgb, least, most);
        weighted[i] = ssr_brightness_weight(color) * vec4(color, 1.0);
    }
    var average = vec3(0.0);
    for (var i = 0; i < 9; i += 1) {
        let corner = vec2(i % 3, i / 3);
        let j = corner.x + 4 * corner.y;
        let sum = weighted[j] + weighted[j + 1] + weighted[j + 4] + weighted[j + 5];
        // A tent filter, which counts every pixel edge equally.
        let weight = select(vec2(0.25), vec2(0.5), corner == vec2(1));
        average += weight.x * weight.y * sum.rgb / sum.a;
    }
    return vec4(average, 1.0);
}
