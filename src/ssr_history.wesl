//! Downsamples the output of temporal antialiasing, for the next frame's
//! reflections.

import package::common::{MAX_HALF_FLOAT, ssr_brightness_weight};

@group(0) @binding(0) var taa_output: texture_2d<f32>;
@group(0) @binding(1) var taa_input: texture_2d<f32>;

@fragment
fn fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let block_start = 2 * vec2<i32>(position.xy);
    let last = vec2<i32>(textureDimensions(taa_input)) - 1;
    var least = vec3(1e9);
    var most = vec3(0.0);
    for (var i = 0; i < 16; i += 1) {
        // Single pixels, since averages would lift the least value of a thin, dark
        // object in front of a bright light, which would then turn as bright.
        let texel = clamp(block_start + vec2(i % 4, i / 4) - 1, vec2(0), last);
        let color = min(textureLoad(taa_input, texel, 0).rgb, vec3(MAX_HALF_FLOAT));
        least = min(least, color);
        most = max(most, color);
    }
    var weighted: array<vec4<f32>, 16>;
    for (var i = 0; i < 16; i += 1) {
        let texel = clamp(block_start + vec2(i % 4, i / 4) - 1, vec2(0), last);
        // TAA's Catmull-Rom filter overshoots next to bright pixels, and inverting its
        // tonemapping amplifies that into flickering highlights.
        let color = clamp(textureLoad(taa_output, texel, 0).rgb, least, most);
        // Without the weight, a bright light behind an object would outshine it in every
        // block along its edge.
        weighted[i] = ssr_brightness_weight(color) * vec4(color, 1.0);
    }
    // With a single block instead of 9, the edges of a light would lose more light where
    // they fall inside of a block than between two, which shows as a grid.
    var average = vec3(0.0);
    for (var i = 0; i < 9; i += 1) {
        let corner = vec2(i % 3, i / 3);
        let j = corner.x + 4 * corner.y;
        let sum = weighted[j] + weighted[j + 1] + weighted[j + 4] + weighted[j + 5];
        let tent_weight = select(vec2(0.25), vec2(0.5), corner == vec2(1));
        average += tent_weight.x * tent_weight.y * sum.rgb / sum.a;
    }
    return vec4(average, 1.0);
}
