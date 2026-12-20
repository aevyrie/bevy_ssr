//! Builds the mip levels of the pyramids that screen space reflections blur
//! rough reflections with, in approximate mode: the reflection pyramid and
//! the distance pyramid, one level of each per dispatch.
//!
//! Each texel of the reflection pyramid holds the color of the hits it covers,
//! premultiplied by the fraction that hit, in RGB, and that fraction in alpha,
//! so that averaging keeps hits and misses in proportion. The distance pyramid
//! holds how far those rays went, weighted alike.

@group(0) @binding(0) var reflection_source: texture_2d<f32>;
@group(0) @binding(1) var reflection_destination: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var distance_source: texture_2d<f32>;
@group(0) @binding(3) var distance_destination: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var linear_sampler: sampler;

@compute
@workgroup_size(8, 8, 1)
fn downsample_reflection(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (any(global_id.xy >= textureDimensions(reflection_destination))) {
        return;
    }
    // A 4x4 tent filter rather than a 2x2 box, so that blurry levels sampled
    // bilinearly don't show the blocks they're made of. Its weights in each
    // axis, 1 3 3 1, pair up into two bilinear samples a quarter of a texel
    // off the middle of each pair, so it takes four samples rather than
    // sixteen loads. The sampler clamps to the edge.
    let size = vec2<f32>(textureDimensions(reflection_source));
    let center = vec2<f32>(global_id.xy) * 2.0 + 1.0;
    let near = (center - 0.75) / size;
    let far = (center + 0.75) / size;
    let uvs = array<vec2<f32>, 4>(near, vec2(far.x, near.y), vec2(near.x, far.y), far);
    var reflection = vec4(0.0);
    var distance = vec4(0.0);
    for (var i = 0; i < 4; i += 1) {
        reflection += textureSampleLevel(reflection_source, linear_sampler, uvs[i], 0.0);
        distance += textureSampleLevel(distance_source, linear_sampler, uvs[i], 0.0);
    }
    textureStore(reflection_destination, global_id.xy, reflection * 0.25);
    textureStore(distance_destination, global_id.xy, distance * 0.25);
}
