//! A hook for timing the passes of screen-space reflections on the GPU.

use bevy::{
    ecs::resource::Resource,
    render::render_resource::{ComputePassDescriptor, RenderPassDescriptor},
};

/// Sets the timestamps that the passes of screen-space reflections write.
///
/// Bevy's diagnostics write timestamps inside passes, which some GPUs don't
/// support. This can write them at the beginning and end of each pass instead.
///
/// Each pass is identified by its label, in the order that they run:
/// `ssr_depth_pyramid`, `ssr_trace_rough`, `ssr_trace`, `ssr_reflection_pyramid`,
/// `ssr_blur_far`, `ssr_blur_wide`, `ssr_blur`, `ssr` and `ssr_history`. The first and fourth
/// are compute passes.
/// Passes that a view doesn't need are skipped.
pub trait SsrPassTimestamps: Send + Sync + 'static {
    /// Called with the descriptor of each compute pass before it begins.
    fn compute_pass<'a>(&'a self, descriptor: &mut ComputePassDescriptor<'a>);

    /// Called with the descriptor of each render pass before it begins.
    fn render_pass<'a>(&'a self, descriptor: &mut RenderPassDescriptor<'a>);
}

/// The [`SsrPassTimestamps`] in use. Insert this in the render world to time
/// the passes.
#[derive(Resource)]
pub struct SsrTimestamps(pub Box<dyn SsrPassTimestamps>);
