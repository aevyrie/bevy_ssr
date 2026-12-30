//! Times the passes of screen space reflections on the GPU, when `SSR_GPU_TIMING` is set.
//!
//! Bevy's `RenderDiagnosticsPlugin` can't: it writes timestamps inside passes, which Apple's GPUs
//! don't support. They only write them where a pass begins or ends, and passes overlap, so a
//! pass's beginning says little. So a pass's cost is the time from the end of the last pass before
//! it that ran to its own end. For the first, a 1x1 marker pass samples the scene's color, which
//! the trace reads, to stamp when the trace could start.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    },
};

use bevy::{
    anti_alias::taa::temporal_anti_alias,
    core_pipeline::{Core3d, Core3dSystems, core_3d::main_opaque_pass_3d},
    prelude::*,
    render::{
        RenderApp, RenderStartup,
        render_resource::{ComputePassDescriptor, RenderPassDescriptor, WgpuFeatures},
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::ViewTarget,
    },
};
use bevy_ssr::{
    SsrPassTimestamps, SsrTimestamps, ViewScreenSpaceReflectionsHistoryTexture,
    ViewScreenSpaceReflectionsUniformOffset, copy_ssr_history, screen_space_reflections,
};

use crate::env;

pub static ARMED: AtomicBool = AtomicBool::new(true);

/// Timed from its own beginning, because it only reads the prepass, so it can end before the marker.
const PYRAMID_LABEL: &str = "ssr_depth_pyramid";

/// Reported names, and the labels listed at [`SsrPassTimestamps`], in the order that they run, which
/// the costs depend on.
const PASSES: [(&str, &str); 6] = [
    ("trace", "ssr_trace"),
    ("reflection_pyramid", "ssr_reflection_pyramid"),
    ("blur_far", "ssr_blur_far"),
    ("blur_wide", "ssr_blur_wide"),
    ("blur", "ssr_blur"),
    ("resolve", "ssr"),
];

const HISTORY_LABEL: &str = "ssr_history";

const START: u32 = 0;
/// Needs its own marker, because other passes run between the composite and it, such as temporal
/// antialiasing. The total leaves it out.
const HISTORY_START: u32 = PASSES.len() as u32 + 1;
const HISTORY: u32 = HISTORY_START + 1;
const PYRAMID_START: u32 = HISTORY + 1;
const PYRAMID: u32 = PYRAMID_START + 1;
const TIMESTAMPS: u32 = PYRAMID + 1;

const SLOTS: usize = 8;

const RESOLVE_AFTER_FRAMES: u64 = 3;

const NO_SLOT: usize = usize::MAX;

/// Each timestamp is resolved alone, so that unwritten ones can be skipped.
const RESOLVE_STRIDE: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;

const TIMESTAMP_SIZE: u64 = wgpu::QUERY_SIZE as u64;

const MARKER_SHADER: &str = "
@group(0) @binding(0) var input: texture_2d<f32>;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let position = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(position * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fragment() -> @location(0) vec4<f32> {
    return textureLoad(input, vec2<i32>(0, 0), 0);
}
";

pub fn plugin(app: &mut App) {
    if !env::timing() {
        return;
    }
    app.sub_app_mut(RenderApp)
        .add_systems(RenderStartup, init_timing)
        .add_systems(
            Core3d,
            (
                begin_frame
                    .after(main_opaque_pass_3d)
                    .before(screen_space_reflections)
                    .in_set(Core3dSystems::MainPass),
                (
                    begin_history
                        .after(temporal_anti_alias)
                        .before(copy_ssr_history),
                    end_frame.after(copy_ssr_history),
                )
                    .in_set(Core3dSystems::EarlyPostProcess),
            )
                .run_if(resource_exists::<Timing>),
        );
}

#[derive(Resource, Clone, Deref)]
struct Timing(Arc<TimingInner>);

struct TimingInner {
    device: wgpu::Device,
    marker: wgpu::RenderPipeline,
    marker_target: wgpu::TextureView,
    slots: Vec<Slot>,
    current: AtomicUsize,
    frames: Mutex<Frames>,
}

struct Slot {
    query_set: wgpu::QuerySet,
    written_bits: AtomicU32,
    resolve_buffer: wgpu::Buffer,
    read_buffer: wgpu::Buffer,
}

struct Frames {
    count: u64,
    states: [SlotState; SLOTS],
    costs: CostsMs,
}

#[derive(Default)]
enum SlotState {
    #[default]
    Free,
    Encoding,
    Written {
        frame: u64,
    },
    Resolved {
        frame: u64,
    },
    Mapping {
        succeeded: Arc<OnceLock<bool>>,
    },
}

struct PassTimestamps(Timing);

impl PassTimestamps {
    fn timestamp(&self, label: Option<&str>) -> Option<(&wgpu::QuerySet, u32)> {
        let label = label?;
        let index = if label == HISTORY_LABEL {
            HISTORY
        } else if label == PYRAMID_LABEL {
            PYRAMID
        } else {
            PASSES.iter().position(|(_, pass)| *pass == label)? as u32 + 1
        };
        let slot = self.0.slots.get(self.0.current.load(Ordering::Relaxed))?;
        self.mark_written(index);
        Some((&slot.query_set, index))
    }

    fn mark_written(&self, index: u32) {
        if let Some(slot) = self.0.slots.get(self.0.current.load(Ordering::Relaxed)) {
            slot.written_bits.fetch_or(1 << index, Ordering::Relaxed);
        }
    }
}

impl SsrPassTimestamps for PassTimestamps {
    fn compute_pass<'a>(&'a self, descriptor: &mut ComputePassDescriptor<'a>) {
        descriptor.timestamp_writes = self.timestamp(descriptor.label).map(|(query_set, index)| {
            let begin = (index == PYRAMID).then_some(PYRAMID_START);
            if begin.is_some() {
                self.mark_written(PYRAMID_START);
            }
            wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: begin,
                end_of_pass_write_index: Some(index),
            }
        });
    }

    fn render_pass<'a>(&'a self, descriptor: &mut RenderPassDescriptor<'a>) {
        descriptor.timestamp_writes = self.timestamp(descriptor.label).map(|(query_set, index)| {
            wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(index),
            }
        });
    }
}

fn init_timing(mut commands: Commands, device: Res<RenderDevice>, queue: Res<RenderQueue>) {
    if !device.features().contains(WgpuFeatures::TIMESTAMP_QUERY) {
        warn!("SSRTIMING: the GPU has no timestamp queries, so nothing is timed");
        return;
    }
    let window = env::value("SSR_TIMING_WINDOW").unwrap_or(600);
    info!(
        "SSRTIMING: enabled, passes {:?}, window {window}",
        PASSES.map(|(name, _)| name)
    );
    let timing = Timing(Arc::new(TimingInner::new(
        device.wgpu_device(),
        f64::from(queue.get_timestamp_period()),
        window,
    )));
    commands.insert_resource(SsrTimestamps(Box::new(PassTimestamps(timing.clone()))));
    commands.insert_resource(timing);
}

fn begin_frame(
    view: ViewQuery<&ViewTarget, With<ViewScreenSpaceReflectionsUniformOffset>>,
    timing: Res<Timing>,
    mut ctx: RenderContext,
) {
    timing.begin_frame(ctx.command_encoder());
    timing.mark(
        ctx.command_encoder(),
        view.into_inner().main_texture_view(),
        START,
    );
}

fn begin_history(
    view: ViewQuery<&ViewTarget, With<ViewScreenSpaceReflectionsHistoryTexture>>,
    timing: Res<Timing>,
    mut ctx: RenderContext,
) {
    timing.mark(
        ctx.command_encoder(),
        view.into_inner().main_texture_view(),
        HISTORY_START,
    );
}

fn end_frame(
    _view: ViewQuery<(), With<ViewScreenSpaceReflectionsUniformOffset>>,
    timing: Res<Timing>,
) {
    timing.end_frame();
}

impl TimingInner {
    fn new(device: &wgpu::Device, timestamp_period_ns: f64, window: usize) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssr_timing_marker"),
            source: wgpu::ShaderSource::Wgsl(MARKER_SHADER.into()),
        });
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let marker = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ssr_timing_marker"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: default(),
                targets: &[Some(format.into())],
            }),
            primitive: default(),
            depth_stencil: None,
            multisample: default(),
            multiview_mask: None,
            cache: None,
        });
        let marker_target = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("ssr_timing_marker"),
                size: wgpu::Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&default());
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let slots = (0..SLOTS)
            .map(|_| Slot {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("ssr_timing"),
                    ty: wgpu::QueryType::Timestamp,
                    count: TIMESTAMPS,
                }),
                written_bits: AtomicU32::new(0),
                resolve_buffer: buffer(
                    "ssr_timing_resolve",
                    u64::from(TIMESTAMPS) * RESOLVE_STRIDE,
                    wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                ),
                read_buffer: buffer(
                    "ssr_timing_read",
                    u64::from(TIMESTAMPS) * TIMESTAMP_SIZE,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                ),
            })
            .collect();
        Self {
            device: device.clone(),
            marker,
            marker_target,
            slots,
            current: AtomicUsize::new(NO_SLOT),
            frames: Mutex::new(Frames {
                count: 0,
                states: default(),
                costs: CostsMs::new(timestamp_period_ns, window),
            }),
        }
    }

    fn begin_frame(&self, encoder: &mut wgpu::CommandEncoder) {
        let _ = self.device.poll(wgpu::PollType::Poll);

        let mut frames = self.frames.lock().unwrap();
        let frames = &mut *frames;
        frames.count += 1;
        let frame = frames.count;
        for (slot, state) in self.slots.iter().zip(&mut frames.states) {
            match state {
                SlotState::Encoding => *state = SlotState::Free,
                SlotState::Written { frame: written }
                    if frame >= *written + RESOLVE_AFTER_FRAMES =>
                {
                    slot.resolve(encoder);
                    *state = SlotState::Resolved { frame };
                }
                SlotState::Resolved { frame: resolved } if frame > *resolved => {
                    *state = SlotState::Mapping {
                        succeeded: slot.map(),
                    };
                }
                SlotState::Mapping { succeeded } => match succeeded.get() {
                    Some(true) => {
                        let timestamps = slot.read();
                        if ARMED.load(Ordering::Relaxed) {
                            frames.costs.add(&timestamps);
                        }
                        *state = SlotState::Free;
                    }
                    Some(false) => *state = SlotState::Free,
                    None => {}
                },
                _ => {}
            }
        }

        let free = frames
            .states
            .iter()
            .position(|state| matches!(state, SlotState::Free));
        if let Some(index) = free {
            frames.states[index] = SlotState::Encoding;
            self.slots[index].written_bits.store(0, Ordering::Relaxed);
        }
        self.current
            .store(free.unwrap_or(NO_SLOT), Ordering::Relaxed);
    }

    fn end_frame(&self) {
        let index = self.current.swap(NO_SLOT, Ordering::Relaxed);
        let mut frames = self.frames.lock().unwrap();
        let frame = frames.count;
        if let Some(state) = frames.states.get_mut(index) {
            *state = SlotState::Written { frame };
        }
    }

    fn mark(&self, encoder: &mut wgpu::CommandEncoder, input: &wgpu::TextureView, index: u32) {
        let Some(slot) = self.slots.get(self.current.load(Ordering::Relaxed)) else {
            return;
        };
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssr_timing_marker"),
            layout: &self.marker.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(input),
            }],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ssr_timing_marker"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.marker_target,
                depth_slice: None,
                resolve_target: None,
                ops: default(),
            })],
            depth_stencil_attachment: None,
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &slot.query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(index),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.marker);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
        slot.written_bits.fetch_or(1 << index, Ordering::Relaxed);
    }
}

impl Drop for TimingInner {
    fn drop(&mut self) {
        if let Ok(frames) = self.frames.get_mut() {
            frames.costs.print("final");
        }
    }
}

/// In the GPU's ticks.
type Timestamps = [Option<u64>; TIMESTAMPS as usize];

impl Slot {
    fn is_written(&self, index: u32) -> bool {
        self.written_bits.load(Ordering::Relaxed) & (1 << index) != 0
    }

    fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        for index in (0..TIMESTAMPS).filter(|index| self.is_written(*index)) {
            let offset = u64::from(index) * RESOLVE_STRIDE;
            encoder.resolve_query_set(
                &self.query_set,
                index..index + 1,
                &self.resolve_buffer,
                offset,
            );
            encoder.copy_buffer_to_buffer(
                &self.resolve_buffer,
                offset,
                &self.read_buffer,
                u64::from(index) * TIMESTAMP_SIZE,
                TIMESTAMP_SIZE,
            );
        }
    }

    fn map(&self) -> Arc<OnceLock<bool>> {
        let succeeded = Arc::new(OnceLock::new());
        let result = succeeded.clone();
        self.read_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |mapping| {
                let _ = result.set(mapping.is_ok());
            });
        succeeded
    }

    fn read(&self) -> Timestamps {
        let mut timestamps = [None; TIMESTAMPS as usize];
        {
            let data = self
                .read_buffer
                .slice(..)
                .get_mapped_range()
                .expect("the buffer is mapped");
            let (ticks, _) = data.as_chunks();
            for (index, (timestamp, ticks)) in timestamps.iter_mut().zip(ticks).enumerate() {
                *timestamp = self
                    .is_written(index as u32)
                    .then(|| u64::from_le_bytes(*ticks));
            }
        }
        self.read_buffer.unmap();
        timestamps
    }
}

struct CostsMs {
    timestamp_period_ns: f64,
    window: usize,
    frames: u64,
    passes: [VecDeque<f64>; PASSES.len()],
    total: VecDeque<f64>,
    pyramid: VecDeque<f64>,
    history: VecDeque<f64>,
}

impl CostsMs {
    fn new(timestamp_period_ns: f64, window: usize) -> Self {
        Self {
            timestamp_period_ns,
            window,
            frames: 0,
            passes: default(),
            total: default(),
            pyramid: default(),
            history: default(),
        }
    }

    fn add(&mut self, timestamps: &Timestamps) {
        let (period, window) = (self.timestamp_period_ns, self.window);
        let push = |costs: &mut VecDeque<f64>, start: Option<u64>, end: Option<u64>| {
            let (Some(start), Some(end)) = (start, end) else {
                return;
            };
            let cost = end.wrapping_sub(start) as i64 as f64 * period / 1e6;
            // Passes can overlap, so their ends can be out of order.
            if cost > 0.0 && cost < 1000.0 {
                costs.push_back(cost);
                if costs.len() > window {
                    costs.pop_front();
                }
            }
        };

        let start = timestamps[START as usize];
        let [pyramid_start, pyramid_end] =
            [PYRAMID_START, PYRAMID].map(|index| timestamps[index as usize]);
        push(&mut self.pyramid, pyramid_start, pyramid_end);
        // The trace reads the pyramid, so it can't start before the pyramid ends.
        let mut last = start.max(pyramid_end);
        let first = last;
        for (costs, &end) in self
            .passes
            .iter_mut()
            .zip(&timestamps[START as usize + 1..])
        {
            push(costs, last, end);
            last = end.or(last);
        }
        // The pyramid's cost counts whether or not it overlapped the passes before it.
        let pyramid_cost = pyramid_end
            .zip(pyramid_start)
            .map_or(0, |(end, start)| end.saturating_sub(start));
        push(
            &mut self.total,
            first.map(|first| first.wrapping_sub(pyramid_cost)),
            last,
        );
        push(
            &mut self.history,
            timestamps[HISTORY_START as usize],
            timestamps[HISTORY as usize],
        );

        self.frames += 1;
        if self.frames.is_multiple_of(100) {
            self.print("progress");
        }
    }

    fn print(&self, tag: &str) {
        let passes = PASSES.iter().map(|(name, _)| *name).zip(&self.passes);
        for (name, costs) in passes.chain([
            ("pyramid", &self.pyramid),
            ("total", &self.total),
            ("history", &self.history),
        ]) {
            let mut costs: Vec<f64> = costs.iter().copied().collect();
            costs.sort_by(f64::total_cmp);
            let (count, frames) = (costs.len(), self.frames);
            if count == 0 {
                println!("SSRTIMING[{tag}] pass={name} n=0 samples_total={frames}");
                continue;
            }
            println!(
                "SSRTIMING[{tag}] pass={name} min={:.4} p10={:.4} med={:.4} p90={:.4} n={count} \
                samples_total={frames}",
                costs[0],
                costs[count / 10],
                costs[count / 2],
                costs[count * 9 / 10],
            );
        }
    }
}
