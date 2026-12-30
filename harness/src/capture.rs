//! Captures the scene offscreen, and times it, when `SSR_SHOT=<png path>` is set.

use core::time::Duration;
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::{PluginGroupBuilder, ScheduleRunnerPlugin},
    camera::RenderTarget,
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::FrameCount,
    prelude::*,
    render::{
        Render, RenderApp, RenderPlugin, RenderSystems,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{PipelineCache, PollType, TextureFormat, WgpuFeatures},
        renderer::RenderDevice,
        settings::WgpuSettings,
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_ssr::{
    ScreenSpaceReflections, ScreenSpaceReflectionsMode, ScreenSpaceReflectionsResolution,
};

use crate::{
    env,
    example::{MetallicBaseModel, ModelQueries},
    scenes::Model,
    showroom, timing,
};

/// Defaults to the size of the reference images.
fn size() -> UVec2 {
    let Ok(size) = std::env::var("SSR_SIZE") else {
        return UVec2::new(2560, 1440);
    };
    let (width, height) = size.split_once('x').expect("SSR_SIZE is WIDTHxHEIGHT");
    UVec2::new(width.parse().unwrap(), height.parse().unwrap())
}

/// The period of the noise in SSAO (64 frames), blue noise (32) and TAA's jitter (8). Stochastic
/// mode also has noise that never repeats, so its frames differ between runs.
const NOISE_PERIOD: u32 = 64;

const ASSET_LOAD_FRAMES: u32 = 40;

/// The first timestamps read back can be from warmup frames, drawn in shared slots.
const UNTIMED_FRAMES: u32 = 20;

#[derive(Resource)]
pub struct Settings {
    shot: PathBuf,
    shot_frame: u32,
    shot_count: u32,
    measure_frames: u32,
    timing: bool,
    view: Option<(Vec3, Vec3)>,
    no_taa: bool,
    /// The Cycles references aren't tonemapped.
    no_tonemapping: bool,
    linear: bool,
    linear_steps: Option<u32>,
    bisection_steps: Option<u32>,
    resolution: ScreenSpaceReflectionsResolution,
    mode: ScreenSpaceReflectionsMode,
    thickness: Option<f32>,
    off: bool,
    default_ranges: bool,
    base: Base,
    base_roughness: Option<f32>,
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Base {
    #[default]
    Water,
    Metallic,
    RedPlane,
}

impl Settings {
    pub fn from_env() -> Option<Self> {
        let shot = PathBuf::from(std::env::var("SSR_SHOT").ok()?);
        assert!(
            shot.file_stem().is_some(),
            "`SSR_SHOT` has to be the path of the image to write"
        );
        let shot_count = env::value("SSR_SEQ").unwrap_or(1);
        assert!(shot_count > 0, "`SSR_SEQ` has to be at least 1");
        Some(Self {
            shot,
            shot_frame: env::value("SSR_SHOT_FRAME").unwrap_or(120),
            shot_count,
            measure_frames: env::value("SSR_FRAMES").unwrap_or(300),
            timing: env::timing(),
            view: view_from_env(),
            no_taa: env::is_on("SSR_NO_TAA"),
            no_tonemapping: env::is_on("SSR_TONEMAP_NONE"),
            linear: env::is_on("SSR_LINEAR"),
            linear_steps: env::value("SSR_LINEAR_STEPS"),
            bisection_steps: env::value("SSR_BISECT"),
            resolution: env::choice(
                "SSR_RES",
                &[
                    ("full", ScreenSpaceReflectionsResolution::Full),
                    ("half", ScreenSpaceReflectionsResolution::Half),
                    ("quarter", ScreenSpaceReflectionsResolution::Quarter),
                ],
            )
            .unwrap_or_default(),
            mode: env::choice(
                "SSR_MODE",
                &[
                    ("approximate", ScreenSpaceReflectionsMode::Approximate),
                    ("stochastic", ScreenSpaceReflectionsMode::Stochastic),
                ],
            )
            .unwrap_or_default(),
            thickness: env::value("SSR_THICKNESS"),
            off: env::is_on("SSR_OFF"),
            default_ranges: env::is_on("SSR_DEFAULT_RANGES"),
            base: env::choice(
                "SSR_BASE",
                &[
                    ("water", Base::Water),
                    ("metallic", Base::Metallic),
                    ("red", Base::RedPlane),
                ],
            )
            .unwrap_or_default(),
            base_roughness: env::value("SSR_BASE_ROUGHNESS"),
        })
    }

    fn label(&self) -> String {
        let name = self.shot.file_stem().unwrap_or_default();
        format!("ssr {}", name.to_string_lossy())
    }

    fn sequence_path(&self, index: u32) -> PathBuf {
        let mut name = self.shot.file_stem().unwrap_or_default().to_owned();
        name.push(format!("-{index:03}"));
        if let Some(extension) = self.shot.extension() {
            name.push(".");
            name.push(extension);
        }
        self.shot.with_file_name(name)
    }
}

/// `SSR_VIEW`: a viewpoint's name, or the eye and its target, as `ex,ey,ez,lx,ly,lz`.
fn view_from_env() -> Option<(Vec3, Vec3)> {
    match std::env::var("SSR_VIEW").as_deref() {
        Ok("steep") => Some((vec3(-1.0, 5.0, 2.5), Vec3::ZERO)),
        Ok("wide") => Some((vec3(-3.0, 1.5, 10.0), vec3(0.0, 0.5, 0.0))),
        Ok("mixed") => Some((vec3(2.2, 1.3, 3.0), vec3(0.0, 0.35, 0.0))),
        _ => env::list("SSR_VIEW")
            .map(|[ex, ey, ez, lx, ly, lz]| (vec3(ex, ey, ez), vec3(lx, ly, lz))),
    }
}

pub fn render_offscreen(plugins: PluginGroupBuilder) -> PluginGroupBuilder {
    let features = if env::timing() {
        WgpuFeatures::TIMESTAMP_QUERY
    } else {
        default()
    };
    plugins
        .set(RenderPlugin {
            render_creation: WgpuSettings {
                features,
                ..default()
            }
            .into(),
            ..default()
        })
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .disable::<WinitPlugin>()
        // Render each frame within its own update, so that the harness controls exactly which
        // frames are drawn inside a gpuq slot.
        .disable::<PipelinedRenderingPlugin>()
        .add(ScheduleRunnerPlugin::run_loop(Duration::ZERO))
}

#[derive(Resource, Clone, Default)]
struct PipelinesReady(Arc<AtomicBool>);

#[derive(Resource)]
struct RenderTargetImage(Handle<Image>);

#[derive(Resource, Clone, Default)]
struct GpuSlot {
    slot: Arc<Mutex<Option<gpuq::client::Slot>>>,
    release_after_render: Arc<AtomicBool>,
}

impl GpuSlot {
    fn acquire(&self, label: &str, exclusive: bool) {
        let mut options = gpuq::client::Options::new(label);
        options.exclusive = exclusive;
        options.name = "ssr harness".into();
        let granted = gpuq::client::Slot::acquire_with(&options)
            .expect("gpuq has to grant a slot before anything is drawn");
        *self.slot.lock().unwrap() = Some(granted);
    }

    fn remaining(&self) -> Duration {
        self.slot
            .lock()
            .unwrap()
            .as_ref()
            .map_or(Duration::ZERO, gpuq::client::Slot::remaining)
    }

    fn release_after_render(&self) {
        self.release_after_render.store(true, Ordering::Relaxed);
    }
}

#[derive(Resource, Clone, Default)]
struct LastShotCaptured(Arc<AtomicBool>);

#[derive(Default)]
enum Phase {
    #[default]
    CompilePipelines,
    QueuePipelines,
    Align,
    Measure,
    Stopping(AppExit),
}

#[derive(Default)]
struct Progress {
    phase: Phase,
    frame: u32,
    steps: u32,
    clean_steps: u32,
    measure_frame: u32,
    shot_taken: bool,
}

pub fn add(app: &mut App, settings: Settings) {
    let ready = PipelinesReady::default();
    let gpu_slot = GpuSlot::default();
    timing::ARMED.store(false, Ordering::Relaxed);

    // Time stands still until the measured frames, which each advance it by the same amount, so a
    // given frame shows the same scene every run.
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
        .insert_resource(settings)
        .insert_resource(ready.clone())
        .insert_resource(gpu_slot.clone())
        .init_resource::<LastShotCaptured>()
        .add_systems(PostStartup, draw_to_image)
        .add_systems(
            Update,
            (apply_settings.run_if(is_second_frame), advance).chain(),
        );
    app.sub_app_mut(RenderApp)
        .insert_resource(ready)
        .insert_resource(gpu_slot)
        .add_systems(Render, finish_frame.in_set(RenderSystems::PostCleanup));
}

fn finish_frame(
    cache: Res<PipelineCache>,
    ready: Res<PipelinesReady>,
    gpu_slot: Res<GpuSlot>,
    device: Res<RenderDevice>,
) {
    ready.0.store(
        cache.waiting_pipelines().next().is_none(),
        Ordering::Relaxed,
    );
    if gpu_slot.release_after_render.swap(false, Ordering::Relaxed) {
        let _ = device.poll(PollType::wait_indefinitely());
        if let Some(granted) = gpu_slot.slot.lock().unwrap().take() {
            let held = granted
                .release()
                .expect("gpuq has to know that the slot is free");
            debug!("SSR harness: held the GPU for {:.2} s", held.as_secs_f64());
        }
    }
}

fn draw_to_image(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut cameras: Query<(Entity, &mut Camera, Has<Camera3d>)>,
) {
    let target = images.add(Image::new_target_texture(
        size().x,
        size().y,
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    for (entity, mut camera, is_3d) in &mut cameras {
        camera.is_active = false;
        if is_3d {
            commands
                .entity(entity)
                .insert(RenderTarget::Image(target.clone().into()));
        }
    }
    commands.insert_resource(RenderTargetImage(target));
}

fn is_second_frame(mut frame: Local<u32>) -> bool {
    *frame += 1;
    *frame == 2
}

fn apply_settings(
    mut commands: Commands,
    settings: Res<Settings>,
    model: Res<Model>,
    mut cameras: Query<(Entity, &mut Transform), With<Camera3d>>,
    mut ssr: Query<&mut ScreenSpaceReflections>,
    metallic_bases: Query<&MeshMaterial3d<StandardMaterial>, With<MetallicBaseModel>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    models: ModelQueries,
    mut visibilities: Query<&mut Visibility>,
) {
    for (entity, mut transform) in &mut cameras {
        if settings.no_taa {
            commands.entity(entity).remove::<TemporalAntiAliasing>();
        }
        if settings.no_tonemapping {
            commands.entity(entity).insert(Tonemapping::None);
        }
        if let Some((from, to)) = settings.view {
            *transform = Transform::from_translation(from).looking_at(to, Vec3::Y);
        }
    }

    for mut ssr in &mut ssr {
        ssr.use_depth_pyramid = !settings.linear;
        ssr.resolution = settings.resolution;
        ssr.mode = settings.mode;
        if let Some(steps) = settings.bisection_steps {
            ssr.bisection_steps = steps;
        }
        if let Some(steps) = settings.linear_steps {
            ssr.linear_steps = steps;
        }
        if let Some(thickness) = settings.thickness {
            ssr.thickness = thickness;
        } else if *model == Model::Car {
            // The car is big and sits low, so rays from the floor beside it pass far behind its
            // body.
            ssr.thickness = 1.0;
        }
        if settings.off {
            ssr.min_perceptual_roughness = 2.0..2.0;
            ssr.max_perceptual_roughness = 2.0..2.0;
        }
        if settings.default_ranges {
            let defaults = ScreenSpaceReflections::default();
            ssr.min_perceptual_roughness = defaults.min_perceptual_roughness;
            ssr.max_perceptual_roughness = defaults.max_perceptual_roughness;
        }
    }

    if let Some(roughness) = settings.base_roughness {
        for material in &metallic_bases {
            if let Some(mut material) = materials.get_mut(&material.0) {
                material.perceptual_roughness = roughness;
            }
        }
    }

    let mut show = |entities: &mut dyn Iterator<Item = Entity>, shown: bool| {
        for entity in entities {
            if let Ok(mut visibility) = visibilities.get_mut(entity) {
                *visibility = if shown {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
        }
    };
    show(&mut models.cube_models.iter(), *model == Model::Cube);
    show(
        &mut models.flight_helmet_models.iter(),
        *model == Model::FlightHelmet,
    );
    show(&mut models.mixed_models.iter(), *model == Model::Mixed);
    show(&mut models.capsule_models.iter(), *model == Model::Capsules);
    show(
        &mut models.water_models.iter(),
        settings.base == Base::Water,
    );
    show(
        &mut models.metallic_base_models.iter(),
        settings.base == Base::Metallic,
    );
    show(
        &mut models.non_metallic_base_models.iter(),
        settings.base == Base::RedPlane,
    );
}

fn advance(
    mut progress: Local<Progress>,
    mut commands: Commands,
    settings: Res<Settings>,
    model: Res<Model>,
    mut cameras: Query<&mut Camera>,
    mut exit: MessageWriter<AppExit>,
    mut time_strategy: ResMut<TimeUpdateStrategy>,
    frame_count: Res<FrameCount>,
    ready: Res<PipelinesReady>,
    gpu_slot: Res<GpuSlot>,
    shot_captured: Res<LastShotCaptured>,
    target: Res<RenderTargetImage>,
) {
    let progress = &mut *progress;
    progress.frame += 1;
    let mut set_active = |active: bool| {
        for mut camera in &mut cameras {
            camera.is_active = active;
        }
    };

    match &progress.phase {
        Phase::CompilePipelines => {
            std::thread::sleep(Duration::from_millis(50));
            if progress.frame < ASSET_LOAD_FRAMES
                || !ready.0.load(Ordering::Relaxed)
                || (*model == Model::Car && !showroom::CAR_PAINTED.load(Ordering::Relaxed))
            {
                return;
            }
            let is_warm = progress.clean_steps >= 2 && progress.steps >= 3;
            if is_warm {
                progress.phase = Phase::Align;
                return;
            }
            gpu_slot.acquire(&format!("{} warmup", settings.label()), false);
            gpu_slot.release_after_render();
            set_active(true);
            progress.steps += 1;
            progress.phase = Phase::QueuePipelines;
        }
        Phase::QueuePipelines => {
            set_active(false);
            if ready.0.load(Ordering::Relaxed) {
                progress.clean_steps += 1;
            } else {
                progress.clean_steps = 0;
            }
            progress.phase = Phase::CompilePipelines;
        }
        Phase::Align => {
            if !frame_count.0.is_multiple_of(NOISE_PERIOD) {
                return;
            }
            gpu_slot.acquire(&settings.label(), settings.timing);
            set_active(true);
            *time_strategy =
                TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(1.0 / 60.0));
            progress.phase = Phase::Measure;
        }
        Phase::Measure => {
            progress.measure_frame += 1;
            let frame = progress.measure_frame;
            let remaining = gpu_slot.remaining();
            if frame == UNTIMED_FRAMES {
                timing::ARMED.store(true, Ordering::Relaxed);
            }

            let mut shoot = |path: PathBuf, last: bool| {
                let mut screenshot = commands.spawn(Screenshot::image(target.0.clone()));
                screenshot.observe(save_to_disk(path));
                if last {
                    let captured = shot_captured.0.clone();
                    screenshot.observe(move |_: On<ScreenshotCaptured>| {
                        captured.store(true, Ordering::Relaxed);
                    });
                }
            };
            if settings.shot_count > 1 {
                if let Some(index) = frame.checked_sub(settings.shot_frame)
                    && index < settings.shot_count
                {
                    let last = index + 1 == settings.shot_count;
                    shoot(settings.sequence_path(index), last);
                    progress.shot_taken |= last;
                }
            } else if !progress.shot_taken
                && (frame >= settings.shot_frame || remaining < Duration::from_secs(4))
            {
                if frame < settings.shot_frame {
                    warn!(
                        "SSR harness: screenshot at frame {frame}, not {}, to fit the slot",
                        settings.shot_frame
                    );
                }
                shoot(settings.shot.clone(), true);
                progress.shot_taken = true;
            }

            let out_of_time = remaining < Duration::from_secs(2);
            let result = if progress.shot_taken {
                let done = frame >= settings.measure_frames || out_of_time;
                if !done || !shot_captured.0.load(Ordering::Relaxed) {
                    return;
                }
                info!(
                    "SSR harness: {frame} measured frames, {:.1} s of the slot left",
                    remaining.as_secs_f64()
                );
                AppExit::Success
            } else if out_of_time {
                error!(
                    "SSR harness: the slot ran out at frame {frame}, before the last of the {} \
                    that `SSR_SEQ` asks for",
                    settings.shot_count
                );
                AppExit::error()
            } else {
                return;
            };
            timing::ARMED.store(false, Ordering::Relaxed);
            gpu_slot.release_after_render();
            progress.phase = Phase::Stopping(result);
        }
        Phase::Stopping(result) => {
            set_active(false);
            exit.write(result.clone());
        }
    }
}
