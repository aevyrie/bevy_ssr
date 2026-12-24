//! Demonstrates screen space reflections in deferred rendering.

use std::fmt;
use std::ops::Range;

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    camera::Hdr,
    color::palettes::css::{BLACK, WHITE},
    feathers::{
        controls::{FeathersNumberInput, HardLimit, NumberInputPrecision},
        display::{label, label_small},
        theme::UiTheme,
        FeathersPlugins,
    },
    image::{
        ImageAddressMode, ImageFilterMode, ImageLoaderSettings, ImageSampler,
        ImageSamplerDescriptor,
    },
    input::mouse::MouseWheel,
    light::Skybox,
    math::{vec3, vec4},
    pbr::{
        DefaultOpaqueRendererMethod, ExtendedMaterial, MaterialExtension,
        ScreenSpaceAmbientOcclusion,
    },
    prelude::*,
    render::render_resource::{AsBindGroup, ShaderType},
    shader::ShaderRef,
    ui_widgets::{radio_self_update, NumericValue, ValueChange},
};
use bevy_ssr::{
    ScreenSpaceReflections, ScreenSpaceReflectionsMode, ScreenSpaceReflectionsPlugin,
    ScreenSpaceReflectionsResolution,
};

#[path = "helpers/radio.rs"]
mod radio;

#[path = "helpers/theme.rs"]
mod theme;

use radio::{feathers_option_buttons, main_ui_node_scene};
use theme::basic_example_theme;

/// This example uses a shader source file from the assets subdirectory
const SHADER_ASSET_PATH: &str = "shaders/water_material.wesl";

// The speed of camera movement.
const CAMERA_KEYBOARD_ZOOM_SPEED: f32 = 0.1;
const CAMERA_KEYBOARD_ORBIT_SPEED: f32 = 0.02;
const CAMERA_MOUSE_WHEEL_ZOOM_SPEED: f32 = 0.25;

// We clamp camera distances to this range.
const CAMERA_ZOOM_RANGE: Range<f32> = 2.0..12.0;

/// A custom [`ExtendedMaterial`] that creates animated water ripples.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct Water {
    /// The normal map image.
    ///
    /// Note that, like all normal maps, this must not be loaded as sRGB.
    #[texture(100)]
    #[sampler(101)]
    normals: Handle<Image>,

    // Parameters to the water shader.
    #[uniform(102)]
    settings: WaterSettings,
}

/// Parameters to the water shader.
#[derive(ShaderType, Debug, Clone)]
struct WaterSettings {
    /// How much to displace each octave each frame, in the u and v directions.
    /// Two octaves are packed into each `vec4`.
    octave_vectors: [Vec4; 2],
    /// How wide the waves are in each octave.
    octave_scales: Vec4,
    /// How high the waves are in each octave.
    octave_strengths: Vec4,
}

/// The current settings that the user has chosen.
#[derive(Resource)]
struct AppSettings {
    /// Whether screen space reflections are on.
    ssr_on: SsrOn,
    /// How reflection rays are marched.
    traversal: Traversal,
    /// The resolution at which reflection rays are traced.
    resolution: Resolution,
    /// How reflections on rough surfaces are found.
    mode: Mode,
    /// Which model is being displayed.
    displayed_model: DisplayedModel,
    /// Which base is being displayed.
    displayed_base: DisplayedBase,
    /// The perceptual roughness range over which SSR begins to fade in.
    min_perceptual_roughness: Range<f32>,
    /// The perceptual roughness range over which SSR begins to fade out.
    max_perceptual_roughness: Range<f32>,
    /// The range over which SSR begins to fade out at the edges of the screen.
    edge_fadeout: Range<f32>,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            ssr_on: default(),
            traversal: default(),
            resolution: default(),
            mode: default(),
            displayed_model: default(),
            displayed_base: default(),
            min_perceptual_roughness: 0.0..0.0,
            max_perceptual_roughness: 0.99..1.0,
            edge_fadeout: 0.0..0.0,
        }
    }
}

/// Whether screen space reflections are on.
#[derive(Clone, Copy, Deref, PartialEq)]
pub struct SsrOn(bool);

impl Default for SsrOn {
    fn default() -> Self {
        Self(true)
    }
}

/// How reflection rays are marched.
#[derive(Default, PartialEq, Copy, Clone)]
enum Traversal {
    /// Through a hierarchical depth buffer, which costs about the same as
    /// linear steps but doesn't step over thin objects and edges.
    #[default]
    DepthPyramid,
    /// In fixed linear steps.
    Linear,
}

/// The resolution at which reflection rays are traced.
#[derive(Default, PartialEq, Copy, Clone, Deref)]
struct Resolution(ScreenSpaceReflectionsResolution);

/// How reflections on rough surfaces are found.
#[derive(Default, PartialEq, Copy, Clone, Deref)]
struct Mode(ScreenSpaceReflectionsMode);

/// Which model is being displayed.
#[derive(Default, PartialEq, Copy, Clone)]
enum DisplayedModel {
    /// The cube is being displayed.
    #[default]
    Cube,
    /// The flight helmet is being displayed.
    FlightHelmet,
    /// The capsules are being displayed.
    Capsules,
}

/// Which base is being displayed.
#[derive(Default, PartialEq, Copy, Clone)]
enum DisplayedBase {
    /// The water base is being displayed.
    #[default]
    Water,
    /// A slightly rough metallic base is being displayed.
    Metallic,
    /// A very rough non-metallic base is being displayed.
    RedPlane,
}

impl fmt::Display for DisplayedModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DisplayedModel::Cube => "Cube",
            DisplayedModel::FlightHelmet => "Flight Helmet",
            DisplayedModel::Capsules => "Capsules",
        };
        write!(f, "{}", name)
    }
}

impl fmt::Display for DisplayedBase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DisplayedBase::Water => "Water",
            DisplayedBase::Metallic => "Metallic",
            DisplayedBase::RedPlane => "Red Plane",
        };
        write!(f, "{}", name)
    }
}

/// A marker component for the single cube model.
#[derive(Component)]
struct CubeModel;

/// A marker component for the flight helmet model.
#[derive(Component)]
struct FlightHelmetModel;

/// A marker component for the mixed test scene of metal objects.
#[derive(Component)]
struct MixedSceneModel;

/// A marker component for the row of capsules model.
#[derive(Component)]
struct CapsuleModel;

/// A marker component for the row of capsules parent.
#[derive(Component)]
struct CapsulesParent;

/// A marker component for the metallic base.
#[derive(Component)]
struct MetallicBaseModel;

/// A marker component for the non-metallic base.
#[derive(Component)]
struct RedPlaneBaseModel;

/// A marker component for the water model.
#[derive(Component)]
struct WaterModel;

/// A marker component for the range value so that
/// the correct value in `AppSettings` can be updated.
/// This derives `Default` so that it is easily compatible for use in bsn!
#[derive(Component, Clone, Copy, PartialEq, Default)]
enum AppNumberInput {
    #[default]
    MinRoughnessStart,
    MinRoughnessEnd,
    MaxRoughnessStart,
    MaxRoughnessEnd,
    EdgeFadeoutStart,
    EdgeFadeoutEnd,
}

#[derive(bevy::ecs::system::SystemParam)]
struct ModelQueries<'w, 's> {
    cube_models: Query<'w, 's, Entity, With<CubeModel>>,
    flight_helmet_models: Query<'w, 's, Entity, With<FlightHelmetModel>>,
    mixed_models: Query<'w, 's, Entity, With<MixedSceneModel>>,
    capsule_models: Query<'w, 's, Entity, Or<(With<CapsuleModel>, With<CapsulesParent>)>>,
    metallic_base_models: Query<'w, 's, Entity, With<MetallicBaseModel>>,
    non_metallic_base_models: Query<'w, 's, Entity, With<RedPlaneBaseModel>>,
    water_models: Query<'w, 's, Entity, With<WaterModel>>,
}

fn main() {
    // Enable deferred rendering, which is necessary for screen-space
    // reflections at this time. Disable multisampled antialiasing, as deferred
    // rendering doesn't support that.
    App::new()
        .insert_resource(DefaultOpaqueRendererMethod::deferred())
        .insert_resource(UiTheme(basic_example_theme(Color::WHITE)))
        .init_resource::<AppSettings>()
        .add_plugins((
            scratch_harness::default_plugins(DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Bevy Screen Space Reflections Example".into(),
                    ..default()
                }),
                ..default()
            })),
            FeathersPlugins,
            ScreenSpaceReflectionsPlugin,
        ))
        .add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, Water>>::default())
        .add_systems(Startup, setup)
        .add_systems(Update, rotate_model)
        .add_systems(Update, studio::polish_car)
        .add_systems(Update, move_camera)
        .add_observer(handle_value_change_ssr_on)
        .add_observer(handle_value_change_traversal)
        .add_observer(handle_value_change_resolution)
        .add_observer(handle_value_change_mode)
        .add_observer(handle_value_change_displayed_model)
        .add_observer(handle_value_change_displayed_base)
        .add_observer(radio_self_update)
        .add_plugins(scratch_harness::plugin)
        .run();
}

// The lens flare evaluation's car showroom, `SSR_MODEL=car`.
#[path = "ssr_studio.rs"]
mod studio;

/// TEMP-SSR-COLUMNS: `SSR_MODEL=columns`, one emissive column on a plane, to
/// compare with Cycles (`columns.py`). At run time: `SSR_COL_ROUGHNESS` and
/// `SSR_COL_REFLECTANCE` of the plane, `SSR_COL_COLOR=r,g,b` of the column.
fn columns_mode() -> bool {
    std::env::var("SSR_MODEL").as_deref() == Ok("columns")
}

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn spawn_columns(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let color: Vec<f32> = std::env::var("SSR_COL_COLOR")
        .unwrap_or("1.0,0.05,0.02".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    assert_eq!(color.len(), 3, "`SSR_COL_COLOR` takes a color as `r,g,b`");
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(20.0, 20.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::BLACK,
            perceptual_roughness: env_f32("SSR_COL_ROUGHNESS", 0.3),
            reflectance: env_f32("SSR_COL_REFLECTANCE", 0.5),
            ..default()
        })),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(0.5, 2.0, 0.5))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(color[0], color[1], color[2]),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        })),
        Transform::from_xyz(0.0, 1.0, 0.0),
    ));
    // A wheel: a cylinder on its side beside the column, its round face
    // turned toward the camera at an angle, in the column's material.
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.35, 0.3).mesh().resolution(64))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(color[0], color[1], color[2]),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        })),
        Transform::from_xyz(1.4, 0.35, 0.0).with_rotation(
            Quat::from_rotation_y(35f32.to_radians()) * Quat::from_rotation_x(90f32.to_radians()),
        ),
    ));
}

fn car_mode() -> bool {
    std::env::var("SSR_MODEL").as_deref() == Ok("car")
}

// SCRATCH-HARNESS-BEGIN
mod scratch_harness {
    //! Offscreen capture and timing harness, enabled by `SSR_SHOT=<png path>`.
    //!
    //! No frame is drawn outside a gpuq slot. Pipelines compile on the CPU with
    //! all cameras inactive; single warmup frames, each in its own shared slot,
    //! queue the pipelines they need. Then one slot (exclusive when timing)
    //! holds the measured frames and the screenshot.
    use bevy::{
        camera::RenderTarget,
        prelude::*,
        render::{
            render_resource::{PipelineCache, PollType, TextureFormat},
            renderer::RenderDevice,
            view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
            Render, RenderApp, RenderSystems,
        },
        time::TimeUpdateStrategy,
    };
    use core::time::Duration;
    use bevy_ssr::{ScreenSpaceReflections, ScreenSpaceReflectionsResolution, SSR_TIMING_ARMED};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    };

    pub fn default_plugins(
        plugins: bevy::app::PluginGroupBuilder,
    ) -> bevy::app::PluginGroupBuilder {
        if std::env::var("SSR_SHOT").is_err() {
            return plugins;
        }
        let timing = std::env::var("SSR_GPU_TIMING").is_ok();
        plugins
            .set(bevy::render::RenderPlugin {
                render_creation: bevy::render::settings::WgpuSettings {
                    features: if timing {
                        bevy::render::settings::WgpuFeatures::TIMESTAMP_QUERY
                    } else {
                        default()
                    },
                    ..default()
                }
                .into(),
                ..default()
            })
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: bevy::window::ExitCondition::DontExit,
                ..default()
            })
            .disable::<bevy::winit::WinitPlugin>()
            // Render each frame within its own update, so that the harness
            // controls exactly which frames are drawn inside a gpuq slot.
            .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>()
            .add(bevy::app::ScheduleRunnerPlugin::run_loop(Duration::ZERO))
    }

    fn env_u32(name: &str, default: u32) -> u32 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    /// Set by the render world when no pipelines are waiting to compile.
    #[derive(Resource, Clone)]
    struct PipelinesReady(Arc<AtomicBool>);

    #[derive(Resource)]
    struct Targets {
        big: Handle<Image>,
    }

    /// The gpuq slot, shared with the render world, which releases it once
    /// the frame's GPU work has finished.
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
            let granted = gpuq::client::Slot::acquire_with(&options).expect("gpuq slot");
            *self.slot.lock().unwrap() = Some(granted);
        }
        fn remaining(&self) -> Duration {
            self.slot
                .lock()
                .unwrap()
                .as_ref()
                .map_or(Duration::ZERO, |s| s.remaining())
        }
    }

    #[derive(Resource, Clone, Default)]
    struct ShotSaved(Arc<AtomicBool>);

    #[derive(Default, PartialEq)]
    enum Phase {
        /// No frames are drawn; pipelines compile on the CPU.
        #[default]
        Compile,
        /// One frame is drawn inside a gpuq slot, to queue more pipelines.
        Step,
        /// No frames are drawn; waits for a frame count that's the same in
        /// every run, modulo the noise period.
        Align,
        Measure,
        Stopping,
    }

    #[derive(Default)]
    struct State {
        phase: Phase,
        frame: u32,
        steps: u32,
        clean_steps: u32,
        measure_frame: u32,
        shot_taken: bool,
    }

    pub fn plugin(app: &mut App) {
        let Ok(shot) = std::env::var("SSR_SHOT") else {
            return;
        };
        let timing = std::env::var("SSR_GPU_TIMING").is_ok();
        let label = format!(
            "ssr {}",
            std::path::Path::new(&shot)
                .file_stem()
                .unwrap()
                .to_string_lossy()
        );

        // Time stands still until the measured frames, which each advance it
        // by the same amount, so a given frame shows the same scene every run.
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
        let ready = PipelinesReady(Arc::new(AtomicBool::new(false)));
        let gpu_slot = GpuSlot::default();
        app.insert_resource(ready.clone())
            .insert_resource(gpu_slot.clone())
            .init_resource::<ShotSaved>();
        app.sub_app_mut(RenderApp)
            .insert_resource(ready)
            .insert_resource(gpu_slot)
            .add_systems(
                Render,
                (|cache: Res<PipelineCache>,
                  ready: Res<PipelinesReady>,
                  gpu_slot: Res<GpuSlot>,
                  device: Res<RenderDevice>| {
                    ready.0.store(
                        cache.waiting_pipelines().next().is_none(),
                        Ordering::Relaxed,
                    );
                    if gpu_slot.release_after_render.swap(false, Ordering::Relaxed) {
                        // Wait for this frame's GPU work, then let go.
                        let _ = device.poll(PollType::wait_indefinitely());
                        if let Some(granted) = gpu_slot.slot.lock().unwrap().take() {
                            let held = granted.release().expect("gpuq release");
                            debug!("SSR harness: held the GPU for {:.2} s", held.as_secs_f64());
                        }
                    }
                })
                .in_set(RenderSystems::PostCleanup),
            );
        SSR_TIMING_ARMED.store(false, Ordering::Relaxed);

        app.add_systems(
            PostStartup,
            |mut commands: Commands,
             mut images: ResMut<Assets<Image>>,
             mut cameras: Query<(Entity, &mut Camera, Has<Camera3d>)>| {
                let format = TextureFormat::Rgba8UnormSrgb;
                let big = images.add(Image::new_target_texture(2560, 1440, format, None));
                for (entity, mut camera, is_3d) in &mut cameras {
                    // Nothing is drawn outside a gpuq slot.
                    camera.is_active = false;
                    if is_3d {
                        commands
                            .entity(entity)
                            .insert(RenderTarget::Image(big.clone().into()));
                    }
                }
                commands.insert_resource(Targets { big });
            },
        );

        let linear = std::env::var("SSR_LINEAR").is_ok();
        let resolution = match std::env::var("SSR_RES").as_deref() {
            Ok("half") => ScreenSpaceReflectionsResolution::Half,
            Ok("quarter") => ScreenSpaceReflectionsResolution::Quarter,
            Ok("full") => ScreenSpaceReflectionsResolution::Full,
            _ => default(),
        };
        let model = std::env::var("SSR_MODEL").unwrap_or_default();
        let shot_frame = env_u32("SSR_SHOT_FRAME", 120);
        // Frames to capture from `shot_frame` on, as `<shot>-NNN.png` when
        // more than one.
        let seq = env_u32("SSR_SEQ", 1);
        let measure_frames = env_u32("SSR_FRAMES", 300);
        app.add_systems(
            Update,
            move |mut state: Local<State>,
                  mut commands: Commands,
                  mut ssr: Query<&mut ScreenSpaceReflections>,
                  mut visibility: Query<(
                &mut Visibility,
                Option<&super::CubeModel>,
                Option<&super::CapsulesParent>,
            )>,
                  mut cameras: Query<&mut Camera>,
                  model_queries: super::ModelQueries,
                  mut base_materials: (
                Query<&MeshMaterial3d<StandardMaterial>, With<super::MetallicBaseModel>>,
                ResMut<Assets<StandardMaterial>>,
            ),
                  mut camera_3d: Query<(Entity, &mut Transform), With<Camera3d>>,
                  mut exit: MessageWriter<AppExit>,
                  mut time_strategy: ResMut<TimeUpdateStrategy>,
                  frame_count: Res<bevy::diagnostic::FrameCount>,
                  ready: Res<PipelinesReady>,
                  gpu_slot: Res<GpuSlot>,
                  saved: Res<ShotSaved>,
                  targets: Option<Res<Targets>>| {
                state.frame += 1;
                if state.frame == 2 {
                    // Other viewpoints: a steep look down, and a wide, low shot
                    // with long rays and more sky.
                    let view = match std::env::var("SSR_VIEW").as_deref() {
                        Ok("steep") => Some((vec3(-1.0, 5.0, 2.5), Vec3::ZERO)),
                        Ok("wide") => Some((vec3(-3.0, 1.5, 10.0), vec3(0.0, 0.5, 0.0))),
                        Ok("mixed") => Some((vec3(2.2, 1.3, 3.0), vec3(0.0, 0.35, 0.0))),
                        // `ex,ey,ez,lx,ly,lz`: from the eye, looking at.
                        Ok(v) => {
                            let n: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                            (n.len() == 6).then(|| (vec3(n[0], n[1], n[2]), vec3(n[3], n[4], n[5])))
                        }
                        _ => None,
                    };
                    let no_taa = std::env::var("SSR_NO_TAA").is_ok();
                    for (entity, mut transform) in &mut camera_3d {
                        if no_taa {
                            commands
                                .entity(entity)
                                .remove::<bevy::anti_alias::taa::TemporalAntiAliasing>();
                        }
                        // Plain sRGB output, to compare with other renderers.
                        if std::env::var("SSR_TONEMAP_NONE").is_ok() {
                            commands
                                .entity(entity)
                                .insert(bevy::core_pipeline::tonemapping::Tonemapping::None);
                        }
                        if let Some((from, to)) = view {
                            *transform = Transform::from_translation(from).looking_at(to, Vec3::Y);
                        }
                    }
                    for mut ssr in &mut ssr {
                        ssr.use_depth_pyramid = !linear;
                        if let Some(n) = std::env::var("SSR_BISECT").ok().and_then(|v| v.parse().ok()) {
                            ssr.bisection_steps = n;
                        }
                        if let Some(n) = std::env::var("SSR_LINEAR_STEPS").ok().and_then(|v| v.parse().ok()) {
                            ssr.linear_steps = n;
                        }
                        ssr.resolution = resolution;
                        // The car is big and sits low, so rays from the
                        // floor beside it pass far behind its body.
                        if super::car_mode() {
                            ssr.thickness = 1.0;
                        }
                        if let Some(t) = std::env::var("SSR_THICKNESS").ok().and_then(|v| v.parse().ok()) {
                            ssr.thickness = t;
                        }
                        if std::env::var("SSR_MODE").as_deref() == Ok("stochastic") {
                            ssr.mode = bevy_ssr::ScreenSpaceReflectionsMode::Stochastic;
                        }
                        // `SSR_OFF` disables SSR on every roughness;
                        // `SSR_DEFAULT_RANGES` uses the component's default
                        // roughness ranges instead of the example's.
                        if std::env::var("SSR_OFF").is_ok() {
                            ssr.min_perceptual_roughness = 2.0..2.0;
                            ssr.max_perceptual_roughness = 2.0..2.0;
                        }
                        if std::env::var("SSR_DEFAULT_RANGES").is_ok() {
                            let d = ScreenSpaceReflections::default();
                            ssr.min_perceptual_roughness = d.min_perceptual_roughness;
                            ssr.max_perceptual_roughness = d.max_perceptual_roughness;
                        }
                    }
                    let base = std::env::var("SSR_BASE").unwrap_or_default();
                    // Override the metallic base's roughness, e.g. to make it a
                    // flat mirror.
                    if let Some(roughness) = std::env::var("SSR_BASE_ROUGHNESS").ok().and_then(|v| v.parse().ok()) {
                        let (handles, materials) = &mut base_materials;
                        for handle in handles.iter() {
                            if let Some(mut material) = materials.get_mut(&handle.0) {
                                material.perceptual_roughness = roughness;
                            }
                        }
                    }
                    let mq = &model_queries;
                    let shown = [
                        (mq.cube_models.iter().collect::<Vec<_>>(), model.is_empty() || model == "cube"),
                        (mq.flight_helmet_models.iter().collect(), model == "helmet"),
                        (mq.mixed_models.iter().collect(), model == "mixed"),
                        (mq.capsule_models.iter().collect(), model == "capsules"),
                        (mq.water_models.iter().collect(), base.is_empty() || base == "water"),
                        (mq.metallic_base_models.iter().collect(), base == "metallic"),
                        (mq.non_metallic_base_models.iter().collect(), base == "red"),
                    ];
                    for (entities, show) in shown {
                        for entity in entities {
                            if let Ok((mut vis, _, _)) = visibility.get_mut(entity) {
                                *vis = if show { Visibility::Visible } else { Visibility::Hidden };
                            }
                        }
                    }
                }
                let Some(targets) = targets else { return };
                let mut set_active = |active: bool| {
                    for mut camera in &mut cameras {
                        camera.is_active = active;
                    }
                };

                match state.phase {
                    Phase::Compile => {
                        std::thread::sleep(Duration::from_millis(50));
                        // Let assets load before the first step.
                        if state.frame < 40
                            || !ready.0.load(Ordering::Relaxed)
                            || (super::car_mode()
                                && !super::studio::CAR_READY.load(Ordering::Relaxed))
                        {
                            return;
                        }
                        // The last step queued no new pipelines: warm.
                        if state.clean_steps >= 2 && state.steps >= 3 {
                            state.phase = Phase::Align;
                            return;
                        }
                        // Draw one frame in a slot. The render world releases
                        // the slot once it's done.
                        gpu_slot.acquire(&format!("{label} warmup"), false);
                        gpu_slot.release_after_render.store(true, Ordering::Relaxed);
                        set_active(true);
                        state.steps += 1;
                        state.phase = Phase::Step;
                    }
                    Phase::Step => {
                        set_active(false);
                        if ready.0.load(Ordering::Relaxed) {
                            state.clean_steps += 1;
                        } else {
                            state.clean_steps = 0;
                        }
                        state.phase = Phase::Compile;
                    }
                    Phase::Align => {
                        if frame_count.0 % 64 != 0 {
                            return;
                        }
                        gpu_slot.acquire(&label, timing);
                        set_active(true);
                        *time_strategy = TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(1.0 / 60.0));
                        state.phase = Phase::Measure;
                    }
                    Phase::Measure => {
                        state.measure_frame += 1;
                        let m = state.measure_frame;
                        let remaining = gpu_slot.remaining();
                        // Skip the first frames, whose stamps may predate the slot.
                        if m == 20 {
                            SSR_TIMING_ARMED.store(true, Ordering::Relaxed);
                        }
                        let out_of_time = remaining < Duration::from_secs(4);
                        if seq > 1 && m >= shot_frame && m < shot_frame + seq {
                            let index = m - shot_frame;
                            let path = shot.replace(".png", &format!("-{index:03}.png"));
                            let mut entity = commands.spawn(Screenshot::image(targets.big.clone()));
                            entity.observe(save_to_disk(path));
                            if index + 1 == seq {
                                let saved = saved.0.clone();
                                entity.observe(move |_: On<ScreenshotCaptured>| {
                                    saved.store(true, Ordering::Relaxed);
                                });
                                state.shot_taken = true;
                            }
                        }
                        if seq == 1 && !state.shot_taken && (m >= shot_frame || out_of_time) {
                            if m < shot_frame {
                                warn!("SSR harness: screenshot at frame {m}, not {shot_frame}, to fit the slot");
                            }
                            state.shot_taken = true;
                            let saved = saved.0.clone();
                            commands
                                .spawn(Screenshot::image(targets.big.clone()))
                                .observe(save_to_disk(shot.clone()))
                                .observe(move |_: On<ScreenshotCaptured>| {
                                    saved.store(true, Ordering::Relaxed);
                                });
                        }
                        let done = m >= measure_frames || remaining < Duration::from_secs(2);
                        if state.shot_taken && saved.0.load(Ordering::Relaxed) && done {
                            SSR_TIMING_ARMED.store(false, Ordering::Relaxed);
                            info!(
                                "SSR harness: {m} measured frames, {:.1} s of the slot left",
                                remaining.as_secs_f64()
                            );
                            // This frame is the last one drawn; the render
                            // world releases the slot after it.
                            gpu_slot.release_after_render.store(true, Ordering::Relaxed);
                            state.phase = Phase::Stopping;
                        }
                    }
                    Phase::Stopping => {
                        set_active(false);
                        exit.write(AppExit::Success);
                    }
                }
            },
        );
    }
}
// SCRATCH-HARNESS-END

// Set up the scene.
fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut standard_materials: ResMut<Assets<StandardMaterial>>,
    mut water_materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, Water>>>,
    asset_server: Res<AssetServer>,
    app_settings: Res<AppSettings>,
    mut images: ResMut<Assets<Image>>,
) {
    if columns_mode() {
        spawn_columns(&mut commands, &mut meshes, &mut standard_materials);
        spawn_camera(&mut commands, &asset_server, &app_settings);
        commands.insert_resource(GlobalAmbientLight { brightness: 0.0, ..default() });
        commands.queue(|world: &mut World| {
            let mut q = world.query_filtered::<Entity, With<Camera3d>>();
            let e = q.single(world).unwrap();
            let mut camera = world.entity_mut(e);
            camera
                .remove::<(Skybox, EnvironmentMapLight, ScreenSpaceAmbientOcclusion)>()
                .insert((
                    // Exposure 1: an emissive value is the pixel's value.
                    bevy::camera::Exposure { ev100: (1.0f32 / 1.2).log2() },
                    Transform::from_xyz(0.0, 1.25, 6.0)
                        .looking_at(vec3(0.0, 0.0, 0.0), Vec3::Y),
                    Projection::Perspective(PerspectiveProjection {
                        fov: 45f32.to_radians(),
                        ..default()
                    }),
                ));
            // `SSR_COL_ENV=r,g,b`: a uniform environment of that radiance,
            // and a background of it.
            let env: Vec<f32> = std::env::var("SSR_COL_ENV")
                .unwrap_or_default()
                .split(',')
                .filter_map(|v| v.parse().ok())
                .collect();
            let background = if env.len() == 3 {
                LinearRgba::rgb(env[0], env[1], env[2])
            } else {
                LinearRgba::BLACK
            };
            camera.get_mut::<Camera>().unwrap().clear_color =
                ClearColorConfig::Custom(background.into());
            if env.len() == 3 {
                let light = world.resource_scope(|_, mut images: Mut<Assets<Image>>| {
                    EnvironmentMapLight::solid_color(&mut images, background)
                });
                world.entity_mut(e).insert(light);
            }
        });
        spawn_buttons(&mut commands, &app_settings);
        return;
    }
    if car_mode() {
        studio::spawn(&mut commands, &asset_server, &mut meshes, &mut standard_materials);
        spawn_camera(&mut commands, &asset_server, &app_settings);
        let bundle = studio::camera(&mut images);
        commands.queue(move |world: &mut World| {
            let mut q = world.query_filtered::<Entity, With<Camera3d>>();
            let e = q.single(world).unwrap();
            world.entity_mut(e).insert(bundle).remove::<Skybox>();
            let light = world.get::<EnvironmentMapLight>(e).unwrap().clone();
            world.spawn(studio::probe(light));
            if let Some(look) = studio::look() {
                world.entity_mut(e).insert(look);
            }
        });
        spawn_buttons(&mut commands, &app_settings);
        return;
    }
    spawn_cube(
        &mut commands,
        &asset_server,
        &mut meshes,
        &mut standard_materials,
    );
    spawn_flight_helmet(&mut commands, &asset_server);
    spawn_mixed_scene(&mut commands, &asset_server, &mut meshes, &mut standard_materials);
    spawn_capsules(&mut commands, &mut meshes, &mut standard_materials);
    spawn_metallic_base(&mut commands, &mut meshes, &mut standard_materials);
    spawn_non_metallic_base(&mut commands, &mut meshes, &mut standard_materials);
    spawn_water(
        &mut commands,
        &asset_server,
        &mut meshes,
        &mut water_materials,
    );
    spawn_camera(&mut commands, &asset_server, &app_settings);
    spawn_buttons(&mut commands, &app_settings);
}

// Spawns the rotating cube.
fn spawn_cube(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    standard_materials: &mut Assets<StandardMaterial>,
) {
    commands
        .spawn((
            Mesh3d(meshes.add(Cuboid::new(1.0, 1.0, 1.0))),
            MeshMaterial3d(standard_materials.add(StandardMaterial {
                base_color: Color::from(WHITE),
                base_color_texture: Some(asset_server.load("branding/icon.png")),
                // Turned to match the Cycles reference, whose face shows the
                // tip of a wing touching the floor.
                uv_transform: bevy::math::Affine2::from_translation(bevy::math::Vec2::splat(0.5))
                    * bevy::math::Affine2::from_angle(
                        std::env::var("SSR_CUBE_TURN").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(-1.0)
                            * std::f32::consts::FRAC_PI_2,
                    )
                    * bevy::math::Affine2::from_translation(bevy::math::Vec2::splat(-0.5)),
                ..default()
            })),
            Transform::from_xyz(0.0, 0.5, 0.0),
        ))
        .insert(CubeModel);
}

// Spawns the flight helmet.
fn spawn_mixed_scene(
    commands: &mut Commands,
    _asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let mut metal = |color: Color, roughness: f32| {
        materials.add(StandardMaterial {
            base_color: color,
            metallic: 1.0,
            perceptual_roughness: roughness,
            ..default()
        })
    };
    let chrome = metal(Color::srgb(0.95, 0.95, 0.95), 0.03);
    let brass = metal(Color::srgb(0.95, 0.75, 0.4), 0.35);
    let plate = metal(Color::srgb(0.8, 0.82, 0.85), 0.12);

    let mut spawn = |mesh: Mesh, material: &Handle<StandardMaterial>, transform: Transform| {
        commands.spawn((
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(material.clone()),
            transform,
            MixedSceneModel,
            Visibility::Hidden,
        ));
    };
    let along_z = Quat::from_rotation_x(core::f32::consts::FRAC_PI_2);

    // A polished back plate.
    spawn(Cuboid::new(3.2, 1.8, 0.06).into(), &plate, Transform::from_xyz(0.0, 0.9, -0.9));

    // A gear in front of the back plate, with a shaft into it.
    let gears = [
        (vec2(-0.55, 0.62), 0.5, 18, 0.14, &brass, 0.0),
    ];
    for (center, radius, teeth, thickness, material, phase) in gears {
        let z = -0.5;
        let body = Transform::from_xyz(center.x, center.y, z).with_rotation(along_z);
        spawn(Cylinder::new(radius * 0.88, thickness).into(), material, body);
        for tooth in 0..teeth {
            let angle = (tooth as f32 + phase) / teeth as f32 * core::f32::consts::TAU;
            let direction = vec2(angle.cos(), angle.sin());
            let position = center + direction * radius * 0.94;
            spawn(
                Cuboid::new(
                    core::f32::consts::TAU * radius / teeth as f32 * 0.5,
                    radius * 0.2,
                    thickness,
                )
                .into(),
                material,
                Transform::from_xyz(position.x, position.y, z)
                    .with_rotation(Quat::from_rotation_z(angle - core::f32::consts::FRAC_PI_2)),
            );
        }
        spawn(
            Cylinder::new(0.05, 0.9).into(),
            &chrome,
            Transform::from_xyz(center.x, center.y, -0.45).with_rotation(along_z),
        );
    }

    // A mirror sphere and a rough one, close to the rest.
    spawn(Sphere::new(0.22).into(), &chrome, Transform::from_xyz(0.25, 0.22, 0.75));
    spawn(Sphere::new(0.2).into(), &brass, Transform::from_xyz(1.25, 0.2, 0.2));
}

fn spawn_flight_helmet(commands: &mut Commands, asset_server: &AssetServer) {
    commands.spawn((
        WorldAssetRoot(
            asset_server
                .load(GltfAssetLabel::Scene(0).from_asset("models/FlightHelmet/FlightHelmet.gltf")),
        ),
        Transform::from_scale(Vec3::splat(2.5)),
        FlightHelmetModel,
        Visibility::Hidden,
    ));
}

// Spawns the row of capsules.
fn spawn_capsules(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    standard_materials: &mut Assets<StandardMaterial>,
) {
    let capsule_mesh = meshes.add(Capsule3d::new(0.4, 0.5));
    let parent = commands
        .spawn((
            Transform::from_xyz(0.0, 0.5, 0.0),
            Visibility::Hidden,
            CapsulesParent,
        ))
        .id();

    for i in 0..5 {
        let roughness = i as f32 * 0.25;
        let child = commands
            .spawn((
                Mesh3d(capsule_mesh.clone()),
                MeshMaterial3d(standard_materials.add(StandardMaterial {
                    base_color: Color::BLACK,
                    perceptual_roughness: roughness.max(0.08),
                    ..default()
                })),
                Transform::from_xyz(i as f32 * 1.1 - (1.1 * 2.0), 0.5, 0.0),
                CapsuleModel,
            ))
            .id();
        commands.entity(parent).add_child(child);
    }
}

// Spawns the metallic base.
fn spawn_metallic_base(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    standard_materials: &mut Assets<StandardMaterial>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(1.0)))),
        MeshMaterial3d(standard_materials.add(StandardMaterial {
            base_color: Color::from(bevy::color::palettes::css::DARK_GRAY),
            metallic: 1.0,
            perceptual_roughness: 0.3,
            ..default()
        })),
        Transform::from_scale(Vec3::splat(100.0)),
        MetallicBaseModel,
        Visibility::Hidden,
    ));
}

// Spawns the non-metallic base.
fn spawn_non_metallic_base(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    standard_materials: &mut Assets<StandardMaterial>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(1.0)))),
        MeshMaterial3d(standard_materials.add(StandardMaterial {
            base_color: Color::from(bevy::color::palettes::css::RED),
            metallic: 0.0,
            perceptual_roughness: 0.2,
            ..default()
        })),
        Transform::from_scale(Vec3::splat(100.0)),
        RedPlaneBaseModel,
        Visibility::Hidden,
    ));
}

// Spawns the water plane.
fn spawn_water(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    water_materials: &mut Assets<ExtendedMaterial<StandardMaterial, Water>>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(1.0)))),
        MeshMaterial3d(
            water_materials.add(ExtendedMaterial {
                base: StandardMaterial {
                    base_color: BLACK.into(),
                    perceptual_roughness: 0.09,
                    ..default()
                },
                extension: Water {
                    normals: asset_server
                        .load_builder()
                        .with_settings::<ImageLoaderSettings>(|settings| {
                            settings.is_srgb = false;
                            settings.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                                address_mode_u: ImageAddressMode::Repeat,
                                address_mode_v: ImageAddressMode::Repeat,
                                mag_filter: ImageFilterMode::Linear,
                                min_filter: ImageFilterMode::Linear,
                                ..default()
                            });
                        })
                        .load("textures/water_normals.png"),
                    // These water settings are just random values to create some
                    // variety.
                    settings: WaterSettings {
                        octave_vectors: [
                            vec4(0.080, 0.059, 0.073, -0.062),
                            vec4(0.153, 0.138, -0.149, -0.195),
                        ],
                        octave_scales: vec4(1.0, 2.1, 7.9, 14.9) * 5.0,
                        octave_strengths: vec4(0.16, 0.18, 0.093, 0.044),
                    },
                },
            }),
        ),
        Transform::from_scale(Vec3::splat(100.0)),
        WaterModel,
    ));
}

// Spawns the camera.
fn spawn_camera(commands: &mut Commands, asset_server: &AssetServer, app_settings: &AppSettings) {
    // Create the camera. Add an environment map and skybox so the water has
    // something interesting to reflect, other than the cube. Enable deferred
    // rendering by adding depth and deferred prepasses. Turn on FXAA to make
    // the scene look a little nicer. Finally, add screen space reflections.
    commands.spawn((
        Camera3d::default(),
        Transform::from_translation(vec3(-1.25, 2.25, 4.5)).looking_at(Vec3::ZERO, Vec3::Y),
        Hdr,
        Msaa::Off,
        TemporalAntiAliasing::default(),
        ScreenSpaceReflections {
            min_perceptual_roughness: app_settings.min_perceptual_roughness.clone(),
            max_perceptual_roughness: app_settings.max_perceptual_roughness.clone(),
            edge_fadeout: app_settings.edge_fadeout.clone(),
            use_depth_pyramid: app_settings.traversal == Traversal::DepthPyramid,
            resolution: *app_settings.resolution,
            mode: *app_settings.mode,
            ..default()
        },
        ScreenSpaceAmbientOcclusion::default(),
        EnvironmentMapLight {
            diffuse_map: asset_server.load("environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2"),
            specular_map: asset_server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2"),
            intensity: 5000.0,
            ..default()
        },
        Skybox {
            image: Some(asset_server.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2")),
            brightness: 5000.0,
            ..default()
        },
    ));
}

fn spawn_buttons(commands: &mut Commands, app_settings: &AppSettings) {
    commands.spawn_scene(bsn! {
        @main_ui_node_scene()
        Children[
            @feathers_option_buttons(
                "SSR",
                &[
                    (SsrOn(true), "On"),
                    (SsrOn(false), "Off"),
                ],
                0,
            )
            --
            @feathers_option_buttons(
                "Traversal",
                &[
                    (Traversal::DepthPyramid, "Depth Pyramid"),
                    (Traversal::Linear, "Linear"),
                ],
                0,
            )
            --
            @feathers_option_buttons(
                "Resolution",
                &[
                    (Resolution(ScreenSpaceReflectionsResolution::Full), "Full"),
                    (Resolution(ScreenSpaceReflectionsResolution::Half), "Half"),
                    (Resolution(ScreenSpaceReflectionsResolution::Quarter), "Quarter"),
                ],
                1,
            )
            --
            @feathers_option_buttons(
                "Rough Reflections",
                &[
                    (Mode(ScreenSpaceReflectionsMode::Approximate), "Approximate"),
                    (Mode(ScreenSpaceReflectionsMode::Stochastic), "Stochastic"),
                ],
                0,
            )
            --
            @feathers_option_buttons(
                "Model",
                &[
                    (DisplayedModel::Cube, "Cube"),
                    (
                        DisplayedModel::FlightHelmet,
                        "Flight Helmet",
                    ),
                    (DisplayedModel::Capsules, "Capsules"),
                ],
                0,
            )
            --
            @feathers_option_buttons(
                "Base",
                &[
                    (DisplayedBase::Water, "Water"),
                    (DisplayedBase::Metallic, "Metallic"),
                    (DisplayedBase::RedPlane, "Red Plane"),
                ],
                0,
            )
            --
            @range_row(
                "Min Roughness",
                app_settings.min_perceptual_roughness.start,
                app_settings.min_perceptual_roughness.end,
                AppNumberInput::MinRoughnessStart,
                AppNumberInput::MinRoughnessEnd,
            )
            --
            @range_row(
                "Max Roughness",
                app_settings.max_perceptual_roughness.start,
                app_settings.max_perceptual_roughness.end,
                AppNumberInput::MaxRoughnessStart,
                AppNumberInput::MaxRoughnessEnd,
            )
            --
            @range_row(
                "Edge Fadeout",
                app_settings.edge_fadeout.start,
                app_settings.edge_fadeout.end,
                AppNumberInput::EdgeFadeoutStart,
                AppNumberInput::EdgeFadeoutEnd,
            )
        ]
    });
}

fn range_row(
    title: &str,
    start_value: f32,
    end_value: f32,
    start_number_input: AppNumberInput,
    end_number_input: AppNumberInput,
) -> impl Scene {
    bsn! {
        Node {
            align_items: AlignItems::Center,
        }
        Children[
            Node {
                width: px(150),
            }
            Children[
                @label(title.to_string())
            ]
            --
            @range_controls(
                start_value,
                start_number_input
            )
            --
            Node {
                margin: UiRect::horizontal(px(10)),
            }
            Children [
                @label_small("to".to_string())
            ]
            --
            @range_controls(end_value, end_number_input)
        ]
    }
}

fn range_controls(value: f32, app_number_input: AppNumberInput) -> impl Scene {
    bsn! {
        @FeathersNumberInput
        NumericValue::F32(value)
        app_number_input
        NumberInputPrecision(3)
        HardLimit::f32(0.0..=1.0)
        Node {
            align_items: AlignItems::Center,
        }
        on(handle_value_change_number_input)
    }
}

fn rotate_model(
    mut query: Query<&mut Transform, Or<(With<CubeModel>, With<FlightHelmetModel>)>>,
    time: Res<Time>,
) {
    for mut transform in query.iter_mut() {
        // Models rotate on the Y axis.
        let angle = if std::env::var("SSR_STILL").is_ok() {
            0.0
        } else {
            time.elapsed_secs()
        };
        transform.rotation = Quat::from_rotation_y(angle);
    }
}

// Processes input related to camera movement.
fn move_camera(
    keyboard_input: Res<ButtonInput<KeyCode>>,
    mut mouse_wheel_reader: MessageReader<MouseWheel>,
    mut cameras: Query<&mut Transform, With<Camera>>,
) {
    let (mut distance_delta, mut theta_delta) = (0.0, 0.0);

    // Handle keyboard events.
    if keyboard_input.pressed(KeyCode::KeyW) {
        distance_delta -= CAMERA_KEYBOARD_ZOOM_SPEED;
    }
    if keyboard_input.pressed(KeyCode::KeyS) {
        distance_delta += CAMERA_KEYBOARD_ZOOM_SPEED;
    }
    if keyboard_input.pressed(KeyCode::KeyA) {
        theta_delta += CAMERA_KEYBOARD_ORBIT_SPEED;
    }
    if keyboard_input.pressed(KeyCode::KeyD) {
        theta_delta -= CAMERA_KEYBOARD_ORBIT_SPEED;
    }

    // Handle mouse events.
    for mouse_wheel in mouse_wheel_reader.read() {
        distance_delta -= mouse_wheel.y * CAMERA_MOUSE_WHEEL_ZOOM_SPEED;
    }

    // Update transforms.
    for mut camera_transform in cameras.iter_mut() {
        let local_z = camera_transform.local_z().as_vec3().normalize_or_zero();
        if distance_delta != 0.0 {
            camera_transform.translation = (camera_transform.translation.length() + distance_delta)
                .clamp(CAMERA_ZOOM_RANGE.start, CAMERA_ZOOM_RANGE.end)
                * local_z;
        }
        if theta_delta != 0.0 {
            camera_transform
                .translate_around(Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, theta_delta));
            camera_transform.look_at(Vec3::ZERO, Vec3::Y);
        }
    }
}

/// Handles changes to the `SsrOn` radio group.
fn handle_value_change_ssr_on(
    event: On<ValueChange<Entity>>,
    new_value_query: Query<&radio::RadioButtonOptionValue<SsrOn>>,
    commands: Commands,
    mut app_settings: ResMut<AppSettings>,
    cameras: Query<Entity, With<Camera>>,
) {
    let Ok(radio::RadioButtonOptionValue(ssr_on)) = new_value_query.get(event.value) else {
        return;
    };
    app_settings.ssr_on = *ssr_on;

    update_views(commands, app_settings, cameras);
}

/// Handles changes to the `Traversal` radio group.
fn handle_value_change_traversal(
    event: On<ValueChange<Entity>>,
    new_value_query: Query<&radio::RadioButtonOptionValue<Traversal>>,
    commands: Commands,
    mut app_settings: ResMut<AppSettings>,
    cameras: Query<Entity, With<Camera>>,
) {
    let Ok(radio::RadioButtonOptionValue(traversal)) = new_value_query.get(event.value) else {
        return;
    };
    app_settings.traversal = *traversal;

    update_views(commands, app_settings, cameras);
}

/// Handles changes to the `Resolution` radio group.
fn handle_value_change_resolution(
    event: On<ValueChange<Entity>>,
    new_value_query: Query<&radio::RadioButtonOptionValue<Resolution>>,
    commands: Commands,
    mut app_settings: ResMut<AppSettings>,
    cameras: Query<Entity, With<Camera>>,
) {
    let Ok(radio::RadioButtonOptionValue(resolution)) = new_value_query.get(event.value) else {
        return;
    };
    app_settings.resolution = *resolution;

    update_views(commands, app_settings, cameras);
}

/// Handles changes to the `Mode` radio group.
fn handle_value_change_mode(
    event: On<ValueChange<Entity>>,
    new_value_query: Query<&radio::RadioButtonOptionValue<Mode>>,
    commands: Commands,
    mut app_settings: ResMut<AppSettings>,
    cameras: Query<Entity, With<Camera>>,
) {
    let Ok(radio::RadioButtonOptionValue(mode)) = new_value_query.get(event.value) else {
        return;
    };
    app_settings.mode = *mode;

    update_views(commands, app_settings, cameras);
}

/// Update the camera views, particularly after `SsrOn` or any of the number inputs change
fn update_views(
    mut commands: Commands,
    app_settings: ResMut<AppSettings>,
    mut cameras: Query<Entity, With<Camera>>,
) {
    for camera in cameras.iter_mut() {
        if app_settings.ssr_on.0 {
            commands.entity(camera).insert(ScreenSpaceReflections {
                min_perceptual_roughness: app_settings.min_perceptual_roughness.clone(),
                max_perceptual_roughness: app_settings.max_perceptual_roughness.clone(),
                edge_fadeout: app_settings.edge_fadeout.clone(),
                use_depth_pyramid: app_settings.traversal == Traversal::DepthPyramid,
                resolution: *app_settings.resolution,
                mode: *app_settings.mode,
                ..default()
            });
        } else {
            commands.entity(camera).remove::<ScreenSpaceReflections>();
        }
    }
}

/// Handles changes to the `DisplayedModel` radio group.
fn handle_value_change_displayed_model(
    event: On<ValueChange<Entity>>,
    new_value_query: Query<&radio::RadioButtonOptionValue<DisplayedModel>>,
    mut app_settings: ResMut<AppSettings>,
    model_queries: ModelQueries,
    mut visibilities: Query<&mut Visibility>,
) {
    let Ok(radio::RadioButtonOptionValue(displayed_model)) = new_value_query.get(event.value)
    else {
        return;
    };
    app_settings.displayed_model = *displayed_model;

    for entity in model_queries.cube_models.iter() {
        if let Ok(mut visibility) = visibilities.get_mut(entity) {
            *visibility = if app_settings.displayed_model == DisplayedModel::Cube {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
    for entity in model_queries.flight_helmet_models.iter() {
        if let Ok(mut visibility) = visibilities.get_mut(entity) {
            *visibility = if app_settings.displayed_model == DisplayedModel::FlightHelmet {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
    for entity in model_queries.capsule_models.iter() {
        if let Ok(mut visibility) = visibilities.get_mut(entity) {
            *visibility = if app_settings.displayed_model == DisplayedModel::Capsules {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
}

/// Handles changes to the `DisplayedBase` radio group.
fn handle_value_change_displayed_base(
    event: On<ValueChange<Entity>>,
    new_value_query: Query<&radio::RadioButtonOptionValue<DisplayedBase>>,
    mut app_settings: ResMut<AppSettings>,
    model_queries: ModelQueries,
    mut visibilities: Query<&mut Visibility>,
) {
    let Ok(radio::RadioButtonOptionValue(displayed_base)) = new_value_query.get(event.value) else {
        return;
    };
    app_settings.displayed_base = *displayed_base;

    for entity in model_queries.metallic_base_models.iter() {
        if let Ok(mut visibility) = visibilities.get_mut(entity) {
            *visibility = if app_settings.displayed_base == DisplayedBase::Metallic {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
    for entity in model_queries.non_metallic_base_models.iter() {
        if let Ok(mut visibility) = visibilities.get_mut(entity) {
            *visibility = if app_settings.displayed_base == DisplayedBase::RedPlane {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
    for entity in model_queries.water_models.iter() {
        if let Ok(mut visibility) = visibilities.get_mut(entity) {
            *visibility = if app_settings.displayed_base == DisplayedBase::Water {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
}

/// Observer that handles changes to number inputs and updates state and the app accordingly.
fn handle_value_change_number_input(
    value_change: On<ValueChange<f32>>,
    mut commands: Commands,
    number_input_q: Query<&AppNumberInput, With<FeathersNumberInput>>,
    mut app_settings: ResMut<AppSettings>,
    cameras: Query<Entity, With<Camera>>,
) {
    if let Ok(app_number_input) = number_input_q.get(value_change.source) {
        match app_number_input {
            AppNumberInput::MinRoughnessStart => {
                app_settings.min_perceptual_roughness.start = value_change.value;
            }
            AppNumberInput::MinRoughnessEnd => {
                app_settings.min_perceptual_roughness.end = value_change.value;
            }
            AppNumberInput::MaxRoughnessStart => {
                app_settings.max_perceptual_roughness.start = value_change.value;
            }
            AppNumberInput::MaxRoughnessEnd => {
                app_settings.max_perceptual_roughness.end = value_change.value;
            }
            AppNumberInput::EdgeFadeoutStart => {
                app_settings.edge_fadeout.start = value_change.value;
            }
            AppNumberInput::EdgeFadeoutEnd => {
                app_settings.edge_fadeout.end = value_change.value;
            }
        }

        commands
            .entity(value_change.source)
            .insert(NumericValue::F32(value_change.value));

        update_views(commands, app_settings, cameras);
    }
}

impl MaterialExtension for Water {
    fn deferred_fragment_shader() -> ShaderRef {
        SHADER_ASSET_PATH.into()
    }
}
