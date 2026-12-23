//! Screen-space reflections for Bevy, implemented via raymarching.

use core::ops::Range;

mod gpu_timing; // TEMP-SSR-TIMING
pub use gpu_timing::SSR_TIMING_ARMED; // TEMP-SSR-TIMING

use bevy::{
    app::{App, Plugin},
    asset::{AssetServer, Assets, Handle, embedded_asset, load_embedded_asset},
    core_pipeline::{
        FullscreenShader,
        core_3d::{
            DEPTH_PREPASS_TEXTURE_SUPPORTED, main_opaque_pass_3d, main_transparent_pass_3d,
            prepare_prepass_textures,
        },
        prepass::{DeferredPrepass, DepthPrepass, ViewPrepassTextures},
        schedule::{Core3d, Core3dSystems},
    },
    ecs::{
        component::Component,
        entity::Entity,
        query::{Has, QueryItem, With},
        reflect::ReflectComponent,
        resource::Resource,
        schedule::IntoScheduleConfigs as _,
        system::{Commands, Query, Res, ResMut, lifetimeless::Read},
    },
    image::Image,
    log::{info, once},
    pbr::{
        AreaLightLuts, Bluenoise, DfgLut, MeshPipeline, MeshPipelineSystems,
        MeshPipelineViewLayoutKey, MeshPipelineViewLayouts, MeshViewBindGroup, ViewKeyCache,
        main_transmissive_pass_3d,
    },
    prelude::{Deref, DerefMut, default},
    reflect::{Reflect, std_traits::ReflectDefault},
    render::{
        GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
        diagnostic::RecordDiagnostics,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        render_asset::RenderAssets,
        render_resource::{
            AddressMode, BindGroup, BindGroupEntries, BindGroupLayoutDescriptor,
            BindGroupLayoutEntries, CachedComputePipelineId, CachedRenderPipelineId,
            ColorTargetState, ColorWrites, ComputePassDescriptor, ComputePipeline,
            ComputePipelineDescriptor, DynamicUniformBuffer, Extent3d, FilterMode, FragmentState,
            MipmapFilterMode, Operations, PipelineCache, RenderPassColorAttachment,
            RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, Sampler,
            SamplerBindingType, SamplerDescriptor, ShaderStages, ShaderType,
            SpecializedRenderPipeline, SpecializedRenderPipelines, StorageTextureAccess,
            TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
            TextureView, TextureViewDescriptor, TextureViewDimension, binding_types,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        sync_component::SyncComponent,
        texture::{CachedTexture, FallbackImage, GpuImage, TextureCache},
        view::{ExtractedView, ViewTarget},
    },
    shader::{Shader, load_shader_library},
};

/// Enables screen-space reflections for a camera.
///
/// Screen-space reflections are currently only supported with deferred rendering.
pub struct ScreenSpaceReflectionsPlugin;

/// Add this component to a camera to enable *screen-space reflections* (SSR).
///
/// Screen-space reflections currently require deferred rendering in order to
/// appear. Therefore, they also need the [`DepthPrepass`] and [`DeferredPrepass`]
/// components, which are inserted automatically,
/// but deferred rendering itself is not automatically enabled.
///
/// Enable the `bluenoise_texture` feature to improve the quality of noise on rough reflections.
///
/// As with all screen-space techniques, SSR can only reflect objects on screen.
/// When objects leave the camera, they will disappear from reflections.
/// An alternative that doesn't suffer from this problem is the combination of
/// a [`LightProbe`](bevy::light::LightProbe) and [`EnvironmentMapLight`](bevy::light::EnvironmentMapLight).
/// The advantage of SSR is that it can reflect all objects, not just static ones.
///
/// SSR is an approximation technique and produces artifacts in some situations.
/// Hand-tuning the settings in this component will likely be useful.
///
/// Screen-space reflections are presently unsupported on WebGL 2 because of a
/// bug whereby Naga doesn't generate correct GLSL when sampling depth buffers,
/// which is required for screen-space raymarching.
#[derive(Clone, Component, Reflect)]
#[reflect(Component, Default, Clone)]
#[require(DepthPrepass, DeferredPrepass)]
#[doc(alias = "Ssr")]
pub struct ScreenSpaceReflections {
    /// The perceptual roughness range over which SSR begins to fade in.
    ///
    /// The first value is the roughness at which SSR begins to appear; the
    /// second value is the roughness at which SSR is fully active.
    pub min_perceptual_roughness: Range<f32>,

    /// The perceptual roughness range over which SSR begins to fade out.
    ///
    /// The first value is the roughness at which SSR begins to fade out; the
    /// second value is the roughness at which SSR is no longer active.
    ///
    /// In [`ScreenSpaceReflectionsMode::Stochastic`], reflections on surfaces
    /// rougher than 0.1 are traced in random directions and are noisy, so they
    /// rely on temporal antialiasing to average out. Without it, keep this below 0.1: smoother surfaces are
    /// traced as perfect mirrors, which are free of noise.
    pub max_perceptual_roughness: Range<f32>,

    /// When marching the depth buffer, we only have 2.5D information and don't
    /// know how thick surfaces are. We shall assume that the depth buffer
    /// fragments are cuboids with a constant thickness defined by this
    /// parameter, in meters.
    ///
    /// Too thin, and rays slip behind large objects that rest on a surface,
    /// such as under a car, and reflect the environment there instead of the
    /// object. Too thick, and rays that pass behind small objects hit them,
    /// which smears their reflections out behind them.
    pub thickness: f32,

    /// The number of steps to be taken at regular intervals to find an initial
    /// intersection. Must not be zero.
    ///
    /// Higher values result in higher-quality reflections, because the
    /// raymarching shader is less likely to miss objects. However, they take
    /// more GPU time.
    pub linear_steps: u32,

    /// Exponent to be applied in the linear part of the march.
    ///
    /// A value of 1.0 will result in equidistant steps, and higher values will
    /// compress the earlier steps, and expand the later ones. This might be
    /// desirable in order to get more detail close to objects.
    ///
    /// For optimal performance, this should be a small unsigned integer, such
    /// as 1 or 2.
    pub linear_march_exponent: f32,

    /// The range over which SSR begins to fade out at the edges of the screen,
    /// in terms of a percentage of the screen dimensions.
    ///
    /// The first value is the percentage from the edge at which SSR is no
    /// longer active; the second value is the percentage at which SSR is fully
    /// active.
    pub edge_fadeout: Range<f32>,

    /// Number of steps in a bisection (binary search) to perform once the
    /// linear search has found an intersection. Helps narrow down the hit,
    /// increasing the chance of the secant method finding an accurate hit
    /// point.
    pub bisection_steps: u32,

    /// Approximate the root position using the secant method—by solving for
    /// line-line intersection between the ray approach rate and the surface
    /// gradient.
    pub use_secant: bool,

    /// Skip empty space along each ray with a hierarchical depth buffer
    /// (Hi-Z) before the linear march.
    ///
    /// When enabled, a pyramid of the nearest depth in each block of pixels is
    /// built every frame. Each ray skips the blocks it passes in front of, up
    /// to the first pixel it may pass behind, and the linear march covers only
    /// the rest of the ray. Rays that pass in front of everything miss without
    /// marching.
    ///
    /// This makes reflections more accurate rather than cheaper. With
    /// [`Self::linear_steps`] alone, a long ray samples the depth buffer far
    /// apart, and can step over thin objects and edges, losing their
    /// reflections. The pyramid finds where a ray may pass behind something,
    /// however thin, so that the linear march samples there. It costs about
    /// as much as the linear march alone, as building the pyramid and
    /// stepping through it offsets the steps it saves.
    pub use_depth_pyramid: bool,

    /// The resolution at which reflection rays are traced.
    ///
    /// At reduced resolutions, one ray is traced per block of pixels, and the
    /// result is upsampled to full resolution with a depth-aware filter. This
    /// greatly reduces the cost of tracing, at the expense of detail in the
    /// reflections.
    pub resolution: ScreenSpaceReflectionsResolution,

    /// How reflections on rough surfaces are found.
    pub mode: ScreenSpaceReflectionsMode,
}

/// How [`ScreenSpaceReflections`] finds reflections on rough surfaces.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug, Reflect)]
#[reflect(Default, Clone, PartialEq, Hash, Debug)]
pub enum ScreenSpaceReflectionsMode {
    /// Trace the mirror reflection only, and blur it by how rough the surface
    /// is and how far the ray traveled.
    ///
    /// This has no noise, and costs about the same however rough the surfaces
    /// are, but it's an approximation: it can't find objects that lie off the
    /// mirror reflection, and it can blur together the reflections of
    /// neighboring objects.
    #[default]
    Approximate,
    /// Trace rays in random directions, in proportion to how likely the surface
    /// is to reflect light from each.
    ///
    /// This finds everything a rough surface reflects, but it's noisy, and
    /// relies on temporal antialiasing to smooth the noise out.
    Stochastic,
}

/// The resolution at which [`ScreenSpaceReflections`] traces rays.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, Debug, Reflect)]
#[reflect(Default, Clone, PartialEq, Hash, Debug)]
pub enum ScreenSpaceReflectionsResolution {
    /// Trace one ray per pixel.
    Full,
    /// Trace one ray per 2×2 block of pixels.
    ///
    /// In [`ScreenSpaceReflectionsMode::Stochastic`], this costs about as much
    /// as [`Self::Quarter`], with much less noise on rough surfaces.
    #[default]
    Half,
    /// Trace one ray per 4×4 block of pixels.
    ///
    /// In [`ScreenSpaceReflectionsMode::Approximate`], this is the fastest. The
    /// edges of reflections are blockier than with [`Self::Half`], and what's
    /// thinner than a block can go missing from them.
    Quarter,
}

impl ScreenSpaceReflectionsResolution {
    /// The width and height, in pixels, of the block that each ray covers.
    pub fn scale(self) -> u32 {
        match self {
            Self::Full => 1,
            Self::Half => 2,
            Self::Quarter => 4,
        }
    }
}

/// A version of [`ScreenSpaceReflections`] for upload to the GPU.
///
/// For more information on these fields, see the corresponding documentation in
/// [`ScreenSpaceReflections`].
#[derive(Clone, Copy, Component, ShaderType)]
pub struct ScreenSpaceReflectionsUniform {
    min_perceptual_roughness: f32,
    min_perceptual_roughness_fully_active: f32,
    max_perceptual_roughness_starts_to_fade: f32,
    max_perceptual_roughness: f32,
    edge_fadeout_fully_active: f32,
    edge_fadeout_no_longer_active: f32,
    thickness: f32,
    linear_steps: u32,
    linear_march_exponent: f32,
    bisection_steps: u32,
    /// A boolean converted to a `u32`.
    use_secant: u32,
    /// Zero if the depth pyramid is disabled.
    depth_pyramid_max_steps: u32,
    /// [`ScreenSpaceReflectionsResolution::scale`].
    resolution_scale: u32,
    /// Whether [`ScreenSpaceReflections::mode`] is
    /// [`ScreenSpaceReflectionsMode::Approximate`], converted to a `u32`.
    approximate: u32,
}

/// Identifies which screen space reflections render pipeline a view needs.
///
/// At reduced resolution, this is the pipeline that upsamples and composites
/// the traced reflections; see [`ScreenSpaceReflectionsTracePipelineId`].
#[derive(Component, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsPipelineId(pub CachedRenderPipelineId);

/// Identifies the pipeline that traces reflections at reduced resolution, for
/// views whose [`ScreenSpaceReflections::resolution`] isn't full.
#[derive(Component, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsTracePipelineId(pub CachedRenderPipelineId);

/// The texture that reflections are traced into at reduced resolution, for
/// views whose [`ScreenSpaceReflections::resolution`] isn't full.
#[derive(Component, Deref, DerefMut)]
pub struct ViewScreenSpaceReflectionsTraceTexture(pub CachedTexture);

/// Identifies the pipelines that blur reflections, the widest part at half the
/// trace texture's resolution and then the rest at all of it, for views whose [`ScreenSpaceReflections::mode`] is
/// [`ScreenSpaceReflectionsMode::Approximate`].
#[derive(Component, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsBlurPipelineIds(pub [CachedRenderPipelineId; 2]);

/// The format of [`ViewScreenSpaceReflectionsTraceTexture`], which packs each
/// ray's direction, length, PDF, and origin depth.
const SSR_TRACE_TEXTURE_FORMAT: TextureFormat = TextureFormat::Rgba32Uint;

/// The maximum number of steps each ray takes through the depth pyramid. A ray
/// that runs out is finished by the linear march, so this only limits how much
/// of the ray the pyramid skips.
const DEPTH_PYRAMID_SKIP_STEPS: u32 = 48;

/// Which of Bevy's optional, feature-gated textures the app has, which the
/// shaders imported from Bevy use when they're present.
#[derive(Resource, Clone, Copy)]
struct SsrBevyFeatures {
    bluenoise_texture: bool,
    dfg_lut: bool,
    area_light_luts: bool,
}

/// What a pass of the SSR shader binds. They all number their bindings alike,
/// but each binds only those it reads: devices may allow a shader no more than
/// 16 textures, and Bevy's view bind group takes up 9 or more of those.
#[derive(Clone, Copy)]
enum SsrBindings {
    /// Traces reflections.
    Trace,
    /// Blurs them, in approximate mode.
    Blur,
    /// Composites what the `Blur` passes found.
    CompositeApproximate,
    /// Composites rays traced in random directions by another pass.
    CompositeStochastic,
}

impl SsrBindings {
    const ALL: [Self; 4] = [
        Self::Trace,
        Self::Blur,
        Self::CompositeApproximate,
        Self::CompositeStochastic,
    ];

    /// The bindings of group 2 in `ssr.wesl` that these passes read.
    fn bindings(self) -> &'static [u32] {
        match self {
            Self::Trace => &[0, 1, 2, 3, 4, 5, 9, 14],
            Self::Blur => &[1, 2, 3, 6, 7, 8, 9, 10, 12, 13],
            Self::CompositeApproximate => &[0, 1, 2, 3, 6, 9, 10, 11, 12, 13, 14],
            Self::CompositeStochastic => &[0, 1, 2, 3, 4, 6, 9],
        }
    }
}

/// The pipelines of the passes that only approximate mode has.
struct ApproximatePipelines<'a> {
    pyramid: &'a ComputePipeline,
    /// One for each of the pyramid's `tile_bind_groups`.
    tiles: [&'a ComputePipeline; 3],
    /// The widest part of the blur, then the rest.
    blur: [&'a RenderPipeline; 2],
}

/// Information relating to the render pipeline for the screen space reflections
/// shader.
#[derive(Resource)]
pub struct ScreenSpaceReflectionsPipeline {
    mesh_view_layouts: MeshPipelineViewLayouts,
    color_sampler: Sampler,
    depth_linear_sampler: Sampler,
    depth_nearest_sampler: Sampler,
    bind_group_layouts: [BindGroupLayoutDescriptor; 4],
    binding_arrays_are_usable: bool,
    bevy_features: SsrBevyFeatures,
    fullscreen_shader: FullscreenShader,
    fragment_shader: Handle<Shader>,
    depth_pyramid_copy_layout: BindGroupLayoutDescriptor,
    depth_pyramid_downsample_layout: BindGroupLayoutDescriptor,
    depth_pyramid_copy_pipeline: CachedComputePipelineId,
    depth_pyramid_downsample_pipeline: CachedComputePipelineId,
    /// Bound in place of the trace texture when there isn't one.
    trace_fallback_view: TextureView,
    reflection_pyramid_layout: BindGroupLayoutDescriptor,
    reflection_pyramid_pipeline: CachedComputePipelineId,
    /// Bound in place of the color pyramid when there isn't one.
    reflection_pyramid_fallback_view: TextureView,
    tile_layout: BindGroupLayoutDescriptor,
    tile_max_pipeline: CachedComputePipelineId,
    tile_dilate_pipelines: [CachedComputePipelineId; 2],
    /// Bound in place of the tiles' reach when there are no tiles.
    tile_fallback_view: TextureView,
}

/// The hierarchical depth buffer that screen space reflections are traced
/// through, for a view with [`ScreenSpaceReflections::use_depth_pyramid`]
/// enabled.
///
/// Each texel holds the nearest depth (the largest value, as Bevy uses
/// reversed Z) of the full-resolution pixels it covers. Mip 0 is a copy of the
/// depth prepass.
#[derive(Component)]
pub struct ViewScreenSpaceReflectionsDepthPyramid {
    /// The pyramid texture.
    pub texture: CachedTexture,
    /// A view of every mip level, for the raymarching shader.
    pub all_mips: TextureView,
    /// One bind group per mip level, which produces that level from the
    /// previous one (or, for level 0, from the depth prepass).
    bind_groups: Vec<BindGroup>,
    /// The size of each mip level.
    mip_sizes: Vec<(u32, u32)>,
}

/// The pyramid of reflections that rough reflections are blurred with, for a
/// view whose [`ScreenSpaceReflections::mode`] is
/// [`ScreenSpaceReflectionsMode::Approximate`].
///
/// The trace pass writes the color each ray found to mip 0, at the trace
/// texture's resolution, and each subsequent level blurs the one before.
#[derive(Component)]
pub struct ViewScreenSpaceReflectionsReflectionPyramid {
    /// The color each ray found, premultiplied by whether it hit, in RGB, and
    /// whether it hit, in alpha.
    reflection: SsrPyramid,
    /// How far on screen the foot of what each ray hit is, in red, whether it
    /// was traced at all, in green, and how wide it blurs, in blue; see
    /// `reflection_pyramid.wesl`.
    distance: SsrPyramid,
    /// One bind group per mip level after the first, which produces that level
    /// of the pyramids from the previous one.
    bind_groups: Vec<BindGroup>,
    /// How far the blur of the hits reaches into each tile of the trace
    /// texture; see `ssr_tiles.wesl`.
    tile_reach: TextureView,
    /// The bind groups that find the widest reach in each tile, then spread
    /// it to the tiles around, along rows and then columns, and the size of
    /// the tiles' textures.
    tile_bind_groups: [BindGroup; 3],
    tile_count: (u32, u32),
    /// The reflections blurred at the trace texture's resolution; see
    /// `SsrBlurOutput` in `ssr.wesl`.
    blur: [TextureView; 3],
    /// The widest part of the blur, at half that resolution; see
    /// `SsrBlurWideOutput`.
    blur_wide: [TextureView; 2],
}

/// The side of a tile of [`ViewScreenSpaceReflectionsReflectionPyramid`]'s
/// reach, in texels of the trace texture; `TILE_SIZE` in `ssr_tiles.wesl`, and
/// in `ssr_tile_reach_at` in `ssr.wesl`.
const SSR_TILE_SIZE: u32 = 16;

/// A texture whose mip levels each blur the one before at half the size.
struct SsrPyramid {
    /// A view of every mip level, for the shader that composites reflections.
    all_mips: TextureView,
    /// A view of each mip level.
    mip_views: Vec<TextureView>,
    /// The size of each mip level.
    mip_sizes: Vec<(u32, u32)>,
}

/// The format of [`ViewScreenSpaceReflectionsReflectionPyramid`].
const SSR_REFLECTION_PYRAMID_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// The most mip levels of [`ViewScreenSpaceReflectionsReflectionPyramid`].
/// Blurring wider than the last level allows makes little difference.
/// `ssr_pyramid_levels` in `ssr.wesl` counts them too.
const SSR_REFLECTION_PYRAMID_MIPS: u32 = 8;

/// A GPU buffer that stores the screen space reflection settings for each view.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsBuffer(pub DynamicUniformBuffer<ScreenSpaceReflectionsUniform>);

/// A component that stores the offset within the
/// [`ScreenSpaceReflectionsBuffer`] for each view.
#[derive(Component, Default, Deref, DerefMut)]
pub struct ViewScreenSpaceReflectionsUniformOffset(u32);

/// Identifies a specific configuration of the SSR pipeline shader.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScreenSpaceReflectionsPipelineKey {
    mesh_pipeline_view_key: MeshPipelineViewLayoutKey,
    target_format: TextureFormat,
    use_depth_pyramid: bool,
    /// Whether reflections are traced by a separate pass: at reduced
    /// resolution, or in approximate mode.
    reduced_resolution: bool,
    /// Whether [`ScreenSpaceReflections::mode`] is
    /// [`ScreenSpaceReflectionsMode::Approximate`].
    approximate: bool,
    /// Whether reflections are read from the last frame, antialiased.
    history: bool,
    /// Which of the passes this pipeline is for.
    pass: ScreenSpaceReflectionsPass,
}

/// The passes that the SSR pipeline shader is specialized for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScreenSpaceReflectionsPass {
    /// Traces reflections, at reduced resolution or in approximate mode.
    Trace,
    /// Blurs the reflections traced, in approximate mode, as wide as the later
    /// levels of the pyramids do, at half the trace texture's resolution.
    BlurWide,
    /// Blurs the reflections traced, in approximate mode.
    Blur,
    /// Composites the reflections, tracing them if no other pass did.
    Composite,
}

impl Plugin for ScreenSpaceReflectionsPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "raymarch.wesl");
        load_shader_library!(app, "ssr.wesl");
        embedded_asset!(app, "depth_pyramid.wesl");
        embedded_asset!(app, "reflection_pyramid.wesl");
        embedded_asset!(app, "ssr_tiles.wesl");

        app.add_plugins(ExtractComponentPlugin::<ScreenSpaceReflections>::default());

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .init_gpu_resource::<ScreenSpaceReflectionsBuffer>()
            .init_gpu_resource::<SpecializedRenderPipelines<ScreenSpaceReflectionsPipeline>>()
            .add_systems(
                RenderStartup,
                init_screen_space_reflections_pipeline.after(MeshPipelineSystems),
            )
            .add_systems(Render, prepare_ssr_pipelines.in_set(RenderSystems::Prepare))
            .add_systems(
                Render,
                prepare_ssr_settings.in_set(RenderSystems::PrepareResources),
            )
            .add_systems(
                Render,
                prepare_ssr_depth_pyramids.in_set(RenderSystems::PrepareBindGroups),
            )
            .add_systems(
                Render,
                prepare_ssr_trace_textures
                    .in_set(RenderSystems::PrepareResources)
                    .after(prepare_prepass_textures),
            )
            .add_systems(
                Core3d,
                screen_space_reflections
                    // After the forward pass, or reflections would miss everything
                    // drawn in it, such as most emissive surfaces.
                    .after(main_opaque_pass_3d)
                    .before(main_transmissive_pass_3d)
                    .before(main_transparent_pass_3d)
                    .in_set(Core3dSystems::MainPass),
            );
        render_app
            .add_systems(
                Render,
                prepare_ssr_history.in_set(RenderSystems::PrepareResources),
            )
            .add_systems(
                Core3d,
                copy_ssr_history
                    .after(bevy::anti_alias::taa::temporal_anti_alias)
                    .in_set(Core3dSystems::EarlyPostProcess),
            );
        gpu_timing::install(
            render_app,
            &["pyramid", "trace", "tiles", "blur", "resolve"],
        );
    }

    fn finish(&self, app: &mut App) {
        // Which of Bevy's optional textures the app was built with, as the
        // shaders this one imports read them only if they're present. Bevy
        // inserts placeholders for the ones it was built without.
        let images = app.world().resource::<Assets<Image>>();
        let label = |handle: &Handle<Image>| {
            images
                .get(handle)
                .and_then(|image| image.texture_descriptor.label)
        };
        let Some(render_app) = app.get_sub_app(RenderApp) else {
            return;
        };
        let world = render_app.world();
        let features = SsrBevyFeatures {
            bluenoise_texture: world
                .get_resource::<Bluenoise>()
                .is_some_and(|bluenoise| label(&bluenoise.texture) == Some("bluenoise")),
            dfg_lut: world
                .get_resource::<DfgLut>()
                .is_some_and(|lut| lut.texture != Handle::default()),
            area_light_luts: world
                .get_resource::<AreaLightLuts>()
                .is_some_and(|luts| label(&luts.image) == Some("area_light_luts")),
        };
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.insert_resource(features);
        }
        // TEMP-SSR-TIMING
    }
}

impl Default for ScreenSpaceReflections {
    // Reasonable default values.
    //
    // These are from
    // <https://gist.github.com/h3r2tic/9c8356bdaefbe80b1a22ae0aaee192db?permalink_comment_id=4552149#gistcomment-4552149>.
    fn default() -> Self {
        Self {
            min_perceptual_roughness: 0.0..0.0,
            max_perceptual_roughness: 0.55..0.6,
            linear_steps: 10,
            bisection_steps: 5,
            use_secant: true,
            thickness: 0.25,
            linear_march_exponent: 1.0,
            edge_fadeout: 0.0..0.0,
            use_depth_pyramid: true,
            resolution: ScreenSpaceReflectionsResolution::Half,
            mode: ScreenSpaceReflectionsMode::Approximate,
        }
    }
}

/// The last frame, after temporal antialiasing, which a view that has it reads
/// its reflections from.
#[derive(Component)]
pub struct SsrHistory {
    texture: bevy::render::render_resource::Texture,
    view: TextureView,
}

/// Creates the texture that [`copy_ssr_history`] fills, for each view with
/// approximate reflections and temporal antialiasing.
fn prepare_ssr_history(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    views: Query<
        (
            Entity,
            &ViewTarget,
            &ScreenSpaceReflectionsUniform,
            Option<&bevy::anti_alias::taa::TemporalAntiAliasing>,
            Option<&SsrHistory>,
        ),
        With<ExtractedView>,
    >,
) {
    for (entity, target, ssr, taa, history) in &views {
        // Only temporal antialiasing leaves a frame worth reading.
        let Some(taa) = taa.filter(|_| ssr.approximate != 0) else {
            if history.is_some() {
                commands.entity(entity).remove::<SsrHistory>();
            }
            continue;
        };
        let main = target.main_texture();
        // A new texture is all zeros, whose alpha says that there's no last frame.
        if !taa.reset
            && history.is_some_and(|h| {
                h.texture.size() == main.size() && h.texture.format() == main.format()
            })
        {
            continue;
        }
        let texture = render_device.create_texture(&TextureDescriptor {
            label: Some("ssr_history"),
            size: main.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: main.format(),
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        commands.entity(entity).insert(SsrHistory { texture, view });
    }
}

/// Keeps the antialiased frame, for the next one's reflections.
fn copy_ssr_history(view: ViewQuery<(&ViewTarget, &SsrHistory)>, mut ctx: RenderContext) {
    let (target, history) = view.into_inner();
    ctx.command_encoder().copy_texture_to_texture(
        target.main_texture().as_image_copy(),
        history.texture.as_image_copy(),
        history.texture.size(),
    );
}

pub fn screen_space_reflections(
    view: ViewQuery<(
        &ViewTarget,
        &MeshViewBindGroup,
        &ScreenSpaceReflectionsPipelineId,
        Option<&ViewScreenSpaceReflectionsDepthPyramid>,
        Option<&ScreenSpaceReflectionsTracePipelineId>,
        Option<&ViewScreenSpaceReflectionsTraceTexture>,
        Option<&ViewScreenSpaceReflectionsReflectionPyramid>,
        Option<&ScreenSpaceReflectionsBlurPipelineIds>,
        &ViewScreenSpaceReflectionsUniformOffset,
        Option<&SsrHistory>,
    )>,
    pipeline_cache: Res<PipelineCache>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    ssr_settings_buffer: Res<ScreenSpaceReflectionsBuffer>,
    bluenoise: Res<Bluenoise>,
    render_images: Res<RenderAssets<GpuImage>>,
    fallback_image: Res<FallbackImage>,
    ssr_timing: Option<Res<gpu_timing::SsrTiming>>, // TEMP-SSR-TIMING
    mut ctx: RenderContext,
) {
    let (
        view_target,
        view_bind_group,
        ssr_pipeline_id,
        depth_pyramid,
        trace_pipeline_id,
        trace_texture,
        reflection_pyramid,
        blur_pipeline_ids,
        ssr_settings_offset,
        history,
    ) = view.into_inner();
    let history_view = history.map_or(&ssr_pipeline.reflection_pyramid_fallback_view, |h| &h.view);
    let Some(ssr_settings_binding) = ssr_settings_buffer.binding() else {
        return;
    };

    // Grab the render pipeline, and at reduced resolution, the trace pipeline.
    let Some(render_pipeline) = pipeline_cache.get_render_pipeline(**ssr_pipeline_id) else {
        return;
    };
    let trace = match (trace_pipeline_id, trace_texture) {
        (Some(trace_pipeline_id), Some(trace_texture)) => {
            let Some(trace_pipeline) = pipeline_cache.get_render_pipeline(**trace_pipeline_id)
            else {
                return;
            };
            Some((trace_pipeline, trace_texture))
        }
        (None, _) => None,
        // The pipelines are for rays traced to a texture, so they need it.
        (Some(_), None) => return,
    };

    // Everything that may not be ready yet has to be checked before
    // `post_process_write` below: returning after that would leave the view
    // with a texture that nothing was drawn to.
    let Some(stbn_texture) = render_images.get(&bluenoise.texture) else {
        return;
    };
    let compute = |id| pipeline_cache.get_compute_pipeline(id);
    let depth_pyramid = match depth_pyramid {
        Some(depth_pyramid) => {
            let (Some(copy_pipeline), Some(downsample_pipeline)) = (
                compute(ssr_pipeline.depth_pyramid_copy_pipeline),
                compute(ssr_pipeline.depth_pyramid_downsample_pipeline),
            ) else {
                return;
            };
            Some((depth_pyramid, copy_pipeline, downsample_pipeline))
        }
        None => None,
    };
    let approximate = match (reflection_pyramid, blur_pipeline_ids) {
        (Some(pyramids), Some(blur_pipeline_ids)) => {
            let [wide, blur] = **blur_pipeline_ids;
            let [dilate_x, dilate_y] = ssr_pipeline.tile_dilate_pipelines;
            let (Some(pyramid), Some(max), Some(dilate_x), Some(dilate_y), Some(wide), Some(blur)) = (
                compute(ssr_pipeline.reflection_pyramid_pipeline),
                compute(ssr_pipeline.tile_max_pipeline),
                compute(dilate_x),
                compute(dilate_y),
                pipeline_cache.get_render_pipeline(wide),
                pipeline_cache.get_render_pipeline(blur),
            ) else {
                return;
            };
            Some((
                pyramids,
                ApproximatePipelines {
                    pyramid,
                    tiles: [max, dilate_x, dilate_y],
                    blur: [wide, blur],
                },
            ))
        }
        (_, None) => None,
        (None, Some(_)) => return,
    };
    let composite_bindings = match (&trace, &approximate) {
        (_, Some(_)) => SsrBindings::CompositeApproximate,
        (Some(_), None) => SsrBindings::CompositeStochastic,
        (None, None) => SsrBindings::Trace,
    };

    // TEMP-SSR-TIMING: a marker pass stamps the start, each pass stamps its end.
    let stamps = ssr_timing
        .as_ref()
        .and_then(|t| t.begin_frame(&mut ctx, view_target.main_texture_view()));
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    // Build the depth pyramid, if this view uses one.
    let depth_pyramid_view = match depth_pyramid {
        Some((depth_pyramid, copy_pipeline, downsample_pipeline)) => {
            let mut compute_pass =
                ctx.command_encoder()
                    .begin_compute_pass(&ComputePassDescriptor {
                        label: Some("ssr_depth_pyramid"),
                        timestamp_writes: gpu_timing::twc(&stamps, 0),
                    });
            let pass_span = diagnostics.pass_span(&mut compute_pass, "ssr_depth_pyramid");
            for (mip, (bind_group, &(width, height))) in depth_pyramid
                .bind_groups
                .iter()
                .zip(&depth_pyramid.mip_sizes)
                .enumerate()
            {
                compute_pass.set_pipeline(if mip == 0 {
                    copy_pipeline
                } else {
                    downsample_pipeline
                });
                compute_pass.set_bind_group(0, bind_group, &[]);
                compute_pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            }
            pass_span.end(&mut compute_pass);

            &depth_pyramid.all_mips
        }
        None => {
            gpu_timing::empty_stamp(&mut ctx, &stamps, 0);
            &fallback_image.d2.texture_view
        }
    };

    // Set up a standard pair of postprocessing textures.
    let postprocess = view_target.post_process_write();

    let stbn_view = stbn_texture.texture.create_view(&TextureViewDescriptor {
        label: Some("ssr_stbn_view"),
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });

    let create_ssr_bind_group = |ctx: &mut RenderContext,
                                 pass: SsrBindings,
                                 trace_view,
                                 reflection_pyramid_view,
                                 distance_pyramid_view,
                                 tile_view,
                                 blur_views: [&TextureView; 3]| {
        let entries = BindGroupEntries::sequential((
            postprocess.source,
            &ssr_pipeline.color_sampler,
            &ssr_pipeline.depth_linear_sampler,
            &ssr_pipeline.depth_nearest_sampler,
            &stbn_view,
            depth_pyramid_view,
            trace_view,
            reflection_pyramid_view,
            distance_pyramid_view,
            ssr_settings_binding.clone(),
            tile_view,
            blur_views[0],
            blur_views[1],
            blur_views[2],
            history_view,
        ));
        let entries: Vec<_> = entries
            .iter()
            .filter(|entry| pass.bindings().contains(&entry.binding))
            .cloned()
            .collect();
        ctx.render_device().create_bind_group(
            "SSR bind group",
            &pipeline_cache.get_bind_group_layout(&ssr_pipeline.bind_group_layouts[pass as usize]),
            &entries,
        )
    };
    let no_blur_views = [&ssr_pipeline.reflection_pyramid_fallback_view; 3];

    // Trace the reflections at reduced resolution, if applicable.
    let trace_view = match trace {
        Some((trace_pipeline, trace_texture)) => {
            let trace_bind_group = create_ssr_bind_group(
                &mut ctx,
                SsrBindings::Trace,
                &ssr_pipeline.trace_fallback_view,
                &ssr_pipeline.reflection_pyramid_fallback_view,
                &ssr_pipeline.reflection_pyramid_fallback_view,
                &ssr_pipeline.tile_fallback_view,
                no_blur_views,
            );
            let mut color_attachments = vec![Some(RenderPassColorAttachment {
                view: &trace_texture.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations::default(),
            })];
            // In approximate mode, the trace pass also writes the color each ray
            // found, and how far it went, to the bases of the pyramids.
            if let Some((pyramids, _)) = &approximate {
                for pyramid in [&pyramids.reflection, &pyramids.distance] {
                    color_attachments.push(Some(RenderPassColorAttachment {
                        view: &pyramid.mip_views[0],
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations::default(),
                    }));
                }
            }
            let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("ssr_trace"),
                color_attachments: &color_attachments,
                depth_stencil_attachment: None,
                timestamp_writes: gpu_timing::tw(&stamps, 1),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let pass_span = diagnostics.pass_span(&mut render_pass, "ssr_trace");
            render_pass.set_render_pipeline(trace_pipeline);
            render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
            render_pass.set_bind_group(1, &view_bind_group.binding_array, &[]);
            render_pass.set_bind_group(2, &trace_bind_group, &[**ssr_settings_offset]);
            render_pass.draw(0..3, 0..1);
            pass_span.end(&mut render_pass);

            &trace_texture.default_view
        }
        None => {
            gpu_timing::empty_stamp(&mut ctx, &stamps, 1);
            &ssr_pipeline.trace_fallback_view
        }
    };

    // In approximate mode, blur the reflections, and how far they are, into
    // the rest of the pyramids.
    let (reflection_pyramid_view, distance_pyramid_view, tile_view) = match &approximate {
        Some((pyramids, approximate)) => {
            let mut compute_pass =
                ctx.command_encoder()
                    .begin_compute_pass(&ComputePassDescriptor {
                        label: Some("ssr_reflection_pyramid"),
                        timestamp_writes: gpu_timing::twc(&stamps, 2),
                    });
            let pass_span = diagnostics.pass_span(&mut compute_pass, "ssr_reflection_pyramid");
            compute_pass.set_pipeline(approximate.pyramid);
            for (bind_group, &(width, height)) in pyramids
                .bind_groups
                .iter()
                .zip(&pyramids.reflection.mip_sizes[1..])
            {
                compute_pass.set_bind_group(0, bind_group, &[]);
                compute_pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            }
            // Bound how far the hits' blur reaches, per tile.
            let (tiles_x, tiles_y) = pyramids.tile_count;
            for (pipeline, bind_group) in approximate
                .tiles
                .into_iter()
                .zip(&pyramids.tile_bind_groups)
            {
                compute_pass.set_pipeline(pipeline);
                compute_pass.set_bind_group(0, bind_group, &[]);
                compute_pass.dispatch_workgroups(tiles_x.div_ceil(8), tiles_y.div_ceil(8), 1);
            }
            pass_span.end(&mut compute_pass);
            (
                &pyramids.reflection.all_mips,
                &pyramids.distance.all_mips,
                &pyramids.tile_reach,
            )
        }
        None => {
            gpu_timing::empty_stamp(&mut ctx, &stamps, 2);
            (
                &ssr_pipeline.reflection_pyramid_fallback_view,
                &ssr_pipeline.reflection_pyramid_fallback_view,
                &ssr_pipeline.tile_fallback_view,
            )
        }
    };

    // In approximate mode, blur the reflections of the pixels that were traced.
    let blur_views = match &approximate {
        Some((pyramids, approximate)) => {
            // First the widest part, at half the resolution, which the rest
            // interpolates between.
            let [wide, blur] = approximate.blur;
            let fallback = &ssr_pipeline.reflection_pyramid_fallback_view;
            let [wide_hit, wide_width] = &pyramids.blur_wide;
            for (label, pipeline, sources, targets, stamps) in [
                (
                    "ssr_blur_wide",
                    wide,
                    no_blur_views,
                    &pyramids.blur_wide[..],
                    &None,
                ),
                (
                    "ssr_blur",
                    blur,
                    [fallback, wide_hit, wide_width],
                    &pyramids.blur[..],
                    &stamps,
                ),
            ] {
                let bind_group = create_ssr_bind_group(
                    &mut ctx,
                    SsrBindings::Blur,
                    trace_view,
                    reflection_pyramid_view,
                    distance_pyramid_view,
                    tile_view,
                    sources,
                );
                let color_attachments: Vec<_> = targets
                    .iter()
                    .map(|view| {
                        Some(RenderPassColorAttachment {
                            view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations::default(),
                        })
                    })
                    .collect();
                let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &color_attachments,
                    depth_stencil_attachment: None,
                    timestamp_writes: gpu_timing::tw(stamps, 3),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let pass_span = diagnostics.pass_span(&mut render_pass, label);
                render_pass.set_render_pipeline(pipeline);
                render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
                render_pass.set_bind_group(1, &view_bind_group.binding_array, &[]);
                render_pass.set_bind_group(2, &bind_group, &[**ssr_settings_offset]);
                render_pass.draw(0..3, 0..1);
                pass_span.end(&mut render_pass);
            }

            pyramids.blur.each_ref()
        }
        None => {
            gpu_timing::empty_stamp(&mut ctx, &stamps, 3);
            no_blur_views
        }
    };

    // Create the bind group for this view.
    let ssr_bind_group = create_ssr_bind_group(
        &mut ctx,
        composite_bindings,
        trace_view,
        reflection_pyramid_view,
        distance_pyramid_view,
        tile_view,
        blur_views,
    );

    // Build the SSR render pass.
    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("ssr"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: postprocess.destination,
            depth_slice: None,
            resolve_target: None,
            ops: Operations::default(),
        })],
        depth_stencil_attachment: None,
        timestamp_writes: gpu_timing::tw(&stamps, 4),
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_pass, "ssr");

    // Set bind groups.
    render_pass.set_render_pipeline(render_pipeline);

    render_pass.set_bind_group(0, &view_bind_group.main, &view_bind_group.main_offsets);
    render_pass.set_bind_group(1, &view_bind_group.binding_array, &[]);

    // Perform the SSR render pass.
    render_pass.set_bind_group(2, &ssr_bind_group, &[**ssr_settings_offset]);
    render_pass.draw(0..3, 0..1);

    pass_span.end(&mut render_pass);
    drop(render_pass);
    if let Some(t) = &ssr_timing {
        t.finish(stamps); // TEMP-SSR-TIMING
    }
}

fn init_screen_space_reflections_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    mesh_pipeline: Res<MeshPipeline>,
    bevy_features: Res<SsrBevyFeatures>,
    mesh_view_layouts: Res<MeshPipelineViewLayouts>,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    // Create the bind group layout.
    let layout_entries = BindGroupLayoutEntries::sequential(
        ShaderStages::FRAGMENT,
        (
            binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
            binding_types::sampler(SamplerBindingType::Filtering),
            binding_types::sampler(SamplerBindingType::Filtering),
            binding_types::sampler(SamplerBindingType::NonFiltering),
            binding_types::texture_2d_array(TextureSampleType::Float { filterable: false }),
            binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
            binding_types::texture_2d(TextureSampleType::Uint),
            binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
            binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
            binding_types::uniform_buffer::<ScreenSpaceReflectionsUniform>(true),
            binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
            binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
            binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
            binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
            binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
        ),
    );
    let bind_group_layouts = SsrBindings::ALL.map(|pass| {
        let entries: Vec<_> = layout_entries
            .iter()
            .filter(|entry| pass.bindings().contains(&entry.binding))
            .copied()
            .collect();
        BindGroupLayoutDescriptor::new("SSR bind group layout", &entries)
    });

    // Create the depth pyramid pipelines. Level 0 copies the depth prepass, and
    // each subsequent level downsamples the one before it.
    let depth_pyramid_copy_layout = BindGroupLayoutDescriptor::new(
        "SSR depth pyramid copy bind group layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                binding_types::texture_depth_2d(),
                binding_types::texture_storage_2d(
                    TextureFormat::R32Float,
                    StorageTextureAccess::WriteOnly,
                ),
            ),
        ),
    );
    let depth_pyramid_downsample_layout = BindGroupLayoutDescriptor::new(
        "SSR depth pyramid downsample bind group layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
                binding_types::texture_storage_2d(
                    TextureFormat::R32Float,
                    StorageTextureAccess::WriteOnly,
                ),
            ),
        ),
    );
    let reflection_pyramid_layout = BindGroupLayoutDescriptor::new(
        "SSR reflection pyramid bind group layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
                binding_types::texture_storage_2d(
                    SSR_REFLECTION_PYRAMID_FORMAT,
                    StorageTextureAccess::WriteOnly,
                ),
                binding_types::texture_2d(TextureSampleType::Float { filterable: true }),
                binding_types::texture_storage_2d(
                    SSR_REFLECTION_PYRAMID_FORMAT,
                    StorageTextureAccess::WriteOnly,
                ),
                binding_types::sampler(SamplerBindingType::Filtering),
            ),
        ),
    );
    let reflection_pyramid_pipeline =
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("SSR reflection pyramid pipeline".into()),
            layout: vec![reflection_pyramid_layout.clone()],
            shader: load_embedded_asset!(asset_server.as_ref(), "reflection_pyramid.wesl"),
            ..default()
        });
    let tile_layout = BindGroupLayoutDescriptor::new(
        "SSR tile bind group layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
                binding_types::texture_storage_2d(
                    TextureFormat::R32Float,
                    StorageTextureAccess::WriteOnly,
                ),
            ),
        ),
    );
    let tile_shader = load_embedded_asset!(asset_server.as_ref(), "ssr_tiles.wesl");
    let [
        tile_max_pipeline,
        tile_dilate_x_pipeline,
        tile_dilate_y_pipeline,
    ] = ["tile_max", "tile_dilate_x", "tile_dilate_y"].map(|entry| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("SSR {entry} pipeline").into()),
            layout: vec![tile_layout.clone()],
            shader: tile_shader.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    });
    let depth_pyramid_shader = load_embedded_asset!(asset_server.as_ref(), "depth_pyramid.wesl");
    let depth_pyramid_copy_pipeline =
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("SSR depth pyramid copy pipeline".into()),
            layout: vec![depth_pyramid_copy_layout.clone()],
            shader: depth_pyramid_shader.clone(),
            shader_defs: vec!["COPY_DEPTH".into()],
            ..default()
        });
    let depth_pyramid_downsample_pipeline =
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("SSR depth pyramid downsample pipeline".into()),
            layout: vec![depth_pyramid_downsample_layout.clone()],
            shader: depth_pyramid_shader,
            ..default()
        });

    // Create the samplers we need.

    let color_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: "SSR color sampler".into(),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Linear,
        ..default()
    });

    let depth_linear_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: "SSR depth linear sampler".into(),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });

    let depth_nearest_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: "SSR depth nearest sampler".into(),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Nearest,
        min_filter: FilterMode::Nearest,
        ..default()
    });

    let trace_fallback_view = render_device
        .create_texture(&TextureDescriptor {
            label: Some("ssr_trace_fallback_texture"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: SSR_TRACE_TEXTURE_FORMAT,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&TextureViewDescriptor::default());

    let reflection_pyramid_fallback_view = render_device
        .create_texture(&TextureDescriptor {
            label: Some("ssr_reflection_pyramid_fallback_texture"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: SSR_REFLECTION_PYRAMID_FORMAT,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&TextureViewDescriptor::default());

    let tile_fallback_view = render_device
        .create_texture(&TextureDescriptor {
            label: Some("ssr_tile_fallback_texture"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&TextureViewDescriptor::default());

    commands.insert_resource(ScreenSpaceReflectionsPipeline {
        mesh_view_layouts: mesh_view_layouts.clone(),
        color_sampler,
        depth_linear_sampler,
        depth_nearest_sampler,
        bind_group_layouts,
        binding_arrays_are_usable: mesh_pipeline.binding_arrays_are_usable,
        bevy_features: *bevy_features,
        fullscreen_shader: fullscreen_shader.clone(),
        // Even though ssr was loaded using load_shader_library, we can still access it like a
        // normal embedded asset (so we can use it as both a library or a kernel).
        fragment_shader: asset_server.load("embedded://bevy_ssr/ssr.wesl"),
        depth_pyramid_copy_layout,
        depth_pyramid_downsample_layout,
        depth_pyramid_copy_pipeline,
        depth_pyramid_downsample_pipeline,
        trace_fallback_view,
        reflection_pyramid_layout,
        reflection_pyramid_pipeline,
        reflection_pyramid_fallback_view,
        tile_layout,
        tile_max_pipeline,
        tile_dilate_pipelines: [tile_dilate_x_pipeline, tile_dilate_y_pipeline],
        tile_fallback_view,
    });
}

/// Creates the depth pyramid texture and its bind groups for each view that
/// uses [`ScreenSpaceReflections::use_depth_pyramid`].
pub fn prepare_ssr_depth_pyramids(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    mut texture_cache: ResMut<TextureCache>,
    views: Query<(
        Entity,
        Option<&ScreenSpaceReflectionsUniform>,
        Option<&ViewPrepassTextures>,
        Has<ViewScreenSpaceReflectionsDepthPyramid>,
    )>,
) {
    for (entity, ssr_uniform, prepass_textures, has_depth_pyramid) in &views {
        let enabled = ssr_uniform.is_some_and(|uniform| uniform.depth_pyramid_max_steps > 0);
        let depth = prepass_textures
            .filter(|_| enabled)
            .and_then(|prepass_textures| {
                Some((
                    prepass_textures.depth.as_ref()?,
                    prepass_textures.depth_only_view()?,
                ))
            });
        let Some((depth, depth_view)) = depth else {
            if has_depth_pyramid {
                commands
                    .entity(entity)
                    .remove::<ViewScreenSpaceReflectionsDepthPyramid>();
            }
            continue;
        };

        // The pyramid covers the whole depth texture, which can be larger than
        // the view's viewport.
        let (width, height) = (
            depth.texture.texture.width(),
            depth.texture.texture.height(),
        );
        let mip_count = 32 - width.max(height).max(1).leading_zeros();

        let texture = texture_cache.get(
            &render_device,
            TextureDescriptor {
                label: Some("ssr_depth_pyramid"),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mip_count,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R32Float,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );

        let mip_views: Vec<TextureView> = (0..mip_count)
            .map(|mip| {
                texture.texture.create_view(&TextureViewDescriptor {
                    label: Some("ssr_depth_pyramid_mip"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..default()
                })
            })
            .collect();

        let copy_layout =
            pipeline_cache.get_bind_group_layout(&ssr_pipeline.depth_pyramid_copy_layout);
        let downsample_layout =
            pipeline_cache.get_bind_group_layout(&ssr_pipeline.depth_pyramid_downsample_layout);
        let bind_groups = (0..mip_views.len())
            .map(|mip| {
                if mip == 0 {
                    render_device.create_bind_group(
                        "ssr_depth_pyramid_copy_bind_group",
                        &copy_layout,
                        &BindGroupEntries::sequential((depth_view, &mip_views[0])),
                    )
                } else {
                    render_device.create_bind_group(
                        "ssr_depth_pyramid_downsample_bind_group",
                        &downsample_layout,
                        &BindGroupEntries::sequential((&mip_views[mip - 1], &mip_views[mip])),
                    )
                }
            })
            .collect();

        let mip_sizes = (0..mip_count)
            .map(|mip| ((width >> mip).max(1), (height >> mip).max(1)))
            .collect();

        commands
            .entity(entity)
            .insert(ViewScreenSpaceReflectionsDepthPyramid {
                all_mips: texture.texture.create_view(&TextureViewDescriptor {
                    label: Some("ssr_depth_pyramid_all_mips"),
                    ..default()
                }),
                texture,
                bind_groups,
                mip_sizes,
            });
    }
}

/// Creates the texture that reflections are traced into, for each view that
/// traces them at reduced resolution.
pub fn prepare_ssr_trace_textures(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    mut texture_cache: ResMut<TextureCache>,
    views: Query<(
        Entity,
        Option<&ScreenSpaceReflectionsUniform>,
        Option<&ViewPrepassTextures>,
        Has<ViewScreenSpaceReflectionsTraceTexture>,
    )>,
) {
    for (entity, ssr_uniform, prepass_textures, has_trace_texture) in &views {
        let scale = ssr_uniform.map_or(1, |ssr_uniform| ssr_uniform.resolution_scale);
        let approximate = ssr_uniform.is_some_and(|ssr_uniform| ssr_uniform.approximate != 0);
        let depth = prepass_textures
            .filter(|_| scale > 1 || approximate)
            .and_then(|prepass_textures| prepass_textures.depth.as_ref());
        let Some(depth) = depth else {
            if has_trace_texture {
                commands.entity(entity).remove::<(
                    ViewScreenSpaceReflectionsTraceTexture,
                    ViewScreenSpaceReflectionsReflectionPyramid,
                )>();
            }
            continue;
        };

        // Like the depth texture, this covers the whole render target, which
        // can be larger than the view's viewport.
        let texture = texture_cache.get(
            &render_device,
            TextureDescriptor {
                label: Some("ssr_trace_texture"),
                size: Extent3d {
                    width: depth.texture.texture.width().div_ceil(scale),
                    height: depth.texture.texture.height().div_ceil(scale),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: SSR_TRACE_TEXTURE_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let trace_size = texture.texture.size();
        commands
            .entity(entity)
            .insert(ViewScreenSpaceReflectionsTraceTexture(texture));

        if !approximate {
            commands
                .entity(entity)
                .remove::<ViewScreenSpaceReflectionsReflectionPyramid>();
            continue;
        }
        let layout = pipeline_cache.get_bind_group_layout(&ssr_pipeline.reflection_pyramid_layout);
        let mut create_pyramid =
            |label| create_ssr_pyramid(&render_device, &mut texture_cache, label, trace_size);
        let reflection = create_pyramid("ssr_reflection_pyramid");
        let distance = create_pyramid("ssr_distance_pyramid");
        let bind_groups = (1..reflection.mip_views.len())
            .map(|mip| {
                render_device.create_bind_group(
                    "ssr_reflection_pyramid_bind_group",
                    &layout,
                    &BindGroupEntries::sequential((
                        &reflection.mip_views[mip - 1],
                        &reflection.mip_views[mip],
                        &distance.mip_views[mip - 1],
                        &distance.mip_views[mip],
                        &ssr_pipeline.color_sampler,
                    )),
                )
            })
            .collect();
        let tile_count = (
            trace_size.width.div_ceil(SSR_TILE_SIZE),
            trace_size.height.div_ceil(SSR_TILE_SIZE),
        );
        let [tile_max, tile_rows, tile_reach] = ["ssr_tile_max", "ssr_tile_rows", "ssr_tile_reach"]
            .map(|label| {
                texture_cache.get(
                    &render_device,
                    TextureDescriptor {
                        label: Some(label),
                        size: Extent3d {
                            width: tile_count.0,
                            height: tile_count.1,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: TextureFormat::R32Float,
                        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                )
            });
        let tile_layout = pipeline_cache.get_bind_group_layout(&ssr_pipeline.tile_layout);
        let tile_bind_groups = [
            (&distance.mip_views[0], &tile_max.default_view),
            (&tile_max.default_view, &tile_rows.default_view),
            (&tile_rows.default_view, &tile_reach.default_view),
        ]
        .map(|(source, destination)| {
            render_device.create_bind_group(
                "ssr_tile_bind_group",
                &tile_layout,
                &BindGroupEntries::sequential((source, destination)),
            )
        });
        let mut create_blur_texture = |label, size| {
            let descriptor = TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: SSR_REFLECTION_PYRAMID_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            };
            texture_cache.get(&render_device, descriptor).default_view
        };
        let blur = ["ssr_blur_near", "ssr_blur_far", "ssr_blur_width"]
            .map(|label| create_blur_texture(label, trace_size));
        let wide_size = Extent3d {
            width: trace_size.width.div_ceil(2),
            height: trace_size.height.div_ceil(2),
            depth_or_array_layers: 1,
        };
        let blur_wide = ["ssr_blur_wide", "ssr_blur_wide_width"]
            .map(|label| create_blur_texture(label, wide_size));
        let pyramids = ViewScreenSpaceReflectionsReflectionPyramid {
            reflection,
            distance,
            bind_groups,
            tile_reach: tile_reach.default_view.clone(),
            tile_bind_groups,
            tile_count,
            blur,
            blur_wide,
        };
        commands.entity(entity).insert(pyramids);
    }
}

/// Creates a pyramid the size of the trace texture, with a view of each level.
fn create_ssr_pyramid(
    render_device: &RenderDevice,
    texture_cache: &mut TextureCache,
    label: &'static str,
    size: Extent3d,
) -> SsrPyramid {
    let mip_count =
        SSR_REFLECTION_PYRAMID_MIPS.min(32 - size.width.max(size.height).max(1).leading_zeros());
    let pyramid = texture_cache.get(
        render_device,
        TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: SSR_REFLECTION_PYRAMID_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
    );
    let mip_views: Vec<TextureView> = (0..mip_count)
        .map(|mip| {
            pyramid.texture.create_view(&TextureViewDescriptor {
                label: Some(label),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..default()
            })
        })
        .collect();
    SsrPyramid {
        all_mips: pyramid.texture.create_view(&TextureViewDescriptor {
            label: Some(label),
            ..default()
        }),
        mip_views,
        mip_sizes: (0..mip_count)
            .map(|mip| ((size.width >> mip).max(1), (size.height >> mip).max(1)))
            .collect(),
    }
}

/// Sets up screen space reflection pipelines for each applicable view.
pub fn prepare_ssr_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    view_key_cache: Res<ViewKeyCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<ScreenSpaceReflectionsPipeline>>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    views: Query<
        (
            Entity,
            &ExtractedView,
            &ScreenSpaceReflectionsUniform,
            Has<bevy::anti_alias::taa::TemporalAntiAliasing>,
        ),
        (With<DepthPrepass>, With<DeferredPrepass>),
    >,
) {
    for (entity, extracted_view, ssr_uniform, taa) in &views {
        let Some(view_key) = view_key_cache.get(&extracted_view.retained_view_entity) else {
            continue;
        };
        // Build the pipeline.
        let key = ScreenSpaceReflectionsPipelineKey {
            mesh_pipeline_view_key: (*view_key).into(),
            target_format: extracted_view.target_format,
            use_depth_pyramid: ssr_uniform.depth_pyramid_max_steps > 0,
            reduced_resolution: ssr_uniform.resolution_scale > 1 || ssr_uniform.approximate != 0,
            approximate: ssr_uniform.approximate != 0,
            history: taa && ssr_uniform.approximate != 0,
            pass: ScreenSpaceReflectionsPass::Composite,
        };
        let pipeline_id = pipelines.specialize(&pipeline_cache, &ssr_pipeline, key);

        // Note which pipeline ID was used.
        commands
            .entity(entity)
            .insert(ScreenSpaceReflectionsPipelineId(pipeline_id));

        // At reduced resolution, reflections are traced by a separate pipeline.
        if key.reduced_resolution {
            let trace_pipeline_id = pipelines.specialize(
                &pipeline_cache,
                &ssr_pipeline,
                ScreenSpaceReflectionsPipelineKey {
                    pass: ScreenSpaceReflectionsPass::Trace,
                    ..key
                },
            );
            commands
                .entity(entity)
                .insert(ScreenSpaceReflectionsTracePipelineId(trace_pipeline_id));
        } else {
            commands
                .entity(entity)
                .remove::<ScreenSpaceReflectionsTracePipelineId>();
        }

        // In approximate mode, so is their blur.
        if key.approximate {
            let blur_pipeline_ids = [
                ScreenSpaceReflectionsPass::BlurWide,
                ScreenSpaceReflectionsPass::Blur,
            ]
            .map(|pass| {
                pipelines.specialize(
                    &pipeline_cache,
                    &ssr_pipeline,
                    ScreenSpaceReflectionsPipelineKey {
                        pass,
                        // They neither march nor draw to the view, so they
                        // needn't be compiled again when these change.
                        target_format: SSR_REFLECTION_PYRAMID_FORMAT,
                        use_depth_pyramid: false,
                        history: false,
                        ..key
                    },
                )
            });
            commands
                .entity(entity)
                .insert(ScreenSpaceReflectionsBlurPipelineIds(blur_pipeline_ids));
        } else {
            commands
                .entity(entity)
                .remove::<ScreenSpaceReflectionsBlurPipelineIds>();
        }
    }
}

/// Gathers up screen space reflection settings for each applicable view and
/// writes them into a GPU buffer.
pub fn prepare_ssr_settings(
    mut commands: Commands,
    views: Query<(Entity, &ScreenSpaceReflectionsUniform), With<ExtractedView>>,
    mut ssr_settings_buffer: ResMut<ScreenSpaceReflectionsBuffer>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let Some(mut writer) =
        ssr_settings_buffer.get_writer(views.iter().len(), &render_device, &render_queue)
    else {
        return;
    };

    for (view, ssr_uniform) in views.iter() {
        let uniform_offset = writer.write(ssr_uniform);
        commands
            .entity(view)
            .insert(ViewScreenSpaceReflectionsUniformOffset(uniform_offset));
    }
}

impl SyncComponent<RenderApp> for ScreenSpaceReflections {
    type Target = (
        ScreenSpaceReflectionsUniform,
        ViewScreenSpaceReflectionsUniformOffset,
        ScreenSpaceReflectionsPipelineId,
        ViewScreenSpaceReflectionsDepthPyramid,
        ScreenSpaceReflectionsTracePipelineId,
        ViewScreenSpaceReflectionsTraceTexture,
        ViewScreenSpaceReflectionsReflectionPyramid,
        ScreenSpaceReflectionsBlurPipelineIds,
        SsrHistory,
    );
}

impl ExtractComponent<RenderApp> for ScreenSpaceReflections {
    type QueryData = Read<ScreenSpaceReflections>;
    type QueryFilter = ();
    type Out = ScreenSpaceReflectionsUniform;

    fn extract_component(settings: QueryItem<'_, '_, Self::QueryData>) -> Option<Self::Out> {
        if !DEPTH_PREPASS_TEXTURE_SUPPORTED {
            once!(info!(
                "Disabling screen-space reflections on this platform because depth textures \
                aren't supported correctly"
            ));
            return None;
        }

        Some(settings.clone().into())
    }
}

impl SpecializedRenderPipeline for ScreenSpaceReflectionsPipeline {
    type Key = ScreenSpaceReflectionsPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let layout = self
            .mesh_view_layouts
            .get_view_layout(key.mesh_pipeline_view_key);
        let layout = vec![
            layout.main_layout,
            layout.binding_array_layout,
            self.bind_group_layouts[match key.pass {
                ScreenSpaceReflectionsPass::Trace => SsrBindings::Trace,
                ScreenSpaceReflectionsPass::BlurWide | ScreenSpaceReflectionsPass::Blur => {
                    SsrBindings::Blur
                }
                ScreenSpaceReflectionsPass::Composite if key.approximate => {
                    SsrBindings::CompositeApproximate
                }
                ScreenSpaceReflectionsPass::Composite if key.reduced_resolution => {
                    SsrBindings::CompositeStochastic
                }
                ScreenSpaceReflectionsPass::Composite => SsrBindings::Trace,
            } as usize]
                .clone(),
        ];

        // Not `SCREEN_SPACE_REFLECTIONS`: that's Bevy's own SSR, whose settings
        // are in the view bind group. This plugin's are in its own.
        let mut shader_defs = vec!["DEPTH_PREPASS".into(), "DEFERRED_PREPASS".into()];

        // Bevy's deferred lighting occludes the environment map's specular
        // light with SSAO, and this pass replaces that light, so it occludes
        // the same way.
        if key
            .mesh_pipeline_view_key
            .contains(MeshPipelineViewLayoutKey::SCREEN_SPACE_AMBIENT_OCCLUSION)
        {
            shader_defs.push("SCREEN_SPACE_AMBIENT_OCCLUSION".into());
        }

        if key
            .mesh_pipeline_view_key
            .contains(MeshPipelineViewLayoutKey::ENVIRONMENT_MAP)
        {
            shader_defs.push("ENVIRONMENT_MAP".into());
        }

        if self.binding_arrays_are_usable {
            shader_defs.push("MULTIPLE_LIGHT_PROBES_IN_ARRAY".into());
        }

        if key
            .mesh_pipeline_view_key
            .contains(MeshPipelineViewLayoutKey::ATMOSPHERE)
        {
            shader_defs.push("ATMOSPHERE".into());
        }

        if key.history {
            shader_defs.push("SSR_HISTORY".into());
        }
        if key
            .mesh_pipeline_view_key
            .contains(MeshPipelineViewLayoutKey::MOTION_VECTOR_PREPASS)
        {
            shader_defs.push("MOTION_VECTOR_PREPASS".into());
        }

        if key.use_depth_pyramid {
            shader_defs.push("DEPTH_PYRAMID_RAYMARCH".into());
        }

        if key.approximate {
            shader_defs.push("SSR_APPROXIMATE".into());
        }

        if key.pass == ScreenSpaceReflectionsPass::Trace {
            shader_defs.push("SSR_TRACE".into());
        } else if key.reduced_resolution {
            shader_defs.push("SSR_RESOLVE".into());
        }
        if matches!(
            key.pass,
            ScreenSpaceReflectionsPass::BlurWide | ScreenSpaceReflectionsPass::Blur
        ) {
            shader_defs.push("SSR_BLUR".into());
        }
        if key.pass == ScreenSpaceReflectionsPass::BlurWide {
            shader_defs.push("SSR_BLUR_WIDE".into());
        }

        if self.bevy_features.bluenoise_texture {
            shader_defs.push("BLUE_NOISE_TEXTURE".into());
        }
        if self.bevy_features.dfg_lut {
            shader_defs.push("DFG_LUT".into());
        }
        if self.bevy_features.area_light_luts {
            shader_defs.push("AREA_LIGHT_LUTS".into());
        }

        #[cfg(not(target_family = "wasm"))]
        shader_defs.push("USE_DEPTH_SAMPLERS".into());

        // The deferred lighting pass leaves all of the environment map's
        // specular light to this one, the clearcoat's included, and reads the
        // clearcoat from the G-buffer whatever the material, as this does.
        shader_defs.push("STANDARD_MATERIAL_CLEARCOAT".into());

        RenderPipelineDescriptor {
            label: Some(
                match key.pass {
                    ScreenSpaceReflectionsPass::Trace => "SSR trace pipeline",
                    ScreenSpaceReflectionsPass::BlurWide => "SSR wide blur pipeline",
                    ScreenSpaceReflectionsPass::Blur => "SSR blur pipeline",
                    ScreenSpaceReflectionsPass::Composite => "SSR pipeline",
                }
                .into(),
            ),
            layout,
            vertex: self.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: self.fragment_shader.clone(),
                shader_defs,
                targets: match key.pass {
                    // The rays, and the bases of the reflection and distance
                    // pyramids.
                    ScreenSpaceReflectionsPass::Trace if key.approximate => vec![
                        SSR_TRACE_TEXTURE_FORMAT,
                        SSR_REFLECTION_PYRAMID_FORMAT,
                        SSR_REFLECTION_PYRAMID_FORMAT,
                    ],
                    ScreenSpaceReflectionsPass::Trace => vec![SSR_TRACE_TEXTURE_FORMAT],
                    ScreenSpaceReflectionsPass::BlurWide => vec![SSR_REFLECTION_PYRAMID_FORMAT; 2],
                    ScreenSpaceReflectionsPass::Blur => vec![SSR_REFLECTION_PYRAMID_FORMAT; 3],
                    ScreenSpaceReflectionsPass::Composite => vec![key.target_format],
                }
                .into_iter()
                .map(|format| {
                    Some(ColorTargetState {
                        format,
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })
                })
                .collect(),
                ..default()
            }),
            ..default()
        }
    }
}

impl From<ScreenSpaceReflections> for ScreenSpaceReflectionsUniform {
    fn from(settings: ScreenSpaceReflections) -> Self {
        Self {
            min_perceptual_roughness: settings.min_perceptual_roughness.start,
            min_perceptual_roughness_fully_active: settings.min_perceptual_roughness.end,
            max_perceptual_roughness_starts_to_fade: settings.max_perceptual_roughness.start,
            max_perceptual_roughness: settings.max_perceptual_roughness.end,
            edge_fadeout_no_longer_active: settings.edge_fadeout.start,
            edge_fadeout_fully_active: settings.edge_fadeout.end,
            thickness: settings.thickness,
            linear_steps: settings.linear_steps,
            linear_march_exponent: settings.linear_march_exponent,
            bisection_steps: settings.bisection_steps,
            use_secant: settings.use_secant as u32,
            depth_pyramid_max_steps: if settings.use_depth_pyramid {
                DEPTH_PYRAMID_SKIP_STEPS
            } else {
                0
            },
            resolution_scale: settings.resolution.scale(),
            approximate: (settings.mode == ScreenSpaceReflectionsMode::Approximate) as u32,
        }
    }
}
