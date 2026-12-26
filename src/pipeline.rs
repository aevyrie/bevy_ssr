//! The pipelines of screen-space reflections, and their bind group layouts.

use bevy::{
    asset::{AssetServer, Assets, Handle, load_embedded_asset},
    core_pipeline::{
        FullscreenShader,
        prepass::{DeferredPrepass, DepthPrepass},
    },
    ecs::{
        component::Component,
        entity::Entity,
        query::Has,
        resource::Resource,
        system::{Commands, Query, Res, ResMut},
        world::World,
    },
    image::Image,
    log::warn_once,
    pbr::{
        AreaLightLuts, Bluenoise, DfgLut, MeshPipeline, MeshPipelineViewLayoutKey,
        MeshPipelineViewLayouts, ViewKeyCache,
    },
    prelude::{Deref, DerefMut, default},
    render::{
        render_resource::{
            AddressMode, BindGroupLayoutDescriptor, BindGroupLayoutEntries, BindingType,
            CachedComputePipelineId, CachedRenderPipelineId, ColorTargetState, ColorWrites,
            ComputePipelineDescriptor, DynamicBindGroupLayoutEntries, FilterMode, FragmentState,
            MipmapFilterMode, PipelineCache, RenderPipelineDescriptor, Sampler, SamplerBindingType,
            SamplerDescriptor, ShaderStages, SpecializedRenderPipeline, SpecializedRenderPipelines,
            StorageTextureAccess, TextureFormat, TextureSampleType, binding_types,
        },
        renderer::RenderDevice,
        view::ExtractedView,
    },
    shader::Shader,
};

use crate::{ScreenSpaceReflectionsUniform, history::SsrHistorySource};

/// Identifies the pipeline that composites reflections for a view.
///
/// In stochastic mode at full resolution, this pipeline also traces them.
#[derive(Component, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsPipelineId(pub CachedRenderPipelineId);

/// Identifies the pipeline of the separate trace pass, for views that trace at
/// reduced resolution or in [`ScreenSpaceReflectionsMode::Approximate`].
///
/// [`ScreenSpaceReflectionsMode::Approximate`]: crate::ScreenSpaceReflectionsMode::Approximate
#[derive(Component, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsTracePipelineId(pub CachedRenderPipelineId);

/// Identifies the blur pipelines of a view in
/// [`ScreenSpaceReflectionsMode::Approximate`]: the far blur, the wide
/// blur, and then the final one.
///
/// [`ScreenSpaceReflectionsMode::Approximate`]: crate::ScreenSpaceReflectionsMode::Approximate
#[derive(Component, Deref, DerefMut)]
pub struct ScreenSpaceReflectionsBlurPipelineIds(pub [CachedRenderPipelineId; 3]);

/// The format of [`ViewScreenSpaceReflectionsTraceTexture`]. It packs each
/// ray's direction, hit distance and origin depth, and either its PDF
/// (stochastic mode) or its surface's roughness and blur shape (approximate
/// mode).
///
/// [`ViewScreenSpaceReflectionsTraceTexture`]: crate::ViewScreenSpaceReflectionsTraceTexture
pub(crate) const SSR_TRACE_TEXTURE_FORMAT: TextureFormat = TextureFormat::Rgba32Uint;

/// The format of the textures in [`ViewScreenSpaceReflectionsBlurTextures`],
/// except the tiles.
///
/// [`ViewScreenSpaceReflectionsBlurTextures`]: crate::ViewScreenSpaceReflectionsBlurTextures
pub(crate) const SSR_REFLECTION_PYRAMID_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Identifies a specific configuration of the SSR pipeline shader.
///
/// As a component of a view, this is the key of its composite pipeline.
#[derive(Component, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScreenSpaceReflectionsPipelineKey {
    mesh_pipeline_view_key: MeshPipelineViewLayoutKey,
    target_format: TextureFormat,
    use_depth_pyramid: bool,
    /// Whether a separate pass traces the rays: at reduced resolution, or in
    /// approximate mode.
    separate_trace_pass: bool,
    /// Whether [`ScreenSpaceReflections::mode`](crate::ScreenSpaceReflections::mode) is
    /// [`ScreenSpaceReflectionsMode::Approximate`](crate::ScreenSpaceReflectionsMode::Approximate).
    approximate: bool,
    /// Whether hits sample the previous frame's antialiased color.
    pub(crate) history: bool,
    /// Which of the passes this pipeline is for.
    pass: ScreenSpaceReflectionsPass,
}

/// The passes that the SSR pipeline shader is specialized for.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScreenSpaceReflectionsPass {
    /// Traces rays to a texture.
    Trace,
    /// Blurs mip levels 2 and up, at a quarter of the trace resolution.
    BlurFar,
    /// Blurs mip level 1, at half the trace resolution, and adds the result of
    /// [`Self::BlurFar`].
    BlurWide,
    /// Blurs mip level 0, and adds the result of [`Self::BlurWide`].
    Blur,
    /// Composites the reflections, tracing them first if there's no trace pass.
    Composite,
}

impl ScreenSpaceReflectionsPipelineKey {
    /// The key of another pass of the same view, given that of its composite
    /// pass.
    pub(crate) fn for_pass(self, pass: ScreenSpaceReflectionsPass) -> Self {
        match pass {
            ScreenSpaceReflectionsPass::Trace | ScreenSpaceReflectionsPass::Composite => {
                Self { pass, ..self }
            }
            // The blur passes don't use these, so fix them to avoid compiling
            // duplicate pipelines.
            ScreenSpaceReflectionsPass::BlurFar
            | ScreenSpaceReflectionsPass::BlurWide
            | ScreenSpaceReflectionsPass::Blur => Self {
                pass,
                target_format: SSR_REFLECTION_PYRAMID_FORMAT,
                use_depth_pyramid: false,
                history: false,
                ..self
            },
        }
    }

    /// What this pass binds.
    pub(crate) fn bindings(self) -> SsrBindings {
        let history = self.history;
        match self.pass {
            ScreenSpaceReflectionsPass::BlurFar
            | ScreenSpaceReflectionsPass::BlurWide
            | ScreenSpaceReflectionsPass::Blur => SsrBindings::Blur,
            ScreenSpaceReflectionsPass::Composite if self.approximate => {
                SsrBindings::CompositeApproximate { history }
            }
            ScreenSpaceReflectionsPass::Composite if self.separate_trace_pass => {
                SsrBindings::CompositeStochastic
            }
            ScreenSpaceReflectionsPass::Trace | ScreenSpaceReflectionsPass::Composite => {
                SsrBindings::Trace { history }
            }
        }
    }
}

/// What a pass binds in group 2.
///
/// All passes share the same binding numbers, but each binds only what it
/// reads, because devices may support no more than 16 sampled textures per
/// shader stage. Bevy's view bind group already uses up to 10 with an environment
/// map, TAA and SSAO, and more with other features.
#[derive(Clone, Copy)]
pub(crate) enum SsrBindings {
    /// The trace pass, or the composite pass when it traces the rays itself.
    Trace {
        /// Whether hits sample the previous frame.
        history: bool,
    },
    /// Both blur passes.
    Blur,
    /// The composite pass in approximate mode.
    CompositeApproximate {
        /// Whether hits sample the previous frame.
        history: bool,
    },
    /// The composite pass in stochastic mode with a separate trace pass.
    CompositeStochastic,
}

/// The layout for each of the [`SsrBindings`]. The render system creates the
/// matching bind groups.
struct SsrBindGroupLayouts {
    trace: BindGroupLayoutDescriptor,
    trace_history: BindGroupLayoutDescriptor,
    blur: BindGroupLayoutDescriptor,
    composite_approximate: BindGroupLayoutDescriptor,
    composite_approximate_history: BindGroupLayoutDescriptor,
    composite_stochastic: BindGroupLayoutDescriptor,
}

impl SsrBindGroupLayouts {
    fn new() -> Self {
        let filterable = TextureSampleType::Float { filterable: true };
        let unfilterable = TextureSampleType::Float { filterable: false };

        let color = (0, binding_types::texture_2d(filterable));
        let color_sampler = (1, binding_types::sampler(SamplerBindingType::Filtering));
        let depth_linear_sampler = (2, binding_types::sampler(SamplerBindingType::Filtering));
        let depth_nearest_sampler = (3, binding_types::sampler(SamplerBindingType::NonFiltering));
        let blue_noise = (4, binding_types::texture_2d_array(unfilterable));
        let depth_pyramid = (5, binding_types::texture_2d(unfilterable));
        let trace = (6, binding_types::texture_2d(TextureSampleType::Uint));
        let reflection_pyramid = (7, binding_types::texture_2d(filterable));
        let distance_pyramid = (8, binding_types::texture_2d(filterable));
        let settings = (
            9,
            binding_types::uniform_buffer::<ScreenSpaceReflectionsUniform>(true),
        );
        let tile_reach = (10, binding_types::texture_2d(unfilterable));
        let blur_near = (11, binding_types::texture_2d(filterable));
        let blur_all = (12, binding_types::texture_2d(filterable));
        let blur_width = (13, binding_types::texture_2d(filterable));
        let history = (14, binding_types::texture_2d(filterable));
        let blur_environment = (15, binding_types::texture_2d(filterable));

        let trace_entries = DynamicBindGroupLayoutEntries::new_with_indices(
            ShaderStages::FRAGMENT,
            (
                color,
                color_sampler,
                depth_linear_sampler,
                depth_nearest_sampler,
                blue_noise,
                depth_pyramid,
                settings,
            ),
        );
        let blur_entries = BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                color_sampler,
                depth_linear_sampler,
                depth_nearest_sampler,
                trace,
                reflection_pyramid,
                distance_pyramid,
                settings,
                tile_reach,
                blur_all,
                blur_width,
            ),
        );
        let composite_approximate_entries = DynamicBindGroupLayoutEntries::new_with_indices(
            ShaderStages::FRAGMENT,
            (
                color,
                color_sampler,
                depth_linear_sampler,
                depth_nearest_sampler,
                depth_pyramid,
                trace,
                settings,
                blur_near,
                blur_all,
                blur_width,
                blur_environment,
            ),
        );
        let composite_stochastic_entries = BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                color,
                color_sampler,
                depth_linear_sampler,
                depth_nearest_sampler,
                blue_noise,
                trace,
                settings,
            ),
        );

        Self {
            trace: BindGroupLayoutDescriptor::new("ssr_trace_bind_group_layout", &trace_entries),
            trace_history: BindGroupLayoutDescriptor::new(
                "ssr_trace_history_bind_group_layout",
                &trace_entries.extend_with_indices((history,)),
            ),
            blur: BindGroupLayoutDescriptor::new("ssr_blur_bind_group_layout", &blur_entries),
            composite_approximate: BindGroupLayoutDescriptor::new(
                "ssr_composite_approximate_bind_group_layout",
                &composite_approximate_entries,
            ),
            composite_approximate_history: BindGroupLayoutDescriptor::new(
                "ssr_composite_approximate_history_bind_group_layout",
                &composite_approximate_entries.extend_with_indices((history,)),
            ),
            composite_stochastic: BindGroupLayoutDescriptor::new(
                "ssr_composite_stochastic_bind_group_layout",
                &composite_stochastic_entries,
            ),
        }
    }

    fn get(&self, bindings: SsrBindings) -> &BindGroupLayoutDescriptor {
        match bindings {
            SsrBindings::Trace { history: false } => &self.trace,
            SsrBindings::Trace { history: true } => &self.trace_history,
            SsrBindings::Blur => &self.blur,
            SsrBindings::CompositeApproximate { history: false } => &self.composite_approximate,
            SsrBindings::CompositeApproximate { history: true } => {
                &self.composite_approximate_history
            }
            SsrBindings::CompositeStochastic => &self.composite_stochastic,
        }
    }
}

/// Which of Bevy's feature-gated lookup textures are available, for the shader
/// defs of the shaders imported from Bevy.
#[derive(Resource, Clone, Copy)]
pub(crate) struct SsrBevyFeatures {
    bluenoise_texture: bool,
    dfg_lut: bool,
    area_light_luts: bool,
}

impl SsrBevyFeatures {
    /// Detects the features that Bevy was built with, which a crate outside of
    /// Bevy can't check with `cfg!`.
    ///
    /// Bevy inserts placeholder textures for disabled features. The shader defs
    /// must match the bound textures.
    pub(crate) fn detect(main_world: &World, render_world: &World) -> Self {
        let images = main_world.resource::<Assets<Image>>();
        let label = |handle: &Handle<Image>| {
            images
                .get(handle)
                .and_then(|image| image.texture_descriptor.label)
        };
        Self {
            bluenoise_texture: render_world
                .get_resource::<Bluenoise>()
                .is_some_and(|bluenoise| label(&bluenoise.texture) == Some("bluenoise")),
            dfg_lut: render_world
                .get_resource::<DfgLut>()
                .is_some_and(|lut| lut.texture != Handle::default()),
            area_light_luts: render_world
                .get_resource::<AreaLightLuts>()
                .is_some_and(|luts| label(&luts.image) == Some("area_light_luts")),
        }
    }
}

/// Information relating to the render pipelines of the trace, blur and
/// composite passes.
#[derive(Resource)]
pub struct ScreenSpaceReflectionsPipeline {
    mesh_view_layouts: MeshPipelineViewLayouts,
    pub(crate) color_sampler: Sampler,
    pub(crate) depth_linear_sampler: Sampler,
    pub(crate) depth_nearest_sampler: Sampler,
    bind_group_layouts: SsrBindGroupLayouts,
    binding_arrays_are_usable: bool,
    bevy_features: SsrBevyFeatures,
    fullscreen_shader: FullscreenShader,
    trace_shader: Handle<Shader>,
    blur_shader: Handle<Shader>,
    composite_shader: Handle<Shader>,
}

impl ScreenSpaceReflectionsPipeline {
    /// The layout of a pass's bind group 2.
    pub(crate) fn bind_group_layout(&self, bindings: SsrBindings) -> &BindGroupLayoutDescriptor {
        self.bind_group_layouts.get(bindings)
    }

    /// The layouts of a pipeline's bind groups.
    fn layouts(&self, key: ScreenSpaceReflectionsPipelineKey) -> Vec<BindGroupLayoutDescriptor> {
        let view_layout = self
            .mesh_view_layouts
            .get_view_layout(key.mesh_pipeline_view_key);
        vec![
            view_layout.main_layout,
            view_layout.binding_array_layout,
            self.bind_group_layout(key.bindings()).clone(),
        ]
    }

    /// The number of sampled textures that a pipeline binds, which devices limit.
    /// Binding arrays have a limit of their own.
    fn sampled_texture_count(&self, key: ScreenSpaceReflectionsPipelineKey) -> usize {
        self.layouts(key)
            .iter()
            .flat_map(|layout| &layout.entries)
            .filter(|entry| {
                matches!(entry.ty, BindingType::Texture { .. })
                    && entry.count.is_none()
                    && entry.visibility.contains(ShaderStages::FRAGMENT)
            })
            .count()
    }
}

/// The pipelines of `depth_pyramid.wesl`.
#[derive(Resource)]
pub struct SsrDepthPyramidPipelines {
    pub(crate) first_layout: BindGroupLayoutDescriptor,
    pub(crate) downsample_layout: BindGroupLayoutDescriptor,
    /// Downsamples the depth prepass to the first 4 mip levels.
    pub(crate) first: CachedComputePipelineId,
    /// Downsamples the last of those to the other 4.
    pub(crate) downsample: CachedComputePipelineId,
}

/// The pipelines of `reflection_pyramid.wesl`.
#[derive(Resource)]
pub struct SsrReflectionPyramidPipelines {
    pub(crate) first_layout: BindGroupLayoutDescriptor,
    pub(crate) layout: BindGroupLayoutDescriptor,
    /// Downsamples mip level 0 to level 1, and finds the maximum reach per tile.
    pub(crate) first: CachedComputePipelineId,
    /// Downsamples any further mip level to the next.
    pub(crate) downsample: CachedComputePipelineId,
}

/// The pipelines of `ssr_tiles.wesl`.
#[derive(Resource)]
pub struct SsrTilePipelines {
    pub(crate) layout: BindGroupLayoutDescriptor,
    /// Dilates the maximum reach per tile along rows, and then along columns.
    pub(crate) ids: [CachedComputePipelineId; 2],
}

pub(crate) fn init_screen_space_reflections_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    mesh_pipeline: Res<MeshPipeline>,
    bevy_features: Res<SsrBevyFeatures>,
    mesh_view_layouts: Res<MeshPipelineViewLayouts>,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
) {
    let color_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: "SSR color sampler".into(),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Nearest,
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

    commands.insert_resource(ScreenSpaceReflectionsPipeline {
        mesh_view_layouts: mesh_view_layouts.clone(),
        color_sampler,
        depth_linear_sampler,
        depth_nearest_sampler,
        bind_group_layouts: SsrBindGroupLayouts::new(),
        binding_arrays_are_usable: mesh_pipeline.binding_arrays_are_usable,
        bevy_features: *bevy_features,
        fullscreen_shader: fullscreen_shader.clone(),
        trace_shader: load_embedded_asset!(asset_server.as_ref(), "trace.wesl"),
        blur_shader: load_embedded_asset!(asset_server.as_ref(), "blur.wesl"),
        composite_shader: load_embedded_asset!(asset_server.as_ref(), "ssr.wesl"),
    });
}

pub(crate) fn init_ssr_depth_pyramid_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let destination =
        binding_types::texture_storage_2d(TextureFormat::R32Float, StorageTextureAccess::WriteOnly);
    let layout = |label: &'static str, source| {
        BindGroupLayoutDescriptor::new(
            label,
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (source, destination, destination, destination, destination),
            ),
        )
    };
    let first_layout = layout(
        "SSR depth pyramid first levels bind group layout",
        binding_types::texture_depth_2d(),
    );
    let downsample_layout = layout(
        "SSR depth pyramid downsample bind group layout",
        binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
    );
    let shader = load_embedded_asset!(asset_server.as_ref(), "depth_pyramid.wesl");
    let first = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("SSR depth pyramid first levels pipeline".into()),
        layout: vec![first_layout.clone()],
        shader: shader.clone(),
        shader_defs: vec!["FIRST_LEVELS".into()],
        ..default()
    });
    let downsample = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("SSR depth pyramid downsample pipeline".into()),
        layout: vec![downsample_layout.clone()],
        shader,
        ..default()
    });

    commands.insert_resource(SsrDepthPyramidPipelines {
        first_layout,
        downsample_layout,
        first,
        downsample,
    });
}

pub(crate) fn init_ssr_reflection_pyramid_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let source = binding_types::texture_2d(TextureSampleType::Float { filterable: true });
    let destination =
        |format| binding_types::texture_storage_2d(format, StorageTextureAccess::WriteOnly);
    let pyramid_destination = destination(SSR_REFLECTION_PYRAMID_FORMAT);
    let layout_entries = DynamicBindGroupLayoutEntries::sequential(
        ShaderStages::COMPUTE,
        (
            source,
            pyramid_destination,
            source,
            pyramid_destination,
            binding_types::sampler(SamplerBindingType::Filtering),
        ),
    );
    let layout =
        BindGroupLayoutDescriptor::new("SSR reflection pyramid bind group layout", &layout_entries);
    let first_layout = BindGroupLayoutDescriptor::new(
        "SSR reflection pyramid first level bind group layout",
        &layout_entries.extend_sequential((destination(TextureFormat::R32Float),)),
    );
    let shader = load_embedded_asset!(asset_server.as_ref(), "reflection_pyramid.wesl");
    let first = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("SSR reflection pyramid first level pipeline".into()),
        layout: vec![first_layout.clone()],
        shader: shader.clone(),
        shader_defs: vec!["FIRST_LEVEL".into()],
        ..default()
    });
    let downsample = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("SSR reflection pyramid pipeline".into()),
        layout: vec![layout.clone()],
        shader,
        ..default()
    });

    commands.insert_resource(SsrReflectionPyramidPipelines {
        first_layout,
        layout,
        first,
        downsample,
    });
}

pub(crate) fn init_ssr_tile_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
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
    let shader = load_embedded_asset!(asset_server.as_ref(), "ssr_tiles.wesl");
    let ids = ["tile_dilate_x", "tile_dilate_y"].map(|entry| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("SSR {entry} pipeline").into()),
            layout: vec![layout.clone()],
            shader: shader.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    });

    commands.insert_resource(SsrTilePipelines { layout, ids });
}

/// Sets up screen space reflection pipelines for each applicable view.
pub fn prepare_ssr_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    view_key_cache: Res<ViewKeyCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<ScreenSpaceReflectionsPipeline>>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    render_device: Res<RenderDevice>,
    views: Query<(
        Entity,
        &ExtractedView,
        &ScreenSpaceReflectionsUniform,
        Has<SsrHistorySource>,
        Has<DepthPrepass>,
        Has<DeferredPrepass>,
    )>,
) {
    for (entity, extracted_view, ssr_uniform, taa, depth_prepass, deferred_prepass) in &views {
        // The pipelines read the prepass textures, so remove them if a view stops
        // rendering those.
        if !depth_prepass || !deferred_prepass {
            remove_pipelines(&mut commands, entity);
            continue;
        }
        let Some(view_key) = view_key_cache.get(&extracted_view.retained_view_entity) else {
            continue;
        };
        let key = ScreenSpaceReflectionsPipelineKey {
            mesh_pipeline_view_key: (*view_key).into(),
            target_format: extracted_view.target_format,
            use_depth_pyramid: ssr_uniform.depth_pyramid_max_steps > 0,
            separate_trace_pass: ssr_uniform.resolution_scale > 1 || ssr_uniform.approximate != 0,
            approximate: ssr_uniform.approximate != 0,
            history: taa && ssr_uniform.approximate != 0,
            pass: ScreenSpaceReflectionsPass::Composite,
        };
        // No other pass binds more textures than the composite pass.
        let max_textures = render_device.limits().max_sampled_textures_per_shader_stage as usize;
        let texture_count = ssr_pipeline.sampled_texture_count(key);
        if texture_count > max_textures {
            warn_once!(
                "Screen space reflections are disabled, because they need {texture_count} textures \
                with this camera's other effects, and this device supports {max_textures}."
            );
            remove_pipelines(&mut commands, entity);
            continue;
        }
        let pipeline_id = pipelines.specialize(&pipeline_cache, &ssr_pipeline, key);

        // Note which pipeline was used.
        commands
            .entity(entity)
            .insert((key, ScreenSpaceReflectionsPipelineId(pipeline_id)));

        // At reduced resolution or in approximate mode, a separate pass traces
        // the rays.
        if key.separate_trace_pass {
            let trace_pipeline_id = pipelines.specialize(
                &pipeline_cache,
                &ssr_pipeline,
                key.for_pass(ScreenSpaceReflectionsPass::Trace),
            );
            commands
                .entity(entity)
                .insert(ScreenSpaceReflectionsTracePipelineId(trace_pipeline_id));
        } else {
            commands
                .entity(entity)
                .remove::<ScreenSpaceReflectionsTracePipelineId>();
        }

        // In approximate mode, separate passes blur the reflections.
        if key.approximate {
            let blur_pipeline_ids = [
                ScreenSpaceReflectionsPass::BlurFar,
                ScreenSpaceReflectionsPass::BlurWide,
                ScreenSpaceReflectionsPass::Blur,
            ]
            .map(|pass| pipelines.specialize(&pipeline_cache, &ssr_pipeline, key.for_pass(pass)));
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

/// Turns off screen space reflections for a view.
fn remove_pipelines(commands: &mut Commands, view: Entity) {
    commands.entity(view).remove::<(
        ScreenSpaceReflectionsPipelineKey,
        ScreenSpaceReflectionsPipelineId,
        ScreenSpaceReflectionsTracePipelineId,
        ScreenSpaceReflectionsBlurPipelineIds,
    )>();
}

impl SpecializedRenderPipeline for ScreenSpaceReflectionsPipeline {
    type Key = ScreenSpaceReflectionsPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        // Not `SCREEN_SPACE_REFLECTIONS`: that's Bevy's own SSR, whose settings
        // are in the view bind group. This plugin's are in its own.
        let mut shader_defs = vec!["DEPTH_PREPASS".into(), "DEFERRED_PREPASS".into()];

        // Bevy's deferred lighting pass applies SSAO to the environment map's
        // specular light. This pass replaces that light, so it needs the same
        // occlusion.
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

        if key.separate_trace_pass && key.pass != ScreenSpaceReflectionsPass::Trace {
            shader_defs.push("SSR_READ_TRACE".into());
        }
        if matches!(
            key.pass,
            ScreenSpaceReflectionsPass::BlurFar | ScreenSpaceReflectionsPass::BlurWide
        ) {
            shader_defs.push("SSR_BLUR_WIDE".into());
        }
        if key.pass == ScreenSpaceReflectionsPass::BlurFar {
            shader_defs.push("SSR_BLUR_FAR".into());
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

        // Bevy's deferred lighting pass always enables this too, so the
        // clearcoat's environment light that this pass replaces matches what
        // was added.
        shader_defs.push("STANDARD_MATERIAL_CLEARCOAT".into());

        let (label, shader) = match key.pass {
            ScreenSpaceReflectionsPass::Trace => ("SSR trace pipeline", &self.trace_shader),
            ScreenSpaceReflectionsPass::BlurFar => ("SSR far blur pipeline", &self.blur_shader),
            ScreenSpaceReflectionsPass::BlurWide => ("SSR wide blur pipeline", &self.blur_shader),
            ScreenSpaceReflectionsPass::Blur => ("SSR blur pipeline", &self.blur_shader),
            ScreenSpaceReflectionsPass::Composite => ("SSR pipeline", &self.composite_shader),
        };

        RenderPipelineDescriptor {
            label: Some(label.into()),
            layout: self.layouts(key),
            vertex: self.fullscreen_shader.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: shader.clone(),
                shader_defs,
                targets: match key.pass {
                    // The rays, and mip level 0 of the reflection and distance
                    // pyramids.
                    ScreenSpaceReflectionsPass::Trace if key.approximate => vec![
                        SSR_TRACE_TEXTURE_FORMAT,
                        SSR_REFLECTION_PYRAMID_FORMAT,
                        SSR_REFLECTION_PYRAMID_FORMAT,
                    ],
                    ScreenSpaceReflectionsPass::Trace => vec![SSR_TRACE_TEXTURE_FORMAT],
                    ScreenSpaceReflectionsPass::BlurFar | ScreenSpaceReflectionsPass::BlurWide => {
                        vec![SSR_REFLECTION_PYRAMID_FORMAT; 2]
                    }
                    ScreenSpaceReflectionsPass::Blur => vec![SSR_REFLECTION_PYRAMID_FORMAT; 4],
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
