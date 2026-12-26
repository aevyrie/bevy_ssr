//! The previous frame, which approximate mode samples hit colors from.
//!
//! This is the only module that depends on Bevy's temporal antialiasing.

use bevy::{
    anti_alias::taa::{TemporalAntiAliasing, temporal_anti_alias},
    app::SubApp,
    asset::{AssetServer, load_embedded_asset},
    core_pipeline::{
        FullscreenShader,
        schedule::{Core3d, Core3dSystems},
    },
    ecs::{
        component::Component,
        entity::Entity,
        query::With,
        resource::Resource,
        schedule::IntoScheduleConfigs as _,
        system::{Commands, Query, Res},
    },
    prelude::default,
    render::{
        Render, RenderStartup, RenderSystems,
        diagnostic::RecordDiagnostics,
        render_resource::{
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
            CachedRenderPipelineId, ColorTargetState, ColorWrites, Extent3d, FragmentState,
            Operations, PipelineCache, RenderPassColorAttachment, RenderPassDescriptor,
            RenderPipelineDescriptor, ShaderStages, Texture, TextureDescriptor, TextureDimension,
            TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
            binding_types,
        },
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::ViewTarget,
    },
};

use crate::{ScreenSpaceReflectionsUniform, SsrTimestamps};

/// The component of views that have a history to sample.
pub(crate) type SsrHistorySource = TemporalAntiAliasing;

/// Adds the systems that keep the previous frame.
pub(crate) fn add_systems(render_app: &mut SubApp) {
    render_app
        .add_systems(RenderStartup, init_ssr_history_pipeline)
        .add_systems(
            Render,
            prepare_ssr_history.in_set(RenderSystems::PrepareResources),
        )
        .add_systems(
            Core3d,
            copy_ssr_history
                .after(temporal_anti_alias)
                .in_set(Core3dSystems::EarlyPostProcess),
        );
}

/// The format of [`ViewScreenSpaceReflectionsHistoryTexture`].
const SSR_HISTORY_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// The previous frame after temporal antialiasing, at half resolution, which
/// approximate mode samples hit colors from.
#[derive(Component)]
pub struct ViewScreenSpaceReflectionsHistoryTexture {
    texture: Texture,
    pub(crate) view: TextureView,
}

/// Creates the history texture for each view with approximate reflections and
/// temporal antialiasing, and removes it from the others, such as inactive
/// cameras.
fn prepare_ssr_history(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    views: Query<(
        Entity,
        Option<&ViewTarget>,
        &ScreenSpaceReflectionsUniform,
        Option<&SsrHistorySource>,
        Option<&ViewScreenSpaceReflectionsHistoryTexture>,
    )>,
) {
    for (entity, target, ssr, taa, history) in &views {
        // Without temporal antialiasing, hits sample the current frame instead.
        let Some((target, taa)) = target.zip(taa).filter(|_| ssr.approximate != 0) else {
            if history.is_some() {
                commands
                    .entity(entity)
                    .remove::<ViewScreenSpaceReflectionsHistoryTexture>();
            }
            continue;
        };
        let main = target.main_texture().size();
        let size = Extent3d {
            width: main.width.div_ceil(2),
            height: main.height.div_ceil(2),
            ..main
        };
        // New textures are zero-initialized, and an alpha of 0 marks the
        // history as invalid.
        if !taa.reset && history.is_some_and(|history| history.texture.size() == size) {
            continue;
        }
        let texture = render_device.create_texture(&TextureDescriptor {
            label: Some("ssr_history"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: SSR_HISTORY_FORMAT,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        commands
            .entity(entity)
            .insert(ViewScreenSpaceReflectionsHistoryTexture { texture, view });
    }
}

/// The pipeline of `ssr_history.wesl`.
#[derive(Resource)]
pub struct SsrHistoryPipeline {
    layout: BindGroupLayoutDescriptor,
    id: CachedRenderPipelineId,
}

fn init_ssr_history_pipeline(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
    histories: Query<Entity, With<ViewScreenSpaceReflectionsHistoryTexture>>,
) {
    // This also runs when recovering from a lost render device, whose textures
    // can't be used anymore.
    for entity in &histories {
        commands
            .entity(entity)
            .remove::<ViewScreenSpaceReflectionsHistoryTexture>();
    }

    let layout = BindGroupLayoutDescriptor::new(
        "ssr_history_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
                binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
            ),
        ),
    );
    let id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("ssr_history_pipeline".into()),
        layout: vec![layout.clone()],
        vertex: fullscreen_shader.to_vertex_state(),
        fragment: Some(FragmentState {
            shader: load_embedded_asset!(asset_server.as_ref(), "ssr_history.wesl"),
            targets: vec![Some(ColorTargetState {
                format: SSR_HISTORY_FORMAT,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        }),
        ..default()
    });
    commands.insert_resource(SsrHistoryPipeline { layout, id });
}

/// Copies the output of temporal antialiasing to
/// [`ViewScreenSpaceReflectionsHistoryTexture`], for the next frame.
pub fn copy_ssr_history(
    view: ViewQuery<(&ViewTarget, &ViewScreenSpaceReflectionsHistoryTexture)>,
    pipeline: Res<SsrHistoryPipeline>,
    pipeline_cache: Res<PipelineCache>,
    timestamps: Option<Res<SsrTimestamps>>,
    mut ctx: RenderContext,
) {
    let (target, history) = view.into_inner();
    let Some(render_pipeline) = pipeline_cache.get_render_pipeline(pipeline.id) else {
        return;
    };
    let bind_group = ctx.render_device().create_bind_group(
        "ssr_history_bind_group",
        &pipeline_cache.get_bind_group_layout(&pipeline.layout),
        &BindGroupEntries::sequential((
            target.main_texture_view(),
            target.main_texture_other_view(),
        )),
    );
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let color_attachments = [Some(RenderPassColorAttachment {
        view: &history.view,
        depth_slice: None,
        resolve_target: None,
        ops: Operations::default(),
    })];
    let mut descriptor = RenderPassDescriptor {
        label: Some("ssr_history"),
        color_attachments: &color_attachments,
        ..default()
    };
    if let Some(timestamps) = &timestamps {
        timestamps.0.render_pass(&mut descriptor);
    }
    let mut pass = ctx.begin_tracked_render_pass(descriptor);
    let pass_span = diagnostics.pass_span(&mut pass, "ssr_history");
    pass.set_render_pipeline(render_pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    pass.draw(0..3, 0..1);
    pass_span.end(&mut pass);
}
