use bevy::{
    core_pipeline::prepass::{
        PreviousViewUniformOffset, PreviousViewUniforms, ViewPrepassTextures,
    },
    ecs::system::Res,
    pbr::{Bluenoise, MeshViewBindGroup},
    prelude::default,
    render::{
        diagnostic::RecordDiagnostics,
        render_asset::RenderAssets,
        render_resource::{
            BindGroupEntries, BindGroupEntry, BindingResource, ComputePass, ComputePassDescriptor,
            ComputePipeline, DynamicBindGroupEntries, Extent3d, Operations, PipelineCache,
            RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, TextureView,
            TextureViewDescriptor, TextureViewDimension,
        },
        renderer::{RenderContext, ViewQuery},
        texture::{FallbackImage, FallbackImageZero, GpuImage},
        view::ViewTarget,
    },
};

use crate::{
    ScreenSpaceReflectionsBlurPipelineIds, ScreenSpaceReflectionsBuffer,
    ScreenSpaceReflectionsPass, ScreenSpaceReflectionsPipeline, ScreenSpaceReflectionsPipelineId,
    ScreenSpaceReflectionsPipelineKey, ScreenSpaceReflectionsTracePipelineId, SsrTimestamps,
    ViewScreenSpaceReflectionsBlurTextures, ViewScreenSpaceReflectionsDepthPyramid,
    ViewScreenSpaceReflectionsHistoryTexture, ViewScreenSpaceReflectionsTraceTexture,
    ViewScreenSpaceReflectionsUniformOffset,
    pipeline::{
        SsrBindings, SsrDepthPyramidPipelines, SsrReflectionPyramidPipelines, SsrTilePipelines,
    },
};

/// Traces, blurs and composites screen-space reflections for a view.
pub fn screen_space_reflections(
    view: ViewQuery<(
        &ViewTarget,
        &MeshViewBindGroup,
        &ViewScreenSpaceReflectionsUniformOffset,
        &ScreenSpaceReflectionsPipelineKey,
        &ScreenSpaceReflectionsPipelineId,
        Option<&ScreenSpaceReflectionsTracePipelineId>,
        Option<&ScreenSpaceReflectionsBlurPipelineIds>,
        Option<&ViewScreenSpaceReflectionsDepthPyramid>,
        Option<&ViewScreenSpaceReflectionsTraceTexture>,
        Option<&ViewScreenSpaceReflectionsBlurTextures>,
        Option<&ViewScreenSpaceReflectionsHistoryTexture>,
        &ViewPrepassTextures,
        &PreviousViewUniformOffset,
    )>,
    pipeline_cache: Res<PipelineCache>,
    ssr_pipeline: Res<ScreenSpaceReflectionsPipeline>,
    depth_pyramid_pipelines: Res<SsrDepthPyramidPipelines>,
    reflection_pyramid_pipelines: Res<SsrReflectionPyramidPipelines>,
    tile_pipelines: Res<SsrTilePipelines>,
    ssr_settings_buffer: Res<ScreenSpaceReflectionsBuffer>,
    previous_view_uniforms: Res<PreviousViewUniforms>,
    bluenoise: Res<Bluenoise>,
    render_images: Res<RenderAssets<GpuImage>>,
    fallback_image: Res<FallbackImage>,
    fallback_image_zero: Res<FallbackImageZero>,
    timestamps: Option<Res<SsrTimestamps>>,
    mut ctx: RenderContext,
) {
    let (
        view_target,
        view_bind_group,
        settings_offset,
        &key,
        composite_pipeline_id,
        trace_pipeline_id,
        blur_pipeline_ids,
        depth_pyramid,
        trace_texture,
        blur_textures,
        history,
        prepass_textures,
        previous_view_offset,
    ) = view.into_inner();
    let timestamps = timestamps.as_deref();

    // Returning after `post_process_write` would leave the view with a texture that nothing
    // was drawn to.
    let Some(settings) = ssr_settings_buffer.binding() else {
        return;
    };
    let Some(previous_view) = previous_view_uniforms.uniforms.binding() else {
        return;
    };
    let previous_depth = prepass_textures.previous_depth_only_view();
    if key.sample_history && previous_depth.is_none() {
        return;
    }
    let Some(composite_pipeline) = pipeline_cache.get_render_pipeline(**composite_pipeline_id)
    else {
        return;
    };
    let Some(stbn_texture) = render_images.get(&bluenoise.texture) else {
        return;
    };
    let depth_pyramid_pass = match depth_pyramid {
        Some(depth_pyramid) => {
            let Some(pass) =
                DepthPyramidPass::new(depth_pyramid, &pipeline_cache, &depth_pyramid_pipelines)
            else {
                return;
            };
            Some(pass)
        }
        None => None,
    };
    let get_trace_pass = || TracePass::new(trace_texture?, trace_pipeline_id?, &pipeline_cache);
    let get_blur_passes = || {
        BlurPasses::new(
            blur_textures?,
            blur_pipeline_ids?,
            &pipeline_cache,
            &reflection_pyramid_pipelines,
            &tile_pipelines,
        )
    };
    let passes = match key.bindings() {
        SsrBindings::CompositeApproximate { .. } => {
            let (Some(trace), Some(blur)) = (get_trace_pass(), get_blur_passes()) else {
                return;
            };
            SsrPasses::Approximate { trace, blur }
        }
        SsrBindings::CompositeStochastic => {
            let Some(trace) = get_trace_pass() else {
                return;
            };
            SsrPasses::Stochastic { trace }
        }
        SsrBindings::Trace | SsrBindings::TraceApproximate { .. } | SsrBindings::Blur => {
            SsrPasses::Composite
        }
    };

    if let Some(pass) = &depth_pyramid_pass {
        pass.run(&mut ctx, timestamps);
    }

    let postprocess = view_target.post_process_write();

    let stbn_view = stbn_texture.texture.create_view(&TextureViewDescriptor {
        label: Some("ssr_stbn_view"),
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    let zero_view = &fallback_image_zero.texture_view;
    let view = SsrView {
        pipeline_cache: &pipeline_cache,
        ssr_pipeline: &ssr_pipeline,
        timestamps,
        view_bind_group,
        settings,
        settings_offset: settings_offset.0,
        key,
        color: postprocess.source,
        stbn: &stbn_view,
        depth_pyramid: depth_pyramid.map_or(&fallback_image.d2.texture_view, |depth_pyramid| {
            &depth_pyramid.pyramid.all_mips
        }),
        history: history.map_or(zero_view, |history| &history.view),
        previous_depth,
        previous_view,
        previous_view_offset: previous_view_offset.offset,
        placeholder: zero_view,
    };

    match &passes {
        SsrPasses::Composite => {}
        SsrPasses::Stochastic { trace } => {
            view.trace(
                &mut ctx,
                trace,
                &view.trace_entries(),
                &[&trace.texture.default_view],
            );
        }
        SsrPasses::Approximate { trace, blur } => {
            let targets = [
                &trace.texture.default_view,
                &blur.textures.reflection.mip_views[0],
                &blur.textures.distance.mip_views[0],
            ];
            view.trace_rough(&mut ctx, blur);
            view.trace(
                &mut ctx,
                trace,
                &view.trace_approximate_entries(blur),
                &targets,
            );
            blur.build_pyramids(&mut ctx, timestamps);
            view.blur(&mut ctx, trace, blur);
        }
    }
    view.composite(
        &mut ctx,
        composite_pipeline,
        &passes,
        postprocess.destination,
    );
}

enum SsrPasses<'a> {
    Composite,
    Stochastic {
        trace: TracePass<'a>,
    },
    Approximate {
        trace: TracePass<'a>,
        blur: BlurPasses<'a>,
    },
}

struct DepthPyramidPass<'a> {
    depth_pyramid: &'a ViewScreenSpaceReflectionsDepthPyramid,
    first_pipeline: &'a ComputePipeline,
    downsample_pipeline: &'a ComputePipeline,
}

impl<'a> DepthPyramidPass<'a> {
    fn new(
        depth_pyramid: &'a ViewScreenSpaceReflectionsDepthPyramid,
        pipeline_cache: &'a PipelineCache,
        pipelines: &SsrDepthPyramidPipelines,
    ) -> Option<Self> {
        Some(Self {
            depth_pyramid,
            first_pipeline: pipeline_cache.get_compute_pipeline(pipelines.first)?,
            downsample_pipeline: pipeline_cache.get_compute_pipeline(pipelines.downsample)?,
        })
    }

    fn run(&self, ctx: &mut RenderContext, timestamps: Option<&SsrTimestamps>) {
        run_compute_pass(ctx, timestamps, "ssr_depth_pyramid", |pass| {
            let ViewScreenSpaceReflectionsDepthPyramid {
                pyramid,
                bind_groups,
            } = self.depth_pyramid;
            let [first, downsample] = bind_groups;
            pass.set_pipeline(self.first_pipeline);
            pass.set_bind_group(0, first, &[]);
            dispatch_8x8(pass, pyramid.mip_sizes[0]);
            pass.set_pipeline(self.downsample_pipeline);
            pass.set_bind_group(0, downsample, &[]);
            dispatch_8x8(pass, pyramid.mip_sizes[4]);
        });
    }
}

struct TracePass<'a> {
    texture: &'a ViewScreenSpaceReflectionsTraceTexture,
    pipeline: &'a RenderPipeline,
}

impl<'a> TracePass<'a> {
    fn new(
        texture: &'a ViewScreenSpaceReflectionsTraceTexture,
        pipeline_id: &ScreenSpaceReflectionsTracePipelineId,
        pipeline_cache: &'a PipelineCache,
    ) -> Option<Self> {
        Some(Self {
            texture,
            pipeline: pipeline_cache.get_render_pipeline(**pipeline_id)?,
        })
    }
}

struct BlurPasses<'a> {
    textures: &'a ViewScreenSpaceReflectionsBlurTextures,
    first_pyramid_pipeline: &'a ComputePipeline,
    pyramid_pipeline: &'a ComputePipeline,
    tile_pipelines: [&'a ComputePipeline; 2],
    rough_trace_pipeline: &'a RenderPipeline,
    far_pipeline: &'a RenderPipeline,
    wide_pipeline: &'a RenderPipeline,
    pipeline: &'a RenderPipeline,
}

impl<'a> BlurPasses<'a> {
    fn new(
        textures: &'a ViewScreenSpaceReflectionsBlurTextures,
        pipeline_ids: &ScreenSpaceReflectionsBlurPipelineIds,
        pipeline_cache: &'a PipelineCache,
        pyramid_pipelines: &SsrReflectionPyramidPipelines,
        tile_pipelines: &SsrTilePipelines,
    ) -> Option<Self> {
        let [rough_trace, far, wide, blur] = **pipeline_ids;
        let [dilate_x, dilate_y] = tile_pipelines.ids;
        Some(Self {
            textures,
            first_pyramid_pipeline: pipeline_cache.get_compute_pipeline(pyramid_pipelines.first)?,
            pyramid_pipeline: pipeline_cache.get_compute_pipeline(pyramid_pipelines.downsample)?,
            tile_pipelines: [
                pipeline_cache.get_compute_pipeline(dilate_x)?,
                pipeline_cache.get_compute_pipeline(dilate_y)?,
            ],
            rough_trace_pipeline: pipeline_cache.get_render_pipeline(rough_trace)?,
            far_pipeline: pipeline_cache.get_render_pipeline(far)?,
            wide_pipeline: pipeline_cache.get_render_pipeline(wide)?,
            pipeline: pipeline_cache.get_render_pipeline(blur)?,
        })
    }

    fn build_pyramids(&self, ctx: &mut RenderContext, timestamps: Option<&SsrTimestamps>) {
        let textures = self.textures;
        run_compute_pass(ctx, timestamps, "ssr_reflection_pyramid", |pass| {
            for (index, (bind_group, &size)) in textures
                .bind_groups
                .iter()
                .zip(&textures.reflection.mip_sizes[1..])
                .enumerate()
            {
                if index == 0 {
                    pass.set_pipeline(self.first_pyramid_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.dispatch_workgroups(
                        textures.tile_count.width,
                        textures.tile_count.height,
                        1,
                    );
                } else {
                    pass.set_pipeline(self.pyramid_pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    dispatch_8x8(pass, size);
                }
            }
            for (pipeline, bind_group) in self.tile_pipelines.iter().zip(&textures.tile_bind_groups)
            {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                dispatch_8x8(pass, textures.tile_count);
            }
        });
    }
}

struct SsrView<'a> {
    pipeline_cache: &'a PipelineCache,
    ssr_pipeline: &'a ScreenSpaceReflectionsPipeline,
    timestamps: Option<&'a SsrTimestamps>,
    view_bind_group: &'a MeshViewBindGroup,
    settings: BindingResource<'a>,
    settings_offset: u32,
    key: ScreenSpaceReflectionsPipelineKey,
    color: &'a TextureView,
    stbn: &'a TextureView,
    depth_pyramid: &'a TextureView,
    history: &'a TextureView,
    previous_depth: Option<&'a TextureView>,
    previous_view: BindingResource<'a>,
    previous_view_offset: u32,
    placeholder: &'a TextureView,
}

impl SsrView<'_> {
    fn trace_rough(&self, ctx: &mut RenderContext, blur: &BlurPasses) {
        self.draw(
            ctx,
            "ssr_trace_rough",
            ScreenSpaceReflectionsPass::TraceRough,
            blur.rough_trace_pipeline,
            &self.trace_entries(),
            &[&blur.textures.rough_trace],
        );
    }

    fn trace(
        &self,
        ctx: &mut RenderContext,
        trace: &TracePass,
        entries: &[BindGroupEntry],
        targets: &[&TextureView],
    ) {
        self.draw(
            ctx,
            "ssr_trace",
            ScreenSpaceReflectionsPass::Trace,
            trace.pipeline,
            entries,
            targets,
        );
    }

    fn blur(&self, ctx: &mut RenderContext, trace: &TracePass, blur: &BlurPasses) {
        let [far_hit, far_width] = &blur.textures.blur_far;
        self.draw(
            ctx,
            "ssr_blur_far",
            ScreenSpaceReflectionsPass::BlurFar,
            blur.far_pipeline,
            &self.blur_entries(trace, blur, [self.placeholder, self.placeholder]),
            &[far_hit, far_width],
        );
        let [wide_hit, wide_width] = &blur.textures.blur_wide;
        self.draw(
            ctx,
            "ssr_blur_wide",
            ScreenSpaceReflectionsPass::BlurWide,
            blur.wide_pipeline,
            &self.blur_entries(trace, blur, [far_hit, far_width]),
            &[wide_hit, wide_width],
        );
        self.draw(
            ctx,
            "ssr_blur",
            ScreenSpaceReflectionsPass::Blur,
            blur.pipeline,
            &self.blur_entries(trace, blur, [wide_hit, wide_width]),
            &blur.textures.blur.each_ref(),
        );
    }

    fn composite(
        &self,
        ctx: &mut RenderContext,
        pipeline: &RenderPipeline,
        passes: &SsrPasses,
        target: &TextureView,
    ) {
        let entries = match passes {
            SsrPasses::Composite => self.trace_entries(),
            SsrPasses::Stochastic { trace } => self.composite_stochastic_entries(trace),
            SsrPasses::Approximate { trace, blur } => {
                self.composite_approximate_entries(trace, blur)
            }
        };
        self.draw(
            ctx,
            "ssr",
            ScreenSpaceReflectionsPass::Composite,
            pipeline,
            &entries,
            &[target],
        );
    }

    fn trace_entries(&self) -> DynamicBindGroupEntries<'_> {
        DynamicBindGroupEntries::new_with_indices((
            (0, self.color),
            (1, &self.ssr_pipeline.color_sampler),
            (2, &self.ssr_pipeline.depth_linear_sampler),
            (3, &self.ssr_pipeline.depth_nearest_sampler),
            (4, self.stbn),
            (5, self.depth_pyramid),
            (9, self.settings.clone()),
        ))
    }

    fn trace_approximate_entries<'a>(
        &'a self,
        blur: &BlurPasses<'a>,
    ) -> DynamicBindGroupEntries<'a> {
        let entries = self
            .trace_entries()
            .extend_with_indices(((6, &blur.textures.rough_trace),));
        self.with_history(entries)
    }

    fn blur_entries<'a>(
        &'a self,
        trace: &TracePass<'a>,
        blur: &BlurPasses<'a>,
        [wide_hit, wide_width]: [&'a TextureView; 2],
    ) -> BindGroupEntries<'a, 8> {
        BindGroupEntries::with_indices((
            (1, &self.ssr_pipeline.color_sampler),
            (6, &trace.texture.default_view),
            (7, &blur.textures.reflection.all_mips),
            (8, &blur.textures.distance.all_mips),
            (9, self.settings.clone()),
            (10, &blur.textures.tile_reach),
            (12, wide_hit),
            (13, wide_width),
        ))
    }

    fn composite_approximate_entries<'a>(
        &'a self,
        trace: &TracePass<'a>,
        blur: &BlurPasses<'a>,
    ) -> DynamicBindGroupEntries<'a> {
        let [near, all, width, environment] = &blur.textures.blur;
        let entries = DynamicBindGroupEntries::new_with_indices((
            (0, self.color),
            (1, &self.ssr_pipeline.color_sampler),
            (2, &self.ssr_pipeline.depth_linear_sampler),
            (3, &self.ssr_pipeline.depth_nearest_sampler),
            (5, self.depth_pyramid),
            (6, &trace.texture.default_view),
            (9, self.settings.clone()),
            (11, near),
            (12, all),
            (13, width),
            (15, environment),
        ));
        self.with_history(entries)
    }

    fn composite_stochastic_entries<'a>(
        &'a self,
        trace: &TracePass<'a>,
    ) -> DynamicBindGroupEntries<'a> {
        DynamicBindGroupEntries::new_with_indices((
            (0, self.color),
            (1, &self.ssr_pipeline.color_sampler),
            (4, self.stbn),
            (6, &trace.texture.default_view),
            (9, self.settings.clone()),
        ))
    }

    fn with_history<'a>(
        &'a self,
        entries: DynamicBindGroupEntries<'a>,
    ) -> DynamicBindGroupEntries<'a> {
        match self.previous_depth {
            Some(previous_depth) if self.key.sample_history => entries.extend_with_indices((
                (14, self.history),
                (16, previous_depth),
                (17, self.previous_view.clone()),
            )),
            _ => entries,
        }
    }

    fn draw(
        &self,
        ctx: &mut RenderContext,
        label: &'static str,
        pass: ScreenSpaceReflectionsPass,
        pipeline: &RenderPipeline,
        entries: &[BindGroupEntry],
        targets: &[&TextureView],
    ) {
        let bindings = self.key.for_pass(pass).bindings();
        let layout = self.ssr_pipeline.bind_group_layout(bindings);
        let bind_group = ctx.render_device().create_bind_group(
            label,
            &self.pipeline_cache.get_bind_group_layout(layout),
            entries,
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
        let mut descriptor = RenderPassDescriptor {
            label: Some(label),
            color_attachments: &color_attachments,
            ..default()
        };
        if let Some(timestamps) = self.timestamps {
            timestamps.0.render_pass(&mut descriptor);
        }

        let diagnostics = ctx.diagnostic_recorder();
        let diagnostics = diagnostics.as_deref();
        let mut render_pass = ctx.begin_tracked_render_pass(descriptor);
        let pass_span = diagnostics.pass_span(&mut render_pass, label);
        render_pass.set_render_pipeline(pipeline);
        render_pass.set_bind_group(
            0,
            &self.view_bind_group.main,
            &self.view_bind_group.main_offsets,
        );
        render_pass.set_bind_group(1, &self.view_bind_group.binding_array, &[]);
        let offsets = [self.settings_offset, self.previous_view_offset];
        let offset_count = if bindings.samples_history() { 2 } else { 1 };
        render_pass.set_bind_group(2, &bind_group, &offsets[..offset_count]);
        render_pass.draw(0..3, 0..1);
        pass_span.end(&mut render_pass);
    }
}

fn run_compute_pass(
    ctx: &mut RenderContext,
    timestamps: Option<&SsrTimestamps>,
    label: &'static str,
    record: impl FnOnce(&mut ComputePass),
) {
    let mut descriptor = ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    };
    if let Some(timestamps) = timestamps {
        timestamps.0.compute_pass(&mut descriptor);
    }
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = ctx.command_encoder().begin_compute_pass(&descriptor);
    let pass_span = diagnostics.pass_span(&mut pass, label);
    record(&mut pass);
    pass_span.end(&mut pass);
}

fn dispatch_8x8(pass: &mut ComputePass, size: Extent3d) {
    pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
}
