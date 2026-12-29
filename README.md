# bevy_ssr: screen-space reflections for Bevy

**Work in progress.**

A standalone Bevy plugin for screen-space reflections (SSR), checked against path-traced Cycles references. It
runs on unmodified Bevy `main` and replaces Bevy's built-in SSR:

- a Hi-Z depth pyramid for the ray march, which finds thin and distant objects that fixed steps miss;
- tracing at full, half or quarter resolution (quarter by default);
- an approximate mode, the default, that traces mirror rays and blurs them by the surface's roughness instead of tracing
  noisy random rays. With temporal antialiasing, it samples the previous frame, so reflections can show other
  reflections;
- reflections of everything opaque, including what the forward pass draws;
- clear coat reflections, which Bevy's SSR loses (not in stochastic mode at full resolution);
- the environment map's reflection where rays miss is occluded by SSAO, as it is with SSR off.

Approximate mode usually takes more GPU time than stochastic mode. If speed matters most, use
`ScreenSpaceReflectionsMode::Stochastic` with temporal antialiasing.

Known limitations:

- Distance fog isn't applied to reflections, so in dense fog, they can be darker or brighter than the fog.
- Forward materials that skip the prepass get the reflections of the surface behind them.
- WebGL 2 isn't supported.
- The order relative to the atmosphere's sky pass is undefined.
- With temporal antialiasing, SSAO and an environment map together, it can exceed the 16 sampled textures that WebGPU
  guarantees. On devices that support no more, reflections are then disabled, with a warning.
- Bevy's temporal antialiasing doesn't support cameras whose viewport is smaller than the render target, so neither do
  reflections with it.
- In stochastic mode at full resolution, clear coats only reflect the environment map.

Report: https://aevyrie.github.io/bevy_ssr/

## Use

```toml
[dependencies]
bevy = { git = "https://github.com/bevyengine/bevy", rev = "d27c313cff6934fa9e178d40e3627a17a7c9e2a4" }
bevy_ssr = { git = "https://github.com/aevyrie/bevy_ssr" }
```

The plugin needs Rust 1.100 or later, and is pinned to this commit of Bevy's `main`. Write the `rev` exactly like this:
with another, even a shorter form of the same commit, Cargo builds a second Bevy, whose types don't match the plugin's.

```rust
use bevy::{pbr::DefaultOpaqueRendererMethod, prelude::*};
use bevy_ssr::{ScreenSpaceReflections, ScreenSpaceReflectionsPlugin};

App::new()
    // SSR needs deferred rendering.
    .insert_resource(DefaultOpaqueRendererMethod::deferred())
    .add_plugins((DefaultPlugins, ScreenSpaceReflectionsPlugin))
    // ...

// Deferred rendering doesn't support multisampling.
commands.spawn((Camera3d::default(), Msaa::Off, ScreenSpaceReflections::default()));
```

This is `bevy_ssr::ScreenSpaceReflections`, not Bevy's own component of the same name. Don't use both on one camera.

## Example

The `ssr` example needs [Bevy's dependencies](https://bevy.org/learn/quick-start/getting-started/setup/)
for your system, and the assets from a Bevy checkout at the commit above:

```
git clone https://github.com/aevyrie/bevy_ssr
git clone https://github.com/bevyengine/bevy
git -C bevy checkout d27c313cff6934fa9e178d40e3627a17a7c9e2a4
cd bevy_ssr
ln -s ../bevy/assets assets
cargo run --release --example ssr
```

Instead of making the link, you can set `BEVY_ASSET_ROOT` to the path of the Bevy checkout. W, A, S, D and the mouse
wheel move the camera.

## Harness

`harness/` is a package of its own that renders and times the scenes in the report. **You can't build it from this
repository alone:** it depends on `gpuq`, a private crate that queues GPU work, and expects it in `../gpuq`. The plugin
and the example don't need it.

```
SSR_SHOT=/tmp/cube.png cargo run --release --manifest-path harness/Cargo.toml
```

With `SSR_SHOT=<png path>`, it queues for the GPU, renders offscreen, saves an image and exits. Without, it opens a
window, and doesn't queue. It uses the same assets as the example. The `car` scene also needs
`scenes/free_1975_porsche_911_930_turbo.glb` in them, which isn't one of Bevy's.

Switches, such as `SSR_STILL`, are on when set to anything but `0`. A value that it can't read is an error.

| Variable | |
|---|---|
| `SSR_MODEL` | `cube` (the default), `helmet`, `mixed`, `capsules`, `columns` or `car` |
| `SSR_STILL` | the models don't turn |
| `SSR_CUBE_TURN` | quarter turns of the cube's texture, -1 by default |
| `SSR_COL_ROUGHNESS`, `SSR_COL_REFLECTANCE`, `SSR_COL_COLOR`, `SSR_COL_ENV` | `columns`: the plane's material, and the column's and the environment's colors, as `r,g,b` |
| `SSR_CAR_T`, `SSR_CAR_LOOK`, `SSR_CAR_METALLIC`, `SSR_NO_SPOTS` | `car`: the time along its camera moves, its own tonemapping and field of view, metallic paint, and no spotlights |
| `LF_CAM`, `LF_LOOK`, `LF_LAMP` | `car`: the camera's position and target, as `x,y,z`, and the lamps' radius |
| `SSR_GPU_TIMING`, `SSR_TIMING_WINDOW` | prints each pass's GPU time, over this many frames (600) |

These work only with `SSR_SHOT`, as does choosing between the example's own models with `SSR_MODEL`:

| Variable | |
|---|---|
| `SSR_SHOT_FRAME`, `SSR_SEQ`, `SSR_FRAMES` | the frame to save (120), how many from there on (1), and how many to render (300) |
| `SSR_BASE`, `SSR_BASE_ROUGHNESS` | `water` (the default), `metallic` or `red`, and the metallic one's roughness |
| `SSR_VIEW` | `steep`, `wide`, `mixed`, or the eye and its target, as `ex,ey,ez,lx,ly,lz` |
| `SSR_SIZE` | the image's size, `2560x1440` by default |
| `SSR_RES`, `SSR_MODE` | `full`, `half` or `quarter`; `approximate` or `stochastic` |
| `SSR_LINEAR`, `SSR_LINEAR_STEPS`, `SSR_BISECT`, `SSR_THICKNESS` | linear marching rather than the depth pyramid, and the march's settings |
| `SSR_OFF`, `SSR_DEFAULT_RANGES` | no reflections, or the component's default roughness ranges |
| `SSR_NO_TAA`, `SSR_TONEMAP_NONE` | no temporal antialiasing, no tonemapping |

## License

MIT or Apache-2.0, like Bevy, which much of this code comes from.
