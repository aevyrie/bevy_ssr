# bevy_ssr: screen-space reflections for Bevy

**Work in progress.**

A standalone Bevy plugin for screen-space reflections (SSR), checked against path-traced Cycles references. It
runs on unmodified Bevy `main` and replaces Bevy's built-in SSR:

- a Hi-Z depth pyramid for the ray march, which finds thin and distant hits at the same cost;
- tracing at full, half or quarter resolution (half by default);
- an approximate mode, the default, that blurs one mirror ray per pixel by the surface's roughness instead of tracing
  noisy random rays, and reads the last antialiased frame when temporal antialiasing is on;
- reflections of everything opaque, including what the forward pass draws;
- clear coat reflections, which Bevy's SSR loses;
- the environment map's reflection where rays miss is occluded by SSAO, as it is with SSR off.

Report: https://aevyrie.github.io/bevy_ssr/

## Use

```toml
[dependencies]
bevy_ssr = { git = "https://github.com/aevyrie/bevy_ssr" }
```

```rust
use bevy::{pbr::DefaultOpaqueRendererMethod, prelude::*};
use bevy_ssr::{ScreenSpaceReflections, ScreenSpaceReflectionsPlugin};

App::new()
    // SSR needs deferred rendering.
    .insert_resource(DefaultOpaqueRendererMethod::deferred())
    .add_plugins((DefaultPlugins, ScreenSpaceReflectionsPlugin))
    // ...
```

Then add `bevy_ssr::ScreenSpaceReflections` to a camera, instead of Bevy's own `ScreenSpaceReflections`. Don't use
both on one camera.

Bevy is pinned to `main` at `d27c313cf`; your app must use the same Bevy.

## Example

The `ssr` example needs Bevy's assets: link a Bevy checkout's `assets` folder here, then run it.

```
ln -s ../bevy/assets assets
cargo run --release --example ssr
```

It still carries the test scenes and timing harness behind the report. It queues its GPU work with
`gpuq`, a local tool, so it builds only next to a `gpuq` checkout for now.

## License

MIT or Apache-2.0, like Bevy, which much of this code comes from.
