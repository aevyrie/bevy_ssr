# Bevy screen-space reflections: Hi-Z and approximate mode

**Work in progress.**

Changes to Bevy's screen-space reflections, checked against path-traced Cycles references:

- a Hi-Z depth pyramid for the ray march, which finds thin and distant hits at the same cost;
- tracing at full, half or quarter resolution (half by default);
- an approximate mode, now the default, that blurs one mirror ray per pixel by the surface's roughness instead of tracing noisy random rays;
- a fix for clear coat reflections lost with SSR on.

Report: https://aevyrie.github.io/bevy_ssr/

The patch, `patch/ssr.diff`, applies to Bevy `main` at `d27c313cf` and changes only `bevy_pbr`:

```
git clone https://github.com/bevyengine/bevy
cd bevy
git checkout d27c313cf
git apply ../bevy_ssr/patch/ssr.diff
cargo run --release --example ssr
```

It still carries temporary test switches and a timing harness.
