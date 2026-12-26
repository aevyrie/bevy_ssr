//! The test harness behind the report: captures and times the `ssr` example's scene, and a few
//! others, as environment variables say. The README lists them.

mod capture;
mod env;
mod example;
mod scenes;
mod showroom;
mod timing;

use bevy::{asset::AssetPlugin, prelude::*};
use bevy_ssr::ScreenSpaceReflectionsPlugin;

fn main() -> AppExit {
    let mut plugins = DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Bevy Screen Space Reflections Harness".into(),
            ..default()
        }),
        ..default()
    });
    // The assets are the repository's, not this package's, where Bevy would look for them.
    if std::env::var_os("BEVY_ASSET_ROOT").is_none() {
        plugins = plugins.set(AssetPlugin {
            file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/../assets").into(),
            ..default()
        });
    }

    let capture = capture::Settings::from_env();
    if capture.is_some() {
        plugins = capture::render_offscreen(plugins);
    }
    let mut app = App::new();
    app.add_plugins((plugins, ScreenSpaceReflectionsPlugin, example::plugin));
    app.add_plugins(timing::plugin);
    if let Some(settings) = capture {
        capture::add(&mut app, settings);
    }
    app.run()
}
