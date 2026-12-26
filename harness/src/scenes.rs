//! The scenes that the example doesn't have.

use std::f32::consts::{FRAC_PI_2, TAU};

use bevy::{
    camera::Exposure,
    light::Skybox,
    math::{vec2, vec3},
    pbr::ScreenSpaceAmbientOcclusion,
    prelude::*,
};

use crate::env;

/// What the scene shows, from `SSR_MODEL`.
#[derive(Resource, Clone, Copy, Default, PartialEq)]
pub enum Model {
    /// The example's scene, showing its cube.
    #[default]
    Cube,
    /// The example's scene, showing its flight helmet.
    FlightHelmet,
    /// The example's scene, showing [`spawn_mixed`]'s metal objects.
    Mixed,
    /// The example's scene, showing its capsules.
    Capsules,
    /// [`spawn_columns`]'s scene.
    Columns,
    /// The car in its showroom, from [`crate::showroom`].
    Car,
}

impl Model {
    /// Reads `SSR_MODEL`. Only captures (`SSR_SHOT`) choose between the example's own models; in a
    /// window, its buttons do.
    pub fn from_env() -> Self {
        env::choice(
            "SSR_MODEL",
            &[
                ("cube", Model::Cube),
                ("helmet", Model::FlightHelmet),
                ("mixed", Model::Mixed),
                ("capsules", Model::Capsules),
                ("columns", Model::Columns),
                ("car", Model::Car),
            ],
        )
        .unwrap_or_default()
    }
}

/// A marker component for the mixed test scene of metal objects.
#[derive(Component)]
pub struct MixedSceneModel;

/// Spawns the mixed test scene: polished and rough metal objects close to each other, hidden until
/// they're chosen.
pub fn spawn_mixed(
    commands: &mut Commands,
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
    let along_z = Quat::from_rotation_x(FRAC_PI_2);

    // A polished back plate.
    spawn(
        Cuboid::new(3.2, 1.8, 0.06).into(),
        &plate,
        Transform::from_xyz(0.0, 0.9, -0.9),
    );

    // A gear in front of the back plate, with a shaft into it.
    let (center, z, radius, thickness) = (vec2(-0.55, 0.62), -0.5, 0.5, 0.14);
    let teeth = 18;
    let body = Transform::from_xyz(center.x, center.y, z).with_rotation(along_z);
    spawn(Cylinder::new(radius * 0.88, thickness).into(), &brass, body);
    for tooth in 0..teeth {
        let angle = tooth as f32 / teeth as f32 * TAU;
        let direction = vec2(angle.cos(), angle.sin());
        let position = center + direction * radius * 0.94;
        spawn(
            Cuboid::new(TAU * radius / teeth as f32 * 0.5, radius * 0.2, thickness).into(),
            &brass,
            Transform::from_xyz(position.x, position.y, z)
                .with_rotation(Quat::from_rotation_z(angle - FRAC_PI_2)),
        );
    }
    spawn(
        Cylinder::new(0.05, 0.9).into(),
        &chrome,
        Transform::from_xyz(center.x, center.y, -0.45).with_rotation(along_z),
    );

    // A mirror sphere and a rough one, close to the rest.
    spawn(
        Sphere::new(0.22).into(),
        &chrome,
        Transform::from_xyz(0.25, 0.22, 0.75),
    );
    spawn(
        Sphere::new(0.2).into(),
        &brass,
        Transform::from_xyz(1.25, 0.2, 0.2),
    );
}

/// Spawns one emissive column on a plane, to compare with Cycles.
///
/// `SSR_COL_ROUGHNESS` and `SSR_COL_REFLECTANCE` are the plane's, and `SSR_COL_COLOR=r,g,b` the
/// column's.
pub fn spawn_columns(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let color = env::list("SSR_COL_COLOR").unwrap_or([1.0, 0.05, 0.02]);
    let emissive = LinearRgba::rgb(color[0], color[1], color[2]);
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(20.0, 20.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::BLACK,
            perceptual_roughness: env::value("SSR_COL_ROUGHNESS").unwrap_or(0.3),
            reflectance: env::value("SSR_COL_REFLECTANCE").unwrap_or(0.5),
            ..default()
        })),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(0.5, 2.0, 0.5))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::BLACK,
            emissive,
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
            emissive,
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        })),
        Transform::from_xyz(1.4, 0.35, 0.0).with_rotation(
            Quat::from_rotation_y(35f32.to_radians()) * Quat::from_rotation_x(90f32.to_radians()),
        ),
    ));
}

/// Sets the camera up for [`spawn_columns`]'s scene, with nothing in it but the scene's own light.
///
/// `SSR_COL_ENV=r,g,b` adds a uniform environment of that radiance, and a background of it.
pub fn set_up_columns_camera(commands: &mut Commands, camera: Entity, images: &mut Assets<Image>) {
    commands.insert_resource(GlobalAmbientLight {
        brightness: 0.0,
        ..default()
    });
    let environment = env::list("SSR_COL_ENV").map(|[r, g, b]: [f32; 3]| LinearRgba::rgb(r, g, b));
    let mut camera = commands.entity(camera);
    camera
        .remove::<(Skybox, EnvironmentMapLight, ScreenSpaceAmbientOcclusion)>()
        .insert((
            Camera {
                clear_color: ClearColorConfig::Custom(
                    environment.unwrap_or(LinearRgba::BLACK).into(),
                ),
                ..default()
            },
            // Exposure 1: an emissive value is the pixel's value.
            Exposure {
                ev100: (1.0f32 / 1.2).log2(),
            },
            Transform::from_xyz(0.0, 1.25, 6.0).looking_at(vec3(0.0, 0.0, 0.0), Vec3::Y),
            Projection::Perspective(PerspectiveProjection {
                fov: 45f32.to_radians(),
                ..default()
            }),
        ));
    if let Some(environment) = environment {
        camera.insert(EnvironmentMapLight::solid_color(images, environment));
    }
}
