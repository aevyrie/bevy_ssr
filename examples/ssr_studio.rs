//! TEMP-SSR-STUDIO: the car showroom from the lens flare evaluation, ported to
//! try screen space reflections on (`SSR_MODEL=car`). Not part of the example.
#![allow(dead_code)]

use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use std::sync::atomic::{AtomicBool, Ordering};

/// A non-negative `f32` as half-float bits, rounded to nearest.
fn f16_bits(v: f32) -> u16 {
    let v = v.max(0.0);
    if v >= 65504.0 {
        return 0x7bff;
    }
    if v < 6.1035156e-5 {
        return (v / 5.9604645e-8).round() as u16;
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    let mut half = ((exponent as u32) << 10) | (mantissa >> 13);
    if mantissa & 0x1fff > 0x1000 || (mantissa & 0x1fff == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    half as u16
}

fn vec3_env(key: &str) -> Option<Vec3> {
    let v: Vec<f32> = std::env::var(key).ok()?.split(',').filter_map(|x| x.parse().ok()).collect();
    (v.len() == 3).then(|| Vec3::new(v[0], v[1], v[2]))
}

/// Set once the car's paint has been found, so the harness can wait for it.
pub static CAR_READY: AtomicBool = AtomicBool::new(false);

fn env<T: std::str::FromStr>(key: &str) -> Option<T> {
    std::env::var(key).ok()?.parse().ok()
}
fn flag(key: &str) -> bool {
    std::env::var(key).is_ok_and(|v| v != "0")
}

/// Spawns the car and the showroom around it.
pub fn spawn(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    commands.spawn((
        WorldAssetRoot(asset_server.load(
            GltfAssetLabel::Scene(0).from_asset("scenes/free_1975_porsche_911_930_turbo.glb"),
        )),
        Transform::from_xyz(0.0, -0.1, 0.0).with_scale(Vec3::splat(0.83)),
    ));
    spawn_showroom_rig(commands, meshes, materials);
    spawn_showroom_room(commands, meshes, materials);
    spawn_showroom_panels(commands, meshes, materials);
}

/// `SSR_CAR_LOOK=1`: the flare evaluation's look, ACES tonemapping and a 40
/// degree field of view, rather than the SSR example's.
pub fn look() -> Option<impl Bundle> {
    flag("SSR_CAR_LOOK").then(|| {
        (
            bevy::core_pipeline::tonemapping::Tonemapping::AcesFitted,
            Projection::Perspective(PerspectiveProjection {
                fov: 40f32.to_radians(),
                ..default()
            }),
        )
    })
}

/// The camera's components for the showroom: its environment, exposure and pose.
pub fn camera(images: &mut Assets<Image>) -> impl Bundle {
    let (diffuse, specular) = studio_environment();
    // `SSR_CAR_T=seconds` along the flare evaluation's camera moves.
    let t = env::<f32>("SSR_CAR_T").unwrap_or(2.0);
    (
        studio_camera(t),
        bevy::camera::Exposure { ev100: 14.9 },
        EnvironmentMapLight {
            diffuse_map: images.add(diffuse),
            specular_map: images.add(specular),
            intensity: STUDIO_RADIANCE,
            ..default()
        },
        // As the flare evaluation: sharper spotlight shadows where the tyres
        // meet the floor, and shadow detail chosen around this camera, which
        // renders offscreen in the harness (without it, the spotlights'
        // shadows are lost).
        // As the flare evaluation: darkens the room's light where the car
        // meets the floor and in its creases, over about the gap under it.
        bevy::pbr::ScreenSpaceAmbientOcclusion {
            radius: 0.5,
            ..default()
        },
        bevy::pbr::ContactShadows::default(),
        bevy::camera::ShadowLodOrigin,
    )
}

/// A reflection probe that places the camera's environment map on the room's walls, so that
/// surfaces reflect the part of the room that they face from where they are, rather than from
/// [`ENVIRONMENT_ORIGIN`].
///
/// The probe is a cube, as a stretched one would sample its map in stretched directions, and
/// stops short of the side walls, which keep the light that their color was chosen for. The
/// map's room is a centimeter larger than the real one, so that no surface lies right on its
/// boundary, which mottles it.
pub fn probe(light: EnvironmentMapLight) -> impl Bundle {
    let size = 2.0 * (ROOM_HALF.x - 0.01);
    let room = Vec3::new(ROOM_HALF.x, ROOM_HEIGHT / 2.0, ROOM_HALF.y) + 0.01;
    (
        LightProbe {
            falloff: Vec3::new(0.0, 0.0, 0.25),
        },
        light,
        bevy::light::ParallaxCorrection::Custom(room / size),
        Transform::from_translation(ENVIRONMENT_ORIGIN).with_scale(Vec3::splat(size)),
    )
}

const LAMP_LUMINANCE: f32 = 1.0e9;

/// The luminance of a spotlight's beam averaged over its lens, in cd/m², which sets the light's
/// strength: bright enough that the beams' pools and the car's shadows show against the light
/// ceiling's light. Below [`LAMP_LUMINANCE`]: the LED fills little of the lens.
const BEAM_LUMINANCE: f32 = 1.0e8;

fn spawn_showroom_rig(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    // `LF_LAMP=metres`: the lamps' lens radius, 0.07 by default.
    let lens_radius = env::<f32>("LF_LAMP").unwrap_or(0.07);
    const HEIGHT: f32 = ROOM_HEIGHT - 0.6;
    let housing = meshes.add(Cylinder::new(lens_radius + 0.025, 0.24));
    let lens = meshes.add(Circle::new(lens_radius));
    let dark_metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.022),
        metallic: 1.0,
        perceptual_roughness: 0.45,
        ..default()
    });
    let glow = materials.add(StandardMaterial {
        base_color: Color::BLACK,
        emissive: LinearRgba::rgb(1.0, 0.93, 0.82) * LAMP_LUMINANCE,
        // In cd/m², so the camera's exposure applies, as to the lights. (Bevy's default, 0,
        // reads emissive as a multiple of the exposure's white.)
        emissive_exposure_weight: 1.0,
        // Forward: the deferred path ignores the exposure weight.
        opaque_render_method: bevy::material::OpaqueRendererMethod::Forward,
        ..default()
    });
    // Candela on axis, times 4π: Bevy gives a spotlight's intensity as the luminous power of a
    // point light of the same intensity.
    let lumens = BEAM_LUMINANCE
        * std::f32::consts::PI
        * lens_radius
        * lens_radius
        * 4.0
        * std::f32::consts::PI;
    // Powder-coated black, as a showroom's rig is.
    // Matte, so the light ceiling doesn't sheen it grey.
    let truss = materials.add(StandardMaterial {
        base_color: Color::srgb(0.01, 0.01, 0.01),
        perceptual_roughness: 0.8,
        reflectance: 0.1,
        ..default()
    });
    for x in [-1.7, 1.7] {
        spawn_truss(
            commands,
            meshes,
            &truss,
            Vec3::new(x, HEIGHT + 0.12, 0.0),
            // Wall to wall, its ends in the walls.
            2.0 * ROOM_HALF.y + 0.2,
        );
        for z in [-2.4, -0.8, 0.8, 2.4] {
            let at = Vec3::new(-0.25 * x, 0.6, 0.7 * z);
            // Looking along the beam: -Z is the beam's direction.
            let pose = Transform::from_xyz(x, HEIGHT, z).looking_at(at, Vec3::Y);
            // The clamp and stem the lamp hangs from, on the truss's bottom chords.
            commands.spawn((
                Mesh3d(meshes.add(Cylinder::new(0.012, 0.12))),
                MeshMaterial3d(dark_metal.clone()),
                Transform::from_xyz(x, HEIGHT + 0.06, z),
            ));
            commands.spawn((
                Mesh3d(meshes.add(Cuboid::new(0.34, 0.05, 0.08))),
                MeshMaterial3d(dark_metal.clone()),
                Transform::from_xyz(x, HEIGHT + 0.12, z),
            ));
            commands.spawn((
                SpotLight {
                    // `SSR_NO_SPOTS`: light from the environment map alone.
                    intensity: if std::env::var("SSR_NO_SPOTS").is_ok() { 0.0 } else { lumens },
                    radius: lens_radius,
                    range: 40.0,
                    outer_angle: 0.42,
                    inner_angle: 0.3,
                    shadow_maps_enabled: true,
                    contact_shadows_enabled: true,
                    ..default()
                },
                pose,
            ));
            // The housing's axis is its local Y; turn it onto the beam.
            let axis = Quat::from_rotation_arc(Vec3::Y, pose.forward().into());
            commands.spawn((
                Mesh3d(housing.clone()),
                MeshMaterial3d(dark_metal.clone()),
                Transform::from_translation(pose.translation - pose.forward() * 0.13)
                    .with_rotation(axis),
            ));
            // The lens faces along the beam, just inside the housing's mouth.
            commands.spawn((
                Mesh3d(lens.clone()),
                MeshMaterial3d(glow.clone()),
                Transform::from_translation(pose.translation - pose.forward() * 0.005)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Z, pose.forward().into())),
            ));
        }
    }
}

/// A box truss, as stage lights hang from: four tube chords `SIDE` apart along Z, `length` long,
/// laced with diagonals on every face, its bottom face centred on `bottom`.
fn spawn_truss(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<StandardMaterial>,
    bottom: Vec3,
    length: f32,
) {
    const SIDE: f32 = 0.29;
    const BAY: f32 = 0.5;
    let mut tube = |a: Vec3, b: Vec3, radius: f32| {
        let d = b - a;
        commands.spawn((
            Mesh3d(meshes.add(Cylinder::new(radius, d.length()))),
            MeshMaterial3d(material.clone()),
            Transform::from_translation((a + b) / 2.0)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, d.normalize())),
        ));
    };
    let h = SIDE / 2.0;
    // The chords' corners, around the truss.
    let corners = [
        Vec2::new(-h, 0.0),
        Vec2::new(h, 0.0),
        Vec2::new(h, SIDE),
        Vec2::new(-h, SIDE),
    ];
    let at = |c: Vec2, z: f32| bottom + Vec3::new(c.x, c.y, z);
    let half = length / 2.0;
    for c in corners {
        tube(at(c, -half), at(c, half), 0.024);
    }
    let bays = (length / BAY).round() as i32;
    for i in 0..bays {
        let (z0, z1) = (-half + i as f32 * BAY, -half + (i + 1) as f32 * BAY);
        for f in 0..4 {
            let (a, b) = (corners[f], corners[(f + 1) % 4]);
            // Zigzag: alternate bays lean the other way.
            let (a, b) = if i % 2 == 0 { (a, b) } else { (b, a) };
            tube(at(a, z0), at(b, z1), 0.01);
        }
    }
    for z in [-half, half] {
        for f in 0..4 {
            tube(at(corners[f], z), at(corners[(f + 1) % 4], z), 0.01);
        }
    }
}

/// The showroom's walls, floor and ceiling: white and lit all over, as a car showroom is. They
/// take their light from the environment map, which holds the room as its light panels light
/// it, so each surface's colour is chosen to give it the luminance the map has for it (see
/// [`studio_radiance`]).
fn spawn_showroom_room(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    // Matte black, as a showroom's is, to hide the rig and the lamps' housings.
    let ceiling = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.02),
        perceptual_roughness: 0.95,
        reflectance: 0.0,
        ..default()
    });
    let mut surface = |value: f32, normal: Vec3, roughness: f32, reflectance: f32| {
        let albedo = (value / studio_irradiance(normal)).clamp(0.02, 0.9);
        materials.add(StandardMaterial {
            base_color: Color::linear_rgb(albedo, albedo, albedo * 1.02),
            perceptual_roughness: roughness,
            reflectance,
            ..default()
        })
    };
    let (half, height) = (ROOM_HALF, ROOM_HEIGHT);
    let x_wall = surface(WALL, Vec3::X, 0.9, 0.0);
    let z_wall = surface(WALL, Vec3::Z, 0.9, 0.0);
    // Somewhat rough: its screen-space reflections of the car and the room are softened.
    let floor = surface(FLOOR, Vec3::Y, 0.3, 0.3);
    let mut slab = |size: Vec3| meshes.add(Cuboid::from_size(size));
    // White up to the black band, which the ceiling's paint runs down into.
    let white = height - BAND;
    for side in [-1.0, 1.0] {
        for (h, y, material) in [
            (white, white / 2.0, x_wall.clone()),
            (BAND, height - BAND / 2.0, ceiling.clone()),
        ] {
            commands.spawn((
                Mesh3d(slab(Vec3::new(0.2, h, 2.0 * half.y))),
                MeshMaterial3d(material),
                Transform::from_xyz(side * (half.x + 0.1), y, 0.0),
            ));
        }
        for (h, y, material) in [
            (white, white / 2.0, z_wall.clone()),
            (BAND, height - BAND / 2.0, ceiling.clone()),
        ] {
            commands.spawn((
                Mesh3d(slab(Vec3::new(2.0 * half.x, h, 0.2))),
                MeshMaterial3d(material),
                Transform::from_xyz(0.0, y, side * (half.y + 0.1)),
            ));
        }
    }
    commands.spawn((
        Mesh3d(slab(Vec3::new(2.0 * half.x, 0.2, 2.0 * half.y))),
        MeshMaterial3d(ceiling),
        Transform::from_xyz(0.0, height + 0.1, 0.0),
    ));
    commands.spawn((
        Mesh3d(slab(Vec3::new(2.0 * half.x, 0.2, 2.0 * half.y))),
        MeshMaterial3d(floor),
        Transform::from_xyz(0.0, -0.1, 0.0),
    ));
}

/// The showroom's floor half-size, x by z, and its height, in metres.
const ROOM_HALF: Vec2 = Vec2::new(6.5, 8.5);
const ROOM_HEIGHT: f32 = 4.0;
/// The depth of the black band the ceiling's paint runs down the walls into, as a showroom's
/// does, to hide its rig: the trusses and lamps hang within it.
const BAND: f32 = 0.8;

/// The luminance of the showroom's walls, ceiling and floor, as fractions of
/// [`STUDIO_RADIANCE`]: light grey walls, about a twelfth of the exposure's white, a black
/// ceiling around the light tiles, and a dark floor, for contrast under the car.
const WALL: f32 = 0.6;
const CEILING: f32 = 0.005;
const FLOOR: f32 = 0.03;

/// Readies the studio's car for a beauty shot: red pigment under a glossy clear coat, which
/// gives the paint its reflections, and hides the Porsche model's own coat shell and baked
pub fn polish_car(
    parts: Query<
        (
            Entity,
            &bevy::gltf::GltfMaterialName,
            &MeshMaterial3d<StandardMaterial>,
        ),
        Added<bevy::gltf::GltfMaterialName>,
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut commands: Commands,
) {
    for (entity, name, material) in &parts {
        if name.0 == "coat" || name.0 == "material_0" {
            commands.entity(entity).insert(Visibility::Hidden);
        }
        if name.0 == "paint"
            && let Some(mut paint) = materials.get_mut(&material.0)
        {
            paint_car(&mut paint, flag("SSR_CAR_METALLIC"));
            CAR_READY.store(true, Ordering::Relaxed);
        }
    }
}

/// Solid red under a clear coat, as a 930 Turbo's Guards Red is, so its gloss reflects the
/// lamps white. Metallic red's flakes reflect them red, under the same clear coat.
fn paint_car(paint: &mut StandardMaterial, metallic: bool) {
    paint.metallic_roughness_texture = None;
    paint.clearcoat = 1.0;
    paint.clearcoat_perceptual_roughness = 0.02;
    if metallic {
        paint.base_color = Color::linear_rgb(0.55, 0.02, 0.015);
        paint.metallic = 1.0;
        paint.perceptual_roughness = 0.06;
    } else {
        paint.base_color = Color::linear_rgb(0.3, 0.008, 0.006);
        paint.perceptual_roughness = 0.12;
        paint.metallic = 0.0;
        // The gloss is the clear coat's; the pigment under it adds little of its own.
        paint.reflectance = 0.1;
    }
}


/// The showroom's luminance in cd/m² for a [`Panel::value`] of 1: about a tenth of the
/// exposure's white (about 4 × 10⁵ cd/m² at EV 14.9).
const STUDIO_RADIANCE: f32 = 40_000.0;

/// A rectangular light panel on the showroom's ceiling or walls.
struct Panel {
    center: Vec3,
    /// Faces this way.
    normal: Vec3,
    /// Half its size along its two sides, as for [`Plane3d`].
    half_size: Vec2,
    /// Luminance, as a fraction of [`STUDIO_RADIANCE`].
    value: f32,
}

impl Panel {
    /// Its two in-plane axes, as [`Plane3d`] lays out its mesh: `half_size.x` along the first.
    fn axes(&self) -> (Vec3, Vec3) {
        let rotation = Quat::from_rotation_arc(Vec3::Y, self.normal);
        (rotation * Vec3::X, rotation * Vec3::Z)
    }
}

/// The showroom's light panels: a light ceiling over the car, three tiles by five, about
/// a third of the exposure's white, whose reflections run over the car's roof, bonnet and
/// floor; and a thin, hot LED line along each long wall at the car's height, which draws a
/// line down its flanks and flares.
fn showroom_panels() -> Vec<Panel> {
    const TILE: f32 = 2.0;
    const LINE: f32 = 120.0;
    let mut panels = Vec::new();
    for i in 0..3 {
        for j in 0..5 {
            panels.push(Panel {
                center: Vec3::new(
                    (i as f32 - 1.0) * 2.0,
                    ROOM_HEIGHT - 0.01,
                    (j as f32 - 2.0) * 2.0,
                ),
                normal: Vec3::NEG_Y,
                half_size: Vec2::splat(0.95),
                value: TILE,
            });
        }
    }
    for side in [-1.0, 1.0] {
        panels.push(Panel {
            center: Vec3::new(side * (ROOM_HALF.x - 0.01), 1.6, 0.0),
            normal: Vec3::new(-side, 0.0, 0.0),
            half_size: Vec2::new(0.025, 7.0),
            value: LINE,
        });
    }
    panels
}

static SHOWROOM_PANELS: std::sync::LazyLock<Vec<Panel>> = std::sync::LazyLock::new(showroom_panels);

/// Where the environment map is seen from: the room's middle. [`probe`] places its reflections
/// on the room's box.
const ENVIRONMENT_ORIGIN: Vec3 = Vec3::new(0.0, ROOM_HEIGHT / 2.0, 0.0);

/// The showroom's radiance in the direction `d`, as seen from [`ENVIRONMENT_ORIGIN`], as a
/// fraction of [`STUDIO_RADIANCE`]: the wall, floor or ceiling it meets, and any light panel.
/// The panels' edges are softened over a centimetre, so filtering doesn't alias.
fn studio_radiance(d: Vec3) -> f32 {
    let box_half = Vec3::new(ROOM_HALF.x, ROOM_HEIGHT / 2.0, ROOM_HALF.y);
    let t = (box_half / d.abs().max(Vec3::splat(1e-6))).min_element();
    let hit = ENVIRONMENT_ORIGIN + d * t;
    let mut value = if hit.y < 0.01 {
        FLOOR
    } else if hit.y > ROOM_HEIGHT - BAND {
        CEILING
    } else {
        WALL
    };
    for panel in SHOWROOM_PANELS.iter() {
        let local = hit - panel.center;
        if local.dot(panel.normal).abs() > 0.05 {
            continue;
        }
        let (u, v) = panel.axes();
        let edge = |x: f32, half: f32| ((half - x.abs()) / 0.01 + 0.5).clamp(0.0, 1.0);
        let cover = edge(local.dot(u), panel.half_size.x) * edge(local.dot(v), panel.half_size.y);
        value += (panel.value - value) * cover;
    }
    value
}

/// The cosine-weighted mean of [`studio_radiance`] around `normal`: what the diffuse
/// environment map holds there.
fn studio_irradiance(normal: Vec3) -> f32 {
    let (t, b) = normal.any_orthonormal_pair();
    let n = 4096;
    (0..n)
        .map(|i| {
            let xi = hammersley(i, n);
            let r = xi.y.sqrt();
            let (s, c) = (std::f32::consts::TAU * xi.x).sin_cos();
            studio_radiance(t * (r * c) + b * (r * s) + normal * (1.0 - xi.y).sqrt())
        })
        .sum::<f32>()
        / n as f32
}

/// A low-discrepancy point in the unit square: the `i`th of `n`.
fn hammersley(i: u32, n: u32) -> Vec2 {
    Vec2::new(
        (i as f32 + 0.5) / n as f32,
        i.reverse_bits() as f32 / 4_294_967_296.0,
    )
}

/// Spawns the showroom's light panels, emissive at the luminance [`studio_radiance`] gives them.
fn spawn_showroom_panels(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    for panel in showroom_panels() {
        commands.spawn((
            Mesh3d(meshes.add(Plane3d::new(panel.normal, panel.half_size))),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::BLACK,
                emissive: LinearRgba::WHITE * (STUDIO_RADIANCE * panel.value),
                emissive_exposure_weight: 1.0,
                // Forward: the deferred path ignores the exposure weight.
                opaque_render_method: bevy::material::OpaqueRendererMethod::Forward,
                ..default()
            })),
            Transform::from_translation(panel.center),
        ));
    }
}

/// The studio's diffuse and specular environment maps, prefiltered here rather than by Bevy's
/// `GeneratedEnvironmentMapLight`, whose few randomly rotated samples per texel leave visible
/// noise in sharp reflections.
///
/// The room's radiance is traced once into a cube map, with a box-filtered mip chain. Each
/// filtered texel then takes the same low-discrepancy set of samples, each read from the mip
/// whose texels are about the size of its share of the lobe (filtered importance sampling), so
/// a few dozen samples give a smooth result.
///
/// The specular map's mip `m` of `n` holds the radiance filtered by a GGX lobe of perceptual
/// roughness `m / (n - 1)`, as Bevy samples it (assuming the view along the normal, as usual).
/// The diffuse map holds the cosine-weighted mean radiance.
fn studio_environment() -> (Image, Image) {
    use bevy::render::render_resource::{
        Extent3d, TextureDimension, TextureViewDescriptor, TextureViewDimension,
    };
    use std::f32::consts::{PI, TAU};
    const SIZE: u32 = 512;
    let mips = SIZE.ilog2() + 1;
    let started = bevy::platform::time::Instant::now();

    // Directions as WebGPU samples a cube texture's faces, at `(u, v)` in -1..1.
    let direction = |face: u32, u: f32, v: f32| {
        match face {
            0 => Vec3::new(1.0, -v, -u),
            1 => Vec3::new(-1.0, -v, u),
            2 => Vec3::new(u, 1.0, v),
            3 => Vec3::new(u, -1.0, -v),
            4 => Vec3::new(u, -v, 1.0),
            _ => Vec3::new(-u, -v, -1.0),
        }
        .normalize()
    };
    // The inverse: the face and `(u, v)` a direction falls on.
    let face_uv = |d: Vec3| {
        let a = d.abs();
        if a.x >= a.y && a.x >= a.z {
            if d.x > 0.0 {
                (0, -d.z / a.x, -d.y / a.x)
            } else {
                (1, d.z / a.x, -d.y / a.x)
            }
        } else if a.y >= a.z {
            if d.y > 0.0 {
                (2, d.x / a.y, d.z / a.y)
            } else {
                (3, d.x / a.y, -d.z / a.y)
            }
        } else if d.z > 0.0 {
            (4, d.x / a.z, -d.y / a.z)
        } else {
            (5, -d.x / a.z, -d.y / a.z)
        }
    };
    // Runs `f` for each face, in parallel where there are threads.
    fn per_face<T: Send>(f: impl Fn(u32) -> T + Sync) -> Vec<T> {
        #[cfg(target_arch = "wasm32")]
        return (0..6).map(f).collect();
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| {
            let f = &f;
            let handles: Vec<_> = (0..6).map(|i| scope.spawn(move || f(i))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    // The radiance, 2 × 2 samples a texel, then its mips, each face's mips in order.
    let base = per_face(|face| {
        let mut levels = vec![Vec::with_capacity((SIZE * SIZE) as usize)];
        for y in 0..SIZE {
            for x in 0..SIZE {
                let mut sum = 0.0;
                for (dx, dy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                    let u = 2.0 * (x as f32 + dx) / SIZE as f32 - 1.0;
                    let v = 2.0 * (y as f32 + dy) / SIZE as f32 - 1.0;
                    sum += studio_radiance(direction(face, u, v));
                }
                levels[0].push(sum / 4.0);
            }
        }
        for mip in 1..mips {
            let size = SIZE >> mip;
            let above = &levels[mip as usize - 1];
            let at = |x: u32, y: u32| above[(y * size * 2 + x) as usize];
            let level = (0..size * size)
                .map(|i| {
                    let (x, y) = (2 * (i % size), 2 * (i / size));
                    (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) / 4.0
                })
                .collect();
            levels.push(level);
        }
        levels
    });
    // The radiance in direction `d`, from mip `lod`, bilinear within a face and linear between
    // mips.
    let fetch = |d: Vec3, lod: f32| {
        let (face, u, v) = face_uv(d);
        // Not the smallest mips: their texels span a face, so they blur across faces.
        let lod = lod.clamp(0.0, (mips - 3) as f32);
        let read = |mip: u32| {
            let size = SIZE >> mip;
            let x = ((u + 1.0) / 2.0 * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0);
            let y = ((v + 1.0) / 2.0 * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0);
            let (x0, y0) = (x as u32, y as u32);
            let (x1, y1) = ((x0 + 1).min(size - 1), (y0 + 1).min(size - 1));
            let (fx, fy) = (x.fract(), y.fract());
            let level = &base[face as usize][mip as usize];
            let at = |x: u32, y: u32| level[(y * size + x) as usize];
            let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
            let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
            top * (1.0 - fy) + bottom * fy
        };
        let m = lod.floor() as u32;
        let f = lod - m as f32;
        if f > 0.0 && m + 1 < mips {
            read(m) * (1.0 - f) + read(m + 1) * f
        } else {
            read(m)
        }
    };
    // A sample's mip: where a texel covers about the solid angle `1 / (count × pdf)`.
    let texel = 4.0 * PI / (6.0 * (SIZE * SIZE) as f32);
    let lod = |pdf: f32, count: u32| 0.5 * (1.0 / (count as f32 * pdf * texel)).log2() + 1.0;
    // Filters one face at one size: samples are a direction around +Z, a weight and a mip.
    let filter = |face: u32, size: u32, samples: &[(Vec3, f32, f32)]| -> Vec<f32> {
        let mut out = Vec::with_capacity((size * size) as usize);
        for y in 0..size {
            for x in 0..size {
                let n = direction(
                    face,
                    2.0 * (x as f32 + 0.5) / size as f32 - 1.0,
                    2.0 * (y as f32 + 0.5) / size as f32 - 1.0,
                );
                let (t, b) = n.any_orthonormal_pair();
                let (mut sum, mut weight) = (0.0, 0.0);
                for &(l, w, mip) in samples {
                    sum += w * fetch(t * l.x + b * l.y + n * l.z, mip);
                    weight += w;
                }
                out.push(if weight > 0.0 { sum / weight } else { 0.0 });
            }
        }
        out
    };
    // GGX lobe of `alpha`, reflected about the normal, weighted by N·L. With the view along
    // the normal, the reflected direction's pdf is D / 4.
    let ggx = |alpha: f32, count: u32| -> Vec<(Vec3, f32, f32)> {
        let a2 = alpha * alpha;
        (0..count)
            .filter_map(|i| {
                let xi = hammersley(i, count);
                let cos = ((1.0 - xi.y) / (1.0 + (a2 - 1.0) * xi.y)).sqrt();
                let sin = (1.0 - cos * cos).max(0.0).sqrt();
                let (s, c) = (TAU * xi.x).sin_cos();
                let h = Vec3::new(sin * c, sin * s, cos);
                let l = 2.0 * h.z * h - Vec3::Z;
                let d = a2 / (PI * (cos * cos * (a2 - 1.0) + 1.0).powi(2));
                (l.z > 0.0).then_some((l, l.z, lod(d / 4.0, count)))
            })
            .collect()
    };
    let cosine: Vec<(Vec3, f32, f32)> = (0..256)
        .map(|i| {
            let xi = hammersley(i, 256);
            let r = xi.y.sqrt();
            let (s, c) = (TAU * xi.x).sin_cos();
            let z = (1.0 - xi.y).sqrt();
            (Vec3::new(r * c, r * s, z), 1.0, lod(z / PI, 256))
        })
        .collect();
    let lobes: Vec<_> = (1..mips)
        .map(|mip| {
            let roughness = mip as f32 / (mips - 1) as f32;
            ggx(roughness * roughness, 64)
        })
        .collect();

    let faces = per_face(|face| {
        let mut specular = base[face as usize][0].clone();
        for mip in 1..mips {
            specular.extend(filter(face, SIZE >> mip, &lobes[mip as usize - 1]));
        }
        (filter(face, 32, &cosine), specular)
    });
    info!("studio environment prefiltered in {:?}", started.elapsed());

    let image = |size: u32, mips: u32, values: Vec<f32>| {
        let data = values
            .into_iter()
            .flat_map(|v| [v, v, v, 1.0])
            .flat_map(|c| f16_bits(c).to_le_bytes())
            .collect();
        let mut image = Image::new(
            Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba16Float,
            default(),
        );
        image.texture_descriptor.mip_level_count = mips;
        image.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            ..default()
        });
        image
    };
    let (diffuse, specular): (Vec<_>, Vec<_>) = faces.into_iter().unzip();
    (
        image(32, 1, diffuse.concat()),
        image(SIZE, mips, specular.concat()),
    )
}

/// The studio's camera at `t` seconds: a sequence of shots, each with its own slow move, cut
/// together.
fn studio_camera(t: f32) -> Transform {
    if let (Some(from), Some(at)) = (vec3_env("LF_CAM"), vec3_env("LF_LOOK")) {
        return Transform::from_translation(from).looking_at(at, Vec3::Y);
    }
    // With the softbox, low in front of the car, sliding across it, so the car's outline cuts
    // into the panel behind it.
    if env::<f32>("LF_SOFTBOX").is_some() {
        let x = -1.6 + 0.35 * t;
        return Transform::from_xyz(x, 0.45, 3.3)
            .looking_at(Vec3::new(0.4 * x, 1.25, -8.5), Vec3::Y);
    }
    const SHOT: f32 = 4.5;
    let shot = (t / SHOT) as u32 % 5;
    let s = (t % SHOT) / SHOT;
    // A steady pace, so each shot is already moving when it cuts in.
    let e = s;
    let look = |from: Vec3, at: Vec3| Transform::from_translation(from).looking_at(at, Vec3::Y);
    match shot {
        // Low at the front three-quarter, orbiting toward the nose and rising a little, so the
        // far lamps sweep across the top of the frame.
        0 => {
            let angle = (40.0 + 26.0 * e).to_radians();
            look(
                Vec3::new(0.2 + 5.4 * angle.cos(), 0.45 + 0.2 * e, 5.4 * angle.sin()),
                Vec3::new(0.2, 1.2, 0.0),
            )
        }
        // Low along the flank, tracking from the nose to the tail with the lit wall behind,
        // turning to keep the car in frame: it opens on the front three-quarter and settles on
        // the rear.
        1 => {
            let z = 2.8 - 5.6 * e;
            look(Vec3::new(3.4, 0.4, z), Vec3::new(0.0, 0.5, 0.8 - 1.6 * e))
        }
        // Low at the rear three-quarter, drifting sideways, so the lamps sweep across the top of
        // the frame.
        2 => look(
            Vec3::new(4.4, 0.45, -3.4).lerp(Vec3::new(3.2, 0.45, -4.4), e),
            Vec3::new(0.0, 1.3, 0.0),
        ),
        // Crane up over the roof from the left side.
        3 => look(
            Vec3::new(-4.2, 0.6 + 2.6 * e, 0.8),
            Vec3::new(0.0, 0.7, 0.1),
        ),
        // Head on and low, pulling back, the rig above the car.
        _ => look(
            Vec3::new(0.4, 0.4, 4.2).lerp(Vec3::new(0.6, 0.45, 5.4), e),
            Vec3::new(0.0, 1.4, 0.0),
        ),
    }
}

