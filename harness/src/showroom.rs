//! The car showroom from the lens flare evaluation (`SSR_MODEL=car`).

use std::sync::atomic::{AtomicBool, Ordering};

use bevy::{
    camera::{Exposure, ShadowLodOrigin},
    core_pipeline::tonemapping::Tonemapping,
    light::Skybox,
    pbr::{ContactShadows, ScreenSpaceAmbientOcclusion},
    prelude::*,
    render::render_resource::TextureFormat,
};

use crate::env;

fn f16_bits(v: f32) -> u16 {
    const MAX_HALF: f32 = 65504.0;
    const MIN_NORMAL_HALF: f32 = 6.1035156e-5;
    const HALF_SUBNORMAL_STEP: f32 = 5.9604645e-8;
    let v = v.max(0.0);
    if v >= MAX_HALF {
        return 0x7bff;
    }
    if v < MIN_NORMAL_HALF {
        return (v / HALF_SUBNORMAL_STEP).round() as u16;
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

pub static CAR_PAINTED: AtomicBool = AtomicBool::new(false);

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

pub fn set_up_camera(commands: &mut Commands, camera: Entity, images: &mut Assets<Image>) {
    let (diffuse, specular) = studio_environment();
    let light = EnvironmentMapLight {
        diffuse_map: images.add(diffuse),
        specular_map: images.add(specular),
        intensity: STUDIO_RADIANCE,
        ..default()
    };
    let mut camera = commands.entity(camera);
    camera
        .insert((
            studio_camera(env::value("SSR_CAR_T").unwrap_or(2.0)),
            Exposure { ev100: 14.9 },
            light.clone(),
            ScreenSpaceAmbientOcclusion {
                // In meters.
                radius: 0.5,
                ..default()
            },
            // Sharpens the spotlights' shadows where the tires meet the floor.
            ContactShadows::default(),
            // Without this, the spotlights' shadows are lost when it renders offscreen, as it does
            // in a capture.
            ShadowLodOrigin,
        ))
        .remove::<Skybox>();
    if env::is_on("SSR_CAR_LOOK") {
        camera.insert((
            Tonemapping::AcesFitted,
            Projection::Perspective(PerspectiveProjection {
                fov: 40f32.to_radians(),
                ..default()
            }),
        ));
    }
    commands.spawn(probe(light));
}

fn probe(light: EnvironmentMapLight) -> impl Bundle {
    // A cube, because a stretched probe would sample its map in stretched directions. It stops short
    // of the side walls, which keep the light that their color was chosen for.
    let size = 2.0 * (ROOM_HALF.x - 0.01);
    // A centimeter larger than the real room, so that no surface lies right on the boundary, which
    // mottles it.
    let room = Vec3::new(ROOM_HALF.x, ROOM_HEIGHT / 2.0, ROOM_HALF.y) + 0.01;
    (
        LightProbe {
            falloff: Vec3::new(0.0, 0.0, 0.25),
        },
        light,
        bevy::light::ParallaxCorrection::Custom(room / size),
        Transform::from_translation(ROOM_CENTER).with_scale(Vec3::splat(size)),
    )
}

/// In cd/m².
const LAMP_LUMINANCE: f32 = 1.0e9;

/// Averaged over the lens, in cd/m². Below [`LAMP_LUMINANCE`]: the LED fills little of the lens.
const BEAM_LUMINANCE: f32 = 1.0e8;

/// `luminance` is in cd/m², so the camera's exposure applies.
fn light_source_material(luminance: LinearRgba) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::BLACK,
        emissive: luminance,
        emissive_exposure_weight: 1.0,
        // The deferred path ignores the exposure weight.
        opaque_render_method: bevy::material::OpaqueRendererMethod::Forward,
        ..default()
    }
}

fn spawn_showroom_rig(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let lens_radius: f32 = env::value("LF_LAMP").unwrap_or(0.07);
    const HEIGHT: f32 = ROOM_HEIGHT - 0.6;
    const WALL_OVERLAP: f32 = 0.1;
    let housing = meshes.add(Cylinder::new(lens_radius + 0.025, 0.24));
    let lens = meshes.add(Circle::new(lens_radius));
    let dark_metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.022),
        metallic: 1.0,
        perceptual_roughness: 0.45,
        ..default()
    });
    let glow = materials.add(light_source_material(
        LinearRgba::rgb(1.0, 0.93, 0.82) * LAMP_LUMINANCE,
    ));
    // Candela on axis, times 4π: Bevy gives a spotlight's intensity as the luminous power of a
    // point light of the same intensity.
    let lumens = BEAM_LUMINANCE
        * std::f32::consts::PI
        * lens_radius
        * lens_radius
        * 4.0
        * std::f32::consts::PI;
    let truss_paint = materials.add(StandardMaterial {
        base_color: Color::srgb(0.01, 0.01, 0.01),
        perceptual_roughness: 0.8,
        reflectance: 0.1,
        ..default()
    });
    for x in [-1.7, 1.7] {
        spawn_truss(
            commands,
            meshes,
            &truss_paint,
            Vec3::new(x, HEIGHT + 0.12, 0.0),
            2.0 * ROOM_HALF.y + 2.0 * WALL_OVERLAP,
        );
        for z in [-2.4, -0.8, 0.8, 2.4] {
            let at = Vec3::new(-0.25 * x, 0.6, 0.7 * z);
            let pose = Transform::from_xyz(x, HEIGHT, z).looking_at(at, Vec3::Y);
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
                    intensity: if env::is_on("SSR_NO_SPOTS") {
                        0.0
                    } else {
                        lumens
                    },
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
            let axis = Quat::from_rotation_arc(Vec3::Y, pose.forward().into());
            commands.spawn((
                Mesh3d(housing.clone()),
                MeshMaterial3d(dark_metal.clone()),
                Transform::from_translation(pose.translation - pose.forward() * 0.13)
                    .with_rotation(axis),
            ));
            commands.spawn((
                Mesh3d(lens.clone()),
                MeshMaterial3d(glow.clone()),
                Transform::from_translation(pose.translation - pose.forward() * 0.005)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Z, pose.forward().into())),
            ));
        }
    }
}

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

fn spawn_showroom_room(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let ceiling = materials.add(StandardMaterial {
        base_color: Color::srgb(0.02, 0.02, 0.02),
        perceptual_roughness: 0.95,
        reflectance: 0.0,
        ..default()
    });
    let mut surface = |value: f32, normal: Vec3, roughness: f32, reflectance: f32| {
        // Under the environment map alone, this albedo gives the luminance `value`.
        let albedo = (value / studio_mean_radiance(normal)).clamp(0.02, 0.9);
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
    let floor = surface(FLOOR, Vec3::Y, 0.3, 0.3);
    let mut slab = |size: Vec3| meshes.add(Cuboid::from_size(size));
    let white = height - BLACK_BAND_HEIGHT;
    for side in [-1.0, 1.0] {
        for (h, y, material) in [
            (white, white / 2.0, x_wall.clone()),
            (
                BLACK_BAND_HEIGHT,
                height - BLACK_BAND_HEIGHT / 2.0,
                ceiling.clone(),
            ),
        ] {
            commands.spawn((
                Mesh3d(slab(Vec3::new(0.2, h, 2.0 * half.y))),
                MeshMaterial3d(material),
                Transform::from_xyz(side * (half.x + 0.1), y, 0.0),
            ));
        }
        for (h, y, material) in [
            (white, white / 2.0, z_wall.clone()),
            (
                BLACK_BAND_HEIGHT,
                height - BLACK_BAND_HEIGHT / 2.0,
                ceiling.clone(),
            ),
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

/// x by z.
const ROOM_HALF: Vec2 = Vec2::new(6.5, 8.5);
const ROOM_HEIGHT: f32 = 4.0;
const BLACK_BAND_HEIGHT: f32 = 0.8;

/// Luminances, as fractions of [`STUDIO_RADIANCE`].
const WALL: f32 = 0.6;
const CEILING: f32 = 0.005;
const FLOOR: f32 = 0.03;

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
        // The clear coat is a second, textured shell, which speckles; `paint_car` replaces it.
        // `material_0` is a baked ground shadow, which the spotlights' shadows and SSAO replace.
        if name.0 == "coat" || name.0 == "material_0" {
            commands.entity(entity).insert(Visibility::Hidden);
        }
        if name.0 == "paint"
            && let Some(mut paint) = materials.get_mut(&material.0)
        {
            paint_car(&mut paint, env::is_on("SSR_CAR_METALLIC"));
            CAR_PAINTED.store(true, Ordering::Relaxed);
        }
    }
}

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
        paint.reflectance = 0.1;
    }
}

/// The showroom's luminance in cd/m² for a [`Panel::value`] of 1: about the exposure's white,
/// 1.2 × 2^14.9.
const STUDIO_RADIANCE: f32 = 40_000.0;

struct Panel {
    center: Vec3,
    normal: Vec3,
    half_size: Vec2,
    /// Luminance, as a fraction of [`STUDIO_RADIANCE`].
    value: f32,
}

impl Panel {
    /// Must match how [`Plane3d`] lays out its mesh: `half_size.x` is along the first axis.
    fn axes(&self) -> (Vec3, Vec3) {
        let rotation = Quat::from_rotation_arc(Vec3::Y, self.normal);
        (rotation * Vec3::X, rotation * Vec3::Z)
    }
}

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

const ROOM_CENTER: Vec3 = Vec3::new(0.0, ROOM_HEIGHT / 2.0, 0.0);

/// As a fraction of [`STUDIO_RADIANCE`].
fn studio_radiance(d: Vec3) -> f32 {
    let box_half = Vec3::new(ROOM_HALF.x, ROOM_HEIGHT / 2.0, ROOM_HALF.y);
    let t = (box_half / d.abs().max(Vec3::splat(1e-6))).min_element();
    let hit = ROOM_CENTER + d * t;
    let mut value = if hit.y < 0.01 {
        FLOOR
    } else if hit.y > ROOM_HEIGHT - BLACK_BAND_HEIGHT {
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
        // Softened over a centimeter, to reduce aliasing.
        let edge = |x: f32, half: f32| ((half - x.abs()) / 0.01 + 0.5).clamp(0.0, 1.0);
        let cover = edge(local.dot(u), panel.half_size.x) * edge(local.dot(v), panel.half_size.y);
        value += (panel.value - value) * cover;
    }
    value
}

fn studio_mean_radiance(normal: Vec3) -> f32 {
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

fn hammersley(i: u32, n: u32) -> Vec2 {
    Vec2::new(
        (i as f32 + 0.5) / n as f32,
        i.reverse_bits() as f32 / 4_294_967_296.0,
    )
}

fn spawn_showroom_panels(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    for panel in showroom_panels() {
        commands.spawn((
            Mesh3d(meshes.add(Plane3d::new(panel.normal, panel.half_size))),
            MeshMaterial3d(materials.add(light_source_material(
                LinearRgba::WHITE * (STUDIO_RADIANCE * panel.value),
            ))),
            Transform::from_translation(panel.center),
        ));
    }
}

/// The studio's diffuse and specular environment maps, prefiltered here rather than by Bevy's
/// `GeneratedEnvironmentMapLight`, whose few randomly rotated samples per texel leave visible
/// noise in sharp reflections.
///
/// The specular map's mip `m` of `n` holds the radiance filtered by a GGX lobe of perceptual
/// roughness `m / (n - 1)`, as Bevy samples it (assuming the view along the normal, as usual).
/// The diffuse map holds the cosine-weighted mean radiance.
fn studio_environment() -> (Image, Image) {
    struct LobeSample {
        /// Around +Z.
        direction: Vec3,
        weight: f32,
        mip: f32,
    }
    use bevy::render::render_resource::{
        Extent3d, TextureDimension, TextureViewDescriptor, TextureViewDimension,
    };
    use std::f32::consts::{PI, TAU};
    const SIZE: u32 = 512;
    let mips = SIZE.ilog2() + 1;
    let started = bevy::platform::time::Instant::now();

    // Directions as WebGPU samples a cube texture's faces, at `(u, v)` in -1..1. Bevy negates z
    // when it samples, which doesn't matter here, because the room is symmetric in z.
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
    fn per_face<T: Send>(f: impl Fn(u32) -> T + Sync) -> Vec<T> {
        std::thread::scope(|scope| {
            let f = &f;
            let handles: Vec<_> = (0..6).map(|i| scope.spawn(move || f(i))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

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
    let fetch = |d: Vec3, lod: f32| {
        let (face, u, v) = face_uv(d);
        // `read` doesn't filter across faces, so the 2x2 and 1x1 mips would show seams between them.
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
    // Filtered importance sampling: the mip whose texels cover 4 times a sample's solid angle,
    // `1 / (count × pdf)`.
    let texel = 4.0 * PI / (6.0 * (SIZE * SIZE) as f32);
    let lod = |pdf: f32, count: u32| 0.5 * (1.0 / (count as f32 * pdf * texel)).log2() + 1.0;
    let filter = |face: u32, size: u32, samples: &[LobeSample]| -> Vec<f32> {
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
                for sample in samples {
                    let l = sample.direction;
                    sum += sample.weight * fetch(t * l.x + b * l.y + n * l.z, sample.mip);
                    weight += sample.weight;
                }
                out.push(if weight > 0.0 { sum / weight } else { 0.0 });
            }
        }
        out
    };
    // With the view along the normal, the reflected direction's pdf is D / 4.
    let ggx = |alpha: f32, count: u32| -> Vec<LobeSample> {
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
                (l.z > 0.0).then_some(LobeSample {
                    direction: l,
                    weight: l.z,
                    mip: lod(d / 4.0, count),
                })
            })
            .collect()
    };
    let cosine: Vec<LobeSample> = (0..256)
        .map(|i| {
            let xi = hammersley(i, 256);
            let r = xi.y.sqrt();
            let (s, c) = (TAU * xi.x).sin_cos();
            let z = (1.0 - xi.y).sqrt();
            LobeSample {
                direction: Vec3::new(r * c, r * s, z),
                weight: 1.0,
                mip: lod(z / PI, 256),
            }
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

fn studio_camera(seconds: f32) -> Transform {
    if let (Some(from), Some(at)) = (env::list("LF_CAM"), env::list("LF_LOOK")) {
        return Transform::from_translation(Vec3::from_array(from))
            .looking_at(Vec3::from_array(at), Vec3::Y);
    }
    const SHOT_SECONDS: f32 = 4.5;
    let shot = (seconds / SHOT_SECONDS) as u32 % 5;
    let s = (seconds % SHOT_SECONDS) / SHOT_SECONDS;
    let look = |from: Vec3, at: Vec3| Transform::from_translation(from).looking_at(at, Vec3::Y);
    match shot {
        0 => {
            let angle = (40.0 + 26.0 * s).to_radians();
            look(
                Vec3::new(0.2 + 5.4 * angle.cos(), 0.45 + 0.2 * s, 5.4 * angle.sin()),
                Vec3::new(0.2, 1.2, 0.0),
            )
        }
        1 => {
            let z = 2.8 - 5.6 * s;
            look(Vec3::new(3.4, 0.4, z), Vec3::new(0.0, 0.5, 0.8 - 1.6 * s))
        }
        2 => look(
            Vec3::new(4.4, 0.45, -3.4).lerp(Vec3::new(3.2, 0.45, -4.4), s),
            Vec3::new(0.0, 1.3, 0.0),
        ),
        3 => look(
            Vec3::new(-4.2, 0.6 + 2.6 * s, 0.8),
            Vec3::new(0.0, 0.7, 0.1),
        ),
        _ => look(
            Vec3::new(0.4, 0.4, 4.2).lerp(Vec3::new(0.6, 0.45, 5.4), s),
            Vec3::new(0.0, 1.4, 0.0),
        ),
    }
}
