//! Draw soft objects and their shadows on a half-metre floor grid. Use
//! `object_vertex` and `paint_object` with the triangle indices, then draw six
//! vertices with `floor_vertex` and `paint_floor`. Clear depth to 0 and keep
//! fragments with greater depth so nearer surfaces hide farther ones.

import gale_gpu::dynamics::particle::ParticleState_3d;
import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::light::brdf::specular_ggx;
import nibe_gpu::light::fresnel::fresnel_schlick_f32;
import nibe_gpu::light::soft_shadow::{
    soft_shadow_begin,
    soft_shadow_done,
    soft_shadow_point,
    soft_shadow_step,
    soft_shadow_visibility
};
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import package::soft_scene::{
    GroupPose,
    RestPoint,
    SoftShape,
    group_bounds,
    group_distance,
    most_groups,
    objects,
    to_rest
};

// Camera settings for one frame, packed by `writeView` in `demo/soft.js`.
struct SoftView {
    // Location of the camera in the scene, in metres.
    eye: vec3f,
    // Unit vector pointing from the camera towards the centre of the image.
    forward: vec3f,
    // On an image plane one metre ahead, this vector runs from the centre to the right edge.
    right: vec3f,
    // Vector from the centre to the top edge of the same plane.
    up: vec3f,
}

@group(0) @binding(0) var<uniform> shapes: array<SoftShape, objects>;
@group(0) @binding(1) var<uniform> view: SoftView;
@group(0) @binding(2) var<storage> rest_points: array<RestPoint>;
@group(0) @binding(3) var<storage> points: array<ParticleState_3d>;
@group(0) @binding(4) var<storage> poses: array<GroupPose>;

// Clip surfaces closer than this many metres along the viewing direction.
const near = 0.05;
// Distance in metres from the floor's centre to each edge.
const floor_size = 40.0;

// Centre of the round lamp in scene coordinates, in metres.
const lamp = vec3f(-2.6, 5.2, 2.4);
// Lamp radius in metres. A larger lamp softens shadow edges.
const lamp_radius = 0.55;
// Warm light from the lamp, in linear RGB.
const lamplight = vec3f(1.0, 0.93, 0.82);
// Cool light from the sky, in linear RGB.
const skylight = vec3f(0.42, 0.50, 0.62);
// The distant floor fades to this colour. `BACKGROUND` in `demo/soft.js` uses
// the colour after the shader adjusts its brightness for display.
const background = vec3f(0.42, 0.52, 0.60);
// Base colour of the floor before lighting and grid lines.
const floor_colour = vec3f(0.50, 0.47, 0.43);

// Position and surface details passed from the vertex shader to the fragment shader.
struct Vertex {
    @builtin(position) position: vec4f,
    // Position in metres before the camera projection.
    @location(0) point: vec3f,
    // Outward direction used for lighting.
    @location(1) normal: vec3f,
    // Shape index shared by the triangle's three corners, or `objects` for the floor.
    @location(2) @interpolate(flat) object: u32,
}

// Project a scene point into clip space. After division by w, depth starts at 1
// at the near plane and approaches 0 in the distance.
fn to_clip(point: vec3f) -> vec4f {
    let offset = point - view.eye;
    let across = dot(offset, view.right) / dot(view.right, view.right);
    let above = dot(offset, view.up) / dot(view.up, view.up);
    return vec4f(across, above, near, dot(offset, view.forward));
}

@vertex
fn floor_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    var corners = array(vec2f(-1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
    let corner = floor_size * corners[index];
    let point = vec3f(corner.x, 0.0, corner.y);
    return Vertex(to_clip(point), point, vec3f(0.0, 1.0, 0.0), objects);
}

@vertex
fn object_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    var object = 0u;
    for (var i = 1u; i < objects; i++) {
        object = select(object, i, index >= shapes[i].first_point);
    }

    // Use the current positions of neighbouring points so the lighting follows
    // each bend. Larger triangles contribute more to the surface normal.
    let point = points[index].position;
    let around = rest_points[index].around;
    var normal = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let a = points[around[i]].position - point;
        let b = points[around[(i + 1u) % 4u]].position - point;
        normal += cross(a, b);
    }
    return Vertex(to_clip(point), point, normalize_or_zero_vec3f(normal), object);
}

// Estimate the signed distance in metres to the object for shadows and lighting.
// Each rounded section follows its group without stretching. Negative means inside.
fn object_distance(object: u32, point: vec3f) -> f32 {
    let shape = shapes[object];
    var nearest = 1e9;
    for (var group = 0u; group < shape.groups; group++) {
        let rest = to_rest(poses[object * most_groups + group].now, point);
        nearest = min(nearest, group_distance(shape, group, rest));
    }
    return nearest;
}

// Find the smallest signed distance in metres to any object.
fn nearest_object(point: vec3f) -> f32 {
    var nearest = 1e9;
    for (var object = 0u; object < objects; object++) {
        nearest = min(nearest, object_distance(object, point));
    }
    return nearest;
}

// Estimate how much of the lamp reaches `point`, from 0 in full shadow to 1 in
// full light. Skip the object being shaded so it cannot block its own light. Pass
// `objects` to include every object when shading the floor.
fn lamp_visibility(point: vec3f, skipped: u32) -> f32 {
    // Most rays pass far from most groups, so list the few that can block the lamp.
    var blockers: array<u32, objects * most_groups>;
    var count = 0u;
    for (var object = 0u; object < objects; object++) {
        for (var group = 0u; group < shapes[object].groups && object != skipped; group++) {
            let slot = object * most_groups + group;
            if can_block(point, group_bounds(shapes[object], group, poses[slot].now)) {
                blockers[count] = slot;
                count++;
            }
        }
    }
    if count == 0u {
        return 1.0;
    }

    var ray = soft_shadow_begin(point, lamp, lamp_radius, 0.01, 0.03, distance(point, lamp));
    for (var i = 0u; i < 40u && !soft_shadow_done(ray); i++) {
        let place = soft_shadow_point(ray);
        var nearest = 1e9;
        for (var j = 0u; j < count; j++) {
            let slot = blockers[j];
            let rest = to_rest(poses[slot].now, place);
            nearest = min(nearest, group_distance(shapes[slot / most_groups], slot % most_groups, rest));
        }
        ray = soft_shadow_step(ray, nearest);
    }
    return soft_shadow_visibility(ray);
}

// Return whether a sphere reaches into the cone from `point` to the rim of the lamp.
// Give the sphere's centre in `xyz` and its radius in `w`.
fn can_block(point: vec3f, sphere: vec4f) -> bool {
    let offset = lamp - point;
    let reach = length(offset);
    let direction = offset / reach;
    let slope = lamp_radius / reach;

    // Find where along the ray the sphere comes closest to the widening cone.
    let along = dot(sphere.xyz - point, direction);
    let aside = distance(sphere.xyz, point + along * direction);
    let nearest = clamp(along + aside * slope / sqrt(1.0 - slope * slope), 0.0, reach);
    return distance(sphere.xyz, point + nearest * direction) < sphere.w + slope * nearest;
}

@fragment
fn paint_floor(in: Vertex) -> @location(0) vec4f {
    // Near the objects, account for both the lamp's shadow and the skylight
    // blocked where an object nearly touches the floor.
    let away = length(in.point.xz);
    var lit = 1.0;
    var open = 1.0;
    if away < 7.0 {
        lit = lamp_visibility(in.point, objects);
        open = mix(0.45, 1.0, smoothstep(-0.02, 0.25, nearest_object(in.point)));
    }

    // Space grid lines half a metre apart. Soften their edges and fade the grid
    // towards the horizon.
    let width = fwidth(in.point.xz);
    let to_line = abs(fract(2.0 * in.point.xz + 0.5) - 0.5) / 2.0;
    let line = 1.0 - smoothstep(vec2f(0.004), vec2f(0.004) + 1.5 * width, to_line);
    let colour = floor_colour * (1.0 - 0.22 * max(line.x, line.y) * exp(-0.2 * away));

    let to_lamp = normalize(lamp - in.point);
    let light = 0.95 * to_lamp.y * lit * lamplight + 0.45 * open * skylight;
    let fade = 1.0 - exp(-0.02 * away * away);
    return vec4f(tone_map_aces_narkowicz_vec3f(mix(colour * light, background, fade)), 1.0);
}

@fragment
fn paint_object(in: Vertex) -> @location(0) vec4f {
    let shape = shapes[in.object];
    let normal = normalize(in.normal);
    let to_eye = normalize(view.eye - in.point);
    let to_lamp = normalize(lamp - in.point);
    let lit = lamp_visibility(in.point + 0.01 * normal, in.object);

    // Let the lamp light wrap around the sides of translucent objects.
    let bleed = 0.5 * shape.clear;
    let facing = dot(normal, to_lamp);
    let diffuse = saturate((facing + bleed) / (1.0 + bleed));

    // Sample behind the visible surface towards the lamp. If the sample is near
    // or beyond the far surface, let more light shine through the thin material.
    let depth = 0.6 * shape.half_size.y;
    let thickness = saturate(-object_distance(in.object, in.point - 0.5 * depth * to_eye + depth * to_lamp) / depth);
    let through = shape.clear * (1.0 - thickness) * mix(0.35, 1.0, lit);

    // Give upward-facing surfaces more skylight and dim it close to the floor.
    let open = mix(0.35, 1.0, smoothstep(0.0, 0.3, in.point.y + 0.15 * normal.y));
    let sky = mix(0.35, 1.0, 0.5 + 0.5 * normal.y) * open;
    var colour = shape.colour * (0.95 * diffuse * lit * lamplight + 0.45 * sky * skylight);
    colour += 0.55 * through * sqrt(shape.colour) * shape.colour * lamplight;

    // Clearer materials show a sharper lamp highlight and reflect more of the sky.
    let half_way = normalize(to_lamp + to_eye);
    let n_dot_v = max(dot(normal, to_eye), 1e-3);
    let n_dot_l = saturate(facing);
    let roughness = mix(0.45, 0.06, shape.clear);
    let highlight = specular_ggx(saturate(dot(normal, half_way)), n_dot_l, n_dot_v, roughness)
        * fresnel_schlick_f32(saturate(dot(to_eye, half_way)), 0.04);
    let mirrored = reflect(-to_eye, normal);
    let gloss = shape.clear * fresnel_schlick_f32(n_dot_v, 0.04) * smoothstep(-0.2, 0.6, mirrored.y);
    colour += 3.0 * min(highlight, 1.5) * n_dot_l * lit * lamplight + gloss * open * background;
    return vec4f(tone_map_aces_narkowicz_vec3f(colour), 1.0);
}
