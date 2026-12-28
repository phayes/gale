//! Draw the field, grass, leaves and shapes of the tumble demo. Clear depth to 0 and keep
//! fragments with greater depth so nearer surfaces hide farther ones. The shapes come from
//! the same list that the grass, leaves and smoke react to.

import gale_gpu::collision::surface::surface_empty_3d;
import gale_gpu::effects::grass::grass_curve;
import nibe_gpu::animation::spring::SpringState_vec2f;
import nibe_gpu::colour::tone_map::tone_map_aces_narkowicz_vec3f;
import nibe_gpu::curve::bezier::{quadratic_bezier_point_vec3f, quadratic_bezier_tangent_vec3f};
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::noise::gradient::gradient_noise_2d;
import nibe_gpu::transforms::quaternion::quat_rotate;
import package::scene::random;
import package::tumble_grass::{tumble_blade, tumble_is_bare};
import package::tumble_leaves::TumbleLeaf;
import package::tumble_scene::{
    TumbleView, clearing, grass_cover, project, skylight, sun, sun_through_smoke, sunlight
};
import package::tumble_solids::{nearest_solid, solids, sun_past_solids};

@group(0) @binding(0) var<uniform> view: TumbleView;
@group(0) @binding(1) var<storage, read> blade_states: array<SpringState_vec2f>;
@group(0) @binding(2) var<storage, read> leaf_states: array<TumbleLeaf>;
@group(0) @binding(5) var gas: texture_3d<f32>;
@group(0) @binding(6) var smooth_sampler: sampler;

// Colour of the distance in linear RGB. `BACKGROUND` in `demo/tumble.js` holds the colour
// after the shader adjusts its brightness for display.
const background = vec3f(0.42, 0.52, 0.60);

// Marks a vertex that belongs to no shape.
const no_solid = 0xffffffffu;

// Quads along each side of a cube face. Half of the others round each edge of a shape and
// the middle one spans its flat part.
const face_quads = 9u;

struct Vertex {
    @builtin(position) position: vec4f,
    // Position in the world, in metres.
    @location(0) point: vec3f,
    // Light leaving a blade or leaf, or the base colour of the ground or a shape.
    @location(1) colour: vec3f,
    @location(2) normal: vec3f,
    // Position relative to the shape's centre, along the shape's own axes.
    @location(3) local: vec3f,
    // Index of the shape, or `no_solid`.
    @location(4) @interpolate(flat) solid: u32,
}

// Return one of six triangle vertices for a square spanning -1 to 1 on each axis.
fn corner(index: u32) -> vec2f {
    const corners = array<vec2f, 6>(
        vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
        vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    );
    return corners[index];
}

// Return a vertex of a thin object that catches light from all sides. Finding its shadow
// here costs less than finding it for every pixel.
fn thin_vertex(point: vec3f, colour: vec3f, facing: f32) -> Vertex {
    let lit = facing * sun_past_solids(point, no_solid);
    return Vertex(project(view, point), point, colour * (lit * sunlight + skylight), vec3f(0.0), vec3f(0.0), no_solid);
}

// Cover the ground with an 80 m square.
@vertex
fn ground_vertex(@builtin(vertex_index) index: u32) -> Vertex {
    let place = 40.0 * corner(index);
    let point = vec3f(place.x, 0.0, place.y);
    return Vertex(project(view, point), point, vec3f(0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0), no_solid);
}

// Draw each blade as a camera-facing strip of seven vertices that narrows to a point.
@vertex
fn grass_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) blade: u32) -> Vertex {
    let shape = tumble_blade(blade);
    if tumble_is_bare(blade, shape) {
        return Vertex();
    }
    let curve = grass_curve(shape, blade_states[blade].position);
    let t = f32(index / 2u) / 3.0;
    let point = quadratic_bezier_point_vec3f(curve, t);
    let across = normalize_or_zero_vec3f(cross(quadratic_bezier_tangent_vec3f(curve, t), view.eye - point));
    let half_width = 0.0075 * (1.0 - t) * select(-1.0, 1.0, index % 2u == 1u);

    // Vary the green by blade, shade the root and brighten blades as they lean.
    let green = mix(vec3f(0.055, 0.13, 0.018), vec3f(0.19, 0.27, 0.05), random(blade, 0u, 9u).x);
    let lean = length(blade_states[blade].position) / shape.length;
    return thin_vertex(point + across * half_width, green * mix(0.2, 1.0, t) * (0.8 + 0.5 * lean), 0.7);
}

// Rotate a 6 by 9 cm rectangle with the leaf and light both faces.
@vertex
fn leaf_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    let leaf = leaf_states[id];
    let place = corner(index) * vec2f(0.03, 0.045);
    let point = leaf.motion.position + quat_rotate(leaf.orientation, vec3f(place.x, 0.0, place.y));
    let normal = quat_rotate(leaf.orientation, vec3f(0.0, 1.0, 0.0));
    let colour = mix(vec3f(0.50, 0.09, 0.012), vec3f(0.62, 0.34, 0.03), random(id, 0u, 10u).x);
    return thin_vertex(point, colour, abs(dot(normal, sun)));
}

// Return a coordinate on a cube face and the side of the shape it belongs to. Lines 0 to
// `face_quads` cover -1 to 1. The two middle lines share coordinate 0 but take opposite
// sides, which leaves a gap for the flat part.
fn face_line(line: u32) -> vec2f {
    const rounded = f32(face_quads / 2u);
    let is_high = line > face_quads / 2u;
    let across = f32(line) - select(0.0, 1.0, is_high);

    // The tangent evens out the size of the quads once they curve around a ball.
    return vec2f(tan(0.7853982 * (across / rounded - 1.0)), select(-1.0, 1.0, is_high));
}

// Wrap six grids of quads around each shape. Stretch a ball at its middle to fit the core.
@vertex
fn solid_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) id: u32) -> Vertex {
    const face_vertices = 6u * face_quads * face_quads;
    let face = index / face_vertices;
    let quad = (index % face_vertices) / 6u;
    let line = vec2u(quad % face_quads, quad / face_quads) + vec2u(corner(index % 6u) > vec2f(0.0));
    let u = face_line(line.x);
    let v = face_line(line.y);

    // Rotate the axes so each pair of faces points along x, y or z. Swap u and v on the
    // negative faces to keep every triangle facing outwards.
    let side = select(-1.0, 1.0, face < 3u);
    let first = select(v, u, face < 3u);
    let second = select(u, v, face < 3u);
    var direction = vec3f(side, first.x, second.x);
    var core_side = vec3f(side, first.y, second.y);
    if face % 3u == 1u {
        direction = direction.zxy;
        core_side = core_side.zxy;
    } else if face % 3u == 2u {
        direction = direction.yzx;
        core_side = core_side.yzx;
    }

    let solid = solids.solids[id];
    direction = normalize(direction);
    let local = core_side * solid.half_size + solid.radius * direction;
    let point = solid.position + quat_rotate(solid.orientation, local);

    // Give each shape a colour of its own.
    let hue = 6.2831853 * fract(0.618034 * f32(id));
    let colour = 0.27 + 0.25 * cos(hue + vec3f(0.0, 2.0944, 4.1888));
    return Vertex(project(view, point), point, colour, quat_rotate(solid.orientation, direction), local, id);
}

// Shade a blade of grass or a leaf, whose light was found for each vertex.
@fragment
fn paint_thin(in: Vertex) -> @location(0) vec4f {
    return vec4f(tone_map_aces_narkowicz_vec3f(in.colour), 1.0);
}

// Shade bare earth in the clearing and darker soil under the grass.
@fragment
fn paint_ground(in: Vertex) -> @location(0) vec4f {
    let place = in.point.xz;
    let away = length(place);
    let mottle = gradient_noise_2d(2.0 * place, 1u) + 0.5 * gradient_noise_2d(9.0 * place, 2u);
    let earth = mix(vec3f(0.15, 0.10, 0.062),vec3f(0.09, 0.115, 0.04), max(grass_cover(place), smoothstep(3.8, 5.0, away)));
    let scorched = mix(0.25, 1.0, smoothstep(0.1, 0.55, distance(place, clearing)));
    let colour = earth * scorched * (1.0 + 0.3 * mottle);

    // Only the field has anything to cast a shadow. Dim the sky close to a shape too.
    var lit = 1.0;
    var open = 1.0;
    if away < 9.0 {
        lit = sun_past_solids(in.point, no_solid) * sun_through_smoke(gas, smooth_sampler, in.point, 12u);
        open = mix(0.3, 1.0, smoothstep(-0.02, 0.3, nearest_solid(in.point, 0.0, surface_empty_3d(1.0)).distance));
    }
    let light = colour * (sun.y * lit * sunlight + open * skylight);
    return vec4f(tone_map_aces_narkowicz_vec3f(mix(background, light, exp(-0.004 * away * away))), 1.0);
}

// Shade a shape, painted in two tones by quarter so its spin is easy to see.
@fragment
fn paint_solid(in: Vertex) -> @location(0) vec4f {
    let quarter = in.local.x * in.local.z;
    let width = max(fwidth(quarter), 1e-6);
    let colour = mix(in.colour, vec3f(0.72, 0.68, 0.60), smoothstep(-width, width, quarter));

    let normal = normalize(in.normal);
    let start = in.point + 0.01 * normal;
    let lit = sun_past_solids(start, in.solid) * sun_through_smoke(gas, smooth_sampler, start, 8u);
    let sunny = max(dot(normal, sun), 0.0) * lit;

    // Blend from light reflected off the ground to light from the sky above.
    let around = mix(vec3f(0.16, 0.13, 0.08), skylight, 0.5 + 0.5 * normal.y);
    let half_way = normalize(sun + normalize(view.eye - in.point));
    let gloss = 0.25 * pow(max(dot(normal, half_way), 0.0), 60.0) * lit;
    return vec4f(tone_map_aces_narkowicz_vec3f(colour * (sunny * sunlight + around) + gloss * sunlight), 1.0);
}
