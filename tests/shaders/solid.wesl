// Find the nearest shape to each point in the application's own buffer, without the list type
// from `host::scene`. Skip shapes beyond the current nearest surface.

import gale_gpu::collision::solid::{
    Solid_3d,
    solid_at_3d,
    solid_bounding_radius_3d,
    solid_nearest_3d,
    solid_surface_3d
};
import gale_gpu::collision::surface::{SurfaceSample_3d, surface_empty_3d};

@group(0) @binding(0) var<storage> points: array<vec4f>;
@group(0) @binding(1) var<storage> solids: array<Solid_3d>;
@group(0) @binding(2) var<storage, read_write> surfaces: array<SurfaceSample_3d>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= min(arrayLength(&points), arrayLength(&surfaces)) {
        return;
    }
    let point = points[id.x].xyz;
    var nearest = surface_empty_3d(100.0);
    for (var i = 0u; i < arrayLength(&solids); i++) {
        let gap = distance(point, solids[i].position) - solid_bounding_radius_3d(solids[i]);
        if gap < nearest.distance {
            nearest = solid_nearest_3d(solids[i], point, 0.0, nearest);
        }
    }

    // Test the first shape again where it will be in 1/60 s.
    let soon = solid_surface_3d(solid_at_3d(solids[0], 1.0 / 60.0), point);
    if soon.distance < 0.0 {
        nearest = soon;
    }
    surfaces[id.x] = nearest;
}
