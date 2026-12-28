//! Defines how the moving hull and the sea surface block air around the ship.

import gale_gpu::collision::surface::{SurfaceSample_3d, rigid_point_velocity_3d, surface_nearest_3d};
import gale_gpu::dynamics::rigid_body::RigidState_3d;
import nibe_gpu::transforms::quaternion::{quat_conjugate, quat_rotate};
import package::ship_hull::hull_distance;

// Distances from the ship's centre to the sides of a box around the hull, in metres.
const hull_reach = vec3f(8.0, 12.0, 27.0);

/// Returns the signed distance to the hull in metres and the hull's velocity in m/s
/// at a scene position in metres. Negative distances lie inside the hull.
/// The surface normal is always zero. Outside the hull's bounding box, the result
/// uses a distance of 1,000 m and zero velocity.
@must_use
public fn hull_at(hull: RigidState_3d, position: vec3f) -> SurfaceSample_3d {
    let offset = position - hull.pose.position;
    let place = quat_rotate(quat_conjugate(hull.pose.orientation), offset);
    if any(abs(place) > hull_reach) {
        return SurfaceSample_3d(1e3, vec3f(0.0), vec3f(0.0));
    }
    return SurfaceSample_3d(hull_distance(place), vec3f(0.0), rigid_point_velocity_3d(hull.velocity, hull.spin, offset));
}

/// Returns the smaller signed distance to the hull or the sea and the corresponding
/// surface velocity, as in `hull_at`. The sea is flat and stationary at y = 0.
@must_use
public fn solid_at(hull: RigidState_3d, position: vec3f) -> SurfaceSample_3d {
    return surface_nearest_3d(SurfaceSample_3d(position.y, vec3f(0.0), vec3f(0.0)), hull_at(hull, position));
}
