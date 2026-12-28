//! Check shape velocities and the bytes that shaders read from the scene buffer.

use gale_host::{SceneSolids, Solid3d};

const UPRIGHT: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// Every field differs between the two shapes to expose misplaced fields or an incorrect
/// record size. The JavaScript test uses the same pair in `demo/scene_solids.test.mjs`.
fn two_solids() -> [Solid3d; 2] {
    [
        Solid3d::rounded_cuboid([1.0, 2.0, 3.0], [0.5; 4], [4.0, 5.0, 6.0], 0.25).with_motion(
            [7.0, 8.0, 9.0],
            [0.125, 0.375, 0.625],
            [1.0, 2.0, 3.0],
        ),
        Solid3d::capsule([-1.0, -2.0, -3.0], UPRIGHT, 1.5, 0.75),
    ]
}

fn hex(bytes: &[u8]) -> String {
    // Print 16 bytes per line so each shape starts on a new line.
    bytes
        .chunks(16)
        .map(|row| {
            row.iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
                + "\n"
        })
        .collect()
}

#[test]
fn a_shape_swings_around_the_centre_of_mass() {
    // The shape's centre is 2 units along x from the centre of mass. Spinning about z at 2
    // rad/s adds 4 units per second along y.
    let solid = Solid3d::sphere([3.0, 0.0, 0.0], 1.0).with_motion(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 2.0],
        [1.0, 0.0, 0.0],
    );
    assert_eq!(solid.velocity, [1.0, 4.0, 0.0]);
    assert_eq!(solid.spin, [0.0, 0.0, 2.0]);

    // With all three axes in use, spin adds (1, 2, 3) × (4, 5, 6) = (−3, 6, −3).
    let solid = Solid3d::sphere([4.0, 5.0, 6.0], 1.0).with_motion(
        [10.0, 20.0, 30.0],
        [1.0, 2.0, 3.0],
        [0.0; 3],
    );
    assert_eq!(solid.velocity, [7.0, 26.0, 27.0]);
}

#[test]
fn the_list_packs_the_layout_that_shaders_read() {
    let mut scene = SceneSolids::new();
    scene.extend(two_solids());
    assert_eq!(scene.len(), 2);
    assert_eq!(hex(scene.as_bytes()), include_str!("two_solids.hex"));
}

#[test]
fn an_empty_list_still_fills_the_smallest_buffer() {
    let mut scene = SceneSolids::new();
    assert!(scene.is_empty());
    assert_eq!(scene.as_bytes(), [0; 96]);
    assert_eq!(SceneSolids::buffer_size(0), 96);

    // Clearing resets the count to zero. The next shape must start at byte 16.
    scene.extend(two_solids());
    scene.clear();
    assert_eq!(scene.as_bytes().len(), 96);
    assert_eq!(scene.as_bytes()[..4], [0; 4]);
    scene.push(two_solids()[1]);
    assert_eq!(scene.as_bytes().len(), SceneSolids::buffer_size(1));
    assert_eq!(scene.as_bytes()[..4], [1, 0, 0, 0]);
    assert_eq!(scene.as_bytes()[16..20], (-1.0_f32).to_le_bytes());
}
