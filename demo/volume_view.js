// Position the camera and draw smoke or mist over the scene in two passes.

import { bindGroup } from './sea.js';

// Angle in radians between the top and bottom of the view.
const FIELD_OF_VIEW = 0.75;

export const add = (a, b, scale = 1) => a.map((value, i) => value + scale * b[i]);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// Position the camera around `target` using `look` from `orbit` in `common.js`. Raise
// the eye to at least `lowest(eye)` without changing the viewing direction.
//
// On a plane one metre ahead, `right` and `up` reach from the image centre to the right
// and top edges. `pixel` gives one pixel's width in metres on that plane.
export function aim(canvas, look, target, lowest) {
  const [across, level, rise] = [Math.sin(look.yaw), Math.cos(look.yaw), Math.sin(look.pitch)];
  const flat = Math.cos(look.pitch);
  const away = [across * flat, rise, level * flat];
  const eye = add(target, away, look.distance);
  eye[1] = Math.max(eye[1], lowest(eye));
  const half = Math.tan(FIELD_OF_VIEW / 2);
  const scaled = (vector, by) => vector.map((value) => value * by);
  return {
    eye,
    forward: away.map((value) => -value),
    right: scaled([level, 0, -across], (half * canvas.width) / canvas.height),
    up: scaled([-across * rise, flat, -level * rise], half),
    pixel: (2 * half) / canvas.height,
  };
}

// Return a ray through the pointer. One step along it advances one metre along the
// camera axis.
export function pointerRay(canvas, { forward, right, up }, event) {
  const x = (2 * event.offsetX) / canvas.clientWidth - 1;
  const y = 1 - (2 * event.offsetY) / canvas.clientHeight;
  return add(add(forward, right, x), up, y);
}

// Draw smoke, fire or mist in two passes with `screen_vertex`. First, `march` draws the
// gas at half the canvas width and height. Then `paint` combines it with the scene at
// full size.
//
// Pass `shared` in binding order for both passes. For `paint`, bind `extra` next,
// followed by the colour and depth from `march`.
export async function createPainter(device, canvas, shader, shared, extra = []) {
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });
  const render = (fragment, formats) => device.createRenderPipelineAsync({
    label: fragment,
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'screen_vertex' },
    fragment: { module: shader, entryPoint: fragment, targets: formats.map((one) => ({ format: one })) },
  });
  const [march, paint] = await Promise.all([render('march', ['rgba16float', 'r32float']), render('paint', [linearFormat])]);
  const marchGroup = bindGroup(device, march.getBindGroupLayout(0), shared);

  // Resize the colour and depth textures with the canvas. Round up so an odd width or
  // height keeps the last column or row.
  let targets;
  const attachment = (view) => ({ view, loadOp: 'clear', storeOp: 'store' });
  return {
    fitCanvas() {
      const largest = Math.max(canvas.clientWidth, canvas.clientHeight, 1);
      const scale = Math.min(devicePixelRatio, 2, device.limits.maxTextureDimension2D / largest);
      const [width, height] = [canvas.clientWidth, canvas.clientHeight].map((n) => Math.max(1, Math.floor(n * scale)));
      if (targets && canvas.width === width && canvas.height === height) return;
      canvas.width = width;
      canvas.height = height;
      targets?.textures.forEach((texture) => texture.destroy());
      const textures = ['rgba16float', 'r32float'].map((one) => device.createTexture({
        label: 'smoke',
        size: [Math.ceil(width / 2), Math.ceil(height / 2)],
        format: one,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      }));
      const views = textures.map((texture) => texture.createView());
      targets = { textures, views, group: bindGroup(device, paint.getBindGroupLayout(0), [...shared, ...extra, ...views]) };
    },

    // Call `fitCanvas` before recording the two passes. An optional `clock` measures
    // their combined time from the start of `march` through the end of `paint`.
    draw(encoder, clock) {
      const { querySet, beginningOfPassWriteIndex, endOfPassWriteIndex } = clock?.writes(2) ?? {};
      const marching = encoder.beginRenderPass({
        colorAttachments: targets.views.map(attachment),
        timestampWrites: clock ? { querySet, beginningOfPassWriteIndex } : undefined,
      });
      marching.setPipeline(march);
      marching.setBindGroup(0, marchGroup);
      marching.draw(3);
      marching.end();
      const painting = encoder.beginRenderPass({
        colorAttachments: [attachment(context.getCurrentTexture().createView({ format: linearFormat }))],
        timestampWrites: clock ? { querySet, endOfPassWriteIndex } : undefined,
      });
      painting.setPipeline(paint);
      painting.setBindGroup(0, targets.group);
      painting.draw(3);
      painting.end();
    },
  };
}

// Return a counter for fixed updates of `step` seconds. Pass each frame's elapsed
// seconds as `dt`. The first frame runs at least one step and each frame runs at most
// `most` steps.
//
// Carry the rounding difference into the next frame to smooth out small timing changes
// near 60 Hz. Discard excess time when the simulation falls too far behind.
export function stepCounter(step, most) {
  let owed = 1;
  return (dt) => {
    owed = Math.min(owed + dt / step, most + 0.49);
    const steps = Math.round(owed);
    owed -= steps;
    return steps;
  };
}
