// Draw sea mist or cannon smoke over the ship and water.

import { bindGroup } from './sea.js';

// Return a function that draws the effect over the scene. The shader's `march` pass traces
// the view at half width and height. Its `blend` pass adds the result at full size. Both
// use `screen_vertex` to cover the canvas.
//
// Pass group 0 resources in `shared`. Reserve binding 15 for scene depth and bindings 16
// and 17 for the colour and depth from `march`. Supply group 1 resources in `extra` if
// needed. Set `format` to the texture format of the destination view.
export async function createOverlay(device, label, shader, shared, format, extra) {
  const render = (entryPoint, targets) => device.createRenderPipelineAsync({
    label: `${label} ${entryPoint}`,
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'screen_vertex' },
    fragment: { module: shader, entryPoint, targets },
  });
  const over = { srcFactor: 'one', dstFactor: 'src-alpha' };
  const formats = ['rgba16float', 'r32float'];
  const [march, blend] = await Promise.all([
    render('march', formats.map((one) => ({ format: one }))),
    render('blend', [{ format, blend: { color: over, alpha: { srcFactor: 'zero', dstFactor: 'one' } } }]),
  ]);
  const extras = [march, blend].map((pipeline) => extra && bindGroup(device, pipeline.getBindGroupLayout(1), extra));

  // Round up so the half-size textures cover the last row and column even on an odd-sized canvas.
  let targets;
  function fit(depth) {
    if (targets?.depth === depth) return;
    targets?.textures.forEach((texture) => texture.destroy());
    const textures = formats.map((one) => device.createTexture({
      label,
      size: [Math.ceil(depth.width / 2), Math.ceil(depth.height / 2)],
      format: one,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    }));
    const views = textures.map((texture) => texture.createView());
    const picture = { at: 15, use: depth.createView() };
    targets = {
      depth,
      textures,
      views,
      marching: bindGroup(device, march.getBindGroupLayout(0), [...shared, picture]),
      blending: bindGroup(device, blend.getBindGroupLayout(0), [...shared, picture, { at: 16, use: views[0] }, { at: 17, use: views[1] }]),
    };
  }

  // Draw into the `picture` view. Pass the scene's multisampled depth texture as `depth`
  // so the ship hides smoke or mist behind it. Optional `timestampWrites` time only the
  // final pass.
  return (encoder, picture, depth, timestampWrites) => {
    fit(depth);
    const attachment = (use, loadOp) => ({ view: use, loadOp, storeOp: 'store' });
    const draw = (pipeline, group, more, colorAttachments, writes) => {
      const pass = encoder.beginRenderPass({ colorAttachments, timestampWrites: writes });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      if (more) pass.setBindGroup(1, more);
      pass.draw(3);
      pass.end();
    };
    draw(march, targets.marching, extras[0], targets.views.map((one) => attachment(one, 'clear')));
    draw(blend, targets.blending, extras[1], [attachment(picture, 'load')], timestampWrites);
  };
}
