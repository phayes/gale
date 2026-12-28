// Time every compute pipeline and render pass of a demo. Add `?profile` to its URL.
//
// After `WARM_UP_FRAMES`, this measures `FRAMES` frames. It then prints `PROFILE` to the console,
// followed by the mean GPU microseconds per frame for each label as one line of JSON. Call
// `startProfile()` in the console to measure again, for example after changing a control.
//
// Each pipeline runs in a pass of its own while measuring, so the total is a little higher than
// normal. Frames run back to back, each simulating 1/60 s, so that every run does the same work
// and the GPU stays at full speed. The page moves faster or slower than real time.

const WARM_UP_FRAMES = 240;
const FRAMES = 240;

// Largest number of timed passes in one frame.
const MOST_PASSES = 512;

// Replace the device's encoders with ones that time each pass. Call this before creating any.
export function profileDevice(device) {
  const { QUERY_RESOLVE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
  const queries = device.createQuerySet({ type: 'timestamp', count: 2 * MOST_PASSES });
  const resolved = device.createBuffer({ size: 16 * MOST_PASSES, usage: QUERY_RESOLVE | COPY_SRC });
  const readback = device.createBuffer({ size: 16 * MOST_PASSES, usage: COPY_DST | MAP_READ });
  let isIdle = true;
  let waiting = WARM_UP_FRAMES;
  let totals = new Map();
  let frames = 0;

  // While measuring, draw the next frame once the GPU has finished all submitted work and tell the
  // page that 1/60 s has passed. Afterwards, draw at the usual rate, but keep counting from the
  // page's time so that it never jumps.
  const nextFrame = window.requestAnimationFrame.bind(window);
  let clock = performance.now();
  let ahead = null;
  window.requestAnimationFrame = (draw) => {
    if (frames >= FRAMES) {
      return nextFrame((now) => {
        ahead ??= clock - now;
        clock = now + ahead;
        draw(clock);
      });
    }
    ahead = null;
    clock += 1000 / 60;
    device.queue.onSubmittedWorkDone().then(() => draw(clock));
  };

  window.startProfile = () => {
    waiting = WARM_UP_FRAMES;
    totals = new Map();
    frames = 0;
  };

  // Add one frame's times to the totals. Print them after the last frame.
  async function collect(labels) {
    const target = totals;
    let stamps;
    try {
      await readback.mapAsync(GPUMapMode.READ);
      stamps = new BigInt64Array(readback.getMappedRange().slice(0));
      readback.unmap();
    } finally {
      isIdle = true;
    }
    if (target !== totals || frames >= FRAMES) return;

    // Passes can overlap, so count only the time after every earlier pass has ended.
    let done = 0n;
    labels.forEach((label, i) => {
      const { time = 0, passes = 0 } = totals.get(label) ?? {};
      const [begin, end] = [stamps[2 * i] > done ? stamps[2 * i] : done, stamps[2 * i + 1]];
      const own = end > begin ? Number(end - begin) / 1e3 : 0;
      totals.set(label, { time: time + own, passes: passes + 1 });
      if (end > done) done = end;
    });
    frames++;
    if (frames < FRAMES) return;
    const rows = [...totals].map(([label, { time, passes }]) => [label, Number((time / FRAMES).toFixed(1)), passes / FRAMES]);
    rows.sort((a, b) => b[1] - a[1]);
    window.profile = { total: Number(rows.reduce((sum, row) => sum + row[1], 0).toFixed(1)), rows };
    console.log(`PROFILE ${JSON.stringify(window.profile)}`);
  }

  // Return an encoder that times its passes and copies the results when it finishes.
  const create = device.createCommandEncoder.bind(device);
  const finished = new Map();
  device.createCommandEncoder = (descriptor) => {
    const encoder = create(descriptor);
    if (waiting > 0 || !isIdle || frames >= FRAMES) {
      waiting--;
      return encoder;
    }
    isIdle = false;
    const labels = [];
    const timed = (label) => {
      if (labels.length === MOST_PASSES) throw new Error(`A frame has more than ${MOST_PASSES} passes to profile.`);
      const first = 2 * labels.length;
      labels.push(label);
      return { querySet: queries, beginningOfPassWriteIndex: first, endOfPassWriteIndex: first + 1 };
    };
    const beginRender = encoder.beginRenderPass.bind(encoder);
    let draws = 0;
    encoder.beginRenderPass = (pass) => beginRender({ ...pass, timestampWrites: timed(`render pass ${++draws}`) });
    const beginCompute = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = () => splitPass((label) => beginCompute({ label, timestampWrites: timed(label) }));
    const finish = encoder.finish.bind(encoder);
    encoder.finish = (options) => {
      if (labels.length) {
        encoder.resolveQuerySet(queries, 0, 2 * labels.length, resolved, 0);
        encoder.copyBufferToBuffer(resolved, 0, readback, 0, 16 * labels.length);
      }
      const commands = finish(options);
      finished.set(commands, labels);
      return commands;
    };
    return encoder;
  };

  const submit = device.queue.submit.bind(device.queue);
  device.queue.submit = (list) => {
    submit(list);
    for (const commands of list) {
      const labels = finished.get(commands);
      finished.delete(commands);
      if (labels?.length) collect(labels);
      else if (labels) isIdle = true;
    }
  };
}

// Stand in for a compute pass. Start a new pass whenever the pipeline changes.
function splitPass(begin) {
  let pass = null;
  let current = null;
  const groups = new Map();
  return {
    setPipeline(pipeline) {
      if (pipeline === current) return;
      pass?.end();
      current = pipeline;
      pass = begin(pipeline.label || 'compute');
      pass.setPipeline(pipeline);
      groups.forEach((args) => pass.setBindGroup(...args));
    },
    setBindGroup(...args) {
      groups.set(args[0], args);
      pass?.setBindGroup(...args);
    },
    dispatchWorkgroups(...size) { pass.dispatchWorkgroups(...size); },
    dispatchWorkgroupsIndirect(...source) { pass.dispatchWorkgroupsIndirect(...source); },
    end() { pass?.end(); },
  };
}
