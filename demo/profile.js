// Add `?profile` to a demo URL to time its compute pipelines and render passes on the GPU.
//
// After `WARM_UP_FRAMES` warm-up frames, the profiler samples `FRAMES` frames. Look for `PROFILE`
// in the console. Each JSON row gives a label, mean GPU time in microseconds per frame and mean
// pass count per frame. Run `startProfile()` in the console to repeat the measurement after
// changing a control.
//
// During profiling, each frame advances the simulation by 1/60 s as soon as the GPU is ready. The
// demo may run faster or slower than real time. Timing each pipeline separately adds some overhead,
// so expect slightly higher totals than usual.

const WARM_UP_FRAMES = 240;
const FRAMES = 240;

// Largest number of timed passes in one frame.
const MOST_PASSES = 512;

// Enable pass timing before the demo creates its first command encoder.
export function profileDevice(device) {
  const { QUERY_RESOLVE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
  const queries = device.createQuerySet({ type: 'timestamp', count: 2 * MOST_PASSES });
  const resolved = device.createBuffer({ size: 16 * MOST_PASSES, usage: QUERY_RESOLVE | COPY_SRC });
  const readback = device.createBuffer({ size: 16 * MOST_PASSES, usage: COPY_DST | MAP_READ });
  let isIdle = true;
  let waiting = WARM_UP_FRAMES;
  let totals = new Map();
  let frames = 0;

  // Advance the simulation clock by 1/60 s per frame while profiling. Keep the offset from real
  // time when normal drawing resumes so the simulation clock stays continuous.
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

    // Count overlapping GPU time only once. Attribute the overlap to the earlier pass.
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

// Split the compute pass at each pipeline change and restore the current bindings in the new pass.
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
