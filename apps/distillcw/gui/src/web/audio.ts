// Web build: the monitor (demo and WAV audio at 1x) and the sound-card input (getUserMedia).

let ctx: AudioContext | null = null;
let gain: GainNode | null = null;
let volume = 0.5;
// a limiter on the monitor: the demo is played 12 dB louder than in the desktop app
// (web/src/lib.rs) for a phone's speaker, and its strongest stations must not clip

/** The audio context; made (or resumed) from a click, as browsers require. */
export async function audioContext(): Promise<AudioContext> {
  if (!ctx) {
    ctx = new AudioContext();
    gain = ctx.createGain();
    gain.gain.value = volume;
    const lim = ctx.createDynamicsCompressor();
    lim.threshold.value = -6;
    lim.knee.value = 3;
    lim.ratio.value = 20;
    lim.attack.value = 0.002;
    lim.release.value = 0.15;
    gain.connect(lim);
    lim.connect(ctx.destination);
  }
  if (ctx.state === 'suspended') await ctx.resume();
  return ctx;
}

export function setVolume(v: number) {
  volume = v;
  if (gain) gain.gain.value = v;
}

/** Output devices, where the browser can choose one (AudioContext.setSinkId). */
export async function outputDevices(): Promise<Map<string, string>> {
  const m = new Map<string, string>();
  if (!('setSinkId' in AudioContext.prototype) || !navigator.mediaDevices?.enumerateDevices) return m;
  for (const d of await navigator.mediaDevices.enumerateDevices()) {
    if (d.kind === 'audiooutput' && d.label && d.deviceId !== 'default') m.set(d.label, d.deviceId);
  }
  return m;
}

export async function setOutput(deviceId: string) {
  const c = await audioContext();
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  if ('setSinkId' in c) await (c as any).setSinkId(deviceId);
}

// ---- monitor: blocks are queued back to back, 0.25 s ahead (again after an underrun)
let next = 0;
const playing = new Set<AudioBufferSourceNode>();

export function play(x: Float32Array, rate: number) {
  if (!ctx || !gain || x.length === 0) return;
  const b = ctx.createBuffer(1, x.length, rate);
  b.copyToChannel(x as Float32Array<ArrayBuffer>, 0);
  const src = ctx.createBufferSource();
  src.buffer = b;
  src.connect(gain);
  const now = ctx.currentTime;
  if (next < now + 0.03) next = now + 0.25;
  src.start(next);
  next += b.duration;
  playing.add(src);
  src.onended = () => playing.delete(src);
}

export function clearMonitor() {
  playing.forEach((s) => {
    try {
      s.stop();
    } catch {
      /* not started */
    }
  });
  playing.clear();
  next = 0;
}

// ---- input: a worklet hands blocks of 2048 mono samples to `onBlock`
const TAP = `
class Tap extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(2048); this.n = 0; }
  process(inputs) {
    const ch = inputs[0];
    if (ch && ch.length) {
      const k = ch.length, len = ch[0].length;
      for (let i = 0; i < len; i++) {
        let v = 0;
        for (let c = 0; c < k; c++) v += ch[c][i];
        this.buf[this.n++] = v / k;
        if (this.n === this.buf.length) {
          this.port.postMessage(this.buf, [this.buf.buffer]);
          this.buf = new Float32Array(2048);
          this.n = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('distillcw-tap', Tap);
`;
let tapLoaded = false;
let input: { stream: MediaStream; node: AudioWorkletNode; src: MediaStreamAudioSourceNode } | null = null;

/** Input devices by label (labels appear once the page may use the microphone). */
export async function inputDevices(): Promise<Map<string, string>> {
  const m = new Map<string, string>();
  if (!navigator.mediaDevices?.enumerateDevices) return m;
  let n = 0;
  for (const d of await navigator.mediaDevices.enumerateDevices()) {
    if (d.kind === 'audioinput' && d.deviceId !== 'default') m.set(d.label || `Input ${++n}`, d.deviceId);
  }
  return m;
}

/** Starts the input; returns its sample rate. */
export async function startInput(deviceId: string | null, onBlock: (x: Float32Array) => void): Promise<number> {
  stopInput();
  const c = await audioContext();
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('this browser gives no audio input (a secure page is needed)');
  // CW wants the signal as it is: no echo cancelling, noise suppression or gain control
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  });
  if (!tapLoaded) {
    const url = URL.createObjectURL(new Blob([TAP], { type: 'text/javascript' }));
    await c.audioWorklet.addModule(url);
    tapLoaded = true;
  }
  const src = c.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(c, 'distillcw-tap', { numberOfInputs: 1, numberOfOutputs: 0 });
  node.port.onmessage = (e) => onBlock(e.data as Float32Array);
  src.connect(node);
  input = { stream, node, src };
  return c.sampleRate;
}

export function stopInput() {
  if (!input) return;
  input.src.disconnect();
  input.node.port.onmessage = null;
  input.stream.getTracks().forEach((t) => t.stop());
  input = null;
}

/** A sound file decoded by the browser, mixed to mono (at the audio context's rate). */
export async function decodeFile(f: File): Promise<{ samples: Float32Array; rate: number }> {
  const c = await audioContext();
  const buf = await c.decodeAudioData(await f.arrayBuffer());
  const out = new Float32Array(buf.length);
  for (let ch = 0; ch < buf.numberOfChannels; ch++) {
    const d = buf.getChannelData(ch);
    for (let i = 0; i < d.length; i++) out[i] += d[i] / buf.numberOfChannels;
  }
  return { samples: out, rate: buf.sampleRate };
}
