// Web build: the monitor (demo and WAV audio at 1x) and the sound-card input (getUserMedia).

let ctx: AudioContext | null = null;
let gain: GainNode | null = null;
let volume = 0.5;
// The demo is played 12 dB louder than in the desktop app (web/src/lib.rs) for a phone's speaker;
// its strong stations are held under full scale there (core's monitor::Monitor, an AGC looking
// 5 ms ahead). A DynamicsCompressor here let each onset through and added make-up gain: it clipped.

/** The audio context; made (or resumed) from a click, as browsers require. Safari and Firefox
 * keep it suspended until the page has been clicked or a key pressed: then it is resumed (a start
 * with none, as `?demo` does, would otherwise stay silent). */
export async function audioContext(): Promise<AudioContext> {
  if (!ctx) {
    // iPhone and iPad (every browser there is WebKit): Web Audio is "ambient" by default, silent
    // while the ring/silent switch is on. iOS 17 lets a page say it plays (audioSession); older
    // ones take that from a media element playing: a silent one, looped, from the first click.
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const nav = navigator as any;
    if (nav.audioSession) {
      try {
        nav.audioSession.type = 'playback';
      } catch {
        /* not settable */
      }
    }
    ctx = new AudioContext();
    gain = ctx.createGain();
    gain.gain.value = volume;
    gain.connect(ctx.destination);
    const unlock = () => {
      if (ctx && ctx.state !== 'running') void ctx.resume();
      if (!nav.audioSession && /iPhone|iPad|iPod|Macintosh/.test(navigator.userAgent) && 'ontouchend' in document) silentLoop();
      if (ctx?.state === 'running') {
        window.removeEventListener('pointerdown', unlock, true);
        window.removeEventListener('keydown', unlock, true);
      }
    };
    window.addEventListener('pointerdown', unlock, true);
    window.addEventListener('keydown', unlock, true);
  }
  // not awaited: without a click it never settles in some browsers, and the start must go on
  if (ctx.state === 'suspended') void ctx.resume().catch(() => {});
  return ctx;
}

let silent: HTMLAudioElement | null = null;

/** A silent WAV played in a loop (older iOS: the page then counts as playing media). */
function silentLoop() {
  if (silent) return;
  // 0.1 s of 8 kHz 8-bit silence
  const n = 800;
  const b = new Uint8Array(44 + n);
  const v = new DataView(b.buffer);
  const str = (o: number, t: string) => [...t].forEach((c, i) => (b[o + i] = c.charCodeAt(0)));
  str(0, 'RIFF');
  v.setUint32(4, 36 + n, true);
  str(8, 'WAVEfmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, 8000, true);
  v.setUint32(28, 8000, true);
  v.setUint16(32, 1, true);
  v.setUint16(34, 8, true);
  str(36, 'data');
  v.setUint32(40, n, true);
  b.fill(128, 44);
  silent = new Audio(URL.createObjectURL(new Blob([b], { type: 'audio/wav' })));
  silent.loop = true;
  silent.setAttribute('playsinline', '');
  void silent.play().catch(() => {
    silent = null;
  });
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

// Firefox makes no buffer under 8000 Hz (Chrome and Safari take 3000): the demo's 3200 Hz is
// played at 3x, 9600 Hz, everywhere, upsampled here by a windowed-sinc low-pass (cutoff 1500 Hz,
// the tones are 400-1200 Hz), its history kept across blocks so that they join without a click.
const UP = 3;
const HALF = 16; // input samples each side
const taps: Float32Array[] = (() => {
  const n = 2 * HALF * UP + 1;
  const h = new Float32Array(n);
  const fc = 1500 / (3200 * UP); // cutoff over the output rate
  for (let i = 0; i < n; i++) {
    const m = i - (n - 1) / 2;
    const sinc = m === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * m) / (Math.PI * m);
    const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)) + 0.08 * Math.cos((4 * Math.PI * i) / (n - 1));
    h[i] = sinc * w * UP;
  }
  // phase p: output sample UP*k + p from inputs k-HALF..k+HALF
  return Array.from({ length: UP }, (_, p) => {
    const t = new Float32Array(2 * HALF + 1);
    for (let j = 0; j < t.length; j++) {
      const i = (j - HALF) * UP + (HALF * UP) - p + ((n - 1) / 2 - HALF * UP);
      t[j] = i >= 0 && i < n ? h[i] : 0;
    }
    return t;
  });
})();
let hist = new Float32Array(2 * HALF); // the last input samples, for the next block
let histRate = 0;

/** `x` at `rate` upsampled 3x; delayed by HALF input samples (5 ms at 3200 Hz). */
function upsample(x: Float32Array, rate: number): Float32Array {
  if (rate !== histRate) {
    hist = new Float32Array(2 * HALF);
    histRate = rate;
  }
  const buf = new Float32Array(hist.length + x.length);
  buf.set(hist);
  buf.set(x, hist.length);
  const out = new Float32Array(x.length * UP);
  for (let k = 0; k < x.length; k++) {
    // centre input buf[k + HALF]
    for (let p = 0; p < UP; p++) {
      const t = taps[p];
      let v = 0;
      for (let j = 0; j < t.length && k + j < buf.length; j++) v += t[j] * buf[k + j];
      out[k * UP + p] = v;
    }
  }
  hist = buf.slice(buf.length - hist.length);
  return out;
}

export function play(x: Float32Array, rate: number) {
  if (!ctx || !gain || x.length === 0) return;
  let y = x;
  let r = rate;
  if (rate < 8000) {
    y = upsample(x, rate);
    r = rate * UP;
  }
  const b = ctx.createBuffer(1, y.length, r);
  b.copyToChannel(y as Float32Array<ArrayBuffer>, 0);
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
  hist = new Float32Array(2 * HALF);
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
