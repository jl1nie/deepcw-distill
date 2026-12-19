/// <reference types="vite/client" />
// Web build: the worker thread of the Tauri back end (gui/src-tauri/src/main.rs: worker), in a
// Web Worker. It owns the session (the engine and the demo, in WASM), paces the audio in real
// time or faster, and sends a snapshot about ten times a second.

import init, { Session } from './pkg/distillcw_web.js';
import wasmUrl from './pkg/distillcw_web_bg.wasm?url';

const ready = init({ module_or_path: wasmUrl });

type Kind = 'demo' | 'wav' | 'device';
let s: Session | null = null;
let kind: Kind = 'demo';
let speed = 1;
let timer: ReturnType<typeof setInterval> | null = null;
// pacing: audio time done since (wall clock) t0
let t0 = 0;
let tAudio = 0;
let lastSnap = 0;
// a file
let wav: Float32Array | null = null;
let rate = 3200;
let wavPos = 0;

const post = (m: unknown, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

function end(e?: unknown) {
  if (timer) clearInterval(timer);
  timer = null;
  if (e !== undefined) post({ type: 'error', message: e instanceof Error ? e.message : String(e) });
  s?.free();
  s = null;
  wav = null;
  post({ type: 'stopped' });
}

function snapshot(force = false) {
  const now = performance.now();
  if (!s || (!force && now - lastSnap < 100)) return;
  lastSnap = now;
  post({ type: 'snapshot', json: s.snapshot() });
}

/** Time `f` (WASM has no clock) and count it as the engine's CPU time. */
function timed<T>(f: () => T): T {
  const c0 = performance.now();
  const r = f();
  s!.add_cpu((performance.now() - c0) / 1000);
  return r;
}

function tick() {
  if (!s) return;
  try {
    const stopAt = performance.now() + 40;
    const due = speed > 0 ? ((performance.now() - t0) / 1000) * speed : Infinity;
    while (s && tAudio < due && performance.now() < stopAt) {
      if (kind === 'demo') {
        tAudio += timed(() => s!.demo_step(speed === 1));
      } else if (wav) {
        const n = Math.max(1, Math.round(0.1 * rate));
        const x = wav.subarray(wavPos, wavPos + n);
        if (x.length === 0) {
          timed(() => s!.flush());
          snapshot(true);
          return end();
        }
        timed(() => s!.push(x));
        if (speed === 1) {
          const m = x.slice();
          post({ type: 'monitor', samples: m, rate }, [m.buffer]);
        }
        wavPos += x.length;
        tAudio += x.length / rate;
        s.set_pos(wavPos / rate, wav.length / rate);
      }
    }
    if (s && kind === 'demo') {
      const m = s.take_monitor();
      // the demo's band noise is about -28 dBFS (room for its strongest stations): 12 dB more
      // for a phone's speaker; audio.ts limits the peaks
      for (let i = 0; i < m.length; i++) m[i] *= 4;
      if (speed === 1 && m.length) post({ type: 'monitor', samples: m, rate: 3200 }, [m.buffer]);
    }
    snapshot();
  } catch (e) {
    end(e);
  }
}

self.onmessage = async (ev: MessageEvent) => {
  const m = ev.data;
  try {
    await ready;
    switch (m.type) {
      case 'start':
        if (s) end();
        kind = m.source.kind;
        speed = m.speed ?? 1;
        rate = m.rate ?? 3200;
        wav = m.samples ?? null;
        wavPos = 0;
        s = new Session(JSON.stringify(m.source), JSON.stringify(m.settings), rate);
        t0 = performance.now();
        tAudio = 0;
        lastSnap = 0;
        // a sound card's blocks come as messages; a file and the demo are paced here
        if (kind !== 'device') timer = setInterval(tick, 20);
        break;
      case 'audio':
        if (s && kind === 'device') {
          timed(() => s!.push(m.samples));
          snapshot();
        }
        break;
      case 'stop':
        if (s) end();
        else post({ type: 'stopped' });
        break;
      case 'speed':
        speed = m.speed;
        t0 = performance.now();
        tAudio = 0;
        break;
      case 'single':
        s?.set_single(m.f);
        break;
      case 'single_auto':
        s?.set_single_auto();
        break;
      case 'skimmer':
        s?.set_skimmer();
        break;
      case 'close':
        s?.close_channel(m.id);
        break;
    }
  } catch (e) {
    end(e);
  }
};
