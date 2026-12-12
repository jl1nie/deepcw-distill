// Per-channel history the window keeps between snapshots: the last 6 s of decoder-input
// frames (what the model sees) and a level trace.
import { SPEC_BINS } from './types';

export const SPEC_COLS = 400; // 6 s of 15 ms frames

export class SpecStore {
  private m = new Map<number, Uint8Array>();

  get(id: number): Uint8Array {
    let a = this.m.get(id);
    if (!a) {
      a = new Uint8Array(SPEC_COLS * SPEC_BINS);
      this.m.set(id, a);
    }
    return a;
  }

  push(id: number, frames: number[]) {
    const a = this.get(id);
    const n = Math.min(frames.length / SPEC_BINS, SPEC_COLS);
    if (!n) return;
    a.copyWithin(0, n * SPEC_BINS);
    const src = frames.slice(frames.length - n * SPEC_BINS);
    a.set(src, (SPEC_COLS - n) * SPEC_BINS);
  }

  keep(ids: Set<number>) {
    for (const k of [...this.m.keys()]) if (!ids.has(k)) this.m.delete(k);
  }

  clear() {
    this.m.clear();
  }
}

/** Draw a stored spectrogram (time across, 400 Hz at the bottom) into a canvas of SPEC_COLS x SPEC_BINS. */
export function drawSpec(canvas: HTMLCanvasElement, a: Uint8Array, lut: Uint8ClampedArray) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const img = ctx.createImageData(SPEC_COLS, SPEC_BINS);
  for (let c = 0; c < SPEC_COLS; c++) {
    for (let b = 0; b < SPEC_BINS; b++) {
      const v = a[c * SPEC_BINS + b];
      const o = ((SPEC_BINS - 1 - b) * SPEC_COLS + c) * 4;
      img.data[o] = lut[v * 3];
      img.data[o + 1] = lut[v * 3 + 1];
      img.data[o + 2] = lut[v * 3 + 2];
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export const mmss = (t: number) => {
  const m = Math.floor(t / 60);
  const s = Math.floor(t - m * 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
};

export const clean = (s: string) => s.trim().split(/\s+/).join(' ');

/** A character the decoder was less sure of than this (percent) is shown as unsure. */
export const LOW_CONF = 60;

/** `clean(text)` with the confidence of each of its characters (spaces get 100). */
export function cleanConf(text: string, conf: number[] | undefined): { text: string; conf: number[] } {
  let out = '';
  const c: number[] = [];
  let gap = false;
  [...text].forEach((ch, i) => {
    if (/\s/.test(ch)) {
      gap = out.length > 0;
      return;
    }
    if (gap) {
      out += ' ';
      c.push(100);
      gap = false;
    }
    out += ch;
    c.push(conf?.[i] ?? 100);
  });
  return { text: out, conf: c };
}

/** Words of a cleaned line, each a list of [character, confidence]. */
export function confWords(text: string, conf: number[]): { word: string; chars: [string, number][] }[] {
  const out: { word: string; chars: [string, number][] }[] = [];
  let cur: [string, number][] = [];
  [...text].forEach((ch, i) => {
    if (ch === ' ') {
      if (cur.length) out.push({ word: cur.map((x) => x[0]).join(''), chars: cur });
      cur = [];
    } else cur.push([ch, conf[i] ?? 100]);
  });
  if (cur.length) out.push({ word: cur.map((x) => x[0]).join(''), chars: cur });
  return out;
}


/** Demo: the channel of the station we are answering. By the engine's channel id; if that
 *  channel has closed, the nearest one within 25 Hz of where we heard the station. */
export function workingId(
  channels: { id: number; f: number }[],
  demo: { working: [string, number] | null; working_ch: number | null } | null,
): number | null {
  const w = demo?.working;
  if (!w) return null;
  if (demo.working_ch !== null && channels.some((c) => c.id === demo.working_ch)) return demo.working_ch;
  const near = channels.filter((c) => Math.abs(c.f - w[1]) <= 25).sort((a, b) => Math.abs(a.f - w[1]) - Math.abs(b.f - w[1]))[0];
  return near ? near.id : null;
}
