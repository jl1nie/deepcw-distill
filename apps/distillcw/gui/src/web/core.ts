// Web build: stands in for @tauri-apps/api/core (vite.config.ts, mode "web"). The commands the
// window gives the Tauri back end go to the worker (worker.ts), or to the audio in the page.

import { emit } from './event';
import { fileByName } from './dialog';
import * as audio from './audio';

let worker: Worker | null = null;
let inputs = new Map<string, string>();
let outputs = new Map<string, string>();

function w(): Worker {
  if (!worker) {
    worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (ev) => {
      const m = ev.data;
      if (m.type === 'snapshot') emit('snapshot', JSON.parse(m.json));
      else if (m.type === 'monitor') audio.play(m.samples, m.rate);
      else if (m.type === 'error') emit('error', m.message);
      else if (m.type === 'stopped') {
        audio.stopInput();
        emit('stopped');
      }
    };
    worker.onerror = (e) => emit('error', e.message || 'the decoder stopped');
  }
  return worker;
}

type Args = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any

async function start(a: Args) {
  const { source, settings } = a;
  await audio.audioContext();
  audio.clearMonitor();
  if (settings.output && outputs.has(settings.output)) await audio.setOutput(outputs.get(settings.output)!);
  if (source.kind === 'wav') {
    const f = fileByName(source.path);
    if (!f) throw new Error('Open the file again (the browser does not keep it between visits)');
    const { samples, rate } = await audio.decodeFile(f);
    w().postMessage({ type: 'start', source: { kind: 'wav' }, settings, speed: source.speed, samples, rate }, [samples.buffer]);
  } else if (source.kind === 'device') {
    const worker = w();
    const id = source.name ? (inputs.get(source.name) ?? null) : null;
    // the worker must have the session before the first block
    let started = false;
    const rate = await audio.startInput(id, (x) => {
      if (started) worker.postMessage({ type: 'audio', samples: x }, [x.buffer]);
    });
    worker.postMessage({ type: 'start', source: { kind: 'device' }, settings, rate });
    started = true;
  } else {
    w().postMessage({ type: 'start', source, settings, speed: source.speed });
  }
}

export async function invoke<T = unknown>(cmd: string, args: Args = {}): Promise<T> {
  let r: unknown = null;
  switch (cmd) {
    case 'autostart_wav': {
      // ?demo starts the pileup demo; ?demo=single, contest, snp (S&P, peek) or snp-confirmed
      // another (as the desktop app's DISTILLCW_DEMO)
      const q = new URLSearchParams(location.search);
      const kinds = ['single', 'contest', 'snp', 'snp-confirmed'];
      r = q.has('demo') ? (kinds.includes(q.get('demo') ?? '') ? q.get('demo') : 'demo') : null;
      break;
    }
    case 'input_devices':
      inputs = await audio.inputDevices();
      r = [...inputs.keys()];
      break;
    case 'output_devices':
      outputs = await audio.outputDevices();
      r = [...outputs.keys()];
      break;
    case 'start':
      await start(args);
      break;
    case 'stop':
      audio.stopInput();
      w().postMessage({ type: 'stop' });
      break;
    case 'set_single':
      w().postMessage({ type: 'single', f: args.f });
      break;
    case 'set_single_auto':
      w().postMessage({ type: 'single_auto' });
      break;
    case 'set_skimmer':
      w().postMessage({ type: 'skimmer' });
      break;
    case 'close_channel':
      w().postMessage({ type: 'close', id: args.id });
      break;
    case 'set_speed':
      audio.clearMonitor();
      w().postMessage({ type: 'speed', speed: args.speed });
      break;
    case 'set_volume':
      audio.setVolume(args.v);
      break;
    default:
      throw new Error(`unknown command ${cmd}`);
  }
  return r as T;
}
