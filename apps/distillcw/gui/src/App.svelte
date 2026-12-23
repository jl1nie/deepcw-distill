<script lang="ts">
  import { invoke } from '@tauri-apps/api/core';
  import { listen } from '@tauri-apps/api/event';
  import { open } from '@tauri-apps/plugin-dialog';
  import { onMount } from 'svelte';
  import WaterfallPanel from './lib/WaterfallPanel.svelte';
  import FocusPanel from './lib/FocusPanel.svelte';
  import LogTable, { type Row } from './lib/LogTable.svelte';
  import OperatorPanel from './lib/OperatorPanel.svelte';
  import PickPanel from './lib/PickPanel.svelte';
  import { SpecStore, clean, cleanConf, mmss } from './lib/store';
  import type { ChannelDto, DemoDto, PickDto, Snapshot } from './lib/types';

  // ---- settings (kept between runs in localStorage)
  const saved = JSON.parse(localStorage.getItem('distillcw') ?? '{}');
  let source = $state<'device' | 'wav' | 'demo'>(saved.source ?? 'demo');
  let demoRate = $state<number>(saved.demoRate ?? 6);
  // contest: W/VE callers a minute (at 2 most CQs go unanswered: too few to try the app on)
  let contestRate = $state<number>(saved.contestRate ?? 4);
  let demoWpm = $state<number>(saved.ourWpm ?? 30);
  let demoFew = $state<boolean>(saved.demoFew ?? false);
  // the contest run (ARRL DX CW from Japan), worked with the single decoder
  let demoContest = $state<boolean>(saved.demoContest ?? false);
  // the contest in search and pounce (we call W/VE runners), calling on the decoder's peek or not
  let demoSnp = $state<boolean>(saved.demoSnp ?? false);
  let demoPeek = $state<boolean>(saved.demoPeek ?? true);
  // stations calling at once in each demo, [least, most] (least 0: as many as are waiting)
  type Range = [number, number];
  const CALLERS: { key: 'pileup' | 'single' | 'run' | 'snp' | 'nearby'; label: string; def: Range; min: number; max: number; title: string }[] = [
    { key: 'pileup', label: 'Pileup', def: [1, 10], min: 1, max: 30, title: 'Pileup (skimmer): stations calling us at once' },
    { key: 'single', label: 'Single', def: [1, 3], min: 1, max: 30, title: 'Single: stations calling us at once' },
    { key: 'run', label: 'Contest Run', def: [1, 5], min: 1, max: 30, title: 'Contest, Run: W/VE stations calling us at once' },
    { key: 'snp', label: 'Contest S&P', def: [1, 5], min: 0, max: 30, title: 'Contest, S&P: other JA stations calling the runner at once, besides us (0-0: we call alone)' },
    { key: 'nearby', label: 'S&P: runners nearby', def: [1, 2], min: 0, max: 4, title: 'Contest, S&P: other stations (W/VE, some JA) running within 250 Hz of the one we go to; of the W/VE ones heard together we call the strongest' },
  ];
  // (the nearby runners' default was 1-4 for a while: too crowded)
  if (String(saved.stationsAtOnce?.nearby) === '1,4') delete saved.stationsAtOnce.nearby;
  let callers = $state(Object.fromEntries(CALLERS.map((c) => [c.key, [...(saved.stationsAtOnce?.[c.key] ?? c.def)]])) as Record<string, Range>);
  /** A range as typed, made whole: numbers from the field's least to its most, the other end moved along. */
  function fixRange(key: string, changed: 0 | 1) {
    const c = CALLERS.find((x) => x.key === key)!;
    const n = (v: unknown, d: number, lo: number) => (typeof v === 'number' && isFinite(v) ? Math.min(Math.max(Math.round(v), lo), c.max) : d);
    let [a, b] = [n(callers[key][0], c.def[0], 0), n(callers[key][1], c.def[1], c.min)];
    if (a > b) changed === 0 ? (b = a) : (a = b);
    callers[key] = [a, b];
  }
  let demoSeed = $state<number>(saved.demoSeed ?? 0);
  // our call in the demo (distillcw_core::ui::DEFAULT_MY_CALL)
  let demoMy = $state<string>(saved.demoMy ?? 'JL1NIE');
  // what we send for our power in the contest (distillcw_core::ui::my_power)
  let demoPower = $state<string>(saved.demoPower ?? 'ATT');
  let device = $state<string>(saved.device ?? '');
  let wavPath = $state<string>(saved.wavPath ?? '');
  let speed = $state<number>(saved.speed ?? 1);
  let bw = $state<number>(saved.bw ?? 50);
  let thresh = $state<number>(saved.thresh ?? 6);
  let maxCh = $state<number>(saved.maxCh ?? 12);
  let reset = $state<boolean>(saved.reset ?? true);
  let lo = $state<number>(saved.lo ?? 300);
  let hi = $state<number>(saved.hi ?? 1200);
  // the radio's IF filter: pitch and -6 dB width set the band and the channel count (0: off)
  let rxPitch = $state<number>(saved.rxPitch ?? 700);
  let rxWidth = $state<number>(saved.rxWidth ?? 0);
  // mirrors distillcw_core::engine::filter_band (keep the two in step; core/tests/filter_band.rs)
  function filterBand(pitch: number, width: number, chBw: number): [number, number, number] {
    const half = Math.max(width / 2 - Math.max(0.1 * width, 25), 50);
    const l = Math.max(pitch - half, 100), h = Math.min(pitch + half, 1550);
    return [l, h, Math.min(Math.max(Math.floor((h - l) / chBw) + 1, 1), 12)];
  }
  const band = $derived(rxWidth > 0 ? filterBand(rxPitch, rxWidth, bw) : [lo, hi, maxCh]);
  let wfHeight = $state<number>(saved.wfHeight ?? 240);
  let volume = $state<number>(saved.volume ?? 0.5);
  let muted = $state<boolean>(saved.muted ?? false);
  let output = $state<string>(saved.output ?? '');
  $effect(() => {
    invoke('set_volume', { v: muted ? 0 : volume });
  });
  $effect(() => {
    localStorage.setItem('distillcw', JSON.stringify({ source, device, wavPath, speed, bw, thresh, maxCh, reset, lo, hi, rxPitch, rxWidth, wfHeight, volume, muted, output, demoRate, contestRate, ourWpm: demoWpm, demoSeed, demoFew, demoContest, demoSnp, demoPeek, demoMy, stationsAtOnce: callers, demoPower }));
  });

  // ---- live state
  let devices = $state<string[]>([]);
  let outputs = $state<string[]>([]);
  let running = $state(false);
  let error = $state('');
  let showSettings = $state(false);
  // the header's height: the settings open under it, at the window's right whatever row ⚙ wraps to
  let headerH = $state(48);
  let mode = $state<'skimmer' | 'single'>('skimmer');
  let t = $state(0);
  let load = $state(0);
  let pos = $state<number | null>(null);
  let duration = $state<number | null>(null);
  let channels = $state<ChannelDto[]>([]);
  let focus = $state<number | null>(null);
  let lastAdvice = ''; // the picker's advice whose channel was last focused for us
  let tick = $state(0);
  let rows = $state<Row[]>([]);
  let demo = $state<DemoDto | null>(null);
  let pick = $state<PickDto | null>(null);
  const store = new SpecStore();
  let wf = $state<WaterfallPanel>();

  // the picked station's call, when the Channel panel shows its channel
  const pickedCall = $derived(pick?.picked && pick.picked.ch === focus ? pick.picked.text : null);
  const focused = $derived(channels.find((c) => c.id === focus) ?? null);
  const status = $derived(error ? 'error' : running ? 'run' : 'off');

  async function refreshDevices() {
    try {
      devices = await invoke<string[]>('input_devices');
      outputs = await invoke<string[]>('output_devices');
    } catch (e) {
      error = String(e);
    }
  }

  async function pickWav() {
    const p = await open({ multiple: false, filters: [{ name: 'WAV audio', extensions: ['wav'] }] });
    if (typeof p === 'string') {
      wavPath = p;
      source = 'wav';
    }
  }

  async function start() {
    error = '';
    channels = [];
    clearRows();
    focus = null;
    lastAdvice = '';
    pick = null;
    store.clear();
    wf?.clear();
    showSettings = false;
    demo = null;
    logged = 0;
    CALLERS.forEach((c) => fixRange(c.key, 0));
    const demoKey = demoContest ? (demoSnp ? 'snp' : 'run') : demoFew ? 'single' : 'pileup';
    const src =
      source === 'wav' ? { kind: 'wav', path: wavPath, speed }
      : source === 'demo' ? { kind: 'demo', seed: demoSeed, rate: demoContest ? contestRate : demoFew ? 2 : demoRate, wpm: demoWpm, speed, few: demoFew && !demoContest, contest: demoContest, my: demoMy, snp: demoContest && demoSnp, peek: demoPeek, callers: $state.snapshot(callers[demoKey]), nearby: $state.snapshot(callers.nearby), power: demoPower }
      : { kind: 'device', name: device || null };
    try {
      // the demo has its own receiver and band: the radio filter is for live audio and WAV files
      await invoke('start', { source: src, settings: { bw, lo: band[0], hi: band[1], thresh_db: thresh, max_channels: source === 'demo' ? maxCh : band[2], reset, output: output || null } });
      running = true;
      mode = 'skimmer';
    } catch (e) {
      error = String(e);
    }
  }

  const stop = () => invoke('stop');
  const single = (f: number) => invoke('set_single', { f });
  const skimmer = () => invoke('set_skimmer');
  const toSingle = () => invoke('set_single_auto');
  const closeCh = (id: number) => invoke('close_channel', { id });
  function setSpeed(s: number) {
    speed = s;
    if (running) invoke('set_speed', { speed: s });
  }

  // rows of the log: one per frequency (stations within 25 Hz share a row); each transmission
  // copied there is added to the right of the row, so a QSO reads left to right
  const segGroup = new Map<string, number>(); // channel line -> row id
  let nextRow = 1;

  function updateRows(s: Snapshot) {
    let next = rows;
    let changed = false;
    const touch = () => {
      if (!changed) next = rows.map((r) => ({ ...r, segs: [...r.segs] }));
      changed = true;
    };
    for (const ch of s.channels) {
      ch.lines.forEach((l, i) => {
        const key = `${ch.id}:${l.t.toFixed(2)}`;
        const { text, conf } = cleanConf(l.text, l.conf);
        if (!text) return;
        const live = i === ch.lines.length - 1 && s.t - l.t < 20;
        let id = segGroup.get(key);
        if (id === -1) return; // its QSO is over and off the log
        let r = id === undefined ? undefined : next.find((x) => x.id === id);
        if (!r) {
          touch();
          // the row of this frequency, unless it has been quiet for 15 s: then a new row
          r = next
            .filter((x) => Math.abs(x.f - ch.f) <= 25 && l.t - x.t <= 15)
            .sort((a, b) => Math.abs(a.f - ch.f) - Math.abs(b.f - ch.f))[0];
          if (!r) {
            r = { id: nextRow++, ch: ch.id, f: ch.f, db: ch.level_db, t: l.t, segs: [] };
            next.push(r);
          }
          segGroup.set(key, r.id);
          r.segs.push({ key, t: l.t, text, conf, live });
          r.segs.sort((a, b) => a.t - b.t);
        }
        const g = r.segs.find((x) => x.key === key)!;
        if (g.text !== text || g.live !== live || r.f !== ch.f) {
          touch();
          const rr = next.find((x) => x.id === r!.id)!;
          const gg = rr.segs.find((x) => x.key === key)!;
          gg.text = text;
          gg.conf = conf;
          gg.live = live;
          rr.f = ch.f;
          rr.ch = ch.id;
          rr.db = ch.level_db;
          rr.t = Math.max(rr.t, l.t);
        }
      });
    }
    // a line whose channel is gone or has moved on is no longer being copied
    const open = new Set(s.channels.flatMap((c) => c.lines.length ? [`${c.id}:${c.lines[c.lines.length - 1].t.toFixed(2)}`] : []));
    for (const r of rows) {
      for (const g of r.segs) {
        if (g.live && !open.has(g.key)) {
          touch();
          next.find((x) => x.id === r.id)!.segs.find((x) => x.key === g.key)!.live = false;
        }
      }
    }
    if (changed) {
      // keep the rows heard most recently; a row keeps its last 40 transmissions
      if (next.length > 300) next = [...next].sort((a, b) => b.t - a.t).slice(0, 200);
      for (const r of next) if (r.segs.length > 40) r.segs = r.segs.slice(-40);
      rows = next;
    }
  }

  // demo: a QSO logged ends that frequency's row: it leaves the log
  let logged = 0;
  function dropWorked(d: DemoDto | null) {
    if (!d) return;
    const done = d.stats.qsos + d.stats.busts;
    if (done <= logged) return;
    logged = done;
    const q = d.log[d.log.length - 1];
    if (!q) return;
    const gone = rows.filter((r) => Math.abs(r.f - q.f) <= 25);
    if (!gone.length) return;
    for (const r of gone) for (const g of r.segs) segGroup.set(g.key, -1); // its lines stay out
    rows = rows.filter((r) => !gone.includes(r));
  }

  function clearRows() {
    rows = [];
    segGroup.clear();
  }

  function onSnapshot(s: Snapshot) {
    t = s.t;
    load = s.load;
    mode = s.mode;
    pos = s.pos;
    duration = s.duration;
    demo = s.demo;
    pick = s.pick;
    dropWorked(s.demo);
    wf?.push(s.wf, s.wf_df);
    for (const c of s.channels) store.push(c.id, c.spec);
    store.keep(new Set(s.channels.map((c) => c.id)));
    channels = s.channels;
    if (focus !== null && !s.channels.some((c) => c.id === focus)) focus = null;
    // a station is picked up: focus its channel and keep it there through its QSO (until
    // another is picked); a click can still look elsewhere meanwhile
    const a = s.pick?.picked ?? null;
    if (a && a.ch !== null && `${a.text}@${a.ch}` !== lastAdvice && s.channels.some((c) => c.id === a.ch)) {
      focus = a.ch;
      lastAdvice = `${a.text}@${a.ch}`;
    }
    if (focus === null && s.channels.length) {
      // follow the strongest channel until the user picks one
      focus = [...s.channels].sort((a, b) => b.level_db - a.level_db)[0].id;
    }
    if (s.mode === 'single' && s.channels.length === 1) focus = s.channels[0].id;
    updateRows(s);
    tick++;
  }

  onMount(() => {
    refreshDevices();
    invoke<string | null>('autostart_wav').then((p) => {
      if (p === 'demo' || p === 'single' || p === 'contest' || p === 'snp' || p === 'snp-confirmed') {
        source = 'demo';
        demoFew = p === 'single';
        demoContest = p === 'contest' || p.startsWith('snp');
        demoSnp = p.startsWith('snp');
        if (demoSnp) demoPeek = p === 'snp';
        start();
      } else if (p) {
        source = 'wav';
        wavPath = p;
        start();
      }
    });
    const un = [
      listen<Snapshot>('snapshot', (e) => onSnapshot(e.payload)),
      listen<string>('error', (e) => (error = e.payload)),
      listen('stopped', () => (running = false)),
    ];
    return () => un.forEach((p) => p.then((f) => f()));
  });
</script>

<header bind:offsetHeight={headerH}>
  <div class="brand" title="DistillCW: a CW skimmer on a small streaming model distilled from DeepCW"><span class="logo">▄ ▄▄▄</span><b>DistillCW</b></div>

  <div class="src">
    <span class="dot {status}" title={status === 'run' ? 'Running' : status === 'error' ? error : 'Stopped'}></span>
    <div class="seg">
      <button class:on={source === 'device'} disabled={running} onclick={() => (source = 'device')}>Sound card</button>
      <button class:on={source === 'wav'} disabled={running} onclick={() => (source = 'wav')}>WAV</button>
      <button class:on={source === 'demo'} disabled={running} onclick={() => (source = 'demo')} title="A simulated pileup, worked automatically from what the skimmer copies">Demo</button>
    </div>
    {#if source === 'device'}
      <select bind:value={device} disabled={running} onfocus={refreshDevices} title="Input device">
        <option value="">Default input</option>
        {#each devices as d (d)}<option value={d}>{d}</option>{/each}
      </select>
    {:else}
      {#if source === 'demo'}
        <div class="seg" title="Pileup: many callers, worked with the skimmer. Single: a few callers at a time, worked with the single decoder.">
          <button class:on={!demoFew && !demoContest} disabled={running} onclick={() => ((demoFew = false), (demoContest = false))}>Pileup</button>
          <button class:on={demoFew && !demoContest} disabled={running} onclick={() => ((demoFew = true), (demoContest = false))}>Single</button>
          <button class:on={demoContest} disabled={running} onclick={() => ((demoFew = false), (demoContest = true))} title="The ARRL DX CW contest from Japan: W/VE stations, the exchange carries their state">Contest</button>
        </div>
        {#if demoContest}
          <div class="seg" title="Run: we call CQ and W/VE stations call us. S&P: we tune from one W/VE runner to the next and call him as his CQ ends, against other JA stations.">
            <button class:on={!demoSnp} disabled={running} onclick={() => (demoSnp = false)}>Run</button>
            <button class:on={demoSnp} disabled={running} onclick={() => (demoSnp = true)}>S&amp;P</button>
          </div>
          {#if demoSnp}
            <label class="chk" title="Call as soon as the decoder's peek completes his CQ (the rest of a chunk taken for noise once his carrier is off), instead of waiting for its final copy (0.5-1 s later)"><input type="checkbox" bind:checked={demoPeek} disabled={running} /> Peek</label>
          {/if}
        {/if}
      {/if}
      {#if source === 'wav'}
        <button onclick={pickWav} disabled={running} title={wavPath}>{wavPath.split(/[\\/]/).pop() || 'Open…'}</button>
      {/if}
      <div class="seg speed" title="Playback speed">
        {#each [1, 2, 4, 0] as s (s)}
          <button class:on={speed === s} onclick={() => setSpeed(s)}>{s ? `${s}×` : 'max'}</button>
        {/each}
      </div>
      <div class="vol" title={speed === 1 ? 'Monitor volume' : 'Sound plays at 1× only'}>
        <button class="icon" onclick={() => (muted = !muted)} aria-label={muted ? 'Unmute' : 'Mute'}>{muted || speed !== 1 ? '🔇' : volume > 0.5 ? '🔊' : '🔉'}</button>
        <input type="range" min="0" max="1" step="0.05" bind:value={volume} disabled={muted || speed !== 1} />
      </div>
    {/if}
    {#if running}
      <button class="primary" onclick={stop}>■ Stop</button>
    {:else}
      <button class="primary" onclick={start} disabled={source === 'wav' && !wavPath}>▶ Start</button>
    {/if}
  </div>

  <div class="seg" title="Skimmer: open a channel on every signal. Single: click the waterfall to decode one frequency.">
    <button class:on={mode === 'skimmer'} disabled={!running || demo?.kind === 'single'} onclick={skimmer}>Skimmer</button>
    <button class:on={mode === 'single'} disabled={!running} onclick={toSingle}
      title="Decode one station: listen to the whole band, lock onto the first signal that appears and follow it; let go after 5 s of silence. Click the waterfall to pin a frequency instead.">Single</button>
  </div>

  <span class="spacer"></span>

  <div class="stat mono">
    {#if duration}
      <div class="prog" title="{mmss(pos ?? 0)} / {mmss(duration)}"><i style:width="{((pos ?? 0) / duration) * 100}%"></i></div>
      <span>{mmss(pos ?? 0)} / {mmss(duration)}</span>
    {:else}
      <span>{mmss(t)}</span>
    {/if}
    <span class="muted">CPU {(load * 100).toFixed(0)}%</span>
  </div>

  <div class="settings">
    <button class="icon" class:on={showSettings} onclick={() => (showSettings = !showSettings)} title="Settings" aria-label="Settings">⚙</button>
    {#if showSettings}
      <div class="popover" style:top="{headerH + 4}px">
        <h2>Decoder</h2>
        <label>Channel filter
          <select bind:value={bw} disabled={running}>
            <option value={25}>±25 Hz</option><option value={50}>±50 Hz</option><option value={100}>±100 Hz</option>
          </select></label>
        <label title="After 4 s without a character the channel's decoder starts afresh (a long stretch of noise otherwise stops a causal model)">
          <span>Reset after silence</span><input type="checkbox" bind:checked={reset} disabled={running} /></label>
        <label title="Where WAV and demo audio is played (at 1x)">Audio output
          <select bind:value={output} disabled={running} onfocus={refreshDevices} class="dev">
            <option value="">System default</option>
            {#each outputs as d (d)}<option value={d}>{d}</option>{/each}
          </select></label>
        <h2>Skimmer</h2>
        <label title="The radio's CW filter (-6 dB width) and its pitch: the skimmer and Single look only inside it, with channels for its width">Radio filter
          <span><select bind:value={rxWidth} disabled={running}>
            <option value={0}>Off</option><option value={1000}>1000 Hz</option><option value={600}>600 Hz</option><option value={500}>500 Hz</option>
            <option value={400}>400 Hz</option><option value={300}>300 Hz</option><option value={250}>250 Hz</option><option value={200}>200 Hz</option>
          </select>{#if rxWidth > 0} at <input type="number" bind:value={rxPitch} min="300" max="1500" step="10" disabled={running} /> Hz{/if}</span></label>
        {#if rxWidth > 0}
          <div class="row">Band <span class="muted">{band[0].toFixed(0)}–{band[1].toFixed(0)} Hz</span></div>
        {:else}
          <label>Band <span><input type="number" bind:value={lo} min="100" max="3000" step="50" disabled={running} />–<input type="number" bind:value={hi} min="200" max="1600" step="50" disabled={running} /> Hz</span></label>
        {/if}
        <label>Detection threshold <span><input type="number" bind:value={thresh} min="3" max="20" disabled={running} /> dB</span></label>
        {#if rxWidth > 0}
          <div class="row">Channels at most <span class="muted">{band[2]}</span></div>
        {:else}
          <label>Channels at most <input type="number" bind:value={maxCh} min="1" max="32" disabled={running} /></label>
        {/if}
        <h2>Demo pileup</h2>
        <label title="New callers a minute (60 are waiting at the start)">Arrivals <span><input type="number" bind:value={demoRate} min="1" max="30" disabled={running} /> /min</span></label>
        <label title="Contest: new W/VE callers a minute (each calls for 20-180 s)">Contest arrivals <span><input type="number" bind:value={contestRate} min="1" max="12" disabled={running} /> /min</span></label>
        <label title="The call we send in CQ and TU">My call <input type="text" class="call" bind:value={demoMy} maxlength="12" spellcheck="false" autocapitalize="characters" disabled={running} oninput={() => (demoMy = demoMy.toUpperCase())} /></label>
        <label title="Contest: what we send for our power after 5NN (ATT = 100 W, KW, 5TT = 500 W, ...)">My power <input type="text" class="call" bind:value={demoPower} maxlength="5" spellcheck="false" autocapitalize="characters" disabled={running} oninput={() => (demoPower = demoPower.toUpperCase())} /></label>
        <label title="Our sending speed">Our speed <span><input type="number" bind:value={demoWpm} min="12" max="45" disabled={running} /> wpm</span></label>
        <label title="Same seed, same pileup">Seed <input type="number" bind:value={demoSeed} min="0" disabled={running} /></label>
        <h2>Stations at once</h2>
        {#each CALLERS as c (c.key)}
          <label title="{c.title}, at least and at most.{c.key === 'snp' || c.key === 'nearby' ? '' : ' At least 0: as many as are waiting, up to the most. 1 or more: each round a number between the two, new stations coming when too few wait.'}">{c.label}
            <span><input type="number" bind:value={callers[c.key][0]} onchange={() => fixRange(c.key, 0)} min="0" max={c.max} aria-label="{c.label}: at least" disabled={running} />–<input type="number" bind:value={callers[c.key][1]} onchange={() => fixRange(c.key, 1)} min={c.min} max={c.max} aria-label="{c.label}: at most" disabled={running} /></span></label>
        {/each}
        <p class="muted small">Changes apply at the next Start.</p>
      </div>
    {/if}
  </div>
</header>

{#if error}
  <div class="error" role="alert"><span>⚠ {error}</span><button class="link" onclick={() => (error = '')}>Dismiss</button></div>
{/if}

<main>
  <div class="right">
    <WaterfallPanel bind:this={wf} lo={demo ? demo.band[0] : band[0]} hi={demo ? demo.band[1] : band[1]} {bw} truth={demo?.on_air ?? []} txing={!!demo?.sending} ours={demo?.snp?.call_df && demo.working ? { f: demo.working[1] + demo.snp.call_df[0], df: demo.snp.call_df[0] } : null} markers={channels} {focus} {running} bind:height={wfHeight}
      onpick={single} onfocus={(id) => (focus = id)} />
    <div class="lower" class:demo={!!demo}>
      {#if demo}
        <div class="pair three">
          <div class="wide"><FocusPanel ch={focused} {store} {tick} {bw} {mode} call={pickedCall} onclose={closeCh} /></div>
          <div class="wide"><PickPanel p={pick} now={t} working={demo.working} onfocus={(id) => (focus = id)} /></div>
          <OperatorPanel d={demo} {t} {channels} />
        </div>
      {:else}
        <div class="pair wide">
          <FocusPanel ch={focused} {store} {tick} {bw} {mode} call={pickedCall} onclose={closeCh} />
          <PickPanel p={pick} now={t} onfocus={(id) => (focus = id)} />
        </div>
      {/if}
      <LogTable {rows} {focus} now={t} working={demo?.working ?? null} onpick={(id) => { if (channels.some((c) => c.id === id)) focus = id; }} onclear={clearRows} />
    </div>
  </div>
</main>

<style>
  header { display: flex; align-items: center; gap: 10px; padding: 6px 10px; background: var(--panel); border-bottom: 1px solid var(--line); flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 6px; font-size: 15px; }
  .logo { color: #f2b84b; letter-spacing: -1px; font-weight: 900; }
  .src { display: flex; align-items: center; gap: 8px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--line); }
  .dot.run { background: #22c55e; box-shadow: 0 0 6px #22c55e; }
  .dot.error { background: #ef4444; }
  .spacer { flex: 1; }
  .vol { display: flex; align-items: center; gap: 4px; }
  .vol .icon { border: none; background: none; padding: 0 2px; }
  .vol input { width: 64px; padding: 0; }
  .stat { display: flex; align-items: center; gap: 10px; font-size: 13px; }
  .prog { width: 90px; height: 6px; background: var(--alt); border-radius: 3px; overflow: hidden; }
  .prog i { display: block; height: 100%; background: var(--accent); }
  .settings { position: relative; }
  .popover {
    position: fixed; right: 8px; z-index: 10; width: 300px; max-height: calc(100vh - 70px); overflow-y: auto;
    background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25); display: flex; flex-direction: column; gap: 8px;
  }
  .popover h2 { margin-top: 4px; }
  .popover label, .popover .row { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 13px; }
  .popover input[type='number'] { width: 64px; padding: 2px 6px; }
  .popover input.call { width: 96px; padding: 2px 6px; text-transform: uppercase; font-family: var(--mono, monospace); }
  .popover .dev { max-width: 170px; }
  .small { font-size: 12px; margin: 0; }
  .error { display: flex; justify-content: space-between; align-items: center; background: var(--err-bg); border-bottom: 1px solid var(--err-line); padding: 6px 12px; }
  main { flex: 1; display: grid; grid-template-columns: minmax(0, 1fr); min-height: 0; }
  .right { display: flex; flex-direction: column; gap: 8px; padding: 8px; min-height: 0; min-width: 0; }
  .lower { flex: 1; display: grid; grid-template-rows: minmax(170px, 1fr) minmax(150px, 1.2fr); gap: 8px; min-height: 0; }
  .lower.demo { grid-template-rows: minmax(230px, 1fr) minmax(200px, 1.3fr); }
  .pair { display: grid; grid-template-columns: 1.4fr 1fr; gap: 8px; min-height: 0; }
  .pair.three { grid-template-columns: 1.3fr 1fr 1.2fr; }
  .pair.three > .wide { display: contents; }
  /* a phone: the waterfall, what was copied and, in the demo, the operator; the channel's
     detail, the candidates, speed, volume slider and CPU only on a wider screen */
  @media (max-width: 700px) {
    header { gap: 6px; padding: 6px; }
    .src { flex-wrap: wrap; gap: 6px; }
    .seg button { padding: 4px 9px; white-space: nowrap; }
    .speed, .prog, .stat .muted, .spacer { display: none; }
    .vol input { width: 80px; }
    .right { padding: 6px; gap: 6px; overflow-y: auto; }
    .right > :global(*) { flex-shrink: 0; }
    .lower, .lower.demo { display: flex; flex-direction: column; flex: 1 0 auto; }
    .wide, .pair.three > .wide { display: none; }
    .pair.three { display: block; }
    .lower > :global(.log) { flex: 1 0 auto; min-height: 45vh; }
    .popover { left: 6px; right: 6px; width: auto; max-height: 80vh; }
  }
</style>
