<script lang="ts">
  import { invoke } from '@tauri-apps/api/core';
  import { listen } from '@tauri-apps/api/event';
  import { open } from '@tauri-apps/plugin-dialog';
  import { onMount } from 'svelte';
  import WaterfallPanel from './lib/WaterfallPanel.svelte';
  import ChannelList from './lib/ChannelList.svelte';
  import FocusPanel from './lib/FocusPanel.svelte';
  import LogTable, { type Row } from './lib/LogTable.svelte';
  import OperatorPanel from './lib/OperatorPanel.svelte';
  import { SpecStore, clean, mmss } from './lib/store';
  import type { ChannelDto, DemoDto, Snapshot } from './lib/types';

  // ---- settings (kept between runs in localStorage)
  const saved = JSON.parse(localStorage.getItem('deepcw-skimmer') ?? '{}');
  let source = $state<'device' | 'wav' | 'demo'>(saved.source ?? 'demo');
  let demoRate = $state<number>(saved.demoRate ?? 6);
  let demoWpm = $state<number>(saved.demoWpm ?? 25);
  let demoSeed = $state<number>(saved.demoSeed ?? 0);
  let device = $state<string>(saved.device ?? '');
  let wavPath = $state<string>(saved.wavPath ?? '');
  let speed = $state<number>(saved.speed ?? 1);
  let bw = $state<number>(saved.bw ?? 50);
  let thresh = $state<number>(saved.thresh ?? 6);
  let maxCh = $state<number>(saved.maxCh ?? 12);
  let reset = $state<boolean>(saved.reset ?? true);
  let lo = $state<number>(saved.lo ?? 300);
  let hi = $state<number>(saved.hi ?? 1500);
  let wfHeight = $state<number>(saved.wfHeight ?? 240);
  let volume = $state<number>(saved.volume ?? 0.5);
  let muted = $state<boolean>(saved.muted ?? false);
  let output = $state<string>(saved.output ?? '');
  $effect(() => {
    invoke('set_volume', { v: muted ? 0 : volume });
  });
  $effect(() => {
    localStorage.setItem('deepcw-skimmer', JSON.stringify({ source, device, wavPath, speed, bw, thresh, maxCh, reset, lo, hi, wfHeight, volume, muted, output, demoRate, demoWpm, demoSeed }));
  });

  // ---- live state
  let devices = $state<string[]>([]);
  let outputs = $state<string[]>([]);
  let running = $state(false);
  let error = $state('');
  let showSettings = $state(false);
  let mode = $state<'skimmer' | 'single'>('skimmer');
  let t = $state(0);
  let load = $state(0);
  let pos = $state<number | null>(null);
  let duration = $state<number | null>(null);
  let channels = $state<ChannelDto[]>([]);
  let focus = $state<number | null>(null);
  let tick = $state(0);
  let rows = $state<Row[]>([]);
  let demo = $state<DemoDto | null>(null);
  const store = new SpecStore();
  let wf = $state<WaterfallPanel>();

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
    store.clear();
    wf?.clear();
    showSettings = false;
    demo = null;
    const src =
      source === 'wav' ? { kind: 'wav', path: wavPath, speed }
      : source === 'demo' ? { kind: 'demo', seed: demoSeed, rate: demoRate, wpm: demoWpm, speed }
      : { kind: 'device', name: device || null };
    try {
      await invoke('start', { source: src, settings: { bw, lo, hi, thresh_db: thresh, max_channels: maxCh, reset, output: output || null } });
      running = true;
      mode = 'skimmer';
    } catch (e) {
      error = String(e);
    }
  }

  const stop = () => invoke('stop');
  const single = (f: number) => invoke('set_single', { f });
  const skimmer = () => invoke('set_skimmer');
  const closeCh = (id: number) => invoke('close_channel', { id });
  function setSpeed(s: number) {
    speed = s;
    if (running) invoke('set_speed', { speed: s });
  }

  // rows of the log: one per line of each channel, keyed by channel and start time
  const rowIndex = new Map<string, number>();
  function updateRows(s: Snapshot) {
    let next = rows;
    let changed = false;
    const touch = () => {
      if (!changed) next = [...rows];
      changed = true;
    };
    const live = new Set<string>();
    for (const ch of s.channels) {
      ch.lines.forEach((l, i) => {
        const key = `${ch.id}:${l.t.toFixed(2)}`;
        const text = clean(l.text);
        if (!text) return;
        const isLive = i === ch.lines.length - 1 && s.t - l.t < 20;
        if (isLive) live.add(key);
        const at = rowIndex.get(key);
        if (at === undefined) {
          touch();
          rowIndex.set(key, next.length);
          next.push({ key, ch: ch.id, t: l.t, f: ch.f, db: ch.level_db, text, live: isLive });
        } else if (next[at].text !== text || next[at].live !== isLive) {
          touch();
          next[at] = { ...next[at], text, live: isLive, f: ch.f };
        }
      });
    }
    rows.forEach((r, i) => {
      if (r.live && !live.has(r.key)) {
        touch();
        next[i] = { ...r, live: false };
      }
    });
    if (next.length > 2000) {
      next = next.slice(next.length - 1500);
      rowIndex.clear();
      next.forEach((r, i) => rowIndex.set(r.key, i));
    }
    if (changed) rows = next;
  }

  function clearRows() {
    rows = [];
    rowIndex.clear();
  }

  function onSnapshot(s: Snapshot) {
    t = s.t;
    load = s.load;
    mode = s.mode;
    pos = s.pos;
    duration = s.duration;
    demo = s.demo;
    wf?.push(s.wf, s.wf_df);
    for (const c of s.channels) store.push(c.id, c.spec);
    store.keep(new Set(s.channels.map((c) => c.id)));
    channels = s.channels;
    if (focus !== null && !s.channels.some((c) => c.id === focus)) focus = null;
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
      if (p === 'demo') {
        source = 'demo';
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

<header>
  <div class="brand" title="DeepCW Skimmer"><span class="logo">▄ ▄▄▄</span><b>DeepCW</b></div>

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
      {#if source === 'wav'}
        <button onclick={pickWav} disabled={running} title={wavPath}>{wavPath.split(/[\\/]/).pop() || 'Open…'}</button>
      {/if}
      <div class="seg" title="Playback speed">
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
    <button class:on={mode === 'skimmer'} disabled={!running} onclick={skimmer}>Skimmer</button>
    <button class:on={mode === 'single'} disabled title="Click the waterfall">Single</button>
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
      <div class="popover">
        <h2>Decoder</h2>
        <label>Channel filter
          <select bind:value={bw} disabled={running}>
            <option value={25}>25 Hz</option><option value={50}>50 Hz</option><option value={100}>100 Hz</option>
          </select></label>
        <label title="After 4 s without a character the channel's decoder starts afresh (a long stretch of noise otherwise stops a causal model)">
          <span>Reset after silence</span><input type="checkbox" bind:checked={reset} disabled={running} /></label>
        <label title="Where WAV and demo audio is played (at 1x)">Audio output
          <select bind:value={output} disabled={running} onfocus={refreshDevices} class="dev">
            <option value="">System default</option>
            {#each outputs as d (d)}<option value={d}>{d}</option>{/each}
          </select></label>
        <h2>Skimmer</h2>
        <label>Band <span><input type="number" bind:value={lo} min="100" max="3000" step="50" disabled={running} />–<input type="number" bind:value={hi} min="200" max="1600" step="50" disabled={running} /> Hz</span></label>
        <label>Detection threshold <span><input type="number" bind:value={thresh} min="3" max="20" disabled={running} /> dB</span></label>
        <label>Channels at most <input type="number" bind:value={maxCh} min="1" max="32" disabled={running} /></label>
        <h2>Demo pileup</h2>
        <label title="New callers a minute (60 are waiting at the start)">Arrivals <span><input type="number" bind:value={demoRate} min="1" max="30" disabled={running} /> /min</span></label>
        <label title="Our sending speed">Our speed <span><input type="number" bind:value={demoWpm} min="12" max="45" disabled={running} /> wpm</span></label>
        <label title="Same seed, same pileup">Seed <input type="number" bind:value={demoSeed} min="0" disabled={running} /></label>
        <p class="muted small">Changes apply at the next Start.</p>
      </div>
    {/if}
  </div>
</header>

{#if error}
  <div class="error" role="alert"><span>⚠ {error}</span><button class="link" onclick={() => (error = '')}>Dismiss</button></div>
{/if}

<main>
  <aside>
    <ChannelList {channels} {store} {tick} {focus} onfocus={(id) => (focus = id)} onclose={closeCh} />
  </aside>
  <div class="right">
    <WaterfallPanel bind:this={wf} lo={demo ? 200 : lo} hi={demo ? 1200 : hi} {bw} truth={demo?.on_air ?? []} txing={!!demo?.sending} markers={channels} {focus} {running} bind:height={wfHeight}
      onpick={single} onfocus={(id) => (focus = id)} />
    <div class="lower" class:demo={!!demo}>
      {#if demo}
        <div class="pair">
          <FocusPanel ch={focused} {store} {tick} {bw} />
          <OperatorPanel d={demo} {t} {channels} />
        </div>
      {:else}
        <FocusPanel ch={focused} {store} {tick} {bw} />
      {/if}
      <LogTable {rows} {focus} onpick={(id) => { if (channels.some((c) => c.id === id)) focus = id; }} onclear={clearRows} />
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
    position: absolute; right: 0; top: calc(100% + 6px); z-index: 10; width: 300px;
    background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25); display: flex; flex-direction: column; gap: 8px;
  }
  .popover h2 { margin-top: 4px; }
  .popover label { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 13px; }
  .popover input[type='number'] { width: 64px; padding: 2px 6px; }
  .popover .dev { max-width: 170px; }
  .small { font-size: 12px; margin: 0; }
  .error { display: flex; justify-content: space-between; align-items: center; background: var(--err-bg); border-bottom: 1px solid var(--err-line); padding: 6px 12px; }
  main { flex: 1; display: grid; grid-template-columns: 290px 1fr; min-height: 0; }
  aside { border-right: 1px solid var(--line); background: var(--bg); min-height: 0; }
  .right { display: flex; flex-direction: column; gap: 8px; padding: 8px; min-height: 0; min-width: 0; }
  .lower { flex: 1; display: grid; grid-template-rows: minmax(170px, 1fr) minmax(150px, 1.2fr); gap: 8px; min-height: 0; }
  .lower.demo { grid-template-rows: minmax(250px, 1.4fr) minmax(120px, 1fr); }
  .pair { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; min-height: 0; }
</style>
