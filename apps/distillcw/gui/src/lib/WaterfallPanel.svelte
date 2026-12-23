<script lang="ts">
  // Waterfall of the whole passband: frequency across (lo..hi), newest row on top, 0.1 s per
  // row. Every channel shows as its filter band with a label; the focused one is outlined.
  // Hover reads the frequency; a click decodes that frequency alone (single mode). The panel
  // folds away and its height is dragged with the grip.
  import { LUT } from './colormap';

  interface Marker { id: number; f: number; pinned: boolean }
  let {
    lo, hi, bw, markers, focus, running, height = $bindable(260), onpick, onfocus, truth = [], txing = false, ours = null,
  }: {
    lo: number; hi: number; bw: number; markers: Marker[]; focus: number | null; running: boolean;
    truth?: { call: string; f: number; snr: number }[]; txing?: boolean;
    /** S&P: where our call went out (Hz on this scale) and how far from the runner */
    ours?: { f: number; df: number } | null;
    height?: number; onpick: (f: number) => void; onfocus: (id: number) => void;
  } = $props();

  const ROWS = 300; // 30 s of history, scaled into the panel height
  let open = $state(true);
  let canvas = $state<HTMLCanvasElement>();
  let box = $state<HTMLDivElement>();
  let width = $state(1024);
  let hoverX = $state<number | null>(null);
  let floorDb = -60;
  let gain = $state(30); // dB span of the colour scale

  export function clear() {
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
  }

  export function push(rows: number[][], df: number) {
    if (!canvas || !rows.length) return;
    const ctx = canvas.getContext('2d')!;
    const w = canvas.width;
    const n = Math.min(rows.length, ROWS);
    ctx.drawImage(canvas, 0, 0, w, ROWS - n, 0, n, w, ROWS - n);
    const img = ctx.createImageData(w, n);
    const bins = new Int32Array(w);
    for (let x = 0; x < w; x++) bins[x] = Math.round((lo + ((hi - lo) * (x + 0.5)) / w) / df);
    for (let r = 0; r < n; r++) {
      const row = rows[rows.length - 1 - r];
      const band: number[] = [];
      for (let x = 0; x < w; x += 8) band.push(row[bins[x]]);
      band.sort((a, b) => a - b);
      floorDb += 0.05 * (band[band.length >> 1] - floorDb);
      for (let x = 0; x < w; x++) {
        const v = row[bins[x]] ?? -120;
        const c = Math.max(0, Math.min(255, ((v - floorDb + 3) / gain) * 255)) | 0;
        const o = (r * w + x) * 4;
        img.data[o] = LUT[c * 3];
        img.data[o + 1] = LUT[c * 3 + 1];
        img.data[o + 2] = LUT[c * 3 + 2];
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  const pct = (f: number) => ((f - lo) / (hi - lo)) * 100;
  const fAt = (ev: MouseEvent) => {
    const r = (ev.currentTarget as HTMLElement).getBoundingClientRect();
    return lo + ((ev.clientX - r.left) / r.width) * (hi - lo);
  };
  const hoverF = $derived(hoverX === null ? null : hoverX);

  const ticks = $derived.by(() => {
    const t: number[] = [];
    for (let f = Math.ceil((lo + 30) / 100) * 100; f <= hi - 30; f += 100) t.push(f);
    return t;
  });

  // grip: drag to resize
  function grip(ev: PointerEvent) {
    const y0 = ev.clientY, h0 = height;
    const el = ev.currentTarget as HTMLElement;
    el.setPointerCapture(ev.pointerId);
    const move = (e: PointerEvent) => (height = Math.max(120, Math.min(700, h0 + e.clientY - y0)));
    const up = () => {
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerup', up);
    };
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', up);
  }

  $effect(() => {
    if (!box) return;
    const ro = new ResizeObserver(() => {
      const w = Math.max(256, Math.min(2048, Math.round(box!.clientWidth)));
      if (w !== width && canvas) {
        // keep the picture: rescale what is there
        const old = document.createElement('canvas');
        old.width = canvas.width;
        old.height = ROWS;
        old.getContext('2d')!.drawImage(canvas, 0, 0);
        width = w;
        canvas.width = w;
        canvas.getContext('2d')!.drawImage(old, 0, 0, w, ROWS);
      }
    });
    ro.observe(box);
    return () => ro.disconnect();
  });
</script>

<section class="wf">
  <div class="bar">
    <button class="link fold" onclick={() => (open = !open)}>{open ? '▾' : '▸'} Waterfall</button>
    <span class="muted small">{lo}–{hi} Hz · {markers.length} channel{markers.length === 1 ? '' : 's'}</span>
    <span class="spacer"></span>
    {#if hoverF !== null}<span class="mono small">{hoverF.toFixed(0)} Hz</span>{/if}
    <label class="small muted" title="Colour range above the noise floor">Range
      <input type="range" min="15" max="60" step="1" bind:value={gain} /> {gain} dB</label>
  </div>
  {#if open}
    <div class="ruler">
      {#each ticks as f (f)}
        <span class="tick" style:left="{pct(f)}%">{f}</span>
      {/each}
    </div>
    <div class="frame" bind:this={box} style:height="{height}px">
      <canvas bind:this={canvas} width={width} height={ROWS} style:height="{height}px"></canvas>
      <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
      <div
        class="over"
        class:live={running}
        onmousemove={(e) => (hoverX = fAt(e))}
        onmouseleave={() => (hoverX = null)}
        onclick={(e) => running && onpick(fAt(e))}
        title={running ? 'Click: decode only this frequency (pinned)' : ''}
      >
        {#each markers as m (m.id)}
          <button
            class="band"
            class:pinned={m.pinned}
            class:focus={m.id === focus}
            style:left="{pct(m.f - bw / 2)}%"
            style:width="{(bw / (hi - lo)) * 100}%"
            onclick={(e) => { e.stopPropagation(); onfocus(m.id); }}
            title="{m.f.toFixed(1)} Hz — show this channel"
          ><span>{m.f.toFixed(0)}</span></button>
        {/each}
        {#each truth as s, i (s.call + s.f + i)}
          <span class="truth" style:left="{pct(s.f)}%" title="on the air (simulation): {s.call} {s.snr.toFixed(0)} dB">{s.call}</span>
        {/each}
        {#if txing}<div class="txbar">TX</div>{/if}
        {#if ours}<span class="ours" style:left="{pct(ours.f)}%" title="Our call: {ours.df >= 0 ? '+' : ''}{ours.df.toFixed(0)} Hz from the runner, away from the others calling him">◆ {ours.df >= 0 ? '+' : ''}{ours.df.toFixed(0)}</span>{/if}
        {#if hoverX !== null}<div class="cursor" style:left="{pct(hoverX)}%"></div>{/if}
      </div>
      {#if !running}<div class="idle muted">stopped</div>{/if}
    </div>
    <!-- svelte-ignore a11y_no_static_element_interactions -->
    <div class="grip" onpointerdown={grip} title="Drag to resize"></div>
  {/if}
</section>

<style>
  .wf { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
  .bar { display: flex; align-items: center; gap: 10px; padding: 4px 8px; border-bottom: 1px solid var(--line); }
  .fold { font-weight: 600; color: var(--text); }
  .spacer { flex: 1; }
  .small { font-size: 12px; }
  label { display: flex; align-items: center; gap: 6px; }
  input[type='range'] { width: 90px; padding: 0; }
  .ruler { position: relative; height: 18px; background: var(--wf-bg); color: #9aa6b8; font-size: 11px; }
  .tick { position: absolute; top: 2px; transform: translateX(-50%); }
  .tick::after { content: ''; position: absolute; left: 50%; top: 14px; height: 4px; border-left: 1px solid #56606e; }
  .frame { position: relative; background: var(--wf-bg); }
  canvas { position: absolute; inset: 0; width: 100%; display: block; image-rendering: auto; }
  .over { position: absolute; inset: 0; }
  .over.live { cursor: crosshair; }
  .band {
    position: absolute; top: 0; bottom: 0; padding: 0; border-radius: 0; cursor: pointer;
    background: rgba(242, 184, 75, 0.07); border: none; border-left: 1px solid rgba(242, 184, 75, 0.55);
    border-right: 1px solid rgba(242, 184, 75, 0.55);
  }
  .band span {
    position: absolute; top: 2px; left: 50%; transform: translateX(-50%);
    background: rgba(242, 184, 75, 0.9); color: #111; font-size: 10px; padding: 0 3px; border-radius: 3px;
    font-family: ui-monospace, Menlo, Consolas, monospace;
  }
  .band.pinned { border-color: rgba(52, 211, 153, 0.8); background: rgba(52, 211, 153, 0.1); }
  .band.pinned span { background: rgba(52, 211, 153, 0.95); }
  .band.focus { border-color: #fff; background: rgba(255, 255, 255, 0.1); }
  .band.focus span { background: #fff; }
  .ours { position: absolute; top: 3px; transform: translateX(-50%); font: 10px ui-monospace, Menlo, Consolas, monospace; color: #0f172a; background: #fb923c; padding: 0 3px; border-radius: 3px; pointer-events: none; white-space: nowrap; }
  .truth { position: absolute; bottom: 3px; transform: translateX(-50%); font: 10px ui-monospace, Menlo, Consolas, monospace; color: #cbd5e1; background: rgba(15, 23, 42, 0.75); padding: 0 3px; border-radius: 3px; pointer-events: none; white-space: nowrap; }
  .txbar { position: absolute; top: 0; left: 0; right: 0; height: 3px; background: #c2410c; box-shadow: 0 0 8px #c2410c; pointer-events: none; font-size: 0; }
  .cursor { position: absolute; top: 0; bottom: 0; border-left: 1px dashed rgba(255, 255, 255, 0.5); pointer-events: none; }
  .idle { position: absolute; right: 10px; bottom: 6px; font-size: 12px; }
  .grip { height: 6px; cursor: ns-resize; background: var(--alt); }
  .grip:hover { background: var(--line); }
  @media (max-width: 700px) {
    .bar label { display: none; }
    .frame, canvas { max-height: 150px; }
    .grip { display: none; }
    .ruler { font-size: 10px; }
  }
</style>
