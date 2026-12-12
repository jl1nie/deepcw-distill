<script lang="ts">
  // The open channels, by frequency: what the model hears (the 800 Hz neighbourhood of its
  // input), a level meter, and the line being copied now. Click to focus, × to close.
  import { LUT } from './colormap';
  import { SPEC_COLS, clean, type SpecStore } from './store';
  import { SPEC_BINS, type ChannelDto } from './types';

  let { channels, store, tick, focus, working = null, workId = null, onfocus, onclose }: {
    channels: ChannelDto[]; store: SpecStore; tick: number; focus: number | null;
    working?: [string, number] | null;
    workId?: number | null;
    onfocus: (id: number) => void; onclose: (id: number) => void;
  } = $props();

  const sorted = $derived([...channels].sort((a, b) => a.f - b.f));
  const canvases = new Map<number, HTMLCanvasElement>();

  // bins 32..97 are 400..1200 Hz in 12.5 Hz steps: 800 Hz is bin 32; show ±150 Hz
  const B0 = 20, B1 = 45, H = B1 - B0;

  function draw(c: HTMLCanvasElement, a: Uint8Array) {
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(SPEC_COLS, H);
    for (let x = 0; x < SPEC_COLS; x++)
      for (let b = B0; b < B1; b++) {
        const v = a[x * SPEC_BINS + b];
        const o = ((B1 - 1 - b) * SPEC_COLS + x) * 4;
        img.data[o] = LUT[v * 3];
        img.data[o + 1] = LUT[v * 3 + 1];
        img.data[o + 2] = LUT[v * 3 + 2];
        img.data[o + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
  }

  $effect(() => {
    void tick;
    for (const ch of channels) {
      const c = canvases.get(ch.id);
      if (c) draw(c, store.get(ch.id));
    }
  });

  function reg(node: HTMLCanvasElement, id: number) {
    canvases.set(id, node);
    draw(node, store.get(id));
    return { destroy: () => canvases.delete(id) };
  }

  const meter = (db: number) => Math.max(0, Math.min(100, ((db + 70) / 60) * 100));
  const last = (ch: ChannelDto) => clean(ch.lines[ch.lines.length - 1]?.text ?? '');
</script>

<div class="list">
  <div class="head"><h2>Channels</h2><span class="muted small">{channels.length}</span></div>
  <div class="rows">
    {#each sorted as ch (ch.id)}
      <div
        class="row"
        class:on={ch.id === focus}
        class:work={!!working && ch.id === workId}
        title={working && ch.id === workId ? `Answering ${working[0]}` : undefined}
        role="button"
        tabindex="0"
        onclick={() => onfocus(ch.id)}
        onkeydown={(e) => (e.key === 'Enter' || e.key === ' ') && onfocus(ch.id)}
      >
        <div class="top">
          {#if ch.pinned}<span class="pin" title="Pinned (single mode)">●</span>{/if}
          <span class="f mono">{ch.f.toFixed(1)}</span><span class="muted small">Hz</span>
          <span class="meter" title="{ch.level_db.toFixed(0)} dB"><i style:width="{meter(ch.level_db)}%"></i></span>
          {#if ch.resets}<span class="muted small" title="Decoder resets after silence">↺{ch.resets}</span>{/if}
          <button class="x" title="Close this channel" onclick={(e) => { e.stopPropagation(); onclose(ch.id); }}>×</button>
        </div>
        <canvas use:reg={ch.id} width={SPEC_COLS} height={H}></canvas>
        <div class="txt mono">{last(ch) || '…'}</div>
      </div>
    {:else}
      <p class="muted empty">No channels yet. In skimmer mode they open as signals appear; click the waterfall to decode one frequency.</p>
    {/each}
  </div>
</div>

<style>
  .list { display: flex; flex-direction: column; min-height: 0; height: 100%; }
  .head { display: flex; align-items: baseline; gap: 8px; padding: 8px 10px 6px; }
  .small { font-size: 12px; }
  .rows { overflow-y: auto; flex: 1; padding: 0 6px 6px; display: flex; flex-direction: column; gap: 4px; }
  .row { border: 1px solid var(--line); border-radius: 6px; padding: 5px 6px; background: var(--panel); cursor: pointer; }
  .row:hover { border-color: var(--muted); }
  .row.on { border-color: var(--accent); background: var(--sel); }
  .top { display: flex; align-items: center; gap: 6px; }
  .f { font-weight: 600; }
  .pin { color: var(--pin); font-size: 10px; }
  .meter { flex: 1; height: 5px; background: var(--alt); border-radius: 3px; overflow: hidden; margin: 0 4px; }
  .meter i { display: block; height: 100%; background: linear-gradient(90deg, #2a9d8f, #e9c46a, #e76f51); }
  .x { border: none; background: none; padding: 0 4px; color: var(--muted); font-size: 15px; }
  canvas { width: 100%; height: 26px; display: block; margin: 4px 0 3px; border-radius: 3px; }
  .txt { font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; direction: rtl; text-align: left; }
  .empty { padding: 10px; font-size: 13px; line-height: 1.5; }
  .row.work { border-color: var(--tx); box-shadow: inset 3px 0 0 var(--tx); background: #2b2410; }
</style>
