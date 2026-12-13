<script lang="ts">
  // The focused channel, large: the decoder's whole input (400-1200 Hz after the channel
  // filter moved the station to 800 Hz, last 6 s) and everything it copied, line by line.
  import { LUT } from './colormap';
  import { LOW_CONF, SPEC_COLS, cleanConf, drawSpec, mmss, type SpecStore } from './store';
  import { SPEC_BINS, type ChannelDto } from './types';

  let { ch, store, tick, bw, mode = 'skimmer', call = null, onclose }: {
    ch: ChannelDto | null; store: SpecStore; tick: number; bw: number; mode?: 'skimmer' | 'single';
    call?: string | null; onclose?: (id: number) => void;
  } = $props();

  let canvas = $state<HTMLCanvasElement>();
  let textEl = $state<HTMLDivElement>();

  $effect(() => {
    void tick;
    if (canvas && ch) drawSpec(canvas, store.get(ch.id), LUT);
  });

  $effect(() => {
    void ch?.lines.length;
    void ch?.lines[ch.lines.length - 1]?.text;
    if (textEl) textEl.scrollTop = textEl.scrollHeight;
  });

  // 800 Hz marker and the channel filter's edges, as fractions from the top
  const yOf = (hz: number) => 1 - (hz - 400) / (SPEC_BINS * 12.5);
</script>

<section class="focus">
  {#if ch}
    <div class="bar">
      <h2>Channel</h2>
      {#if call}<span class="call mono" title="The station picked up">{call}</span>{/if}
      <span class="f mono">{ch.f.toFixed(1)} Hz</span>
      {#if ch.pinned}<span class="tag pin">single · pinned</span>{:else}<span class="tag">{mode} · AFC</span>{/if}
      <span class="muted small">level {ch.level_db.toFixed(0)} dB</span>
      {#if ch.resets}<span class="muted small">resets {ch.resets}</span>{/if}
      <span class="spacer"></span>
      {#if onclose}<button class="x" title="Close this channel" onclick={() => onclose(ch.id)}>×</button>{/if}
    </div>
    <div class="body">
      <div class="spec">
        <div class="plot">
          <div class="axis muted">
            <span style:top="{yOf(1200) * 100}%">1200</span>
            <span style:top="{yOf(800) * 100}%">800</span>
            <span style:top="{yOf(400) * 100}%">400</span>
          </div>
          <div class="pic">
            <canvas bind:this={canvas} width={SPEC_COLS} height={SPEC_BINS}></canvas>
            <div class="edge" style:top="{yOf(800 + bw / 2) * 100}%" style:height="{(bw / (SPEC_BINS * 12.5)) * 100}%"></div>
          </div>
        </div>
        <div class="time muted"><span>−6 s</span><span>now</span></div>
      </div>
      <div class="text mono" bind:this={textEl}>
        {#each ch.lines as l (l.t)}
          {@const cc = cleanConf(l.text, l.conf)}
          <div class="line"><span class="t">{mmss(l.t)}</span><span>{#each [...cc.text] as c, j (j)}{#if cc.conf[j] < LOW_CONF}<span class="low" title="{cc.conf[j]}% sure">{c}</span>{:else}{c}{/if}{/each}</span></div>
        {:else}
          <div class="muted">listening…</div>
        {/each}
      </div>
    </div>
  {:else}
    <div class="bar"><h2>Channel</h2><span class="muted small">no channel yet: a picked station shows here; click a channel on the waterfall, the log or Pick to look at it</span></div>
  {/if}
</section>

<style>
  .focus { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; display: flex; flex-direction: column; min-height: 0; }
  .bar { display: flex; align-items: center; gap: 10px; padding: 6px 10px; border-bottom: 1px solid var(--line); }
  .f { font-weight: 700; font-size: 15px; }
  .small { font-size: 12px; }
  .tag { font-size: 11px; padding: 1px 6px; border-radius: 10px; background: var(--alt); color: var(--muted); }
  .tag.pin { background: var(--pin); color: #fff; }
  .call { font-size: 20px; font-weight: 700; color: var(--tx); background: #2b2410; padding: 0 8px; border-radius: 4px; letter-spacing: 0.05em; }
  .spacer { flex: 1; }
  .x { border: none; background: none; color: var(--muted); padding: 0 4px; font-size: 16px; }
  .body { display: grid; grid-template-columns: 200px 1fr; gap: 10px; padding: 8px 10px; min-height: 0; flex: 1; }
  .spec { display: flex; flex-direction: column; min-height: 0; }
  .plot { flex: 1; display: flex; gap: 4px; min-height: 110px; }
  .axis { position: relative; width: 32px; font-size: 10px; }
  .axis span { position: absolute; right: 2px; transform: translateY(-50%); }
  .pic { position: relative; flex: 1; }
  canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; border-radius: 4px; }
  .edge { position: absolute; left: 0; right: 0; border-top: 1px dashed rgba(255, 255, 255, 0.35); border-bottom: 1px dashed rgba(255, 255, 255, 0.35); pointer-events: none; }
  .time { display: flex; justify-content: space-between; font-size: 10px; padding-left: 36px; }
  .text { overflow-y: auto; font-size: 15px; line-height: 1.5; min-height: 0; }
  .line { display: flex; gap: 10px; }
  .t { color: var(--muted); font-size: 11px; padding-top: 3px; flex: none; }
  .low { color: var(--muted); text-decoration: underline dotted; text-underline-offset: 3px; }
</style>
