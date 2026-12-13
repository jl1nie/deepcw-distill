<script lang="ts">
  // Whom to pick up: the picker's advice, and this round's calls and fragments in the order
  // they came in. A round starts when the callers start (after our transmission). In the demo
  // each copy is checked against who really called.
  import type { PickDto } from './types';

  let { p, now, working = null, onfocus }: {
    p: PickDto | null; now: number; working?: [string, number] | null; onfocus: (ch: number) => void;
  } = $props();

  const THETA = 0.9; // the picker answers a call only when every character is this sure
  const age = $derived(p ? Math.max(0, now - p.from) : 0);
  const advice = $derived.by(() => {
    if (!p) return null;
    if (p.picked) return { text: p.picked.text, kind: 'picked' };
    if (p.advice) return { text: p.advice.partial ? `${p.advice.text}?` : p.advice.text, kind: p.advice.partial ? 'partial' : 'call' };
    if (p.over && p.active) return { text: 'AGN?', kind: 'agn' };
    return null;
  });
</script>

<section class="pick">
  <div class="bar">
    <h2>Pick</h2>
    {#if p}
      <span class="muted small mono" title="Time since this round of calls began">round +{age.toFixed(1)} s</span>
      <span class="state" class:over={p.over}>{p.over ? 'quiet' : p.active ? 'calling' : 'waiting'}</span>
    {/if}
  </div>
  <div class="advice mono {advice?.kind ?? ''}" title={p?.picked ? 'Picked up: kept until its QSO ends' : 'The station to pick up now'}>
    {#if advice}
      <span class="lbl">{p?.picked ? 'QSO' : '▶'}</span>{advice.text}
      {#if p?.picked}<span class="muted small">{p.picked.f.toFixed(0)} Hz</span>
      {:else if p?.advice}<span class="muted small">{p.advice.f.toFixed(0)} Hz</span>{/if}
    {:else}
      <span class="muted">—</span>
    {/if}
  </div>
  <div class="list">
    <table>
      <tbody>
        {#each p?.words ?? [] as w, i (w.text)}
          {@const ok = p?.truth?.ok[i]}
          {@const right = p?.truth?.call[i]}
          <tr class:cand={w.cand} class:adv={!!p?.advice && p.advice.text === w.text} class:work={!!working && working[0] === w.text}
            class:frag={!w.call} class:live={w.live} onclick={() => w.ch !== null && onfocus(w.ch)}>
            <td class="num mono muted">+{Math.max(0, w.t - (p?.from ?? 0)).toFixed(1)}</td>
            <td class="call mono">{w.text}{#if !w.call}?{/if}{#if w.n > 1}<span class="muted small"> ×{w.n}</span>{/if}</td>
            <td class="num mono muted">{w.f.toFixed(0)}</td>
            <td class="num mono muted">{w.level.toFixed(0)}<span class="small"> dB</span></td>
            <td class="num mono" class:low={w.conf < THETA} title="The least sure character">{Math.round(w.conf * 100)}%</td>
            {#if p?.truth}
              <td class="truth mono">
                {#if ok}<span class="ok">✓</span>{#if !w.call && right}<span class="muted small"> {right}</span>{/if}
                {:else}<span class="bad">✗</span>{#if right}<span class="small"> {right}</span>{/if}{/if}
              </td>
            {/if}
          </tr>
        {/each}
        {#each p?.truth?.missed ?? [] as m (m.call)}
          <tr class="missed" title="Called this round, not copied (simulation truth)">
            <td class="num mono muted">—</td>
            <td class="call mono">{m.call}</td>
            <td class="num mono muted">{m.f.toFixed(0)}</td>
            <td class="num mono muted">{m.snr >= 0 ? '+' : ''}{m.snr.toFixed(0)}<span class="small"> SNR</span></td>
            <td></td>
            <td class="truth small">missed</td>
          </tr>
        {/each}
        {#if !p?.words.length && !p?.truth?.missed.length}
          <tr><td class="muted empty" colspan="6">no calls this round</td></tr>
        {/if}
      </tbody>
    </table>
  </div>
</section>

<style>
  .pick { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; display: flex; flex-direction: column; min-height: 0; min-width: 0; }
  .bar { display: flex; align-items: center; gap: 10px; padding: 6px 10px; border-bottom: 1px solid var(--line); }
  .state { font-size: 11px; padding: 1px 8px; border-radius: 10px; background: #12301f; color: var(--pin); }
  .state.over { background: var(--alt); color: var(--muted); }
  .small { font-size: 11px; }
  .advice { display: flex; align-items: baseline; gap: 10px; padding: 8px 12px; font-size: 24px; font-weight: 700; letter-spacing: 0.06em; border-bottom: 1px solid var(--line); min-height: 50px; }
  .advice .lbl { font-size: 14px; color: var(--muted); }
  .advice.call, .advice.picked { color: var(--tx); }
  .advice.picked { background: #2b2410; }
  .advice.partial { color: var(--warn); }
  .advice.agn { color: var(--muted); }
  .list { overflow-y: auto; flex: 1; min-height: 0; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  td { padding: 2px 8px; border-bottom: 1px solid var(--alt); white-space: nowrap; }
  .num { text-align: right; width: 1%; }
  tr { cursor: pointer; }
  tbody tr:hover { background: var(--alt); }
  .call { font-weight: 600; }
  tr.frag .call { color: var(--muted); font-weight: 400; }
  tr.cand .call { color: var(--accent); font-weight: 700; }
  tr.adv { background: #2b2410; }
  tr.adv .call, tr.work .call { color: var(--tx); }
  tr.live .call { font-style: italic; }
  tr.missed { opacity: 0.5; cursor: default; }
  .low { color: var(--warn); }
  .truth { width: 1%; }
  .ok { color: var(--pin); }
  .bad { color: #f87171; }
  .empty { padding: 8px; }
</style>
