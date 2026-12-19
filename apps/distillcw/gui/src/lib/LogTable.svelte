<script lang="ts">
  // What has been copied, one row per frequency (stations within 25 Hz share a row), rows in
  // frequency order. Each transmission is added to the right of its row, so a QSO on one
  // frequency reads left to right; the row heard last is marked.
  import { LOW_CONF, confWords, mmss } from './store';

  export interface Seg { key: string; t: number; text: string; conf: number[]; live: boolean }
  export interface Row { id: number; ch: number; f: number; db: number; t: number; segs: Seg[] }

  let { rows, focus, now, working = null, onpick, onclear }: {
    rows: Row[]; focus: number | null; now: number; working?: [string, number] | null;
    onpick: (ch: number) => void; onclear: () => void;
  } = $props();
  let old = $state(false); // also rows not heard for a minute

  let search = $state('');
  let only = $state(false);
  let short = $state(false); // show 1-2 character transmissions (mostly noise on an idle channel)

  const keep = (g: Seg) => short || g.live || g.text.replace(/\s/g, '').length >= 3;
  const shown = $derived.by(() => {
    const q = search.trim().toUpperCase();
    return rows
      .map((r) => ({ ...r, segs: r.segs.filter(keep) }))
      .filter((r) => r.segs.length && (old || now - r.t <= 60) && (!only || r.ch === focus) && (!q || r.segs.some((g) => g.text.includes(q))))
      // the station we answer first, then the focused channel, then the rest by frequency:
      // what matters is never scrolled out of sight
      .sort((a, b) => rank(a) - rank(b) || a.f - b.f);
  });
  const isWork = (r: Row) => !!working && Math.abs(r.f - working[1]) <= 25 && now - r.t <= 30;
  const rank = (r: Row) => (isWork(r) ? 0 : r.ch === focus ? 1 : 2);
  const latest = $derived(shown.reduce((m, r) => Math.max(m, r.t), -1));

  // each row shows its end: the newest transmission stays in view
  function tail(el: HTMLElement, _dep: unknown) {
    const go = () => (el.scrollLeft = el.scrollWidth);
    go();
    return { update: go };
  }

  // calls stand out: letters and digits mixed, 3+ characters
  const CALL = /^(?=.*\d)(?=.*[A-Z])[A-Z0-9/]{3,}$/;
</script>

<section class="log">
  <div class="toolbar">
    <h2>Log</h2>
    <label class="check"><input type="checkbox" bind:checked={only} disabled={focus === null} /> This channel</label>
    <label class="check opt" title="Transmissions of 1-2 characters are mostly noise copied on an idle channel"><input type="checkbox" bind:checked={short} /> Short</label>
    <label class="check opt" title="Also frequencies not heard for a minute"><input type="checkbox" bind:checked={old} /> Old</label>
    <input class="search" bind:value={search} placeholder="Search" spellcheck="false" />
    <span class="muted small opt">{shown.length} frequencies</span>
    <span class="muted small opt" title="Characters the decoder was less than {LOW_CONF}% sure of"><span class="low">X</span> unsure</span>
    <span class="spacer"></span>
    <button class="link" onclick={onclear}>Clear</button>
  </div>
  <div class="table">
    <table>
      <thead><tr><th class="num">Hz</th><th class="num opt">dB</th><th class="opt">Last</th><th class="msg">Copied, oldest → newest</th></tr></thead>
      <tbody>
        {#each shown as r (r.id)}
          <tr class:on={r.ch === focus} class:latest={r.t === latest} class:stale={now - r.t > 60}
            class:work={isWork(r)} class:top={rank(r) < 2} onclick={() => onpick(r.ch)}>
            <td class="num mono">{r.f.toFixed(0)}</td>
            <td class="num mono muted opt">{r.db.toFixed(0)}</td>
            <td class="mono muted opt">{mmss(r.t)}</td>
            <td class="msg"><div class="line mono" use:tail={r.segs}>
              {#each r.segs as g (g.key)}<span class="seg" class:live={g.live} title={mmss(g.t)}>{#each confWords(g.text, g.conf) as w, i (i)}<span class="w" class:call={CALL.test(w.word)} class:worked={!!working && w.word === working[0]}>{#each w.chars as [c, p], j (j)}{#if p < LOW_CONF}<span class="low" title="{p}% sure">{c}</span>{:else}{c}{/if}{/each}</span>{/each}</span>{/each}
            </div></td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
</section>

<style>
  .log { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; display: flex; flex-direction: column; min-height: 0; }
  .toolbar { display: flex; align-items: center; gap: 10px; padding: 6px 10px; border-bottom: 1px solid var(--line); }
  .check { display: flex; align-items: center; gap: 4px; font-size: 13px; }
  .search { width: 160px; padding: 3px 8px; }
  .small { font-size: 12px; }
  .spacer { flex: 1; }
  .table { overflow-y: auto; flex: 1; min-height: 0; }
  table { width: 100%; border-collapse: collapse; }
  thead th { position: sticky; top: 0; background: var(--panel); text-align: left; font-weight: 600; font-size: 12px; color: var(--muted); padding: 4px 8px; border-bottom: 1px solid var(--line); }
  td { padding: 3px 8px; border-bottom: 1px solid var(--alt); white-space: nowrap; vertical-align: top; }
  .num { text-align: right; width: 1%; }
  tr { cursor: pointer; }
  tbody tr:hover { background: var(--alt); }
  tr.on { background: var(--sel); }
  .seg { padding-right: 4px; margin-right: 6px; border-right: 1px solid var(--line); }
  .seg:last-child { border-right: none; }
  .w + .w { margin-left: 0.6ch; }
  /* a character the decoder was unsure of */
  .low { color: var(--muted); text-decoration: underline dotted; text-underline-offset: 3px; font-weight: 400; }
  .seg.live::after { content: '▍'; color: var(--accent); animation: blink 1s steps(1) infinite; }
  tr.latest td:first-child { box-shadow: inset 3px 0 0 var(--accent); }
  tr.stale { opacity: 0.5; }
  /* the station we are answering */
  tr.work { background: #2b2410; }
  tr.top + tr:not(.top) td { border-top: 2px solid var(--line); }
  tr.work td:first-child { box-shadow: inset 3px 0 0 var(--tx); }
  .worked { color: var(--tx) !important; background: #3b2d0f; border-radius: 3px; padding: 0 2px; }
  .line { overflow-x: auto; white-space: nowrap; scrollbar-width: thin; }
  @keyframes blink { 50% { opacity: 0; } }
  .msg { font-size: 14px; width: 100%; max-width: 0; }
  .call { font-weight: 700; color: var(--accent); }
  @media (max-width: 700px) {
    .opt { display: none; }
    .toolbar { gap: 8px; padding: 4px 8px; }
    .search { width: 110px; }
    td { padding: 3px 5px; }
  }
</style>
