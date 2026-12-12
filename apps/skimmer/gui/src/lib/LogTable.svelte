<script lang="ts">
  // Every transmission copied, one row each (a new row starts after 3 s without a character),
  // from open and closed channels. Rows still being copied grow in place.
  import { mmss } from './store';

  export interface Row { key: string; ch: number; t: number; f: number; db: number; text: string; live: boolean }

  let { rows, focus, onpick, onclear }: {
    rows: Row[]; focus: number | null; onpick: (ch: number) => void; onclear: () => void;
  } = $props();

  let search = $state('');
  let only = $state(false);
  let short = $state(false); // show 1-2 character rows (mostly noise on an idle channel)
  let follow = $state(true);
  let box = $state<HTMLDivElement>();

  const shown = $derived.by(() => {
    const q = search.trim().toUpperCase();
    return rows.filter((r) => (!only || r.ch === focus) && (short || r.text.replace(/\s/g, '').length >= 3) && (!q || r.text.includes(q)));
  });

  $effect(() => {
    void shown.length;
    void shown[shown.length - 1]?.text;
    if (follow && box) box.scrollTop = box.scrollHeight;
  });

  function onscroll() {
    if (box) follow = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
  }

  // calls stand out: letters and digits mixed, 3+ characters
  const CALL = /^(?=.*\d)(?=.*[A-Z])[A-Z0-9/]{3,}$/;
</script>

<section class="log">
  <div class="toolbar">
    <h2>Log</h2>
    <label class="check"><input type="checkbox" bind:checked={only} disabled={focus === null} /> This channel</label>
    <label class="check" title="Rows of 1-2 characters are mostly noise copied on an idle channel"><input type="checkbox" bind:checked={short} /> Short</label>
    <input class="search" bind:value={search} placeholder="Search" spellcheck="false" />
    <span class="muted small">{shown.length} rows</span>
    <span class="spacer"></span>
    {#if !follow}<button class="link" onclick={() => (follow = true)}>Follow ↓</button>{/if}
    <button class="link" onclick={onclear}>Clear</button>
  </div>
  <div class="table" bind:this={box} {onscroll}>
    <table>
      <thead><tr><th>Time</th><th class="num">Hz</th><th class="num">dB</th><th class="msg">Text</th></tr></thead>
      <tbody>
        {#each shown as r (r.key)}
          <tr class:on={r.ch === focus} class:live={r.live} onclick={() => onpick(r.ch)}>
            <td class="mono muted">{mmss(r.t)}</td>
            <td class="num mono">{r.f.toFixed(1)}</td>
            <td class="num mono muted">{r.db.toFixed(0)}</td>
            <td class="mono msg">
              {#each r.text.split(' ') as w, i (i)}<span class:call={CALL.test(w)}>{w}</span>{' '}{/each}
            </td>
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
  td { padding: 3px 8px; border-bottom: 1px solid var(--alt); white-space: nowrap; }
  .num { text-align: right; width: 1%; }
  tr { cursor: pointer; }
  tbody tr:hover { background: var(--alt); }
  tr.on { background: var(--sel); }
  tr.live .msg::after { content: '▍'; color: var(--accent); animation: blink 1s steps(1) infinite; }
  @keyframes blink { 50% { opacity: 0; } }
  .msg { white-space: normal; font-size: 14px; width: 100%; }
  .call { font-weight: 700; color: var(--accent); }
</style>
