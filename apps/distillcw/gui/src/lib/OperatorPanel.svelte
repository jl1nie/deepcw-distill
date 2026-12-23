<script lang="ts">
  // Demo: the virtual DX operator. What it sends, what it has logged, and the truth of the
  // simulation (who is really on the air) to compare with what the skimmer copied.
  import { mmss } from './store';
  import type { DemoDto } from './types';

  let { d, t, channels }: { d: DemoDto; t: number; channels: { f: number }[] } = $props();

  const rate = $derived(t > 30 ? (d.stats.qsos * 3600) / t : 0);
  const STATE: Record<DemoDto['state'], string> = {
    idle: 'idle', calls: 'listening for calls', exchange: 'exchange',
    tuning: 'tuning to the next runner', finding: 'listening for the spotted call', hunt: 'waiting for his CQ to end', calling: 'called: his answer?', logged: 'logged',
  };
  const sp = $derived(d.snp);
  // 7023.4 kHz as a rig shows it: 7.023.40
  const fmtKhz = (k: number) => {
    const hz10 = Math.round(k * 100);
    const mhz = Math.floor(hz10 / 100000);
    const khz = Math.floor((hz10 % 100000) / 100);
    return `${mhz}.${String(khz).padStart(3, '0')}.${String(hz10 % 100).padStart(2, '0')}`;
  };
  let logEl = $state<HTMLDivElement>();
  $effect(() => {
    void d.log.length;
    if (logEl) logEl.scrollTop = logEl.scrollHeight;
  });
  const covered = (f: number) => channels.some((c) => Math.abs(c.f - f) <= 25);
  // the part of the current transmission already sent (by time)
  const sentPart = $derived.by(() => {
    const s = d.sending;
    if (!s) return { done: '', rest: '' };
    const k = Math.max(0, Math.min(1, (t - s.t) / Math.max(0.1, s.t1 - s.t)));
    const n = Math.round(s.text.length * k);
    return { done: s.text.slice(0, n), rest: s.text.slice(n) };
  });
</script>

<section class="op">
  <div class="bar">
    <h2>Operator</h2>
    <span class="me mono">{d.my}</span>
    <span class="muted small">{d.wpm.toFixed(0)} wpm</span>
    <span class="muted small">{sp ? `S&P, ${sp.peek ? 'peek on' : 'peek off'}` : d.contest ? 'contest, single decoder' : d.kind === 'single' ? 'single decoder' : 'skimmer'}</span>
    {#if sp}{#key fmtKhz(sp.freq_khz)}<span class="mono freq" title="The frequency we are on{sp.by_spot ? ', come to from a spot' : ''} (blinks as we move)">{fmtKhz(sp.freq_khz)}</span>{/key}<span class="mono" title="The W/VE runner we are on">{sp.runner ?? '—'}</span>{/if}
    <span class="state {d.state}">{STATE[d.state]}</span>
    <span class="spacer"></span>
    <span class="big mono" title="QSOs an hour so far">{rate.toFixed(0)}<small> QSO/h</small></span>
  </div>
  <div class="tx mono" class:on={!!d.sending}>
    <span class="lbl">TX</span>
    {#if d.sending}
      <span class="done">{sentPart.done}</span><span class="rest">{sentPart.rest}</span>
      {#if sp?.call_df && d.sending.t - sp.call_df[1] < 0.05 && sp.call_df[1] - d.sending.t < 0.05}<span class="df" title="Our call's pitch from the runner's: moved away from the others calling him">{sp.call_df[0] >= 0 ? '+' : ''}{sp.call_df[0].toFixed(0)} Hz</span>{/if}
    {:else}
      <span class="muted">—</span>
    {/if}
  </div>
  {#if sp}
  <div class="stats">
    <div><b>{d.stats.qsos}</b><span>QSOs</span></div>
    <div class:bad={d.stats.busts > 0} title="Logged although he had answered another"><b>{d.stats.busts}</b><span>busted</span></div>
    <div class:bad={d.stats.exch_wrong > 0} title="Logged with the wrong state: lost in log checking"><b>{d.stats.exch_wrong}</b><span>wrong state</span></div>
    <div title="His CQs ending while we waited for one / our calls"><b>{sp.calls}/{sp.chances}</b><span>called</span></div>
    <div title="Calls he answered"><b>{sp.calls ? Math.round((100 * sp.won) / sp.calls) : 0}%</b><span>won</span></div>
    <div title="Our call's start after his CQ's true end (median)"><b>{sp.delay == null ? '—' : sp.delay.toFixed(2)}</b><span>s to call</span></div>
  </div>
  {:else}
  <div class="stats">
    <div><b>{d.stats.qsos}</b><span>QSOs</span></div>
    <div class:bad={d.stats.busts > 0}><b>{d.stats.busts}</b><span>busted</span></div>
    {#if d.contest}<div class:bad={d.stats.exch_wrong > 0} title="Logged with the right call but the wrong state: lost in log checking"><b>{d.stats.exch_wrong}</b><span>wrong state</span></div>{/if}
    <div><b>{d.stats.agn}</b><span>AGN?</span></div>
    <div><b>{d.stats.partials}</b><span>partial</span></div>
    <div><b>{d.stats.corrections}</b><span>corrected</span></div>
    <div><b>{d.waiting}</b><span>waiting</span></div>
  </div>
  {/if}
  <div class="cols">
    <div class="col">
      <h3>Log <span class="muted" title={d.calls_from}>{d.calls_from.startsWith('made') ? '(made-up calls)' : '(real calls, ALLCALL7)'}</span>{#if sp}<span class="muted"> · {d.waiting} JA calling him</span>{/if}</h3>
      <div class="list mono" bind:this={logEl}>
        {#each d.log as q, i (i)}
          <div class="q" class:bust={!q.ok}><span class="muted">{mmss(q.t)}</span> <b>{q.call}</b> {#if d.contest}<b class:wrongst={!q.exch_ok}>{q.exch}</b> {/if}<span class="muted">{q.f.toFixed(0)} Hz</span>{#if !q.ok}<span class="tag">bust</span>{:else if d.contest && !q.exch_ok}<span class="tag">wrong state</span>{/if}</div>
        {:else}
          <div class="muted">no QSOs yet</div>
        {/each}
      </div>
    </div>
    <div class="col">
      <h3>On the air <span class="muted">(truth: Hz, SNR dB, wpm)</span></h3>
      <div class="list mono">
        {#each [...d.on_air].sort((a, b) => a.f - b.f) as s, i (s.call + s.text + i)}
          <div class="air" class:miss={!covered(s.f)} title={covered(s.f) ? 'a channel is on it' : 'no channel on this station'}>
            <span class="f">{s.f.toFixed(0)}</span>
            <span class="snr">{s.snr >= 0 ? '+' : ''}{s.snr.toFixed(0)}</span>
            <span class="wpm">{s.wpm.toFixed(0)}w</span>
            <span>{s.text}</span>
          </div>
        {:else}
          <div class="muted">silence</div>
        {/each}
      </div>
    </div>
  </div>
</section>

<style>
  .op { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; display: flex; flex-direction: column; min-height: 0; }
  .bar { display: flex; align-items: center; gap: 10px; padding: 6px 10px; border-bottom: 1px solid var(--line); }
  .me { font-weight: 700; color: var(--tx); }
  .state { font-size: 11px; padding: 1px 8px; border-radius: 10px; background: var(--alt); color: var(--muted); }
  .state.exchange { background: #3b2d0f; color: var(--tx); }
  .state.calls, .state.hunt { background: #12301f; color: var(--pin); }
  .state.calling { background: #3b2d0f; color: var(--tx); }
  .spacer { flex: 1; }
  .big { font-size: 20px; font-weight: 700; }
  .big small { font-size: 11px; color: var(--muted); font-weight: 400; }
  .tx { display: flex; align-items: baseline; gap: 10px; padding: 8px 12px; font-size: 22px; letter-spacing: 0.08em; border-bottom: 1px solid var(--line); min-height: 48px; }
  .tx .lbl { font-size: 11px; letter-spacing: 0; padding: 2px 6px; border-radius: 4px; background: var(--alt); color: var(--muted); align-self: center; }
  .tx.on .lbl { background: #c2410c; color: #fff; box-shadow: 0 0 8px #c2410c; }
  .done { color: var(--tx); }
  .rest { color: #6b5a33; }
  .stats { display: grid; grid-template-columns: repeat(6, 1fr); border-bottom: 1px solid var(--line); }
  .stats div { display: flex; flex-direction: column; align-items: center; padding: 4px 0; }
  .stats b { font-size: 16px; }
  .stats span { font-size: 11px; color: var(--muted); }
  .stats .bad b { color: #f87171; }
  .cols { flex: 1; display: grid; grid-template-columns: 1fr 1.2fr; min-height: 0; }
  .col { display: flex; flex-direction: column; min-height: 0; padding: 4px 10px; }
  .col + .col { border-left: 1px solid var(--line); }
  h3 { font-size: 11px; font-weight: 600; margin: 2px 0 4px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .list { overflow-y: auto; flex: 1; font-size: 13px; line-height: 1.55; }
  .q b { color: var(--text); }
  .q.bust b { color: #f87171; text-decoration: line-through; }
  .tag { margin-left: 6px; font-size: 10px; padding: 0 4px; border-radius: 3px; background: #7f1d1d; color: #fecaca; }
  .air { display: flex; gap: 8px; }
  .air .f { width: 3.2em; text-align: right; color: var(--muted); }
  .air .snr { width: 2.6em; text-align: right; color: var(--muted); }
  .air .wpm { width: 2.6em; text-align: right; color: var(--muted); }
  .air.miss { opacity: 0.45; }
  .small { font-size: 12px; }
  @media (max-width: 700px) {
    .bar .small { display: none; }
    .tx { font-size: 17px; letter-spacing: 0.04em; padding: 6px 8px; min-height: 40px; overflow-x: auto; white-space: nowrap; }
    .stats b { font-size: 14px; }
    .cols { display: block; }
    .col + .col { display: none; }
    .list { max-height: 6.5em; }
  }
  .df { margin-left: 8px; padding: 0 4px; border-radius: 3px; background: #fb923c; color: #0f172a; font-size: 11px; }
  /* made anew at each move ({#key}), so it blinks then */
  .freq { color: #fbbf24; animation: moved 0.3s step-end 3; }
  @keyframes moved { 0% { opacity: 0.15; } 50% { opacity: 1; } }
  @media (prefers-reduced-motion: reduce) { .freq { animation: none; } }
</style>
