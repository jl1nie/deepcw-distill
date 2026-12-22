// Mirrors the Rust Snapshot sent with the `snapshot` event.
export interface Line { t: number; text: string; conf: number[] }
export interface ChannelDto {
  id: number; f: number; pinned: boolean; level_db: number; resets: number;
  lines: Line[];
  spec: number[]; // new decoder-input frames, [rows x 65], 0..255
}
export interface Closed { t: number; f: number; text: string }
export interface Snapshot {
  t: number; mode: 'skimmer' | 'single'; load: number;
  wf: number[][]; wf_df: number;
  channels: ChannelDto[]; closed: Closed[];
  pos: number | null; duration: number | null;
  demo: DemoDto | null;
  pick: PickDto | null;
}
export const SPEC_BINS = 65;

export interface Sent { t: number; t1: number; text: string }
export interface Qso { t: number; call: string; ok: boolean; f: number; exch: string; exch_ok: boolean }
export interface OnAir { call: string; f: number; snr: number; wpm: number; text: string }
export interface DemoDto {
  kind: 'pileup' | 'single' | 'snp';
  /** a contest run (worked as 'single'): the log carries each station's state */
  contest: boolean;
  my: string;
  wpm: number;
  /** run: idle / calls / exchange; snp: tuning / finding / hunt / calling / logged */
  state: 'idle' | 'calls' | 'exchange' | 'tuning' | 'finding' | 'hunt' | 'calling' | 'logged';
  stats: { qsos: number; busts: number; corrections: number; agn: number; partials: number; cq: number; exch_wrong: number; st_asks: number; exch_lost: number };
  sending: Sent | null;
  sends: Sent[];
  log: Qso[];
  on_air: OnAir[];
  waiting: number;
  calls_from: string;
  /** the station we are answering now: [call as copied, Hz] */
  working: [string, number] | null;
  /** the engine channel of the station we answer, if known */
  working_ch: number | null;
  /** the band the callers fall in, Hz */
  band: [number, number];
  /** search and pounce (kind 'snp') */
  snp: SnpDto | null;
}

/** The search-and-pounce demo: we call W/VE runners as their CQs end. */
export interface SnpDto {
  /** we call on the decoder's copy completed by its peek (else on its final copy) */
  peek: boolean;
  /** the runner we are on (null: tuning to the next) */
  runner: string | null;
  chances: number;
  calls: number;
  won: number;
  /** our call's start after his CQ's true end, median, s */
  delay: number | null;
  /** our last call to him: its pitch from his, Hz (moved away from the others calling him), and when, s */
  call_df: [number, number] | null;
  /** the frequency we are on, kHz, and whether we came from a spot */
  freq_khz: number;
  by_spot: boolean;
}

/** A call or fragment of the current round (the picker's view). conf is 0..1. */
export interface PickWord {
  text: string; t: number; f: number; ch: number | null; conf: number; level: number;
  call: boolean; cand: boolean; live: boolean; n: number;
}
export interface PickDto {
  from: number;
  over: boolean;
  active: boolean;
  advice: { text: string; f: number; ch: number | null; partial: boolean } | null;
  /** the station picked up, kept through its QSO */
  picked: { text: string; f: number; ch: number | null; partial: boolean } | null;
  words: PickWord[];
  /** how sure every character of a call must be for the picker to answer it */
  theta: number;
  /** demo only: per word, copied right / the caller it was; callers not copied */
  truth: { ok: boolean[]; call: (string | null)[]; missed: OnAir[] } | null;
}
