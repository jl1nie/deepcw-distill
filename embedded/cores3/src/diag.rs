//! Where the time goes: CPU time per FreeRTOS task (and core), and the decoder's parts from
//! `distillcw_tiny::prof`, logged every [`EVERY`] blocks of audio. Needs
//! CONFIG_FREERTOS_USE_TRACE_FACILITY, CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS and
//! CONFIG_FREERTOS_VTASKLIST_INCLUDE_COREID (sdkconfig.defaults).

use std::collections::HashMap;

use esp_idf_svc::sys;

/// Log every this many 0.1 s blocks.
pub const EVERY: usize = 200;

pub struct Diag {
    last: HashMap<String, u64>,
    t_last: u64,
    /// the screen task's own time in `block`, us
    pub ui_us: u64,
}

impl Diag {
    pub fn new() -> Self {
        let mut d = Self { last: HashMap::new(), t_last: 0, ui_us: 0 };
        d.tasks();
        d.t_last = now();
        distillcw_tiny::prof::take();
        d
    }

    /// (name, core, run-time counter in us) for every task
    fn tasks(&mut self) -> Vec<(String, i32, u64)> {
        let mut buf: Vec<sys::TaskStatus_t> = Vec::with_capacity(64);
        // SAFETY: the array has room for `capacity` entries; FreeRTOS fills at most that many
        let n = unsafe {
            let n = sys::uxTaskGetSystemState(buf.as_mut_ptr(), buf.capacity() as u32, core::ptr::null_mut());
            buf.set_len(n as usize);
            n
        };
        if n == 0 {
            // SAFETY: plain query
            log::warn!("[cpu] uxTaskGetSystemState: 0 of {} tasks", unsafe { sys::uxTaskGetNumberOfTasks() });
        }
        buf.iter()
            .map(|t| {
                // SAFETY: FreeRTOS task names are NUL-terminated
                let name = unsafe { core::ffi::CStr::from_ptr(t.pcTaskName) }.to_string_lossy().into_owned();
                let core = if t.xCoreID as u32 > 1 { -1 } else { t.xCoreID as i32 };
                (name, core, t.ulRunTimeCounter as u64)
            })
            .collect()
    }

    /// Log the time since the last call. `audio_s`: seconds of audio decoded meanwhile.
    pub fn report(&mut self, audio_s: f64) {
        let t = now();
        let wall = (t - self.t_last).max(1) as f64;
        self.t_last = t;
        let mut rows: Vec<(String, i32, f64)> = Vec::new();
        for (name, core, run) in self.tasks() {
            let key = format!("{name}/{core}");
            let prev = self.last.insert(key, run).unwrap_or(run);
            let d = run.wrapping_sub(prev) as u32 as f64; // the counter is 32-bit
            if d >= 0.0 {
                rows.push((name, core, 100.0 * d / wall));
            }
        }
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        let s: Vec<String> = rows.iter().take(12).map(|(n, c, p)| format!("{n}@{c} {p:.1}%")).collect();
        log::info!("[cpu] {:.1} s wall: {}", wall / 1e6, s.join(", "));
        {
            use std::sync::atomic::Ordering::Relaxed;
            let c = &crate::core1::CALLS;
            let (calls, untaken, waits, us) = (c.swap(0, Relaxed), crate::core1::UNTAKEN.swap(0, Relaxed), crate::core1::WAITS.swap(0, Relaxed), crate::core1::WAIT_US.swap(0, Relaxed));
            log::info!("[par2] {calls} taken by core 1, {untaken} not; core 0 waited at {waits} of them, {:.0} ms per s of audio", us as f64 / 1e3 / audio_s.max(1e-9));
        }
        let parts = distillcw_tiny::prof::take();
        let counts = distillcw_tiny::prof::take_counts();
        let step = distillcw_tiny::prof::Part::Step as usize;
        log::info!(
            "[steps] {} model steps for {audio_s:.1} s of audio ({:.2} per chunk of audio); {:.0} ms a step",
            counts[step],
            counts[step] as f64 / (audio_s / 0.48),
            parts[step] as f64 / 1e3 / counts[step].max(1) as f64
        );
        let per = |us: u64| us as f64 / 1e3 / audio_s.max(1e-9);
        let s: Vec<String> = distillcw_tiny::prof::NAMES
            .iter()
            .zip(parts)
            .filter(|(_, us)| *us > 0)
            .map(|(n, us)| format!("{} {:.0}", n.trim(), per(us)))
            .collect();
        log::info!("[prof] ms per s of audio ({audio_s:.1} s): {}; screen task {:.0}", s.join(", "), per(self.ui_us));
        self.ui_us = 0;
    }
}

fn now() -> u64 {
    // SAFETY: a plain clock read
    unsafe { sys::esp_timer_get_time() as u64 }
}
