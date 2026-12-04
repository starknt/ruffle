//! Per-session scheduling on the native host's monotonic clock.
//! The VM owns the budget. Render and presentation completions report observations
//! back to that owner, without sharing mutable VM state with graphics threads.
use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    Gc,
    Preload,
    Executor,
    Reclaim,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Usage {
    pub spent: Duration,
    pub longest: Duration,
    pub overruns: u32,
    pub denied: u32,
    pub units: u32,
    waiting_since: Option<u64>,
}

#[derive(Debug, Default)]
struct Account {
    epoch: Cell<u64>,
    work: [Cell<Usage>; 4],
}

#[derive(Clone, Debug)]
pub struct FrameBudget {
    account: Rc<Account>,
    epoch: u64,
    display: Instant,
    reserve: Duration,
    period: Duration,
}

impl FrameBudget {
    pub fn display_deadline(&self) -> Instant {
        self.display
    }
    pub fn work_deadline(&self) -> Instant {
        self.display - self.reserve
    }
    pub fn reserve(&self) -> Duration {
        self.reserve
    }
    pub fn period(&self) -> Duration {
        self.period
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn usage(&self, work: Work) -> Usage {
        self.account.work[work as usize].get()
    }

    /// The VM has handed off its picture or has no redraw to issue, and the host
    /// has already chosen an absolute wake time. Spend only part of that wait.
    pub fn idle_sweep(&self, now: Instant, wake: Instant) -> Option<Grant> {
        if self.account.epoch.get() != self.epoch {
            return None;
        }
        let room = (self.period / 8)
            .min(Duration::from_millis(2))
            .saturating_sub(self.usage(Work::Gc).spent);
        let available = wake
            .saturating_duration_since(now)
            .saturating_sub(Duration::from_micros(75));
        let slice = available.min(room).min(Duration::from_micros(250));
        if slice < Duration::from_micros(64) {
            return None;
        }
        Some(Grant {
            budget: self.clone(),
            work: Work::Gc,
            start: now,
            end: now + slice,
        })
    }

    /// After two periods without service, allow one cooperative unit. Preload
    /// checks its deadline between SWF tags and can share a short slice across them.
    pub fn grant(&self, work: Work, now: Instant, quota: Duration) -> Option<Grant> {
        self.grant_with_minimum(work, now, quota, Duration::ZERO)
    }

    /// A large previous sweep can leave more new objects ahead of the sweep
    /// cursor than it retained from its starting heap. Reserve one short unit
    /// per display period in that case, even when the render reserve is due.
    pub fn grant_sweep(&self, now: Instant, quota: Duration, minimum: Duration) -> Option<Grant> {
        let minimum = minimum
            .min(self.period / 24)
            .min(Duration::from_micros(650));
        self.grant_with_minimum(Work::Gc, now, quota, minimum)
    }

    fn grant_with_minimum(
        &self,
        work: Work,
        now: Instant,
        quota: Duration,
        minimum: Duration,
    ) -> Option<Grant> {
        if self.account.epoch.get() != self.epoch {
            return None;
        }
        let cell = &self.account.work[work as usize];
        let mut usage = cell.get();
        let remaining = quota.saturating_sub(usage.spent);
        let available = self.work_deadline().saturating_duration_since(now);
        let available = if usage.units == 0 {
            available.max(minimum)
        } else {
            available
        };
        let mut time = remaining.min(available);
        if time.is_zero() {
            let since = *usage.waiting_since.get_or_insert(self.epoch);
            if usage.units != 0 || self.epoch.saturating_sub(since) < 2 {
                usage.denied = usage.denied.saturating_add(1);
                cell.set(usage);
                return None;
            }
            if work == Work::Preload {
                time = remaining
                    .min(self.period / 64)
                    .min(Duration::from_micros(250));
            }
        }
        cell.set(usage);
        Some(Grant {
            budget: self.clone(),
            work,
            start: now,
            end: now + time,
        })
    }
}

#[must_use = "charge the completed work to the display period with finish"]
pub struct Grant {
    budget: FrameBudget,
    work: Work,
    start: Instant,
    end: Instant,
}

impl Grant {
    pub fn deadline(&self) -> Instant {
        self.end
    }
    pub fn finish(self, now: Instant) {
        if self.budget.account.epoch.get() != self.budget.epoch {
            return;
        }
        let cell = &self.budget.account.work[self.work as usize];
        let mut usage = cell.get();
        let elapsed = now.saturating_duration_since(self.start);
        usage.waiting_since = None;
        usage.units = usage.units.saturating_add(1);
        usage.spent = usage.spent.saturating_add(elapsed);
        usage.longest = usage.longest.max(elapsed);
        usage.overruns = usage.overruns.saturating_add(u32::from(now > self.end));
        cell.set(usage);
    }
}

#[derive(Debug)]
pub struct FrameScheduler {
    period: Duration,
    display: Option<Instant>,
    reserve: Duration,
    account: Rc<Account>,
    costs: [Duration; 32],
    next_cost: usize,
    count: usize,
    updated: bool,
}

impl FrameScheduler {
    pub fn new(period: Duration) -> Self {
        assert!(!period.is_zero());
        Self {
            period,
            display: None,
            reserve: period / 4,
            account: Rc::default(),
            costs: [Duration::ZERO; 32],
            next_cost: 0,
            count: 0,
            updated: false,
        }
    }

    pub fn epoch(&self) -> u64 {
        self.account.epoch.get()
    }

    pub fn submission_cost(&mut self, duration: Duration) {
        self.costs[self.next_cost] = duration;
        self.next_cost = (self.next_cost + 1) % self.costs.len();
        self.count = (self.count + 1).min(self.costs.len());
        self.updated = true;
    }

    pub fn period(&self) -> Duration {
        self.period
    }
    pub fn next_deadline(&self) -> Option<Instant> {
        self.display
    }

    pub fn begin_wake(&mut self, now: Instant) -> FrameBudget {
        let expired = self.display.is_none_or(|end| now >= end);
        if expired {
            // Anchor the clock to its original phase and skip missed opportunities.
            let next = match self.display {
                Some(old) if now.duration_since(old) < self.period => old + self.period,
                Some(old) => {
                    let ns = (now - old).as_nanos() % self.period.as_nanos();
                    let phase =
                        Duration::new((ns / 1_000_000_000) as u64, (ns % 1_000_000_000) as u32);
                    let remaining = self.period - phase;
                    // A stalled host can wake just before a phase boundary. Carry
                    // this opportunity forward when even the reserved submission
                    // would miss it, instead of issuing two consecutive frames.
                    if remaining <= self.reserve {
                        now + remaining + self.period
                    } else {
                        now + remaining
                    }
                }
                None => now + self.period,
            };
            let periods = self.display.map_or(1, |old| {
                u64::try_from((next - old).as_nanos() / self.period.as_nanos()).unwrap_or(u64::MAX)
            });
            self.display = Some(next);
            self.account
                .epoch
                .set(self.account.epoch.get().saturating_add(periods));
            for cell in &self.account.work {
                cell.set(Usage {
                    waiting_since: cell.get().waiting_since,
                    ..Usage::default()
                });
            }
            if self.updated {
                let mut costs = self.costs;
                let index = (self.count * 9).div_ceil(10) - 1;
                let (_, p90, _) = costs[..self.count].select_nth_unstable(index);
                self.reserve = (*p90).clamp(self.period / 8, self.period / 2);
                self.updated = false;
            }
        }
        FrameBudget {
            display: self.display.expect("active display period"),
            period: self.period,
            epoch: self.account.epoch.get(),
            reserve: self.reserve,
            account: self.account.clone(),
        }
    }
}

#[cfg(test)]
mod tests;
