//! Opt-in Linux/NVIDIA experiment. Only fully retired command pools are lent
//! to the device. A later retirement can reclaim a different, parked encoder.
use alloc::{
    sync::{Arc, Weak},
    vec::Vec,
};
use ash::vk;
use core::{
    mem,
    sync::atomic::{AtomicU64, Ordering},
};
use parking_lot::Mutex;
use std::time::{Duration, Instant};

const BUSY: usize = 768;
const KEEP: usize = 512;
// Normal room traffic uses about 300 buffers per encoder. Preserve a larger
// set of already recorded buffers for the first frame when a portrait reopens.
const PRIMARY_BUFFERS: usize = 1280;
const BATCH: usize = 1024;
const QUIET: Duration = Duration::from_secs(4);
const ENCODER_QUIET: Duration = Duration::from_secs(15);
const INTERVAL: Duration = Duration::from_millis(150);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Reset,
    Buffers,
    Pool,
    Split,
    Decay,
}

/// The encoder owns both pools while recording. The registry can access them
/// only after reset_all has returned every buffer and parked this partition.
#[derive(Debug)]
pub(super) struct Partition {
    family: u32,
    primary_limit: usize,
    primary: Vec<vk::CommandBuffer>,
    overflow: Option<vk::CommandPool>,
}

impl Partition {
    pub fn allocate(
        &mut self,
        device: &ash::Device,
        mut info: vk::CommandBufferAllocateInfo<'_>,
    ) -> Result<Vec<vk::CommandBuffer>, vk::Result> {
        let remaining = self.primary_limit - self.primary.len();
        if remaining != 0 {
            info.command_buffer_count = info.command_buffer_count.min(remaining as u32);
            let buffers = unsafe { device.allocate_command_buffers(&info) }?;
            self.primary.extend_from_slice(&buffers);
            return Ok(buffers);
        }
        if let Some(pool) = self.overflow {
            info.command_pool = pool;
            return unsafe { device.allocate_command_buffers(&info) };
        }
        let desc = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = unsafe { device.create_command_pool(&desc, None) }?;
        info.command_pool = pool;
        match unsafe { device.allocate_command_buffers(&info) } {
            Ok(buffers) => {
                self.overflow = Some(pool);
                Ok(buffers)
            }
            Err(error) => {
                unsafe { device.destroy_command_pool(pool, None) };
                Err(error)
            }
        }
    }
}

#[derive(Debug)]
struct Parked {
    allocated: usize,
    buffers: Vec<vk::CommandBuffer>,
    partition: Option<Partition>,
}

impl Parked {
    /// All buffers have retired. A failed begin/end can omit a handle from
    /// the reusable list; the allocation count still includes that handle.
    fn detach_overflow(&mut self) -> Option<(vk::CommandPool, usize, usize)> {
        let partition = self.partition.as_mut()?;
        let pool = partition.overflow.take()?;
        let keep = partition.primary.len();
        let removed = self.allocated - keep;
        self.allocated = keep;
        self.buffers.clear();
        self.buffers.extend_from_slice(&partition.primary);
        Some((pool, removed, keep))
    }
}

#[derive(Debug)]
struct Retired {
    raw: vk::CommandPool,
    family: u32,
    free: Option<Parked>,
    eligible_after: Option<Instant>,
}

#[derive(Debug)]
pub(super) struct Slot {
    state: Arc<Mutex<Retired>>,
    parked: bool,
    pub(super) allocated: usize,
    pub(super) partition: Option<Partition>,
}
impl Slot {
    pub fn overflow_pool(&self) -> Option<vk::CommandPool> {
        self.partition.as_ref()?.overflow
    }

    pub fn checkout(
        &mut self,
        raw: &mut vk::CommandPool,
        free: &mut Vec<vk::CommandBuffer>,
        recording: Option<&super::DeviceShared>,
    ) {
        if self.parked {
            let mut state = self.state.lock();
            *raw = state.raw;
            let mut owned = state
                .free
                .take()
                .expect("parked encoder owns its buffer list");
            let reclaim = recording.and_then(|device| {
                let trim = device.pool_trim.as_ref()?;
                if trim.mode != Mode::Decay
                    || state
                        .eligible_after
                        .is_none_or(|deadline| Instant::now() < deadline)
                {
                    return None;
                }
                let overflow = owned.detach_overflow()?;
                state.eligible_after = None;
                Some((trim, &device.raw, overflow))
            });
            drop(state);
            self.allocated = owned.allocated;
            *free = owned.buffers;
            self.partition = owned.partition;
            self.parked = false;
            if let Some((trim, device, overflow)) = reclaim {
                trim.destroy_overflow(device, overflow);
            }
        }
    }
}

#[derive(Debug)]
struct Registry {
    next_scan: Instant,
    slots: Vec<Weak<Mutex<Retired>>>,
}

#[derive(Debug)]
pub(super) struct Trimmer {
    mode: Mode,
    registry: Mutex<Registry>,
    resets: AtomicU64,
    freed: AtomicU64,
    replaced: AtomicU64,
    reserved: AtomicU64,
    allocated_buffers: AtomicU64,
    trimmed_buffers: AtomicU64,
}

impl Trimmer {
    pub fn from_env(vendor: u32) -> Option<Self> {
        if !cfg!(target_os = "linux") || vendor != crate::auxil::db::nvidia::VENDOR {
            return None;
        }
        let mode = match std::env::var("RUFFLE_VK_POOL_TRIM").as_deref() {
            Ok("reset") => Mode::Reset,
            Ok("buffers") => Mode::Buffers,
            Ok("pool") => Mode::Pool,
            Ok("split") => Mode::Split,
            Ok("decay") => Mode::Decay,
            _ => return None,
        };
        Some(Self {
            mode,
            registry: Mutex::new(Registry {
                next_scan: Instant::now() + QUIET,
                slots: Vec::new(),
            }),
            resets: AtomicU64::new(0),
            freed: AtomicU64::new(0),
            replaced: AtomicU64::new(0),
            reserved: AtomicU64::new(0),
            allocated_buffers: AtomicU64::new(0),
            trimmed_buffers: AtomicU64::new(0),
        })
    }

    pub fn register(&self, raw: vk::CommandPool, family: u32) -> Slot {
        let state = Arc::new(Mutex::new(Retired {
            raw,
            family,
            free: None,
            eligible_after: None,
        }));
        let mut registry = self.registry.lock();
        registry.slots.retain(|slot| slot.strong_count() != 0);
        registry.slots.push(Arc::downgrade(&state));
        Slot {
            state,
            parked: false,
            allocated: 0,
            partition: matches!(self.mode, Mode::Split | Mode::Decay).then(|| Partition {
                family,
                primary_limit: if self.mode == Mode::Decay {
                    KEEP
                } else {
                    PRIMARY_BUFFERS
                },
                primary: Vec::new(),
                overflow: None,
            }),
        }
    }

    fn destroy_overflow(
        &self,
        device: &ash::Device,
        (pool, released, kept): (vk::CommandPool, usize, usize),
    ) {
        // The retired encoder and every scanner have lost access to this
        // pool. Destroying it needs neither the registry nor the encoder lock.
        unsafe { device.destroy_command_pool(pool, None) };
        self.reserved.fetch_add(kept as u64, Ordering::Relaxed);
        self.trimmed_buffers
            .fetch_add(released as u64, Ordering::Relaxed);
        self.replaced.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_allocation(&self, count: usize) {
        self.allocated_buffers
            .fetch_add(count as u64, Ordering::Relaxed);
    }

    pub fn retired(
        &self,
        slot: &mut Slot,
        free: &mut Vec<vk::CommandBuffer>,
        used: usize,
        device: &ash::Device,
    ) {
        let now = Instant::now();
        let excess = slot
            .partition
            .as_ref()
            .map_or(free.len() > KEEP, |p| p.overflow.is_some());
        if excess {
            let mut state = slot.state.lock();
            if self.mode == Mode::Decay {
                // Only heavy use of this encoder renews its overflow lease.
                // Quiet encoders can be trimmed while other encoders are busy.
                if used > KEEP || state.eligible_after.is_none() {
                    state.eligible_after = Some(now + ENCODER_QUIET);
                }
            } else if used >= BUSY {
                state.eligible_after = Some(now);
            }
            state.free = Some(Parked {
                allocated: slot.allocated,
                buffers: mem::take(free),
                partition: slot.partition.take(),
            });
            slot.parked = true;
        }
        let mut registry = self.registry.lock();
        if self.mode != Mode::Decay && used >= BUSY {
            registry.next_scan = now + QUIET;
            return;
        }
        if now < registry.next_scan {
            return;
        }
        registry.next_scan = now + INTERVAL;
        let slots = registry.slots.clone();
        drop(registry);
        for weak in &slots {
            let Some(state) = weak.upgrade() else {
                continue;
            };
            let Some(mut state) = state.try_lock() else {
                continue;
            };
            if state.eligible_after.is_none_or(|deadline| now < deadline) {
                continue;
            }
            let raw = state.raw;
            let family = state.family;
            let Some(parked) = &mut state.free else {
                continue;
            };
            // reset_all returned the encoder after its fence. Recording and
            // destruction take ownership under this same lock before reuse.
            if parked.partition.is_some() {
                let Some(overflow) = parked.detach_overflow() else {
                    continue;
                };
                state.eligible_after = None;
                drop(state);
                self.destroy_overflow(device, overflow);
                break;
            }
            let buffers = &mut parked.buffers;
            if self.mode == Mode::Pool {
                let desc = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT);
                // Acquire the replacement before destroying the old pool so a
                // failed allocation leaves the parked encoder usable.
                let Ok(replacement) = (unsafe { device.create_command_pool(&desc, None) }) else {
                    break;
                };
                let allocate = vk::CommandBufferAllocateInfo::default()
                    .command_pool(replacement)
                    .command_buffer_count(KEEP as u32);
                let Ok(reserve) = (unsafe { device.allocate_command_buffers(&allocate) }) else {
                    unsafe { device.destroy_command_pool(replacement, None) };
                    break;
                };
                let reserved = reserve.len();
                self.record_allocation(reserved);
                self.trimmed_buffers
                    .fetch_add(parked.allocated as u64, Ordering::Relaxed);
                parked.allocated = reserved;
                unsafe { device.destroy_command_pool(raw, None) };
                *buffers = reserve;
                state.raw = replacement;
                state.eligible_after = None;
                self.reserved.fetch_add(reserved as u64, Ordering::Relaxed);
                self.replaced.fetch_add(1, Ordering::Relaxed);
                break;
            }
            if self.mode == Mode::Buffers {
                let release = buffers.len().saturating_sub(KEEP).min(BATCH);
                if release != 0 {
                    let keep = buffers.len() - release;
                    unsafe {
                        device.free_command_buffers(raw, &buffers[keep..]);
                    }
                    buffers.truncate(keep);
                    parked.allocated -= release;
                    self.freed.fetch_add(release as u64, Ordering::Relaxed);
                    self.trimmed_buffers
                        .fetch_add(release as u64, Ordering::Relaxed);
                    if keep > KEEP {
                        break;
                    }
                }
            }
            if unsafe {
                device.reset_command_pool(raw, vk::CommandPoolResetFlags::RELEASE_RESOURCES)
            }
            .is_ok()
            {
                self.resets.fetch_add(1, Ordering::Relaxed);
                state.eligible_after = None;
            }
            break;
        }
    }
}

impl super::Device {
    /// Command buffers allocated and handles released by explicit trimming.
    /// Destruction of the encoder itself is outside these trim counters.
    pub fn command_pool_buffer_activity(&self) -> Option<[u64; 2]> {
        let trim = self.shared.pool_trim.as_ref()?;
        Some([
            trim.allocated_buffers.load(Ordering::Relaxed),
            trim.trimmed_buffers.load(Ordering::Relaxed),
        ])
    }

    /// Totals for release resets, freed handles, reclaimed whole pools, and
    /// buffers immediately reusable by the corresponding encoders after reclaim.
    pub fn command_pool_trim_counts(&self) -> Option<[u64; 4]> {
        let trim = self.shared.pool_trim.as_ref()?;
        Some([
            trim.resets.load(Ordering::Relaxed),
            trim.freed.load(Ordering::Relaxed),
            trim.replaced.load(Ordering::Relaxed),
            trim.reserved.load(Ordering::Relaxed),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn trimmed_count_includes_handles_missing_from_the_free_list() {
        // These values are opaque test handles. No Vulkan entry point is called.
        let a = vk::CommandBuffer::from_raw(1);
        let b = vk::CommandBuffer::from_raw(2);
        let pool = vk::CommandPool::from_raw(3);
        let mut parked = Parked {
            allocated: 5,
            buffers: alloc::vec![a],
            partition: Some(Partition {
                family: 0,
                primary_limit: 2,
                primary: alloc::vec![a, b],
                overflow: Some(pool),
            }),
        };
        assert_eq!(parked.detach_overflow(), Some((pool, 3, 2)));
        assert_eq!(parked.allocated, 2);
        assert_eq!(parked.buffers, [a, b]);
        assert_eq!(parked.detach_overflow(), None);
    }
}
