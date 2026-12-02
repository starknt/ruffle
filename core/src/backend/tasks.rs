//! Player-thread futures may capture AVM handles. Hosts drive them outside the player lock.
use crate::loader::Error;
use async_executor::LocalExecutor as TaskPool;
use futures::task::AtomicWaker;
pub use futures::task::SpawnError;
use std::cell::Cell;
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::task::{Context, Wake, Waker};

pub type OwnedFuture<T, E> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<T, E>> + 'static>>;

pub type PlayerTask = OwnedFuture<(), Error>;

pub trait TaskSpawner {
    /// Accept a task without polling it inline. A closed session rejects new tasks.
    fn try_spawn(&self, task: PlayerTask) -> Result<(), SpawnError>;

    fn spawn(&self, task: PlayerTask) {
        if let Err(error) = self.try_spawn(task) {
            tracing::error!("Could not schedule player task: {error}");
        }
    }
}

#[derive(Default)]
pub struct LocalExecutor {
    pool: Rc<TaskPool<'static>>,
    pending: Rc<Cell<usize>>,
}

impl LocalExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn spawner(&self) -> LocalTaskSpawner {
        LocalTaskSpawner {
            spawner: Rc::downgrade(&self.pool),
            pending: self.pending.clone(),
        }
    }

    pub fn pending_tasks(&self) -> usize {
        self.pending.get()
    }

    /// Returns true when the next period should retry work denied by the budget.
    pub fn run_budgeted(&mut self, budget: &ruffle_scheduler::FrameBudget) -> bool {
        // Sleeping futures do not cause busy wakes. A runnable which wakes itself
        // again goes to the tail, and each poll must acquire its own allowance.
        while self.pending_tasks() != 0 {
            let Some(grant) = budget.grant(
                ruffle_scheduler::Work::Executor,
                std::time::Instant::now(),
                budget.period() / 8,
            ) else {
                return true;
            };
            if !self.pool.try_tick() {
                break;
            }
            grant.finish(std::time::Instant::now());
        }
        false
    }

    pub fn run(&mut self) {
        while self.pool.try_tick() {}
    }
}

#[derive(Clone)]
pub struct LocalTaskSpawner {
    spawner: Weak<TaskPool<'static>>,
    pending: Rc<Cell<usize>>,
}

/// Cross-thread callbacks only wake the local queue and the host. The player thread
/// owns the future and drops it when the session closes, even if it never wakes.
struct HostWake<F> {
    local: AtomicWaker,
    notify: F,
}

impl<F: Fn() -> Result<(), SpawnError> + Send + Sync + 'static> Wake for HostWake<F> {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        if let Some(local) = self.local.take() {
            local.wake();
            let _ = (self.notify)();
        }
    }
}

impl LocalTaskSpawner {
    /// Queue a task for a host event loop. The callback must only post an event;
    /// the host calls `LocalExecutor::run` on the player thread when it receives it.
    pub fn try_spawn_with_wake(
        &self,
        mut task: PlayerTask,
        notify: impl Fn() -> Result<(), SpawnError> + Send + Sync + 'static,
    ) -> Result<(), SpawnError> {
        self.spawner.upgrade().ok_or_else(SpawnError::shutdown)?;
        notify()?;
        let wake = Arc::new(HostWake {
            local: AtomicWaker::new(),
            notify,
        });
        let waker = Waker::from(wake.clone());
        self.try_spawn(Box::pin(futures::future::poll_fn(move |cx| {
            wake.local.register(cx.waker());
            task.as_mut().poll(&mut Context::from_waker(&waker))
        })))
    }
}

struct PendingTask(Rc<Cell<usize>>);

impl Drop for PendingTask {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
    }
}

impl TaskSpawner for LocalTaskSpawner {
    fn try_spawn(&self, task: PlayerTask) -> Result<(), SpawnError> {
        let pool = self.spawner.upgrade().ok_or_else(SpawnError::shutdown)?;
        self.pending.set(self.pending.get() + 1);
        let pending = PendingTask(self.pending.clone());
        pool.spawn(async move {
            let _pending = pending;
            if let Err(error) = task.await {
                tracing::error!("Asynchronous player error: {error}");
            }
        })
        .detach();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cooperative_step_polls_only_one_ready_future() {
        let mut executor = LocalExecutor::new();
        let calls = Rc::new(Cell::new(0));
        for _ in 0..3 {
            let calls = calls.clone();
            executor.spawner().spawn(Box::pin(async move {
                calls.set(calls.get() + 1);
                Ok(())
            }));
        }
        let start = std::time::Instant::now();
        let period = std::time::Duration::from_millis(2);
        let mut clock = ruffle_scheduler::FrameScheduler::new(period);
        for n in 0..2 {
            let budget = clock.begin_wake(start - (3 - n) * period);
            executor.run_budgeted(&budget);
        }
        let overdue = clock.begin_wake(start - period);
        executor.run_budgeted(&overdue);
        assert_eq!(calls.get(), 1);
        assert_eq!(executor.pending_tasks(), 2);
    }

    #[test]
    fn native_event_loop_wakes_for_io_and_closing_drops_a_sleeping_task() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let mut executor = LocalExecutor::new();
        let spawner = executor.spawner();
        let wakes = Arc::new(AtomicUsize::new(0));
        let (ready, wait) = futures::channel::oneshot::channel::<()>();
        let held = Rc::new(());
        let task_held = held.clone();
        let notified = wakes.clone();
        spawner
            .try_spawn_with_wake(
                Box::pin(async move {
                    let _held = task_held;
                    wait.await.unwrap();
                    futures::future::pending().await
                }),
                move || {
                    notified.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(wakes.load(Ordering::Relaxed), 1);
        executor.run();
        std::thread::spawn(move || ready.send(()).unwrap())
            .join()
            .unwrap();
        assert_eq!(wakes.load(Ordering::Relaxed), 2);
        executor.run();
        assert_eq!(Rc::strong_count(&held), 2);
        drop(executor);
        assert_eq!(Rc::strong_count(&held), 1);
        assert_eq!(spawner.pending.get(), 0);
    }

    #[test]
    fn a_closed_event_loop_rejects_a_task_before_it_enters_the_local_queue() {
        let executor = LocalExecutor::new();
        let spawner = executor.spawner();
        let error = spawner
            .try_spawn_with_wake(Box::pin(std::future::pending()), || {
                Err(SpawnError::shutdown())
            })
            .unwrap_err();
        assert!(error.is_shutdown());
        assert_eq!(executor.pending_tasks(), 0);
    }

    #[test]
    fn closing_executor_cancels_unpolled_tasks_and_rejects_new_ones() {
        let executor = LocalExecutor::new();
        let spawner = executor.spawner();
        spawner.try_spawn(Box::pin(std::future::pending())).unwrap();
        assert_eq!(executor.pending_tasks(), 1);
        drop(executor);
        assert_eq!(spawner.pending.get(), 0);
        assert!(
            spawner
                .try_spawn(Box::pin(async { Ok(()) }))
                .unwrap_err()
                .is_shutdown()
        );
        assert_eq!(spawner.pending.get(), 0);
    }
    #[test]
    fn local_executor_reports_pending_tasks_until_completion() {
        let mut executor = LocalExecutor::new();
        let spawner = executor.spawner();
        let (sender, receiver) = futures::channel::oneshot::channel::<()>();

        spawner.spawn(Box::pin(async move {
            let _ = receiver.await;
            Ok::<(), Error>(())
        }));

        assert_eq!(executor.pending_tasks(), 1);
        executor.run();
        assert_eq!(executor.pending_tasks(), 1);

        sender.send(()).unwrap();
        executor.run();
        assert_eq!(executor.pending_tasks(), 0);
    }
}
