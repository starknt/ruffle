use super::*;

#[test]
fn early_wakes_share_deadline_and_spent_gc_time() {
    let start = Instant::now();
    let period = Duration::from_millis(16);
    let mut scheduler = FrameScheduler::new(period);
    let first = scheduler.begin_wake(start);
    let quota = Duration::from_micros(200);
    let grant = first.grant(Work::Gc, start, quota).unwrap();
    grant.finish(start + quota);
    let second = scheduler.begin_wake(start + period / 2);
    assert_eq!(first.display_deadline(), second.display_deadline());
    assert!(second.grant(Work::Gc, start + period / 2, quota).is_none());
    let next = scheduler.begin_wake(start + period);
    assert_eq!(next.display_deadline(), start + 2 * period);
    assert!(next.grant(Work::Gc, start + period, quota).is_some());
    assert!(first.grant(Work::Gc, start + period, quota).is_none());
}

#[test]
fn reserve_uses_last_32_submissions_and_clamps_the_tail() {
    let start = Instant::now();
    let period = Duration::from_millis(16);
    let mut scheduler = FrameScheduler::new(period);
    assert_eq!(scheduler.begin_wake(start).reserve(), period / 4);
    for _ in 0..29 {
        scheduler.submission_cost(Duration::from_millis(1));
    }
    for _ in 0..3 {
        scheduler.submission_cost(Duration::from_millis(100));
    }
    assert_eq!(scheduler.begin_wake(start + period).reserve(), period / 8);
    scheduler.submission_cost(period);
    assert_eq!(
        scheduler.begin_wake(start + 2 * period).reserve(),
        period / 2
    );
}

#[test]
fn a_starved_class_receives_just_one_cooperative_unit() {
    let start = Instant::now();
    let period = Duration::from_millis(16);
    let mut scheduler = FrameScheduler::new(period);
    for n in 0..2 {
        let budget = scheduler.begin_wake(start + n * period);
        assert!(
            budget
                .grant(Work::Executor, budget.display_deadline(), period)
                .is_none()
        );
    }
    let budget = scheduler.begin_wake(start + 2 * period);
    let now = budget.display_deadline();
    let grant = budget.grant(Work::Executor, now, period).unwrap();
    assert_eq!(grant.deadline(), now);
    grant.finish(now + Duration::from_micros(30));
    assert!(budget.grant(Work::Executor, now, period).is_none());
}

#[test]
fn a_starved_preload_can_parse_more_than_one_tag_in_a_bounded_slice() {
    let start = Instant::now();
    for (period, quota, expected) in [(32_000, 2_000, 250), (8_000, 1_000, 125), (16_000, 80, 80)] {
        let period = Duration::from_micros(period);
        let quota = Duration::from_micros(quota);
        let mut clock = FrameScheduler::new(period);
        for i in 0..2 {
            let budget = clock.begin_wake(start + i * period);
            assert!(
                budget
                    .grant(Work::Preload, budget.work_deadline(), quota)
                    .is_none()
            );
        }
        let budget = clock.begin_wake(start + 2 * period);
        let now = budget.work_deadline();
        let slice = budget.grant(Work::Preload, now, quota).unwrap();
        let end = now + Duration::from_micros(expected);
        assert_eq!(
            slice.deadline(),
            end,
            "starved preload only got a single tag"
        );
        slice.finish(end);
        assert_eq!(budget.usage(Work::Preload).overruns, 0);
        assert!(budget.grant(Work::Preload, end, quota).is_none());
        let next = clock.begin_wake(budget.display_deadline());
        assert!(
            next.grant(Work::Preload, next.work_deadline(), quota)
                .is_none()
        );
        assert!(budget.grant(Work::Preload, now, quota).is_none());
    }
}

#[test]
fn a_stall_skips_missed_opportunities_without_moving_the_clock_phase() {
    let now = Instant::now();
    let period = Duration::from_millis(16);
    let mut scheduler = FrameScheduler::new(period);
    let first = scheduler.begin_wake(now);
    assert!(
        first
            .grant(Work::Reclaim, first.display_deadline(), period)
            .is_none()
    );
    let late = scheduler.begin_wake(now + Duration::from_millis(81));
    assert_eq!(late.display_deadline(), now + period * 6);
    assert_eq!(late.epoch() - first.epoch(), 5);
    assert!(
        late.grant(Work::Reclaim, late.display_deadline(), period)
            .is_some()
    );
}

#[test]
fn idle_sweep_can_use_only_the_existing_wait_and_shared_gc_quota() {
    let start = Instant::now();
    let mut scheduler = FrameScheduler::new(Duration::from_millis(16));
    let budget = scheduler.begin_wake(start);
    let now = budget.work_deadline();
    assert!(budget.idle_sweep(now, now).is_none());
    assert!(
        budget
            .idle_sweep(now, now + Duration::from_micros(50))
            .is_none()
    );
    let wake = now + Duration::from_micros(250);
    let grant = budget
        .idle_sweep(now, wake)
        .expect("time already reserved for a host wait");
    assert!(grant.deadline() > now && grant.deadline() < wake);
    grant.finish(now + Duration::from_millis(2));
    assert_eq!(budget.usage(Work::Gc).units, 1);
    assert_eq!(budget.usage(Work::Gc).spent, Duration::from_millis(2));
    assert!(budget.idle_sweep(now, wake).is_none());
    scheduler.begin_wake(budget.display_deadline());
    assert!(budget.idle_sweep(now, wake).is_none());
}

#[test]
fn sweep_feedback_restores_one_bounded_grant_in_a_late_epoch() {
    let now = Instant::now();
    let period = Duration::from_millis(16);
    let mut clock = FrameScheduler::new(period);
    let budget = clock.begin_wake(now);
    let late = budget.display_deadline();
    let quota = Duration::from_micros(1800);
    assert!(budget.grant(Work::Gc, late, quota).is_none());
    let grant = budget
        .grant_sweep(late, quota, Duration::from_micros(450))
        .unwrap();
    assert_eq!(grant.deadline(), late + Duration::from_micros(450));
    grant.finish(late + Duration::from_micros(460));
    assert!(
        budget
            .grant_sweep(
                late + Duration::from_micros(470),
                quota,
                Duration::from_micros(450)
            )
            .is_none()
    );
    let next = clock.begin_wake(late);
    assert!(budget.grant_sweep(late, quota, quota).is_none());
    let t = next.display_deadline();
    assert_eq!(
        next.grant_sweep(t, quota, Duration::from_secs(4))
            .unwrap()
            .deadline(),
        t + Duration::from_micros(650)
    );
}
