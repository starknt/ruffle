use crate::DEFAULT_PLAYER_VERSION;
use crate::avm_rng::AvmRng;
use crate::avm1::Attribute;
use crate::avm1::Avm1;
use crate::avm1::Object;
use crate::avm1::Value;
use crate::avm1::VariableDumper;
use crate::avm1::{Activation, ActivationIdentifier};
use crate::avm2::globals::flash::display::shader_job::{PendingShaderJob, ShaderJobQueue};
use crate::avm2::object::EventObject as Avm2EventObject;
use crate::avm2::{Activation as Avm2Activation, Avm2, CallStack, SharedObjectObject};
use crate::backend::navigator::ErrorResponse;
use crate::backend::navigator::FetchReason;
use crate::backend::navigator::OwnedFuture;
use crate::backend::navigator::SuccessResponse;
use crate::backend::ui::FontDefinition;
use crate::backend::{
    audio::{AudioBackend, AudioManager},
    locale::LocaleBackend,
    log::LogBackend,
    navigator::{NavigatorBackend, Request},
    storage::StorageBackend,
    ui::{MouseCursor, UiBackend},
};
use crate::compatibility_rules::CompatibilityRules;
use crate::config::Letterbox;
use crate::context::{ActionQueue, ActionType, RenderContext, UpdateContext};
use crate::context_menu::{
    BuiltInItemFlags, ContextMenuCallback, ContextMenuItem, ContextMenuState,
};
use crate::display_object::Avm2MousePick;
use crate::display_object::{
    EditText, GotoInfo, InteractiveObject, Stage, StageAlign, StageDisplayState, StageScaleMode,
    StopOrPlay, TInteractiveObject,
};
use crate::events::GamepadButton;
use crate::events::PlayerNotification;
use crate::events::{
    ButtonKeyCode, ClipEvent, ClipEventResult, ImeCursorArea, KeyCode, MouseButton, PlayerEvent,
};
use crate::external::{ExternalInterface, ExternalInterfaceProvider, NullFsCommandProvider};
use crate::external::{FsCommandProvider, Value as ExternalValue};
use crate::focus_tracker::NavigationDirection;
use crate::font::DefaultFont;
use crate::frame_lifecycle::{FramePhase, run_all_phases_avm2};
use crate::input::InputEvent;
use crate::input::InputManager;
use crate::library::Library;
use crate::limits::ExecutionLimit;
use crate::loader::resource::Resources;
use crate::loader::{LoadBehavior, LoadManager};
use crate::local_connection::LocalConnections;
use crate::net_connection::NetConnections;
use crate::orphan_manager::OrphanManager;
use crate::prelude::*;
use crate::socket::Sockets;
use crate::streams::StreamManager;
use crate::string::{AvmString, AvmStringInterner, StringContext};
use crate::stub::StubCollection;
use crate::system_properties::SystemProperties;
use crate::tag_utils::{SwfMovie, SwfMovieData};
use crate::timer::Timers;
use crate::vminterface::Instantiator;
use async_channel::Sender;
use enumset::EnumSet;
use fnv::FnvHashSet;
use gc_arena::lock::GcRefLock;
use gc_arena::{Collect, DynamicRootSet, Mutation, Rootable};
use ruffle_common::duration::FloatDuration;
use ruffle_macros::istr;
use ruffle_render::backend::{
    BitmapCacheEntry, RenderBackend, ViewportDimensions, null::NullRenderer,
};
use ruffle_render::commands::CommandList;
use ruffle_render::quality::StageQuality;
use ruffle_render::transform::TransformStack;
use ruffle_scheduler::{FrameBudget, Work};
use ruffle_video::backend::VideoBackend;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::rc::{Rc, Weak as RcWeak};
use std::str::FromStr;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};
use tracing::instrument;

#[cfg(feature = "default_font")]
pub const FALLBACK_DEVICE_FONT: &[u8] = include_bytes!("../assets/notosans.subset.ttf.gz");

#[derive(Collect)]
#[collect(no_drop)]
struct GcRoot<'gc> {
    avm2_callstack: GcRefLock<'gc, CallStack<'gc>>,
    data: GcRefLock<'gc, GcRootData<'gc>>,
}

#[derive(Clone)]
pub struct StaticCallstack {
    arena: RcWeak<RefCell<GcArena>>,
}

impl StaticCallstack {
    pub fn avm2(&self, f: impl for<'gc> FnOnce(&CallStack<'gc>)) {
        if let Some(arena) = self.arena.upgrade()
            && let Ok(arena) = arena.try_borrow()
        {
            arena.mutate(|_, root| {
                let callstack = root.avm2_callstack.borrow();
                if !callstack.is_empty() {
                    f(&callstack);
                }
            })
        }
    }
}

#[derive(Collect)]
#[collect(no_drop)]
pub struct MouseData<'gc> {
    /// A set of custom cursors registered via `flash.ui.Mouse.registerCursor()`.
    pub custom_cursors: FnvHashSet<AvmString<'gc>>,

    /// When setting `flash.ui.Mouse.cursor`, if the value exists
    /// in `custom_cursors`, then it will be stored here for the
    /// getter to return, but `forced_cursor` will still be `None`.
    pub current_custom_cursor: Option<AvmString<'gc>>,

    /// The object that the mouse is currently hovering over.
    pub hovered: Option<InteractiveObject<'gc>>,

    /// If the mouse is down, the object that the mouse is currently pressing.
    pub pressed: Option<InteractiveObject<'gc>>,
    pub right_pressed: Option<InteractiveObject<'gc>>,
    pub middle_pressed: Option<InteractiveObject<'gc>>,

    /// The cursor forced through `flash.ui.Mouse.cursor`. `None` corresponds to
    /// `MouseCursor.AUTO`: the cursor is chosen automatically from the object
    /// under the pointer. Any other value overrides that automatic choice.
    #[collect(require_static)]
    pub forced_cursor: Option<MouseCursor>,

    /// Whether `Player::update_drag` is currently inside its drop-target
    /// mouse pick.
    ///
    /// That pick resolves AVM1 `hitArea` properties, which can run a user
    /// getter that calls `stopDrag()` and thereby re-enter `update_drag`
    /// while the drag is still active; this flag makes the nested call a
    /// no-op instead of recursing until stack overflow.
    pub updating_drop_target: bool,
}

impl<'gc> MouseData<'gc> {
    pub fn pressed(&self, button: MouseButton) -> Option<InteractiveObject<'gc>> {
        match button {
            MouseButton::Unknown => None,
            MouseButton::Left => self.pressed,
            MouseButton::Right => self.right_pressed,
            MouseButton::Middle => self.middle_pressed,
        }
    }

    pub fn set_pressed(&mut self, button: MouseButton, value: Option<InteractiveObject<'gc>>) {
        match button {
            MouseButton::Unknown => {}
            MouseButton::Left => self.pressed = value,
            MouseButton::Right => self.right_pressed = value,
            MouseButton::Middle => self.middle_pressed = value,
        }
    }
}

#[derive(Collect)]
#[collect(no_drop)]
struct GcRootData<'gc> {
    root_swf: SwfMovie<'gc>,

    library: Library<'gc>,

    /// The root of the display object hierarchy.
    ///
    /// It's children are the `level`s of AVM1, it may also be directly
    /// accessed in AVM2.
    stage: Stage<'gc>,

    mouse_data: MouseData<'gc>,

    /// The object being dragged via a `startDrag` action.
    drag_object: Option<DragObject<'gc>>,

    /// Interpreter state for AVM1 code.
    avm1: Avm1<'gc>,

    /// Interpreter state for AVM2 code.
    avm2: Avm2<'gc>,

    action_queue: ActionQueue<'gc>,
    interner: AvmStringInterner<'gc>,

    /// Object which manages asynchronous processes that need to interact with
    /// data in the GC arena.
    load_manager: LoadManager<'gc>,

    avm1_shared_objects: HashMap<String, Object<'gc>>,

    avm2_shared_objects: HashMap<String, SharedObjectObject<'gc>>,

    /// Text fields with unbound variable bindings.
    unbound_text_fields: Vec<EditText<'gc>>,

    /// Timed callbacks created with `setInterval`/`setTimeout`.
    timers: Timers<'gc>,

    current_context_menu: Option<ContextMenuState<'gc>>,

    /// External interface for (for example) JavaScript <-> ActionScript interaction
    external_interface: ExternalInterface<'gc>,

    /// Manager of active sound instances.
    audio_manager: AudioManager<'gc>,

    /// List of actively playing streams to decode.
    stream_manager: StreamManager<'gc>,

    sockets: Sockets<'gc>,

    /// List of active NetConnection objects.
    net_connections: NetConnections<'gc>,

    local_connections: LocalConnections<'gc>,

    orphan_manager: OrphanManager<'gc>,

    /// Dynamic root for allowing handles to GC objects to exist outside of the GC.
    dynamic_root: DynamicRootSet<'gc>,

    post_frame_callbacks: Vec<PostFrameCallback<'gc>>,
    shader_job_queue: ShaderJobQueue,
    pending_shader_jobs: VecDeque<PendingShaderJob<'gc>>,
    active_shader_jobs: VecDeque<PendingShaderJob<'gc>>,
}

#[derive(Collect)]
#[collect(no_drop)]
pub struct PostFrameCallback<'gc> {
    #[collect(require_static)]
    #[expect(clippy::type_complexity)]
    pub callback: Box<dyn for<'b> FnOnce(&mut UpdateContext<'b>, DisplayObject<'b>) + 'static>,
    pub data: DisplayObject<'gc>,
}

impl<'gc> GcRootData<'gc> {
    /// Splits out parameters for creating an `UpdateContext`
    /// (because we can borrow fields of `self` independently)
    #[expect(clippy::type_complexity)]
    fn update_context_params(
        &mut self,
    ) -> (
        Stage<'gc>,
        &mut SwfMovie<'gc>,
        &mut Library<'gc>,
        &mut ActionQueue<'gc>,
        &mut AvmStringInterner<'gc>,
        &mut Avm1<'gc>,
        &mut Avm2<'gc>,
        &mut Option<DragObject<'gc>>,
        &mut LoadManager<'gc>,
        &mut HashMap<String, Object<'gc>>,
        &mut HashMap<String, SharedObjectObject<'gc>>,
        &mut Vec<EditText<'gc>>,
        &mut Timers<'gc>,
        &mut Option<ContextMenuState<'gc>>,
        &mut ExternalInterface<'gc>,
        &mut AudioManager<'gc>,
        &mut StreamManager<'gc>,
        &mut Sockets<'gc>,
        &mut NetConnections<'gc>,
        &mut LocalConnections<'gc>,
        &mut OrphanManager<'gc>,
        &mut Vec<PostFrameCallback<'gc>>,
        &mut ShaderJobQueue,
        &mut VecDeque<PendingShaderJob<'gc>>,
        &mut VecDeque<PendingShaderJob<'gc>>,
        &mut MouseData<'gc>,
        DynamicRootSet<'gc>,
    ) {
        (
            self.stage,
            &mut self.root_swf,
            &mut self.library,
            &mut self.action_queue,
            &mut self.interner,
            &mut self.avm1,
            &mut self.avm2,
            &mut self.drag_object,
            &mut self.load_manager,
            &mut self.avm1_shared_objects,
            &mut self.avm2_shared_objects,
            &mut self.unbound_text_fields,
            &mut self.timers,
            &mut self.current_context_menu,
            &mut self.external_interface,
            &mut self.audio_manager,
            &mut self.stream_manager,
            &mut self.sockets,
            &mut self.net_connections,
            &mut self.local_connections,
            &mut self.orphan_manager,
            &mut self.post_frame_callbacks,
            &mut self.shader_job_queue,
            &mut self.pending_shader_jobs,
            &mut self.active_shader_jobs,
            &mut self.mouse_data,
            self.dynamic_root,
        )
    }
}

type GcArena = gc_arena::Arena<Rootable![GcRoot<'_>]>;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum RunState {
    Playing,
    Suspended,
    Stepping,
}

pub struct PlayerSession {
    player: Arc<Mutex<Player>>,
    executor: crate::backend::tasks::LocalExecutor,
}

impl std::ops::Deref for PlayerSession {
    type Target = Mutex<Player>;

    fn deref(&self) -> &Self::Target {
        &self.player
    }
}

impl PlayerSession {
    /// The handle may be locked by tasks. Release its guard before polling.
    pub fn player(&self) -> &Arc<Mutex<Player>> {
        &self.player
    }

    pub fn poll_tasks(&mut self) {
        self.executor.run();
    }

    pub fn poll_tasks_with_budget(&mut self, budget: &FrameBudget) {
        self.executor.run_budgeted(budget);
    }

    pub fn pending_tasks(&self) -> usize {
        self.executor.pending_tasks()
    }
}

#[derive(Default)]
struct ExternalGcPacing {
    observed_bytes: u64,
    /// Backing growth still to charge. Keep bytes so a pressure change can reprice it.
    pending_bytes: f64,
}

// Sweep visits only objects present when the sweep began. A sustained stream
// of births during a long sweep survives until the next cycle even when weakly held.
fn sweep_minimum(cycle: gc_arena::metrics::CompletedCycle) -> Duration {
    if cycle.remembered < GC_BACKLOG_UNITS as usize {
        return Duration::ZERO;
    }
    let births = cycle.objects.saturating_sub(cycle.remembered);
    let excess = births.saturating_sub(cycle.remembered / 2);
    let fraction = (excess as f64 / cycle.remembered as f64).min(1.0);
    Duration::from_micros((650.0 * fraction) as u64)
}

fn gc_phase_name(phase: gc_arena::arena::CollectionPhase) -> &'static str {
    use gc_arena::arena::CollectionPhase;
    match phase {
        CollectionPhase::Sleeping => "sleeping",
        CollectionPhase::Marking => "marking",
        CollectionPhase::Marked => "marked",
        CollectionPhase::Sweeping => "sweeping",
    }
}

// Below this many outstanding object allocations the normal small slice suffices.
const GC_BACKLOG_UNITS: f64 = 8192.0;

/// Work an embedder can admit while waiting for its next wake.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IdleSweep {
    /// Spend the slice paying outstanding allocation debt.
    PayDebt,
    /// Advance the current sweep even if the mutator has stopped allocating.
    FinishCycle,
}

impl ExternalGcPacing {
    fn schedule(
        &mut self,
        metrics: &gc_arena::metrics::Metrics,
        live_bytes: u64,
        pressure: ruffle_memory::PressureLevel,
    ) {
        use ruffle_memory::PressureLevel;
        let (bytes_per_unit, slice) = match pressure {
            PressureLevel::Normal => (2048.0, 512.0),
            PressureLevel::Moderate => (2048.0, 1024.0),
            PressureLevel::High | PressureLevel::Critical => (1024.0, 2048.0),
        };
        let previous = std::mem::replace(&mut self.observed_bytes, live_bytes);
        let released = previous.saturating_sub(live_bytes) as f64;
        let mut retained = (self.pending_bytes - released).max(0.0);
        // At normal and moderate pressure, charge growth that survives an update.
        self.pending_bytes = live_bytes.saturating_sub(previous) as f64;
        if pressure >= PressureLevel::High {
            retained += std::mem::take(&mut self.pending_bytes);
        }
        if retained == 0.0 {
            return;
        }

        // A single large backing need not schedule more work than the current heap.
        let eligible = (retained / bytes_per_unit).min(metrics.total_gc_count() as f64);
        // Paying the collector's sleep threshold does no tracing or sweeping. Count all
        // retained growth towards waking it, then defer only work above this update's
        // allowance. The arena's own allocation debt and explicit GC requests take priority.
        let natural = metrics.allocation_debt();
        metrics.adjust_debt(eligible);
        let deferred = (metrics.allocation_debt() - natural.max(slice)).clamp(0.0, eligible);
        if deferred > 0.0 {
            metrics.adjust_debt(-deferred);
            self.pending_bytes += deferred * bytes_per_unit;
        }
    }
}

pub struct Player {
    gc_memory: ruffle_memory::MemoryLease,
    external_gc: ExternalGcPacing,
    full_gc_requested: bool,
    pressure_gc_pending: bool,
    unload_gc: Option<u64>,
    pressure_collection: Option<ruffle_memory::PressureCollection>,
    tick_deadline: Option<Instant>,
    frame_budget: Option<FrameBudget>,
    first_logic_start: Option<Instant>,
    gc_serviced_this_tick: bool,
    sweep_feedback: bool,
    feedback_grants: u64,
    idle_sweep_visits: u64,
    idle_sweep_time: Duration,
    idle_sweep_freed: u64,
    render_epoch: u64,
    snapshots: crate::display_object::snapshot::Cache,
    /// The version of the player we're emulating.
    ///
    /// This serves a few purposes, primarily for compatibility:
    ///
    /// * ActionScript can query the player version, ostensibly for graceful
    ///   degradation on older platforms. Certain SWF files broke with the
    ///   release of Flash Player 10 because the version string contains two
    ///   digits. This allows the user to play those old files.
    /// * Player-specific behavior that was not properly versioned in Flash
    ///   Player can be enabled by setting a particular player version.
    player_version: u8,

    /// The runtime we're emulating (Flash Player or Adobe AIR).
    /// In Adobe AIR mode, additional classes are available
    #[expect(unused)]
    player_runtime: PlayerRuntime,

    /// Whether we're emulating the release or the debug build.
    player_mode: PlayerMode,
    cache_mouse_pick_masks: bool,
    cache_pick_transforms: bool,
    skip_redundant_place_notifications: bool,

    run_state: RunState,
    needs_render: bool,

    renderer: Box<dyn RenderBackend>,
    audio: Box<dyn AudioBackend>,
    navigator: Box<dyn NavigatorBackend>,
    task_spawner: Box<dyn crate::backend::tasks::TaskSpawner>,
    storage: Box<dyn StorageBackend>,
    log: Box<dyn LogBackend>,
    ui: Box<dyn UiBackend>,
    video: Box<dyn VideoBackend>,
    locale: Box<dyn LocaleBackend>,

    transform_stack: TransformStack,

    rng: AvmRng,

    gc_arena: Rc<RefCell<GcArena>>,

    frame_rate: f64,
    forced_frame_rate: bool,
    actions_since_timeout_check: u32,

    frame_phase: FramePhase,

    stub_tracker: StubCollection,

    /// A time budget for executing frames.
    /// Gained by passage of time between host frames, spent by executing SWF frames.
    /// This is how we support custom SWF framerates
    /// and compensate for small lags by "catching up" (up to MAX_FRAMES_PER_TICK).
    frame_accumulator: FloatDuration,
    recent_run_frame_timings: VecDeque<f64>,

    /// Faked time passage for fooling hand-written busy-loop FPS limiters.
    time_offset: u32,

    input: InputManager,

    mouse_in_stage: bool,
    mouse_position: Point<Twips>,

    /// The current mouse cursor icon.
    mouse_cursor: MouseCursor,
    mouse_cursor_needs_check: bool,

    system: SystemProperties,

    page_url: Option<String>,

    /// The current instance ID. Used to generate default `instanceN` names.
    instance_counter: i32,

    /// Time remaining until the next timer will fire.
    time_til_next_timer: Option<f64>,

    /// The instant at which the SWF was launched.
    start_time: Instant,
    playback: crate::playback::PlaybackClock,
    host_playback: crate::playback::HostPlayback,

    /// The maximum amount of time that can be called before a `Error::ExecutionTimeout`
    /// is raised. This defaults to 15 seconds but can be changed.
    max_execution_duration: Duration,

    /// Self-reference to ourselves.
    ///
    /// This is a weak reference that is upgraded and handed out in various
    /// contexts to other parts of the player. It can be used to ensure the
    /// player lives across `await` calls in async code.
    self_reference: Weak<Mutex<Self>>,

    /// The current frame of the main timeline, if available.
    /// The first frame is frame 1.
    current_frame: Option<u16>,

    /// How Ruffle should load movies.
    load_behavior: LoadBehavior,

    /// The root SWF URL provided to ActionScript. If None,
    /// the actual loaded url will be used
    spoofed_url: Option<String>,

    /// Any compatibility rules to apply for this movie.
    resources: Resources,

    /// Sends notifications back from the core player to the frontend.
    notification_sender: Option<Sender<PlayerNotification>>,

    /// Debug UI windows
    #[cfg(feature = "egui")]
    debug_ui: Rc<RefCell<crate::debug_ui::DebugUi>>,
}

impl Player {
    // This method will panic if called inside an `enter_arena_mut` call.
    fn enter_arena<F, T>(&self, f: F) -> T
    where
        F: for<'gc> FnOnce(&'gc Mutation<'gc>, &'gc GcRootData<'gc>, &'gc Self) -> T,
    {
        let scope = self.gc_memory.scope();
        let borrow = self.gc_arena.try_borrow().ok();
        let result = borrow.and_then(|arena| {
            arena.mutate(|mc, root| {
                let root = root.data.try_borrow().ok()?;

                // SAFETY: The 'gc lifetime is generative, and can be soundly conflated with
                // the lifetime of shorter borrows, as `&'gc T`s aren't `Collect` and cannot
                // outlive the closure.
                Some(unsafe {
                    let root = &*(root.deref() as *const _);
                    let this = &*(self as *const _);
                    scope.enter(|| f(mc, root, this))
                })
            })
        });
        result.expect("arena already mutably borrowed")
    }

    // This method will panic if called inside another `enter_arena_mut` call.
    fn enter_arena_mut<F, T>(&mut self, f: F) -> T
    where
        F: for<'gc> FnOnce(&'gc Mutation<'gc>, &'gc mut GcRootData<'gc>, &'gc mut Self) -> T,
    {
        // To allow passing a `&mut Self` to the user-provided function, we avoid borrowing directly from self.
        let scope = self.gc_memory.scope().clone();
        let arena = Rc::clone(&self.gc_arena);

        // Do not borrow the arena mutably, to keep it accessible while inside a panic handler.
        let borrow = arena.try_borrow().ok();

        let result = borrow.and_then(|arena| {
            arena.mutate(|mc, root| {
                let mut root = root.data.try_borrow_mut(mc).ok()?;

                // SAFETY: The 'gc lifetime is generative, and can be soundly conflated with
                // the lifetime of shorter borrows, as `&'gc T`s aren't `Collect` and cannot
                // outlive the closure.
                Some(unsafe {
                    let root = &mut *(root.deref_mut() as *mut _);
                    let this = &mut *(self as *mut _);
                    scope.enter(|| f(mc, root, this))
                })
            })
        });
        self.gc_memory
            .resize(arena.borrow().metrics().total_gc_bytes() as u64);
        result.expect("arena already borrowed")
    }

    /// Fetch the root movie.
    ///
    /// A new request replaces the previous root load.
    ///
    /// `parameters` are *extra* parameters to set on the LoaderInfo -
    /// parameters from `movie_url` query parameters will be automatically added.
    pub fn fetch_root_movie(
        &mut self,
        movie_url: String,
        parameters: Vec<(String, String)>,
        on_metadata: Box<dyn FnOnce(&swf::HeaderExt)>,
    ) {
        self.mutate_with_update_context(|context| {
            let future = crate::loader::load_root_movie(
                context,
                Request::get(movie_url),
                parameters,
                on_metadata,
            );
            context.spawn_future(future);
        });
    }

    /// Get rough estimate of the max # of times we can update the frame.
    ///
    /// In some cases, we might want to update several times in a row.
    /// For example, if the game runs at 60FPS, but the host runs at 30FPS
    /// Or if for some reason the we miss a couple of frames.
    /// However, if the code is simply slow, this is the opposite of what we want;
    /// If run_frame() consistently takes say 100ms, we don't want `tick` to try to "catch up",
    /// as this will only make it worse.
    ///
    /// This rough heuristic manages this job; for example if average run_frame()
    /// takes more than 1/3 of frame_time, we shouldn't run it more than twice in a row.
    /// This logic is far from perfect, as it doesn't take into account
    /// that things like rendering also take time. But for now it's good enough.
    fn max_frames_per_tick(&self) -> u32 {
        const MAX_FRAMES_PER_TICK: u32 = 5;

        if self.recent_run_frame_timings.is_empty() {
            5
        } else {
            let frame_time = self.frame_time(1000.0);
            let average_run_frame_time = self.recent_run_frame_timings.iter().sum::<f64>()
                / self.recent_run_frame_timings.len() as f64;
            ((frame_time / average_run_frame_time) as u32).clamp(1, MAX_FRAMES_PER_TICK)
        }
    }

    fn add_frame_timing(&mut self, elapsed: f64) {
        self.recent_run_frame_timings.push_back(elapsed);
        if self.recent_run_frame_timings.len() >= 10 {
            self.recent_run_frame_timings.pop_front();
        }
    }

    fn frame_time(&self, time_unit: f64) -> f64 {
        let frame_rate = self.frame_rate;
        if frame_rate == 0.0 || frame_rate.is_nan() {
            0.0
        } else {
            time_unit / frame_rate
        }
    }

    /// Returns the duration of a single frame.
    fn frame_duration(&self) -> FloatDuration {
        FloatDuration::from_millis(self.frame_time(1000.0))
    }

    /// Install this session's eligibility policy. A newly restricted player immediately
    /// resumes ordinary wall-clock playback without advancing its sample clock.
    pub fn set_playback_policy(
        &mut self,
        policy: std::rc::Rc<dyn crate::playback::PlaybackPolicy>,
    ) {
        self.host_playback.install(policy);
        if !self.host_playback.allows_acceleration() {
            self.set_playback_rate(crate::playback::PlaybackRate::Normal);
        }
    }

    pub fn set_realtime_avm2_classes(&mut self, classes: &'static [(&'static str, &'static str)]) {
        self.host_playback.wall_classes = classes;
    }

    pub fn has_mixed_protocol_timer(&mut self) -> bool {
        !self.host_playback.wall_classes.is_empty()
            && self.mutate_with_update_context(|ctx| ctx.timers.has_mixed())
    }

    pub fn has_active_streams(&mut self) -> bool {
        self.mutate_with_update_context(|ctx| ctx.stream_manager.is_active())
    }

    pub fn playback_rate(&self) -> crate::playback::PlaybackRate {
        self.playback.rate
    }

    pub fn playback_time_ms(&self) -> f64 {
        self.playback.read(self.start_time)
    }

    /// Selects a host-driven simulation clock for this player. Scripts observe
    /// this elapsed time until the frontend sets the next sample, including
    /// while executing an action. Timeline advancement still uses `tick`.
    pub fn set_sample_time(&mut self, elapsed: Duration) {
        self.playback.sample_time = Some(elapsed);
        self.enter_arena_mut(|_, root, _| root.timers.set_sample_time(elapsed));
    }

    /// Shorten a host sample interval to the next authored frame or live timer.
    /// Returns the supplied interval for players using the realtime clock.
    pub fn next_sample_step(&self, remaining: Duration) -> Duration {
        let Some(now) = self.playback.sample_time else {
            return remaining;
        };
        if !self.is_playing() {
            return remaining;
        }
        let mut step = remaining;
        let frame = self.frame_duration();
        if frame > FloatDuration::ZERO {
            step = step.min((frame - self.frame_accumulator).to_std());
        }
        if let Some(deadline) = self.enter_arena(|_, root, _| root.timers.next_sample_deadline()) {
            step = step.min(deadline.saturating_sub(now));
        }
        // A deadline can already be due, or round to zero at nanosecond precision.
        step.max(Duration::from_nanos(1)).min(remaining)
    }

    pub fn set_playback_rate(&mut self, rate: crate::playback::PlaybackRate) {
        if rate != crate::playback::PlaybackRate::Normal
            && (!self.host_playback.allows_acceleration() || self.has_mixed_protocol_timer())
        {
            return;
        }
        if self.playback.rate == rate {
            return;
        }
        if self.playback.elapsed.is_none() {
            self.playback.elapsed = Some(self.playback_time_ms());
        }
        self.playback.credit = 0.0;
        self.playback.wall_frame_credit = 0.0;
        self.playback.wall_frame_due = false;
        self.playback.rate = rate;
        self.frame_budget = None;
        self.audio
            .set_simulated_output(rate != crate::playback::PlaybackRate::Normal);
    }

    pub fn render_failure(&self) -> Option<ruffle_render::error::RenderFailure> {
        self.renderer.health().failure()
    }

    fn check_render_health(&mut self) -> Result<(), ruffle_render::error::RenderFailure> {
        if let Err(error) = self.renderer.health().check() {
            self.renderer.discard_frame();
            self.set_is_playing(false);
            self.needs_render = false;
            return Err(error);
        }
        Ok(())
    }

    pub fn tick(&mut self, dt: FloatDuration) -> Result<(), ruffle_render::error::RenderFailure> {
        self.tick_with_deadline(
            dt,
            Instant::now() + self.frame_duration().to_std().min(Duration::from_secs(1)),
        )
    }

    /// One host wake can service several subsystems. Only cooperative work observes
    /// this deadline; a timeline action always runs through its synchronous effects.
    pub fn tick_with_deadline(
        &mut self,
        dt: FloatDuration,
        deadline: Instant,
    ) -> Result<(), ruffle_render::error::RenderFailure> {
        self.frame_budget = None;
        self.drive_tick(dt, deadline)
    }

    pub fn logical_frame_debt(&self) -> Duration {
        Duration::from_secs_f64((self.frame_accumulator.as_millis() / 1000.0).max(0.0))
    }

    /// Earliest completed timeline frame since the last observation.
    pub fn take_logic_start(&mut self) -> Option<Instant> {
        self.first_logic_start.take()
    }

    /// Input callbacks and owner-local futures can call update before the timeline tick.
    pub fn set_frame_budget(&mut self, budget: FrameBudget) {
        self.frame_budget = (self.playback.sample_time.is_none()
            && self.playback.rate == crate::playback::PlaybackRate::Normal)
            .then_some(budget);
    }

    pub fn tick_with_budget(
        &mut self,
        dt: FloatDuration,
        budget: FrameBudget,
    ) -> Result<(), ruffle_render::error::RenderFailure> {
        let deadline = budget.work_deadline();
        self.set_frame_budget(budget);
        // A busy movie can spend the entire work window in ActionScript. Give
        // existing debt access to the same period's quota before that happens.
        if !self.full_gc_requested
            && self.frame_budget.as_ref().is_some_and(|clock| {
                clock.usage(Work::Gc).units == 0
                    && (self.pressure_gc_pending
                        || Instant::now() < clock.work_deadline()
                        || (self.sweep_feedback && {
                            let arena = self.gc_arena.borrow();
                            arena.collection_phase() == gc_arena::arena::CollectionPhase::Sweeping
                                && !sweep_minimum(arena.metrics().last_completed_cycle()).is_zero()
                        }))
            })
            && (self.pressure_gc_pending
                || self.unload_gc.is_some()
                || self.gc_arena.borrow().metrics().allocation_debt() > GC_BACKLOG_UNITS)
        {
            self.collect_garbage();
        }
        self.drive_tick(dt, deadline)
    }

    fn drive_tick(
        &mut self,
        dt: FloatDuration,
        deadline: Instant,
    ) -> Result<(), ruffle_render::error::RenderFailure> {
        self.check_render_health()?;
        self.tick_deadline = (self.playback.sample_time.is_none()
            && self.playback.rate == crate::playback::PlaybackRate::Normal)
            .then_some(deadline);
        self.gc_serviced_this_tick = false;
        self.tick_inner(dt);
        self.tick_deadline = None;
        self.check_render_health()
    }

    fn tick_inner(&mut self, dt: FloatDuration) {
        let _logic = ruffle_render::profile::time(ruffle_render::profile::Phase::Logic);
        if !self.is_playing() {
            return;
        }
        if self.playback.rate == crate::playback::PlaybackRate::Normal {
            let game_dt = if self.playback.elapsed.is_some() && dt.as_millis() > 1000.0 {
                FloatDuration::ZERO
            } else {
                dt
            };
            if let Some(time) = &mut self.playback.elapsed {
                *time += game_dt.as_millis().max(0.0);
            }
            self.tick_step(game_dt, Some(dt));
            self.refresh_wall_deadline();
            return;
        }
        {
            let _socket = ruffle_render::profile::time(ruffle_render::profile::Phase::Socket);
            self.update_sockets();
        }
        {
            let _net_connection =
                ruffle_render::profile::time(ruffle_render::profile::Phase::NetConnection);
            self.update_net_connections();
        }
        {
            let _wall_timers =
                ruffle_render::profile::time(ruffle_render::profile::Phase::WallTimers);
            self.mutate_with_update_context(|ctx| Timers::update_wall_timers(ctx, dt));
        }
        let frame_ms = self.frame_duration().as_millis().max(1.0);
        self.playback.wall_frame_credit += dt.as_millis();
        if self.playback.wall_frame_credit >= frame_ms {
            self.playback.wall_frame_due = true;
            self.playback.wall_frame_credit %= frame_ms;
        }
        let begin = Instant::now();
        let real = dt.as_millis().max(0.0);
        let rate = self.playback.rate as u8 as f64;
        self.playback.credit = if real > 1000.0 {
            0.0
        } else {
            (self.playback.credit + real * rate).min(100.0 * rate)
        };
        // Only the last simulated scene needs host mouse hit testing. Give slower real
        // scenes a share of one display interval while retaining a bounded input latency.
        self.playback.batching_input = true;
        let budget = Duration::from_secs_f64((real * 0.8).clamp(8., 32.) / 1000.);
        for _ in 0..16 {
            if self.playback.credit < 0.001 || !self.is_playing() {
                break;
            }
            let step = self
                .playback
                .credit
                .min(self.frame_duration().as_millis().clamp(1.0, 32.0));
            self.playback.credit -= step;
            *self.playback.elapsed.as_mut().expect("accelerated clock") += step;
            self.audio.advance_simulated_output(step);
            self.tick_step(FloatDuration::from_millis(step), None);
            if !self.host_playback.allows_acceleration() || self.has_mixed_protocol_timer() {
                self.set_playback_rate(crate::playback::PlaybackRate::Normal);
                break;
            }
            if begin.elapsed() >= budget {
                break;
            }
        }
        self.playback.batching_input = false;
        self.refresh_wall_deadline();
        {
            let _streams = ruffle_render::profile::time(ruffle_render::profile::Phase::Streams);
            self.update(|context| StreamManager::tick(context, dt));
        }
        {
            let _audio_tick =
                ruffle_render::profile::time(ruffle_render::profile::Phase::AudioTick);
            self.audio.tick();
        }
    }

    fn refresh_wall_deadline(&mut self) {
        if !self.host_playback.wall_classes.is_empty() {
            self.playback.wall_deadline =
                self.mutate_with_update_context(|ctx| ctx.timers.wall_deadline());
        }
    }

    fn tick_step(&mut self, dt: FloatDuration, wall_dt: Option<FloatDuration>) {
        if !self.is_playing() {
            return;
        }

        self.frame_accumulator += dt;
        let frame_duration = self.frame_duration();

        let sampled = self.playback.sample_time.is_some();
        // The host clock rounds each deadline to the nearest nanosecond. Keep
        // the fractional debt when subtracting the actual authored duration.
        let tolerance = if sampled {
            FloatDuration::from_millis(0.5e-6)
        } else {
            FloatDuration::ZERO
        };
        let max_frames_per_tick = if sampled {
            if frame_duration > FloatDuration::ZERO {
                u32::MAX
            } else {
                0
            }
        } else if self.tick_deadline.is_some() {
            self.max_frames_per_tick().min(2)
        } else {
            self.max_frames_per_tick()
        };
        let mut frame = 0;

        while frame < max_frames_per_tick && self.frame_accumulator + tolerance >= frame_duration {
            let timer = Instant::now();
            if frame != 0
                && self.tick_deadline.is_some_and(|end| {
                    let estimate_ms = self
                        .recent_run_frame_timings
                        .back()
                        .copied()
                        .unwrap_or_default();
                    timer >= end
                        || (self.frame_budget.is_some()
                            && end.duration_since(timer).as_secs_f64() * 1_000.0 < estimate_ms)
                })
            {
                break;
            }
            self.run_frame();
            self.playback.wall_frame_due = false;
            let elapsed = timer.elapsed().as_secs_f64() * 1_000.0;

            self.add_frame_timing(elapsed);

            self.frame_accumulator -= frame_duration;
            frame += 1;
            // The script probably tried implementing an FPS limiter with a busy loop.
            // We fooled the busy loop by pretending that more time has passed that actually did.
            // Then we need to actually pass this time, by decreasing frame_accumulator
            // to delay the future frame.
            if self.time_offset > 0 {
                self.frame_accumulator -= FloatDuration::from_millis(self.time_offset as f64);
            }

            // If we are stepping a single frame, immediately suspend ourselves.
            if self.run_state == RunState::Stepping {
                self.set_run_state(RunState::Suspended);
                break;
            }
        }

        ruffle_render::profile::work(|w| w.catch_up_frames += u64::from(frame.saturating_sub(1)));

        // Now that we're done running code,
        // we can stop pretending that more time passed than actually did.
        // Note: update_timers(dt) doesn't need to see this either.
        // Timers will run at correct times and see correct time.
        // Also note that in Flash, a blocking busy loop would delay setTimeout
        // and cancel some setInterval callbacks, but here busy loops don't block
        // so timer callbacks won't get cancelled/delayed.
        self.time_offset = 0;

        // Sanity: If we had too many frames to tick, just reset the accumulator
        // to prevent running at turbo speed.
        if self.tick_deadline.is_none() && self.frame_accumulator >= frame_duration {
            ruffle_render::profile::work(|w| {
                w.discarded_frame_debt_us += (self.frame_accumulator.as_millis() * 1000.0) as u64
            });
            self.frame_accumulator = FloatDuration::ZERO;
        }

        // Adjust playback speed for next frame to stay in sync with timeline audio tracks ("stream" sounds).
        if wall_dt.is_some() && !sampled {
            let cur_frame_offset = self.frame_accumulator.as_millis();
            let audio_skew = {
                let _audio_skew =
                    ruffle_render::profile::time(ruffle_render::profile::Phase::AudioSkew);
                self.mutate_with_update_context(|context| {
                    context
                        .audio_manager
                        .audio_skew_time(context.audio, cur_frame_offset)
                })
            };
            self.frame_accumulator += FloatDuration::from_secs(audio_skew);
        }

        if let Some(wall_dt) = wall_dt {
            {
                let _socket = ruffle_render::profile::time(ruffle_render::profile::Phase::Socket);
                self.update_sockets();
            }
            {
                let _net_connection =
                    ruffle_render::profile::time(ruffle_render::profile::Phase::NetConnection);
                self.update_net_connections();
            }
            if !self.host_playback.wall_classes.is_empty() {
                let _wall_timers =
                    ruffle_render::profile::time(ruffle_render::profile::Phase::WallTimers);
                self.mutate_with_update_context(|ctx| Timers::update_wall_timers(ctx, wall_dt));
            }
        }
        {
            let _timers = ruffle_render::profile::time(ruffle_render::profile::Phase::Timers);
            self.update_timers(dt);
        }
        if let Some(wall_dt) = wall_dt {
            {
                let _streams = ruffle_render::profile::time(ruffle_render::profile::Phase::Streams);
                self.update(|context| {
                    StreamManager::tick(context, wall_dt);
                });
            }
            {
                let _audio_tick =
                    ruffle_render::profile::time(ruffle_render::profile::Phase::AudioTick);
                self.audio.tick();
            }
        }
    }

    pub fn time_til_next_timer(&self) -> Option<f64> {
        self.time_til_next_timer
    }

    /// Returns the approximate duration of time until the next frame is due to run.
    /// This is only an approximation to be used for sleep durations.
    pub fn time_til_next_frame(&self) -> Duration {
        let frame_duration = self.frame_duration();
        let mut time_til_next = if self.frame_accumulator.as_millis() <= 0.0 {
            frame_duration
        } else if self.frame_accumulator >= frame_duration {
            FloatDuration::ZERO
        } else {
            frame_duration - self.frame_accumulator
        };

        if let Some(time_til_next_timer) = self.time_til_next_timer {
            time_til_next = time_til_next.min(FloatDuration::from_millis(time_til_next_timer));
        }

        let game = time_til_next
            .max(FloatDuration::ZERO)
            .to_std()
            .div_f64(self.playback.rate as u8 as f64);
        self.playback.wall_deadline.map_or(game, |ms| {
            game.min(Duration::from_secs_f64(ms.max(0.) / 1000.))
        })
    }

    pub fn is_playing(&self) -> bool {
        if self.renderer.health().check().is_err() {
            return false;
        }
        match self.run_state {
            RunState::Playing | RunState::Stepping => true,
            RunState::Suspended => false,
        }
    }

    pub fn mouse_in_stage(&self) -> bool {
        self.mouse_in_stage
    }

    pub fn set_mouse_in_stage(&mut self, is_in: bool) {
        self.mouse_in_stage = is_in;
    }

    pub fn mouse_cursor(&self) -> MouseCursor {
        self.mouse_cursor
    }

    /// Returns the master volume of the player. 1.0 is 100% volume.
    ///
    /// The volume is linear and not adapted for logarithmic hearing.
    pub fn volume(&self) -> f32 {
        self.audio.volume()
    }

    /// Sets the master volume of the player. 1.0 is 100% volume.
    ///
    /// The volume should be linear and not adapted for logarithmic hearing.
    pub fn set_volume(&mut self, volume: f32) {
        self.audio.set_volume(volume)
    }

    pub fn prepare_context_menu(&mut self) -> Vec<ContextMenuItem> {
        self.mutate_with_update_context(|context| {
            if !context.stage.show_menu() {
                return vec![];
            }

            let display_obj = Player::get_context_menu_display_object(context);

            let menu = if let Some(obj) = display_obj.and_then(|obj| obj.object1()) {
                let mut activation =
                    Activation::from_stub(context, ActivationIdentifier::root("[ContextMenu]"));
                let menu_object = if let Ok(Value::Object(menu)) =
                    obj.get(istr!("menu"), &mut activation)
                {
                    if let Ok(Value::Object(on_select)) =
                        menu.get(istr!("onSelect"), &mut activation)
                    {
                        Self::run_context_menu_custom_callback(menu, on_select, activation.context);
                    }
                    Some(menu)
                } else {
                    None
                };

                crate::avm1::make_context_menu_state(menu_object, display_obj, &mut activation)
            } else if let Some(hit_obj) = display_obj.and_then(|obj| obj.object2()) {
                let mut activation = Avm2Activation::from_nothing(context);

                let menu_object = display_obj
                    .expect("Root is confirmed to exist here")
                    .as_interactive()
                    .map(|iobj| iobj.context_menu())
                    .and_then(|v| v.as_object());

                if let Some(menu_object) = menu_object {
                    // TODO: contextMenuOwner and mouseTarget might not be the same
                    let context_menu_event_cls = activation.avm2().classes().contextmenuevent;
                    let menu_select_string = istr!("menuSelect");
                    let menu_evt = Avm2EventObject::from_class_and_args(
                        &mut activation,
                        context_menu_event_cls,
                        &[
                            menu_select_string.into(),
                            false.into(),
                            false.into(),
                            hit_obj.into(),
                            hit_obj.into(),
                        ],
                    );

                    Avm2::dispatch_event(activation.context, menu_evt, menu_object);
                }

                crate::avm2::make_context_menu_state(menu_object, display_obj, &mut activation)
            } else {
                // no AVM1 or AVM2 object - so just prepare the builtin items
                let mut menu = ContextMenuState::new();
                let builtin_items = BuiltInItemFlags::for_stage(context.stage);
                menu.build_builtin_items(builtin_items, context);
                menu
            };

            let ret = menu.info().clone();
            *context.current_context_menu = Some(menu);
            ret
        })
    }

    pub fn clear_custom_menu_items(&mut self) {
        self.enter_arena_mut(|_, gc_root, _| {
            gc_root.current_context_menu = None;
        });
    }

    pub fn run_context_menu_callback(&mut self, index: usize) {
        self.mutate_with_update_context(|context| {
            let menu = &context.current_context_menu;
            if let Some(menu) = menu {
                match menu.callback(index) {
                    ContextMenuCallback::Avm1 { item, callback } => {
                        Self::run_context_menu_custom_callback(*item, *callback, context)
                    }
                    ContextMenuCallback::Play => Self::toggle_play_root_movie(context),
                    ContextMenuCallback::Forward => Self::forward_root_movie(context),
                    ContextMenuCallback::Back => Self::back_root_movie(context),
                    ContextMenuCallback::Rewind => Self::rewind_root_movie(context),
                    ContextMenuCallback::Avm2 { item } => {
                        if let Some(display_obj) = menu.get_display_object() {
                            let menu_item = *item;
                            let mut activation = Avm2Activation::from_nothing(context);

                            let menu_obj = display_obj
                                .as_interactive()
                                .map(|iobj| iobj.context_menu())
                                .and_then(|v| v.as_object());

                            if menu_obj.is_some() {
                                // TODO: contextMenuOwner and mouseTarget might not be the same (see above comment)
                                let context_menu_event_cls =
                                    activation.avm2().classes().contextmenuevent;
                                let menu_item_select_string = istr!("menuItemSelect");
                                let menu_evt = Avm2EventObject::from_class_and_args(
                                    &mut activation,
                                    context_menu_event_cls,
                                    &[
                                        menu_item_select_string.into(),
                                        false.into(),
                                        false.into(),
                                        display_obj.object2_or_null(),
                                        display_obj.object2_or_null(),
                                    ],
                                );

                                Avm2::dispatch_event(context, menu_evt, menu_item);
                            }
                        }
                    }
                    ContextMenuCallback::QualityLow => {
                        context.stage.set_quality(context, StageQuality::Low)
                    }
                    ContextMenuCallback::QualityMedium => {
                        context.stage.set_quality(context, StageQuality::Medium)
                    }
                    ContextMenuCallback::QualityHigh => {
                        context.stage.set_quality(context, StageQuality::High)
                    }
                    ContextMenuCallback::TextControl { code, text } => {
                        text.text_control_input(*code, context)
                    }
                    _ => {}
                }
                Self::run_actions(context);
            }
        });
    }

    fn run_context_menu_custom_callback<'gc>(
        item: Object<'gc>,
        callback: Object<'gc>,
        context: &mut UpdateContext<'gc>,
    ) {
        if let Some(menu_state) = context.current_context_menu
            && let Some(display_object) = menu_state.get_display_object()
        {
            let mut activation = Activation::from_nothing(
                context,
                ActivationIdentifier::root("[Context Menu Callback]"),
                display_object,
            );

            let params = [display_object.object1_or_undef(), Value::Object(item)];

            let _ = callback.call(
                "[Context Menu Callback]",
                &mut activation,
                Value::Undefined,
                &params,
            );
        }
    }

    ///Returns the first display object that the mouse is hovering over that has a custom context menu. Returns root if none is found.
    fn get_context_menu_display_object<'gc>(
        context: &mut UpdateContext<'gc>,
    ) -> Option<DisplayObject<'gc>> {
        let mut picked_obj =
            run_mouse_pick(context, false).map(|picked_obj| picked_obj.as_displayobject());

        while let Some(display_obj) = picked_obj {
            if let Some(obj) = display_obj.object1() {
                let mut activation =
                    Activation::from_stub(context, ActivationIdentifier::root("[ContextMenu]"));

                if let Ok(Value::Object(_)) = obj.get(istr!("menu"), &mut activation) {
                    return Some(display_obj);
                }
            }

            picked_obj = display_obj.parent();
        }

        context.stage.root_clip()
    }

    pub fn is_fullscreen(&mut self) -> bool {
        self.mutate_with_update_context(|context| {
            context.stage.display_state() != StageDisplayState::Normal
        })
    }

    pub fn set_fullscreen(&mut self, is_fullscreen: bool) {
        self.mutate_with_update_context(|context| {
            let display_state = if is_fullscreen {
                StageDisplayState::FullScreen
            } else {
                StageDisplayState::Normal
            };
            context.stage.set_display_state(context, display_state);
        });
    }

    fn toggle_play_root_movie(context: &mut UpdateContext<'_>) {
        if let Some(mc) = context
            .stage
            .root_clip()
            .and_then(|root| root.as_movie_clip())
        {
            if mc.playing() {
                mc.stop(context);
            } else {
                mc.play();
            }
        }
    }
    fn rewind_root_movie(context: &mut UpdateContext<'_>) {
        if let Some(mc) = context
            .stage
            .root_clip()
            .and_then(|root| root.as_movie_clip())
        {
            let goto_info = GotoInfo {
                frame: 1,
                stop_or_play: StopOrPlay::Stop,
            };

            mc.goto_frame(context, goto_info);
        }
    }
    fn forward_root_movie(context: &mut UpdateContext<'_>) {
        if let Some(mc) = context
            .stage
            .root_clip()
            .and_then(|root| root.as_movie_clip())
        {
            mc.next_frame(context);
        }
    }
    fn back_root_movie(context: &mut UpdateContext<'_>) {
        if let Some(mc) = context
            .stage
            .root_clip()
            .and_then(|root| root.as_movie_clip())
        {
            mc.prev_frame(context);
        }
    }

    fn set_run_state(&mut self, state: RunState) {
        if state == RunState::Suspended {
            self.pressure_collection = None;
            self.pressure_gc_pending = false;
        }
        if state == RunState::Suspended && self.is_playing() {
            self.playback.elapsed = Some(self.playback_time_ms());
            self.playback.credit = 0.;
            self.playback.wall_frame_credit = 0.;
            self.playback.wall_frame_due = false;
        }
        let play_audio = match state {
            RunState::Playing => true,
            RunState::Suspended => false,
            // Do not run audio when stepping frame-by-frame,
            // to avoid unpleasant short bursts of sound.
            RunState::Stepping => false,
        };

        if play_audio {
            self.audio.play();
        } else {
            self.audio.pause();
        }

        self.run_state = state;
    }

    pub fn set_is_playing(&mut self, v: bool) {
        self.set_run_state(if v {
            RunState::Playing
        } else {
            RunState::Suspended
        });
    }

    pub fn suspend_after_next_frame(&mut self) {
        self.set_run_state(RunState::Stepping);
    }

    pub fn memory_scope(&self) -> &ruffle_memory::MemoryScope {
        self.gc_memory.scope()
    }

    /// Cumulative uncompressed sizes for detached AVM2 loader contents.
    /// An activity counter, not an estimate of currently live memory.
    pub fn unloaded_movie_bytes(&self) -> u64 {
        self.gc_arena
            .borrow()
            .mutate(|_, root| root.data.borrow().load_manager.unloaded_movie_bytes)
    }

    /// A collection already in progress can have marked objects before unload.
    /// Natural GC during the grace period counts toward this checkpoint.
    pub fn unload_gc_target(&self) -> u64 {
        let arena = self.gc_arena.borrow();
        let active = arena.collection_phase() != gc_arena::arena::CollectionPhase::Sleeping;
        arena
            .metrics()
            .last_completed_cycle()
            .number
            .saturating_add(1 + u64::from(active))
    }

    pub fn unload_gc_complete(&self, target: u64) -> bool {
        self.gc_arena
            .borrow()
            .metrics()
            .last_completed_cycle()
            .number
            >= target
    }

    pub fn request_unload_gc(&mut self, target: u64) {
        if !self.unload_gc_complete(target) {
            self.unload_gc = Some(
                target
                    .min(self.unload_gc_target())
                    .max(self.unload_gc.unwrap_or(0)),
            );
        }
    }

    pub fn snapshot_cache_state(&self) -> (usize, u64, usize) {
        self.snapshots.trim_state()
    }

    pub fn trim_snapshot_record(&mut self, through: u64) -> usize {
        self.snapshots.trim_one(through)
    }

    pub fn memory_snapshot(&self) -> ruffle_memory::MemorySnapshot {
        self.memory_scope().manager().snapshot()
    }

    pub fn set_mouse_pick_mask_cache(&mut self, enabled: bool) {
        self.cache_mouse_pick_masks = enabled;
    }

    pub fn set_pick_transform_cache(&mut self, enabled: bool) {
        self.cache_pick_transforms = enabled;
    }

    pub fn skip_redundant_place_notifications(&self) -> bool {
        self.skip_redundant_place_notifications
    }

    pub fn set_sweep_feedback(&mut self, enabled: bool) {
        self.sweep_feedback = enabled;
    }

    pub fn set_sweep_wakeup(&mut self, enabled: bool) {
        self.gc_arena.borrow().metrics().set_sweep_wakeup(enabled);
    }

    pub fn gc_object_count(&self) -> usize {
        self.gc_arena.borrow().metrics().total_gc_count()
    }

    /// A constant-time sample for native memory diagnostics. Objects allocated
    /// since the last sweep are reported separately from its end-of-cycle state.
    pub fn gc_pacing_observation(&self) -> serde_json::Value {
        let arena = self.gc_arena.borrow();
        let metrics = arena.metrics();
        let last = metrics.last_completed_cycle();
        let (retired_method_tables, trimmed_orphan_slots) = arena.mutate(|_, root| {
            let data = root.data.borrow();
            (
                data.avm2.pic_budget.retired_tables(),
                data.orphan_manager.trimmed_slots(),
            )
        });
        let unload_and_stop = crate::stub::Stub::Avm2Method {
            class: "flash.display.Loader".into(),
            method: "unloadAndStop".into(),
            specifics: None,
        };
        serde_json::json!({
            "retiredBitmapObserversProcessTotal": crate::bitmap::bitmap_data::retired_display_observers(),
            "retiredMethodTables": retired_method_tables,
            "trimmedOrphanSlots": trimmed_orphan_slots,
            "unloadAndStopObserved": self.stub_tracker.contains(&unload_and_stop),
            "phase": gc_phase_name(arena.collection_phase()),
            "debt": metrics.allocation_debt(),
            "objects": metrics.total_gc_count(),
            "heapBytes": metrics.total_gc_bytes(),
            "feedbackGrants": self.feedback_grants,
            "idleSweepVisits": self.idle_sweep_visits,
            "idleSweepUs": self.idle_sweep_time.as_micros() as u64,
            "idleSweepFreed": self.idle_sweep_freed,
            "completed": {
                "number": last.number, "objects": last.objects, "bytes": last.bytes,
                "allocated": last.allocated, "freed": last.freed, "remembered": last.remembered,
                "allocatedDuringSweep": last.objects.saturating_sub(last.remembered),
                "allocatedDuringSweepBytes": last.allocated_during_sweep_bytes,
                "rememberedBytes": last.bytes - last.allocated_during_sweep_bytes,
                "sweepWakeupAdjusted": last.sweep_wakeup_adjusted,
            },
        })
    }

    /// The host calls this only at a mutator safe point before its existing wait.
    pub fn pay_idle_sweep(&mut self, budget: &FrameBudget, wake: Instant) {
        self.advance_idle_sweep(budget, wake, IdleSweep::PayDebt);
    }

    /// Spend an admitted idle slice on the sweep already in progress.
    /// Synchronous checkpoints and pressure cycles retain their normal ownership.
    pub fn advance_idle_sweep(&mut self, budget: &FrameBudget, wake: Instant, mode: IdleSweep) {
        if self.full_gc_requested || self.pressure_gc_pending {
            return;
        }
        let mut arena = self.gc_arena.borrow_mut();
        if arena.collection_phase() != gc_arena::arena::CollectionPhase::Sweeping {
            return;
        }
        let debt = arena.metrics().allocation_debt();
        if mode == IdleSweep::PayDebt && debt <= GC_BACKLOG_UNITS {
            return;
        }
        let start = Instant::now();
        let Some(grant) = budget.idle_sweep(start, wake) else {
            return;
        };
        let count = arena.metrics().total_gc_count();
        let deadline = grant.deadline();
        let _phase = ruffle_render::profile::time(ruffle_render::profile::Phase::Gc);
        let expired = || Instant::now() >= deadline;
        let advanced = match mode {
            IdleSweep::PayDebt => arena.pay_sweep_debt_until(expired),
            IdleSweep::FinishCycle => arena.sweep_until(expired),
        };
        if !advanced {
            return;
        }
        let end = Instant::now();
        grant.finish(end);
        let remaining = arena.metrics().total_gc_count();
        self.idle_sweep_visits += 1;
        self.idle_sweep_time += end - start;
        self.idle_sweep_freed += count.saturating_sub(remaining) as u64;
        self.gc_memory
            .resize(arena.metrics().total_gc_bytes() as u64);
        if ruffle_render::profile::enabled() {
            ruffle_render::profile::record_gc(ruffle_render::profile::GcSample {
                nanos: (end - start).as_nanos() as u64,
                phase_before: "sweeping",
                phase_after: gc_phase_name(arena.collection_phase()),
                objects_before: count,
                objects_after: remaining,
                debt_before: debt,
                debt_after: arena.metrics().allocation_debt(),
            });
        }
    }

    /// Request collection at the next ordinary post-update safe point.
    pub fn request_full_gc(&mut self) {
        self.full_gc_requested = true;
    }

    pub fn needs_render(&self) -> bool {
        self.needs_render
    }

    pub fn background_color(&mut self) -> Option<Color> {
        self.mutate_with_update_context(|context| context.stage.background_color())
    }

    pub fn set_background_color(&mut self, color: Option<Color>) {
        self.mutate_with_update_context(|context| context.stage.set_background_color(color))
    }

    pub fn letterbox(&mut self) -> Letterbox {
        self.mutate_with_update_context(|context| context.stage.letterbox())
    }

    pub fn set_letterbox(&mut self, letterbox: Letterbox) {
        self.mutate_with_update_context(|context| context.stage.set_letterbox(letterbox))
    }

    pub fn movie_width(&mut self) -> u32 {
        self.mutate_with_update_context(|context| context.stage.movie_size().0)
    }

    pub fn movie_height(&mut self) -> u32 {
        self.mutate_with_update_context(|context| context.stage.movie_size().1)
    }

    pub fn viewport_dimensions(&mut self) -> ViewportDimensions {
        self.mutate_with_update_context(|context| context.renderer.viewport_dimensions())
    }

    /// Project the stage-space rectangle from an IME notification into physical
    /// viewport pixels using the movie's current scale mode and alignment.
    pub fn ime_area_in_viewport(&self, area: &ImeCursorArea) -> ImeCursorArea {
        let bounds = Rectangle {
            x_min: Twips::from_pixels(area.x),
            y_min: Twips::from_pixels(area.y),
            x_max: Twips::from_pixels(area.x + area.width),
            y_max: Twips::from_pixels(area.y + area.height),
        };
        let bounds = self.enter_arena(|_, root, _| root.stage.view_matrix() * bounds);
        ImeCursorArea {
            x: bounds.x_min.to_pixels(),
            y: bounds.y_min.to_pixels(),
            width: bounds.width().to_pixels(),
            height: bounds.height().to_pixels(),
        }
    }

    pub fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
        self.mutate_with_update_context(|context| {
            if let Err(error) = context.renderer.set_viewport_dimensions(dimensions) {
                context.renderer.health().fail(error);
                return;
            }
            context.stage.build_matrices(context);
        });

        // Flash Player renders right away when the viewport is resized,
        // without waiting for the next frame.
        self.needs_render = true;
    }

    pub fn set_show_menu(&mut self, show_menu: bool) {
        self.mutate_with_update_context(|context| {
            let stage = context.stage;
            stage.set_show_menu(show_menu);
        })
    }

    /// Set whether the Stage's display state can be changed.
    pub fn set_allow_fullscreen(&mut self, allow_fullscreen: bool) {
        self.mutate_with_update_context(|context| {
            let stage = context.stage;
            stage.set_allow_fullscreen(allow_fullscreen);
        })
    }

    pub fn quality(&self) -> StageQuality {
        self.enter_arena(|_, root, _| root.stage.quality())
    }

    pub fn set_quality(&mut self, quality: StageQuality) {
        self.mutate_with_update_context(|context| {
            context.stage.set_quality(context, quality);
        })
    }

    pub fn scale_mode(&mut self) -> StageScaleMode {
        self.mutate_with_update_context(|context| context.stage.scale_mode())
    }

    pub fn set_scale_mode(&mut self, scale_mode: StageScaleMode) {
        self.mutate_with_update_context(|context| {
            context.stage.set_scale_mode(context, scale_mode, false);
        })
    }

    pub fn forced_scale_mode(&mut self) -> bool {
        self.mutate_with_update_context(|context| context.stage.forced_scale_mode())
    }

    pub fn set_forced_scale_mode(&mut self, force: bool) {
        self.mutate_with_update_context(|context| {
            context.stage.set_forced_scale_mode(force);
        })
    }

    /// Handle an event sent into the player from the external windowing system
    /// or an HTML element.
    pub fn handle_event(&mut self, event: PlayerEvent) -> bool {
        if self.check_render_health().is_err() {
            return false;
        }
        match event {
            PlayerEvent::FocusGained | PlayerEvent::FocusLost => self.handle_focus_event(event),
            PlayerEvent::KeyDown { .. }
            | PlayerEvent::KeyUp { .. }
            | PlayerEvent::MouseMove { .. }
            | PlayerEvent::MouseUp { .. }
            | PlayerEvent::MouseDown { .. }
            | PlayerEvent::MouseLeave
            | PlayerEvent::MouseWheel { .. }
            | PlayerEvent::GamepadButtonDown { .. }
            | PlayerEvent::GamepadButtonUp { .. }
            | PlayerEvent::Ime { .. }
            | PlayerEvent::TextInput { .. }
            | PlayerEvent::TextControl { .. } => self.handle_input_event(event),
        }
    }

    fn handle_focus_event(&mut self, event: PlayerEvent) -> bool {
        if let PlayerEvent::FocusLost = event {
            self.mutate_with_update_context(|context| {
                let focus_tracker = context.focus_tracker;
                focus_tracker.reset_focus(context);
            });
        }

        true
    }

    /// Input event handling is a complicated affair, involving several different
    /// concerns that need to resolve with specific priority.
    ///
    /// 0. Transform gamepad button events into key events.
    /// 1. (In `avm_debug` builds)
    ///    If Ctrl-Alt-V is pressed, dump all AVM1 variables in the player.
    ///    If Ctrl-Alt-D is pressed, toggle debug output for AVM1 and AVM2.
    ///    If Ctrl-Alt-F is pressed, dump the display object tree.
    /// 2. If the incoming event is text input or key input that could be
    ///    related to text input (e.g. pressing a letter key), we dispatch a
    ///    key press event onto the stage.
    /// 3. If the event from step 3 was not handled, we check if an `EditText`
    ///    object is in focus and dispatch a text-control event to said object.
    /// 4. If the incoming event is text input, and neither step 3 nor step 4
    ///    resulted in an event being handled, we dispatch a text input event
    ///    to the currently focused `EditText` (if present).
    /// 5. Regardless of all prior event handling, we dispatch the event
    ///    through the stage normally.
    /// 6. Then, we dispatch the event through AVM1 global listener objects.
    /// 7. The AVM1 action queue is drained.
    /// 8. Mouse state is updated. This triggers button rollovers, which are a
    ///    second wave of event processing.
    fn handle_input_event(&mut self, event: PlayerEvent) -> bool {
        let mut player_event_handled = false;
        let prev_mouse_buttons = self.input.get_mouse_down_buttons();
        let Some(event) = self.input.process_event(event) else {
            return false;
        };

        let changed_mouse_buttons = self
            .input
            .get_mouse_down_buttons()
            .symmetric_difference(prev_mouse_buttons);

        if cfg!(feature = "avm_debug") {
            match event {
                InputEvent::KeyDown {
                    key_code: KeyCode::V,
                    ..
                } if self.input.is_key_down(KeyCode::CONTROL)
                    && self.input.is_key_down(KeyCode::ALT) =>
                {
                    self.mutate_with_update_context(|context| {
                        let mut dumper = VariableDumper::new("  ");

                        let mut activation = Activation::from_stub(
                            context,
                            ActivationIdentifier::root("[Variable Dumper]"),
                        );

                        dumper.print_variables(
                            "Global Variables:",
                            "_global",
                            activation.global_object(),
                            &mut activation,
                        );

                        for display_object in activation.context.stage.iter_render_list() {
                            let level = display_object.depth();
                            if let Some(object) = display_object.object1() {
                                dumper.print_variables(
                                    &format!("Level #{level}:"),
                                    &format!("_level{level}"),
                                    object,
                                    &mut activation,
                                );
                            }
                        }
                        tracing::info!("Variable dump:\n{}", dumper.output());
                    });
                }
                InputEvent::KeyDown {
                    key_code: KeyCode::D,
                    ..
                } if self.input.is_key_down(KeyCode::CONTROL)
                    && self.input.is_key_down(KeyCode::ALT) =>
                {
                    self.mutate_with_update_context(|context| {
                        if context.avm1.show_debug_output() {
                            tracing::info!(
                                "AVM Debugging turned off! Press CTRL+ALT+D to turn on again."
                            );
                            context.avm1.set_show_debug_output(false);
                            context.avm2.set_show_debug_output(false);
                        } else {
                            tracing::info!(
                                "AVM Debugging turned on! Press CTRL+ALT+D to turn off."
                            );
                            context.avm1.set_show_debug_output(true);
                            context.avm2.set_show_debug_output(true);
                        }
                    });
                }
                InputEvent::KeyDown {
                    key_code: KeyCode::F,
                    ..
                } if self.input.is_key_down(KeyCode::CONTROL)
                    && self.input.is_key_down(KeyCode::ALT) =>
                {
                    self.mutate_with_update_context(|context| {
                        context.stage.display_render_tree(0);
                    });
                }
                _ => {}
            }
        }

        self.mutate_with_update_context(|context| {
            let button_event = ButtonKeyCode::from_input_event(&event)
                .map(|key_code| ClipEvent::KeyPress { key_code });

            if let InputEvent::KeyDown {
                key_code,
                key_char,
                key_location,
            }
            | InputEvent::KeyUp {
                key_code,
                key_char,
                key_location,
            } = &event
            {
                let ctrl_key = context.input.is_key_down(KeyCode::CONTROL);
                let alt_key = context.input.is_key_down(KeyCode::ALT);
                let shift_key = context.input.is_key_down(KeyCode::SHIFT);

                let mut activation = Avm2Activation::from_nothing(context);

                let event_name = match event {
                    InputEvent::KeyDown { .. } => istr!("keyDown"),
                    InputEvent::KeyUp { .. } => istr!("keyUp"),
                    _ => unreachable!(),
                };

                let keyboardevent_class = activation.avm2().classes().keyboardevent;

                // ctrlKey and controlKey can be different from each other on Mac.
                // commandKey should be supported.
                let keyboard_event = Avm2EventObject::from_class_and_args(
                    &mut activation,
                    keyboardevent_class,
                    &[
                        event_name.into(),                       /* type */
                        true.into(),                             /* bubbles */
                        false.into(),                            /* cancelable */
                        key_char.map_or(0, |c| c as u32).into(), /* charCode */
                        key_code.value().into(),                 /* keyCode */
                        (*key_location as u32).into(),           /* keyLocation */
                        ctrl_key.into(),                         /* ctrlKey */
                        alt_key.into(),                          /* altKey */
                        shift_key.into(),                        /* shiftKey */
                        ctrl_key.into(),                         /* controlKey */
                    ],
                );

                let target_object = activation
                    .context
                    .focus_tracker
                    .get()
                    .map(|o| o.as_displayobject())
                    .unwrap_or_else(|| activation.context.stage.into());

                if target_object.movie().is_action_script_3() {
                    let target = target_object
                        .object2()
                        .expect("DisplayObject was not constructed!");

                    Avm2::dispatch_event(activation.context, keyboard_event, target.into());
                }
            }

            // Propagate clip events.
            let (clip_event, listener) = match &event {
                InputEvent::KeyDown { .. } => (
                    Some(ClipEvent::KeyDown),
                    Some((istr!(context, "Key"), istr!(context, "onKeyDown"), vec![])),
                ),
                InputEvent::KeyUp { .. } => (
                    Some(ClipEvent::KeyUp),
                    Some((istr!(context, "Key"), istr!(context, "onKeyUp"), vec![])),
                ),
                InputEvent::MouseMove { .. } => (
                    Some(ClipEvent::MouseMove),
                    Some((
                        istr!(context, "Mouse"),
                        istr!(context, "onMouseMove"),
                        vec![],
                    )),
                ),
                InputEvent::MouseUp {
                    button: MouseButton::Left,
                    ..
                } => (
                    Some(ClipEvent::MouseUp),
                    Some((istr!(context, "Mouse"), istr!(context, "onMouseUp"), vec![])),
                ),
                InputEvent::MouseDown {
                    button: MouseButton::Left,
                    ..
                } => (
                    Some(ClipEvent::MouseDown),
                    Some((
                        istr!(context, "Mouse"),
                        istr!(context, "onMouseDown"),
                        vec![],
                    )),
                ),
                InputEvent::MouseWheel { delta } => {
                    let delta = Value::from(delta.lines());
                    (
                        None,
                        Some((
                            istr!(context, "Mouse"),
                            istr!(context, "onMouseWheel"),
                            vec![delta],
                        )),
                    )
                }
                InputEvent::MouseUp {
                    button: MouseButton::Right,
                    ..
                } => (Some(ClipEvent::RightMouseUp), None),
                InputEvent::MouseDown {
                    button: MouseButton::Right,
                    ..
                } => (Some(ClipEvent::RightMouseDown), None),
                InputEvent::MouseUp {
                    button: MouseButton::Middle,
                    ..
                } => (Some(ClipEvent::MiddleMouseUp), None),
                InputEvent::MouseDown {
                    button: MouseButton::Middle,
                    ..
                } => (Some(ClipEvent::MiddleMouseDown), None),
                _ => (None, None),
            };

            // Fire clip event on all clips.
            if let Some(clip_event) = clip_event
                && context.stage.handle_clip_event(context, clip_event) == ClipEventResult::Handled
            {
                player_event_handled = true;
            }

            // Fire event listener on appropriate object
            if let Some((listener_type, event_name, args)) = listener
                && let Some(root_clip) = context.stage.root_clip()
            {
                context.action_queue.queue_action(
                    root_clip,
                    ActionType::NotifyListeners {
                        listener: listener_type,
                        method: event_name,
                        args,
                    },
                    false,
                );
            }

            // Propagate button events.
            // It has to be done after propagating the clip event,
            // so that KeyPress is always fired after KeyDown.
            let key_press_handled = if let Some(button_event) = button_event {
                context.stage.handle_clip_event(context, button_event) == ClipEventResult::Handled
            } else {
                false
            };

            if key_press_handled {
                player_event_handled = true;
            }

            // KeyPress events take precedence over text input.
            if !key_press_handled && let Some(text) = context.focus_tracker.get_as_edit_text() {
                if let InputEvent::TextInput { codepoint } = &event {
                    text.text_input((*codepoint).to_string(), context);
                }
                if let InputEvent::TextControl { code } = &event {
                    text.text_control_input(*code, context);
                }
                if let InputEvent::Ime(ime) = &event {
                    text.ime(ime.clone(), context);
                }
            }

            // KeyPress events also take precedence over tabbing.
            if !key_press_handled
                && let InputEvent::KeyDown {
                    key_code: KeyCode::TAB,
                    ..
                } = &event
            {
                let reversed = context.input.is_key_down(KeyCode::SHIFT);
                let tracker = context.focus_tracker;
                tracker.cycle(context, reversed);
            }

            // KeyPress events also take precedence over keyboard navigation.
            // Note that keyboard navigation works only when the highlight is visible.
            if !key_press_handled
                && context.focus_tracker.highlight().is_visible()
                && let Some(focus) = context.focus_tracker.get()
            {
                if matches!(
                    &event,
                    InputEvent::KeyDown {
                        key_code: KeyCode::ENTER,
                        ..
                    } | InputEvent::TextInput { codepoint: ' ' }
                ) {
                    // The button/clip is pressed and then immediately released.
                    // We do not have to wait for KeyUp.
                    focus.handle_clip_event(context, ClipEvent::Press { index: 0 });
                    focus.handle_clip_event(context, ClipEvent::Release { index: 0 });
                }

                if let InputEvent::KeyDown { key_code, .. } = &event
                    && let Some(direction) = NavigationDirection::from_key_code(*key_code)
                {
                    let tracker = context.focus_tracker;
                    tracker.navigate(context, direction);
                }
            }

            Self::run_actions(context);
        });

        // Update mouse state.
        if let InputEvent::MouseMove { x, y }
        | InputEvent::MouseDown { x, y, .. }
        | InputEvent::MouseUp { x, y, .. } = event
        {
            let inverse_view_matrix =
                self.mutate_with_update_context(|context| context.stage.inverse_view_matrix());
            let prev_mouse_position = self.mouse_position;
            self.mouse_position = inverse_view_matrix * Point::from_pixels(x, y);

            // Update the dragged object here to keep it constantly in sync with the mouse position.
            self.mutate_with_update_context(|context| {
                Self::update_drag(context);
            });

            let is_mouse_moved = prev_mouse_position != self.mouse_position;

            // This fires button rollover/press events, which should run after the above mouseMove events.
            if self.update_mouse_state(
                changed_mouse_buttons,
                is_mouse_moved,
                &mut player_event_handled,
            ) {
                self.needs_render = true;
            }
        }

        if let InputEvent::MouseWheel { delta } = &event {
            self.mutate_with_update_context(|context| {
                let target = if let Some(over_object) = context.mouse_data.hovered {
                    if over_object.as_displayobject().movie().is_action_script_3()
                        || !over_object.as_displayobject().avm1_removed()
                    {
                        Some(over_object)
                    } else {
                        None
                    }
                } else {
                    Some(context.stage.into())
                };
                if let Some(target) = target {
                    let event = ClipEvent::MouseWheel { delta: *delta };
                    if target.event_dispatch_to_avm2(context, event) == ClipEventResult::Handled {
                        player_event_handled = true;
                    }
                    if target.handle_clip_event(context, event) == ClipEventResult::Handled {
                        player_event_handled = true;
                    }
                }
            });
        }

        if let InputEvent::MouseLeave = event
            && self.update_mouse_state(changed_mouse_buttons, true, &mut player_event_handled)
        {
            self.needs_render = true;
        }

        self.mutate_with_update_context(|context| {
            if Self::should_reset_highlight(context, event) {
                context.focus_tracker.reset_highlight();
            }
        });

        player_event_handled
    }

    fn should_reset_highlight(context: &mut UpdateContext<'_>, event: InputEvent) -> bool {
        if matches!(
            event,
            InputEvent::MouseDown {
                button: MouseButton::Left,
                ..
            }
        ) {
            // Left mouse button down always resets the highlight.
            return true;
        }

        if context.root_swf.version() < 9
            && matches!(
                event,
                InputEvent::MouseDown {
                    button: MouseButton::Left | MouseButton::Right,
                    ..
                } | InputEvent::MouseUp {
                    button: MouseButton::Left | MouseButton::Right,
                    ..
                } | InputEvent::MouseMove { .. }
            )
        {
            // For SWF8 and older, other mouse events also reset the highlight.
            return true;
        }

        false
    }

    /// Update dragged object, if any.
    pub fn update_drag(context: &mut UpdateContext<'_>) {
        if context.mouse_data.updating_drop_target {
            // Prevent stack overflow.
            return;
        }
        let mouse_position = *context.mouse_position;
        if let Some(drag_object) = context.drag_object {
            let display_object = drag_object.display_object;
            if !display_object.movie().is_action_script_3() && display_object.avm1_removed() {
                // Be sure to clear the drag if the object was removed.
                *context.drag_object = None;
                return;
            }

            let local_to_global_matrix = match display_object.parent() {
                Some(parent) => parent.local_to_global_matrix(),
                None => Matrix::IDENTITY,
            };
            let global_to_local_matrix = local_to_global_matrix.inverse().unwrap_or_default();

            let new_position = if drag_object.lock_center {
                let new_position = global_to_local_matrix * mouse_position;
                drag_object.constraint.clamp(new_position)
            } else {
                // TODO: Introduce `DisplayObject::position()`?
                let position = Point::new(display_object.x(), display_object.y());
                let mouse_delta = mouse_position - drag_object.last_mouse_position;
                let new_position = position + global_to_local_matrix * mouse_delta;
                let new_position = drag_object.constraint.clamp(new_position);

                let mouse_delta = local_to_global_matrix * (new_position - position);
                drag_object.last_mouse_position += mouse_delta;

                new_position
            };

            display_object.set_position(new_position.x, new_position.y);

            // Update `_droptarget` property of dragged object.
            if let Some(movie_clip) = display_object.as_movie_clip() {
                // Turn the dragged object invisible so that we don't pick it.
                // TODO: This could be handled via adding a `HitTestOptions::SKIP_DRAGGED`.
                let was_visible = display_object.visible();
                display_object.set_visible(context, false);
                // Set `_droptarget` to the object the mouse is hovering over.
                context.mouse_data.updating_drop_target = true;
                let drop_target_object = run_mouse_pick(context, false);
                context.mouse_data.updating_drop_target = false;
                movie_clip.set_drop_target(
                    context.gc(),
                    drop_target_object.map(|d| d.as_displayobject()),
                );
                display_object.set_visible(context, was_visible);
            }
        }
    }

    /// Updates the hover state of buttons.
    fn update_mouse_state(
        &mut self,
        changed_mouse_buttons: EnumSet<MouseButton>,
        is_mouse_moved: bool,
        player_event_handled: &mut bool,
    ) -> bool {
        let mut new_cursor = self.mouse_cursor;
        let mut mouse_cursor_needs_check = self.mouse_cursor_needs_check;
        let mouse_in_stage = self.mouse_in_stage();

        // Determine the display object the mouse is hovering over.
        // Search through levels from top-to-bottom, returning the first display object that is under the mouse.
        let needs_render = self.mutate_with_update_context(|context| {
            // Objects may be hovered using Tab,
            // skip mouse hover when it's not necessary.
            let mut skip_mouse_hover = !is_mouse_moved
                && changed_mouse_buttons.is_empty()
                && context.mouse_data.hovered.is_some();

            let new_over_object = if mouse_in_stage {
                run_mouse_pick(context, true)
            } else {
                None
            };
            let mut events: smallvec::SmallVec<[(InteractiveObject<'_>, ClipEvent); 2]> =
                Default::default();

            if is_mouse_moved {
                events.push((
                    new_over_object.unwrap_or_else(|| context.stage.into()),
                    ClipEvent::MouseMoveInside,
                ));
            }

            let mut new_over_object_updated = false;
            if let Some(hovered) = context.mouse_data.hovered {
                let display = hovered.as_displayobject();
                // Cancel hover if an object is removed from the stage.
                if !display.movie().is_action_script_3() && display.avm1_removed() {
                    context.mouse_data.hovered = None;
                    if let Some(new_object) = new_over_object
                        && Self::check_display_object_equality(
                            new_object.as_displayobject(),
                            display,
                        )
                    {
                        if let Some(state) = display.state() {
                            new_object.as_displayobject().set_state(context, state);
                        }
                        context.mouse_data.hovered = Some(new_object);
                        new_over_object_updated = true;
                    }
                }

                // Removing an AVM2 panel leaves its children visible inside the
                // detached tree. Repick after button release so an idle pointer
                // doesn't keep that tree alive. A tab hover still on stage wins.
                if !display.visible()
                    || (skip_mouse_hover
                        && !InteractiveObject::option_ptr_eq(Some(hovered), new_over_object)
                        && display.movie().is_action_script_3()
                        && display.avm2_stage(context).is_none()
                        && context.input.get_mouse_down_buttons().is_empty())
                {
                    skip_mouse_hover = false;
                }
            }

            if let Some(pressed) = context.mouse_data.pressed
                && !pressed.as_displayobject().movie().is_action_script_3()
                && pressed.as_displayobject().avm1_removed()
            {
                context.mouse_data.pressed = None;
                let mut display_object = None;
                if let Some(root_clip) = context.stage.root_clip() {
                    display_object =
                        Self::find_first_character_instance(root_clip, pressed.as_displayobject());
                }

                if let Some(new_down_object) = display_object {
                    if let Some(state) = pressed.as_displayobject().state() {
                        new_down_object.set_state(context, state);
                    }

                    context.mouse_data.pressed = new_down_object.as_interactive();
                }
            }

            // Update the cursor if the object was removed from the stage.
            if new_cursor != MouseCursor::Arrow {
                let object_removed =
                    context.mouse_data.hovered.is_none() && context.mouse_data.pressed.is_none();
                if !object_removed {
                    mouse_cursor_needs_check = false;
                    if changed_mouse_buttons.contains(MouseButton::Left) {
                        // The object is pressed/released and may be removed immediately, we need to check
                        // in the next frame if it still exists. If it doesn't, we'll update the cursor.
                        mouse_cursor_needs_check = true;
                    }
                } else if mouse_cursor_needs_check {
                    mouse_cursor_needs_check = false;
                    new_cursor = MouseCursor::Arrow;
                } else if !context.input.is_mouse_down(MouseButton::Left)
                    && (is_mouse_moved || changed_mouse_buttons.contains(MouseButton::Left))
                {
                    // In every other case, the cursor remains until the user interacts with the mouse again.
                    new_cursor = MouseCursor::Arrow;
                }
            } else {
                mouse_cursor_needs_check = false;
            }

            let cur_over_object = context.mouse_data.hovered;
            // Check if a new object has been hovered over.
            if !skip_mouse_hover
                && !InteractiveObject::option_ptr_eq(cur_over_object, new_over_object)
            {
                // If the mouse button is down, the object the user clicked on grabs the focus
                // and fires "drag" events.
                if context.input.is_mouse_down(MouseButton::Left) {
                    context.mouse_data.hovered = new_over_object;
                    if let Some(down_object) = context.mouse_data.pressed {
                        if InteractiveObject::option_ptr_eq(
                            context.mouse_data.pressed,
                            cur_over_object,
                        ) {
                            // Dragged from inside the clicked object to the outside.
                            events.push((
                                down_object,
                                ClipEvent::DragOut {
                                    to: new_over_object,
                                },
                            ));
                        } else if InteractiveObject::option_ptr_eq(
                            context.mouse_data.pressed,
                            new_over_object,
                        ) {
                            // Dragged from outside the clicked object to the inside.
                            events.push((
                                down_object,
                                ClipEvent::DragOver {
                                    from: cur_over_object,
                                },
                            ));
                        }
                    }

                    // While dragging, dispatch hover roll/drag events.
                    // Suppress RollOver/RollOut and DragOver/DragOut events to hovered objects while AVM1 startDrag is active
                    let suppress_hover_events = context.drag_object.is_some()
                        && !context.stage.movie().is_action_script_3();

                    if !suppress_hover_events {
                        // For AVM1, avoid roll events while dragging; only drag events should be emitted.
                        let allow_roll_while_dragging = context.stage.movie().is_action_script_3();

                        if let Some(cur_over_object) = cur_over_object {
                            if allow_roll_while_dragging {
                                events.push((
                                    cur_over_object,
                                    ClipEvent::RollOut {
                                        to: new_over_object,
                                    },
                                ));
                            }
                            if !InteractiveObject::option_ptr_eq(
                                context.mouse_data.pressed,
                                Some(cur_over_object),
                            ) && !cur_over_object
                                .as_displayobject()
                                .movie()
                                .is_action_script_3()
                            {
                                events.push((
                                    cur_over_object,
                                    ClipEvent::DragOut {
                                        to: new_over_object,
                                    },
                                ));
                            }
                        }
                        if let Some(new_over_object) = new_over_object {
                            if allow_roll_while_dragging {
                                events.push((
                                    new_over_object,
                                    ClipEvent::RollOver {
                                        from: cur_over_object,
                                    },
                                ));
                            }
                            if !InteractiveObject::option_ptr_eq(
                                context.mouse_data.pressed,
                                Some(new_over_object),
                            ) && !new_over_object
                                .as_displayobject()
                                .movie()
                                .is_action_script_3()
                            {
                                events.push((
                                    new_over_object,
                                    ClipEvent::DragOver {
                                        from: cur_over_object,
                                    },
                                ));
                            }
                        }
                    }
                } else {
                    // The mouse button is up, so fire rollover states for the object we are hovering over.
                    // Rolled out of the previous object.
                    if let Some(cur_over_object) = cur_over_object {
                        events.push((
                            cur_over_object,
                            ClipEvent::RollOut {
                                to: new_over_object,
                            },
                        ));
                    }
                    // Rolled over the new object.
                    if let Some(new_over_object) = new_over_object {
                        events.push((
                            new_over_object,
                            ClipEvent::RollOver {
                                from: cur_over_object,
                            },
                        ));
                    }
                }
            }
            if !skip_mouse_hover && !new_over_object_updated {
                context.mouse_data.hovered = new_over_object;
            }

            // This needs set even when the new_over_object hasn't changed,
            // so that the forced cursor, if previously set, can reset properly.
            if is_mouse_moved && context.mouse_data.forced_cursor.is_none() {
                new_cursor =
                    new_over_object.map_or(MouseCursor::Arrow, |o| o.mouse_cursor(context));
            }

            // Handle presses and releases.
            for button in [MouseButton::Left, MouseButton::Middle, MouseButton::Right] {
                if !changed_mouse_buttons.contains(button) {
                    continue;
                }

                if context.input.is_mouse_down(button) {
                    let event = match button {
                        MouseButton::Left => ClipEvent::Press {
                            index: context.input.last_click_index(),
                        },
                        MouseButton::Right => ClipEvent::RightPress,
                        MouseButton::Middle => ClipEvent::MiddlePress,
                        _ => unreachable!(),
                    };
                    // Pressed on a hovered object.
                    if let Some(over_object) = context.mouse_data.hovered {
                        events.push((over_object, event));
                        context
                            .mouse_data
                            .set_pressed(button, context.mouse_data.hovered);
                    } else {
                        events.push((context.stage.into(), event));
                    }
                } else {
                    let event = match button {
                        MouseButton::Left => ClipEvent::MouseUpInside,
                        MouseButton::Right => ClipEvent::RightMouseUpInside,
                        MouseButton::Middle => ClipEvent::MiddleMouseUpInside,
                        _ => unreachable!(),
                    };
                    if let Some(over_object) = context.mouse_data.hovered {
                        events.push((over_object, event));
                    } else {
                        events.push((context.stage.into(), event));
                    }

                    let mut released_inside = InteractiveObject::option_ptr_eq(
                        context.mouse_data.pressed(button),
                        context.mouse_data.hovered,
                    );
                    if let Some(down) = context.mouse_data.pressed(button)
                        && let Some(over) = context.mouse_data.hovered
                        && !released_inside
                    {
                        released_inside = Self::check_display_object_equality(
                            down.as_displayobject(),
                            over.as_displayobject(),
                        );
                    }
                    if released_inside {
                        let event = match button {
                            MouseButton::Left => ClipEvent::Release {
                                index: context.input.last_click_index(),
                            },
                            MouseButton::Right => ClipEvent::RightRelease,
                            MouseButton::Middle => ClipEvent::MiddleRelease,
                            _ => unreachable!(),
                        };
                        // Released inside the clicked object.
                        if let Some(down_object) = context.mouse_data.pressed(button) {
                            if button == MouseButton::Left {
                                new_cursor = down_object.mouse_cursor(context);
                            }
                            events.push((down_object, event));
                        } else {
                            events.push((context.stage.into(), event));
                        }
                    } else {
                        let event = match button {
                            MouseButton::Left => ClipEvent::ReleaseOutside,
                            MouseButton::Right => ClipEvent::RightReleaseOutside,
                            MouseButton::Middle => ClipEvent::MiddleReleaseOutside,
                            _ => unreachable!(),
                        };
                        // Released outside the clicked object.
                        if let Some(down_object) = context.mouse_data.pressed(button) {
                            events.push((down_object, event));
                        } else {
                            events.push((context.stage.into(), event));
                        }

                        if button == MouseButton::Left {
                            // The new object is rolled over immediately.
                            if let Some(over_object) = context.mouse_data.hovered {
                                new_cursor = over_object.mouse_cursor(context);
                                events.push((
                                    over_object,
                                    ClipEvent::RollOver {
                                        from: cur_over_object,
                                    },
                                ));
                            } else {
                                new_cursor = MouseCursor::Arrow;
                            }
                        }
                    }
                    context.mouse_data.set_pressed(button, None);
                }
            }

            // Fire any pending mouse events.
            let needs_render = if events.is_empty() {
                false
            } else {
                let mut refresh = false;
                for (object, event) in events {
                    let display_object = object.as_displayobject();
                    if !display_object.avm1_removed() {
                        if object.handle_clip_event(context, event) == ClipEventResult::Handled {
                            *player_event_handled = true;
                        }
                        if matches!(event, ClipEvent::Press { .. }) {
                            Self::update_focus_on_mouse_press(context, display_object);
                        }
                        if object.event_dispatch_to_avm2(context, event) == ClipEventResult::Handled
                        {
                            *player_event_handled = true;
                        }
                    }
                    if !refresh && event.is_button_event() {
                        let is_button_mode = display_object.as_avm1_button().is_some()
                            || display_object.as_avm2_button().is_some()
                            || display_object
                                .as_movie_clip()
                                .map(|mc| mc.is_button_mode(context))
                                .unwrap_or_default();
                        if is_button_mode {
                            refresh = true;
                        }
                    }
                }
                refresh
            };

            // A cursor forced through `flash.ui.Mouse.cursor`
            // overrides the automatic cursor.
            if let Some(forced) = context.mouse_data.forced_cursor {
                new_cursor = forced;
            }

            Self::run_actions(context);
            needs_render
        });

        // Update mouse cursor if it has changed.
        if new_cursor != self.mouse_cursor {
            self.mouse_cursor = new_cursor;
            self.ui.set_mouse_cursor(new_cursor)
        }
        self.mouse_cursor_needs_check = mouse_cursor_needs_check;

        needs_render
    }

    fn update_focus_on_mouse_press<'gc>(
        context: &mut UpdateContext<'gc>,
        pressed_object: DisplayObject<'gc>,
    ) {
        let tracker = context.focus_tracker;
        let mut pressed_object = pressed_object.as_interactive();
        if InteractiveObject::option_ptr_eq(pressed_object, Some(context.stage.into())) {
            pressed_object = None;
        }

        let should_focus = pressed_object.is_some_and(|int| {
            // AVM2 fires focus change events even if the related object is not focusable
            int.as_displayobject().movie().is_action_script_3()
                || int.is_focusable_by_mouse(context)
        });
        if should_focus {
            tracker.set_by_mouse(pressed_object, context);
        } else if tracker
            .get()
            .is_some_and(|int| int.is_focusable_by_mouse(context))
        {
            // Need to clear the focus if an object focusable by mouse was un-focused.
            tracker.set_by_mouse(None, context);
        }
    }

    //Checks if two displayObjects have the same depth and id and accur in the same movie.s
    fn check_display_object_equality<'gc>(
        object1: DisplayObject<'gc>,
        object2: DisplayObject<'gc>,
    ) -> bool {
        object1.depth() == object2.depth()
            && object1.id() == object2.id()
            && SwfMovie::ptr_eq(&object1.movie(), &object2.movie())
    }
    ///This searches for a display object by it's id.
    ///When a button is being held down but the mouse stops hovering over the object
    ///we need to know if th button is still there after goto.
    //TODO: is there a better place to place next two functions?
    fn find_first_character_instance<'gc>(
        obj: DisplayObject<'gc>,
        previous_object: DisplayObject<'gc>,
    ) -> Option<DisplayObject<'gc>> {
        if let Some(parent) = obj.as_container() {
            for child in parent.iter_render_list() {
                if Self::check_display_object_equality(child, previous_object) {
                    return Some(child);
                }

                let display_object = Self::find_first_character_instance(child, previous_object);
                if display_object.is_some() {
                    return display_object;
                }
            }
        }
        None
    }

    /// Preload all pending movies in the player, including the root movie.
    ///
    /// This should be called periodically with a reasonable execution limit.
    /// By default, the Player will do so after every `run_frame` using a limit
    /// derived from the current frame rate and execution time. Clients that
    /// want synchronous or 'lockstep' preloading may call this function with
    /// an unlimited execution limit.
    ///
    /// Returns true if all preloading work has completed. Clients that want to
    /// simulate a particular load condition or stress chunked loading may use
    /// this in lieu of an unlimited execution limit.
    pub fn preload(&mut self, limit: &mut ExecutionLimit) -> bool {
        self.mutate_with_update_context(|context| {
            let imports_finished = LoadManager::preload_imports(context, limit);
            let mut did_finish = true;

            if let Some(root) = context
                .stage
                .root_clip()
                .and_then(|root| root.as_movie_clip())
            {
                let was_deferred = limit.is_deferred();
                let was_root_movie_loaded = root.loaded_bytes() as i32 == root.total_bytes();
                did_finish = root.preload(context, limit);
                let is_root_movie_loaded = root.loaded_bytes() as i32 == root.total_bytes();

                // The final `progress` event is fired at the end of the frame, together with
                // `init` and `complete` (see `LoaderInfoObject::fire_init_and_complete_events`).
                if let Some(loader_info) = root
                    .loader_info()
                    .filter(|_| !was_deferred && !was_root_movie_loaded && !is_root_movie_loaded)
                {
                    let mut activation = Avm2Activation::from_nothing(context);

                    let progress_evt = Avm2EventObject::progress_event(
                        &mut activation,
                        "progress",
                        root.compressed_loaded_bytes() as usize,
                        root.compressed_total_bytes() as usize,
                    );

                    Avm2::dispatch_event(context, progress_evt, loader_info.into());
                }
            }

            if did_finish {
                did_finish = LoadManager::preload_tick(context, limit);
            }

            Self::run_actions(context);

            did_finish && imports_finished
        })
    }

    #[instrument(level = "debug", skip_all)]
    pub fn run_frame(&mut self) {
        if self.check_render_health().is_err() {
            return;
        }
        let logic_start = self.frame_budget.as_ref().map(|_| Instant::now());
        let frame_time = Duration::from_nanos(self.frame_time(750_000_000.0) as u64);
        let frame_time = self.tick_deadline.map_or(frame_time, |end| {
            frame_time.min(end.saturating_duration_since(Instant::now()))
        });
        let may_execute_while_streaming = self.load_behavior == LoadBehavior::Streaming;
        let preload_finished = {
            let _preload = ruffle_render::profile::time(ruffle_render::profile::Phase::Preload);
            if self.load_behavior == LoadBehavior::Blocking {
                self.preload(&mut ExecutionLimit::none())
            } else {
                ExecutionLimit::for_preload(
                    self.frame_budget.clone().as_ref(),
                    ExecutionLimit::with_max_ops_and_time(10000, frame_time),
                    |limit| self.preload(limit),
                )
            }
        };

        if !preload_finished && !may_execute_while_streaming {
            return;
        }

        self.update(|context| {
            crate::avm2::globals::flash::display::shader_job::begin_frame(context);
            // TODO: Is this order correct?
            {
                let _avm2 = ruffle_render::profile::time(ruffle_render::profile::Phase::Avm2);
                run_all_phases_avm2(context);
            }
            {
                let _avm1 = ruffle_render::profile::time(ruffle_render::profile::Phase::Avm1);
                Avm1::run_frame(context);
            }
            {
                let _audio = ruffle_render::profile::time(ruffle_render::profile::Phase::Audio);
                AudioManager::update_sounds(context);
            }
            {
                let _connections =
                    ruffle_render::profile::time(ruffle_render::profile::Phase::Connections);
                LocalConnections::update_connections(context);
            }

            // Only run the current list of callbacks - any callbacks added during callback execution
            // will be run at the end of the *next* frame.
            {
                let _post_frame =
                    ruffle_render::profile::time(ruffle_render::profile::Phase::PostFrame);
                for cb in std::mem::take(context.post_frame_callbacks) {
                    (cb.callback)(context, cb.data);
                }
                crate::avm2::globals::flash::display::shader_job::process_post_frame(context);
            }
        });

        self.first_logic_start = self.first_logic_start.or(logic_start);
        ruffle_render::profile::logical_frame();
        if self.playback.sample_time.is_some() {
            // Script-visible redraws follow the movie even when the host exports
            // fewer (or more) images than there are authored frames.
            self.broadcast_render_if_invalidated();
        }
        self.needs_render = true;
    }

    #[instrument(level = "debug", skip_all)]
    pub fn render(
        &mut self,
    ) -> Result<ruffle_render::backend::FrameOutcome, ruffle_render::error::RenderFailure> {
        self.render_opportunity()?;
        self.render_stage()
    }

    /// Dispatch a pending realtime RENDER on the VM thread. Hosts with a bounded
    /// output queue call this once per redraw opportunity, even without a target.
    /// Fixed-step sessions dispatch at the authored frame boundary in `run_frame`.
    pub fn render_opportunity(&mut self) -> Result<(), ruffle_render::error::RenderFailure> {
        self.check_render_health()?;
        if self.playback.sample_time.is_none() {
            self.broadcast_render_if_invalidated();
        }
        self.check_render_health()
    }

    /// Extract and submit the stage after the host has driven the render opportunity.
    /// The host may defer this step until its presentation target has capacity.
    pub fn render_stage(
        &mut self,
    ) -> Result<ruffle_render::backend::FrameOutcome, ruffle_render::error::RenderFailure> {
        self.extract_stage(|renderer, clear, commands, caches| {
            renderer.submit_prepared_frame(clear, commands, caches)
        })
        .map(|submission| {
            submission.map_or(ruffle_render::backend::FrameOutcome::Deferred, Into::into)
        })
    }

    /// Extract one reserved picture on the VM owner. The consumer can capture an
    /// owned packet or submit immediately. A missing output leaves the stage dirty.
    pub fn extract_stage<R>(
        &mut self,
        consume: impl FnOnce(
            &mut dyn RenderBackend,
            Color,
            CommandList,
            Vec<BitmapCacheEntry>,
        ) -> Result<R, ruffle_render::error::RenderFailure>,
    ) -> Result<Option<R>, ruffle_render::error::RenderFailure> {
        self.try_extract_stage(|renderer, clear, commands, caches| {
            consume(renderer, clear, commands, caches).map(Some)
        })
    }

    /// A consumer without enough queue capacity can defer just the picture.
    /// Reliable writes already encoded during extraction remain ordered.
    pub fn try_extract_stage<R>(
        &mut self,
        consume: impl FnOnce(
            &mut dyn RenderBackend,
            Color,
            CommandList,
            Vec<BitmapCacheEntry>,
        ) -> Result<Option<R>, ruffle_render::error::RenderFailure>,
    ) -> Result<Option<R>, ruffle_render::error::RenderFailure> {
        self.check_render_health()?;
        let result = self.extract_stage_inner(consume);
        if let Err(error) = &result {
            self.renderer.health().fail(error.clone());
        }
        self.check_render_health()?;
        result
    }

    fn broadcast_render_if_invalidated(&mut self) {
        let invalidated = self.enter_arena(|_, gc_root, _| gc_root.stage.invalidated());

        if invalidated {
            self.update(|context| {
                let stage = context.stage;
                stage.broadcast_render(context);
            });
            self.needs_render = true;
        }
    }

    fn extract_stage_inner<R>(
        &mut self,
        consume: impl FnOnce(
            &mut dyn RenderBackend,
            Color,
            CommandList,
            Vec<BitmapCacheEntry>,
        ) -> Result<Option<R>, ruffle_render::error::RenderFailure>,
    ) -> Result<Option<R>, ruffle_render::error::RenderFailure> {
        if !self.renderer.prepare_frame()? {
            self.needs_render = true;
            return Ok(None);
        }

        self.render_epoch = self.render_epoch.wrapping_add(1);
        let mut background_color = Color::WHITE;

        let (cache_draws, commands) = self.enter_arena_mut(|gc_context, gc_root, this| {
            let _render_tree =
                ruffle_render::profile::time(ruffle_render::profile::Phase::RenderTree);
            let stage = gc_root.stage;

            let mut cache_draws = vec![];
            let display_sampling = this.renderer.display_classifier().map(|classify| {
                crate::context::DisplaySampling {
                    classify,
                    revision: this.renderer.display_sampling_revision(),
                }
            });
            this.snapshots.begin_frame(display_sampling.is_some());
            let mut render_context = RenderContext {
                render_epoch: this.render_epoch,
                snapshots: Some(&mut this.snapshots),
                snapshot_allowed: true,
                snapshot_barriers: 0,
                snapshot_recording: false,
                display_sampling,
                has_display_target: false,
                renderer: this.renderer.deref_mut(),
                commands: CommandList::new(),
                cache_draws: &mut cache_draws,
                gc_context,
                library: &mut gc_root.library,
                ui: this.ui.deref(),
                transform_stack: &mut this.transform_stack,
                is_offscreen: false,
                use_bitmap_cache: true,
                stage,
            };

            stage.render_viewport(&mut render_context);

            #[cfg(feature = "egui")]
            {
                this.debug_ui
                    .borrow_mut()
                    .draw_debug_rects(&mut render_context, gc_root.dynamic_root);
            }

            background_color = stage.background_color().unwrap_or(Color::WHITE);

            let commands = render_context.commands;

            gc_root.library.sweep_font_caches();

            (cache_draws, commands)
        });

        self.check_render_health()?;
        let picture = consume(
            self.renderer.as_mut(),
            background_color,
            commands,
            cache_draws,
        )?;
        self.check_render_health()?;
        self.needs_render = picture.is_none();
        Ok(picture)
    }

    /// The current frame of the main timeline, if available.
    /// The first frame is frame 1.
    pub fn current_frame(&self) -> Option<u16> {
        self.current_frame
    }

    pub fn audio(&self) -> &dyn AudioBackend {
        &*self.audio
    }

    pub fn audio_mut(&mut self) -> &mut dyn AudioBackend {
        &mut *self.audio
    }

    pub fn navigator(&self) -> &dyn NavigatorBackend {
        &*self.navigator
    }

    pub fn navigator_mut(&mut self) -> &mut dyn NavigatorBackend {
        &mut *self.navigator
    }

    // The frame rate of the current movie in FPS.
    pub fn frame_rate(&self) -> f64 {
        self.frame_rate
    }

    pub fn renderer(&self) -> &dyn RenderBackend {
        &*self.renderer
    }

    pub fn renderer_mut(&mut self) -> &mut dyn RenderBackend {
        &mut *self.renderer
    }

    pub fn storage(&self) -> &dyn StorageBackend {
        &*self.storage
    }

    pub fn storage_mut(&mut self) -> &mut dyn StorageBackend {
        &mut *self.storage
    }

    /// Only used by tests.
    // TODO: consider removing this?
    pub fn swap_storage(&mut self, storage: &mut Box<dyn StorageBackend>) {
        std::mem::swap(&mut self.storage, storage);
    }

    pub fn ui(&self) -> &dyn UiBackend {
        &*self.ui
    }

    pub fn ui_mut(&mut self) -> &mut dyn UiBackend {
        &mut *self.ui
    }

    pub fn run_actions(context: &mut UpdateContext<'_>) {
        // Note that actions can queue further actions, so a while loop is necessary here.
        while let Some(action) = context.action_queue.pop_action() {
            // We don't run frame actions if the clip was removed (or scheduled to be removed) after it queued the action.
            if !action.is_unload
                && (!action.clip.movie().is_action_script_3()
                    && (action.clip.avm1_removed() || action.clip.avm1_pending_removal()))
            {
                continue;
            }

            match action.action_type {
                // DoAction/clip event code.
                ActionType::Normal { bytecode, name }
                | ActionType::Initialize { bytecode, name } => {
                    Avm1::run_stack_frame_for_action(action.clip, name, bytecode, context);
                }
                // Change the prototype of a MovieClip and run constructor events.
                ActionType::Construct {
                    constructor: Some(constructor),
                    events,
                } => {
                    let mut activation = Activation::from_nothing(
                        context,
                        ActivationIdentifier::root("[Construct]"),
                        action.clip,
                    );
                    // TODO(moulins): should this use `Object::prototype`?
                    if let Ok(prototype) = constructor.get(istr!("prototype"), &mut activation)
                        && let Some(object) = action.clip.object1()
                    {
                        object.define_value(
                            activation.gc(),
                            istr!("__proto__"),
                            prototype,
                            Attribute::DONT_ENUM | Attribute::DONT_DELETE,
                        );
                        for event in events {
                            let _ = activation.run_child_frame_for_action(
                                "[Actions]",
                                action.clip,
                                event,
                            );
                        }

                        let _ = constructor.construct_on_existing(&mut activation, object, &[]);
                    }
                }
                // Run constructor events without changing the prototype.
                ActionType::Construct {
                    constructor: None,
                    events,
                } => {
                    for event in events {
                        Avm1::run_stack_frame_for_action(
                            action.clip,
                            "[Construct]",
                            event,
                            context,
                        );
                    }
                }
                // Event handler method call (e.g. onEnterFrame).
                ActionType::Method { object, name, args } => {
                    Avm1::run_stack_frame_for_method(action.clip, object, name, &args, context);
                }

                // Event handler method call (e.g. onEnterFrame).
                ActionType::NotifyListeners {
                    listener,
                    method,
                    args,
                } => {
                    // A native function ends up resolving immediately,
                    // so this doesn't require any further execution.
                    Avm1::notify_system_listeners(action.clip, listener, method, &args, context);
                }
            }
        }
    }

    /// Runs the closure `f` with an `UpdateContext`.
    /// This takes cares of populating the `UpdateContext` struct, avoiding borrow issues.
    pub fn mutate_with_update_context<F, R>(&mut self, f: F) -> R
    where
        F: for<'gc> FnOnce(&mut UpdateContext<'gc>) -> R,
    {
        let previous = self.playback.executing_since;
        if previous.is_none() && self.playback.elapsed.is_some() {
            self.playback.begin_action();
        }
        let result = self.enter_arena_mut(|gc_context, gc_root, this| {
            #[allow(unused_variables)]
            let (
                stage,
                root_swf,
                library,
                action_queue,
                interner,
                avm1,
                avm2,
                drag_object,
                load_manager,
                avm1_shared_objects,
                avm2_shared_objects,
                unbound_text_fields,
                timers,
                current_context_menu,
                external_interface,
                audio_manager,
                stream_manager,
                sockets,
                net_connections,
                local_connections,
                orphan_manager,
                post_frame_callbacks,
                shader_job_queue,
                pending_shader_jobs,
                active_shader_jobs,
                mouse_data,
                dynamic_root,
            ) = gc_root.update_context_params();

            let mut update_context = UpdateContext {
                player_version: this.player_version,
                player_mode: this.player_mode,
                cache_mouse_pick_masks: this.cache_mouse_pick_masks,
                cache_pick_transforms: this.cache_pick_transforms,
                skip_redundant_place_notifications: this.skip_redundant_place_notifications,
                root_swf,
                library,
                rng: &mut this.rng,
                renderer_health: this.renderer.health().clone(),
                renderer: this.renderer.deref_mut(),
                audio: this.audio.deref_mut(),
                navigator: this.navigator.deref_mut(),
                resources: &this.resources,
                spoofed_url: this.spoofed_url.as_deref(),
                task_spawner: this.task_spawner.as_ref(),
                ui: this.ui.deref_mut(),
                action_queue,
                gc_context,
                strings: StringContext::from_parts(gc_context, interner),
                stage,
                mouse_data,
                input: &this.input,
                mouse_position: &this.mouse_position,
                drag_object,
                player: this.self_reference.clone(),
                load_manager,
                system: &mut this.system,
                page_url: &mut this.page_url,
                instance_counter: &mut this.instance_counter,
                storage: this.storage.deref_mut(),
                log: this.log.deref_mut(),
                video: this.video.deref_mut(),
                locale: this.locale.deref_mut(),
                avm1_shared_objects,
                avm2_shared_objects,
                unbound_text_fields,
                timers,
                current_context_menu,
                needs_render: &mut this.needs_render,
                avm1,
                avm2,
                external_interface,
                start_time: this.start_time,
                playback: &this.playback,
                host_playback: &this.host_playback,
                update_start: Instant::now(),
                preload_budget: this
                    .frame_budget
                    .as_ref()
                    .filter(|_| this.load_behavior != LoadBehavior::Blocking),
                max_execution_duration: this.max_execution_duration,
                focus_tracker: stage.focus_tracker(),
                times_get_time_called: 0,
                time_offset: &mut this.time_offset,
                audio_manager,
                frame_rate: &mut this.frame_rate,
                forced_frame_rate: this.forced_frame_rate,
                actions_since_timeout_check: &mut this.actions_since_timeout_check,
                frame_phase: &mut this.frame_phase,
                stub_tracker: &mut this.stub_tracker,
                stream_manager,
                sockets,
                net_connections,
                local_connections,
                orphan_manager,
                dynamic_root,
                post_frame_callbacks,
                shader_job_queue,
                pending_shader_jobs,
                active_shader_jobs,
                notification_sender: this.notification_sender.as_ref(),
                frame_script_cleanup_queue: VecDeque::new(),
            };

            let prev_frame_rate = *update_context.frame_rate;

            let ret = f(&mut update_context);

            // If we changed the framerate, let the audio handler now.
            if *update_context.frame_rate != prev_frame_rate {
                update_context
                    .audio
                    .set_frame_rate(*update_context.frame_rate);
            }

            this.current_frame = update_context
                .stage
                .root_clip()
                .and_then(|root| root.as_movie_clip())
                .map(|clip| clip.current_frame());
            ret
        });
        self.playback.executing_since = previous;
        result
    }

    #[cfg(feature = "egui")]
    pub fn show_debug_ui(&mut self, egui_ctx: &egui::Context, movie_offset: f64) {
        // To allow using `mutate_with_update_context` and passing the context inside the debug ui,
        // we avoid borrowing directly from self here.
        // This method should only be called once and it will panic if it tries to recursively render.
        let debug_ui = self.debug_ui.clone();
        let mut debug_ui = debug_ui.borrow_mut();
        self.mutate_with_update_context(|context| {
            debug_ui.show(egui_ctx, context, movie_offset);
        });
    }

    #[cfg(feature = "egui")]
    pub fn debug_ui(&mut self) -> core::cell::RefMut<'_, crate::debug_ui::DebugUi> {
        self.debug_ui.borrow_mut()
    }

    /// Update the current state of the player.
    ///
    /// The given function will be called with the current stage root, current
    /// mouse hover node, AVM, and an update context.
    ///
    /// This particular function runs necessary post-update bookkeeping, such
    /// as executing any actions queued on the update context, keeping the
    /// hover state up to date, and running garbage collection.
    pub fn update<F, R>(&mut self, func: F) -> R
    where
        F: for<'gc> FnOnce(&mut UpdateContext<'gc>) -> R,
    {
        let rval = self.mutate_with_update_context(|context| {
            let rval = func(context);

            Self::run_actions(context);

            rval
        });

        if self.playback.batching_input {
            return rval;
        }
        // Update mouse state (check for new hovered button, etc.)
        self.mutate_with_update_context(|context| {
            Self::update_drag(context);
        });
        self.update_mouse_state(EnumSet::empty(), false, &mut false);

        self.collect_garbage();
        rval
    }

    fn collect_garbage(&mut self) {
        use gc_arena::arena::CollectionPhase;

        let _gc_time = ruffle_render::profile::time(ruffle_render::profile::Phase::Gc);
        #[cfg(feature = "tracy_avm")]
        let _gc_span = tracy_client::Client::running()
            .map(|client| client.span(tracy_client::span_location!("Aola GC collect_debt"), 0));
        let mut arena = self.gc_arena.borrow_mut();
        let previous_cycle = arena.metrics().last_completed_cycle().number;
        if self
            .unload_gc
            .is_some_and(|target| previous_cycle >= target)
        {
            self.unload_gc = None;
        }
        let watch_clocks = !self.host_playback.wall_classes.is_empty();
        let was_sweeping = watch_clocks && arena.collection_phase() == CollectionPhase::Sweeping;
        let before = ruffle_render::profile::enabled().then(|| {
            (
                Instant::now(),
                gc_phase_name(arena.collection_phase()),
                arena.metrics().total_gc_count(),
                arena.metrics().allocation_debt(),
            )
        });
        let (external, pressure, mut request) = self.gc_memory.scope().incremental_gc_pressure();
        self.pressure_gc_pending = request.is_some() || self.pressure_collection.is_some();
        if std::mem::take(&mut self.full_gc_requested) {
            // An explicit checkpoint must also reclaim objects that stopped being
            // reachable after the current marking pass (even during an emergency).
            if arena.collection_phase() != CollectionPhase::Sleeping {
                arena.finish_cycle();
            }
            arena.finish_cycle();
            if let Some(request) = request.take().or(self.pressure_collection.take()) {
                request.complete();
            }
            self.pressure_gc_pending = false;
            self.external_gc = ExternalGcPacing {
                observed_bytes: external,
                pending_bytes: 0.0,
            };
        } else {
            self.external_gc
                .schedule(arena.metrics(), external, pressure.level);
            let debt = arena.metrics().allocation_debt();
            if debt > 0.0 || self.pressure_gc_pending || self.unload_gc.is_some() {
                // Natural debt discounts work already done. During marking it
                // can approach the live object count without ever exceeding it.
                use ruffle_memory::PressureLevel;
                let base = match pressure.level {
                    PressureLevel::Normal => 200,
                    PressureLevel::Moderate => 400,
                    PressureLevel::High | PressureLevel::Critical => 1800,
                };
                let half_heap = arena.metrics().total_gc_count() as f64 / 2.0;
                let backlog =
                    ((debt - GC_BACKLOG_UNITS) / half_heap.max(GC_BACKLOG_UNITS)).clamp(0.0, 1.0);
                let slice = Duration::from_micros(base + ((1800 - base) as f64 * backlog) as u64);
                let started = Instant::now();
                let urgent = self.pressure_gc_pending || debt > GC_BACKLOG_UNITS;
                let sweep_floor = if self.sweep_feedback
                    && debt > GC_BACKLOG_UNITS
                    && !self.pressure_gc_pending
                    && arena.collection_phase() == gc_arena::arena::CollectionPhase::Sweeping
                {
                    sweep_minimum(arena.metrics().last_completed_cycle())
                } else {
                    Duration::ZERO
                };
                let mut collect_until = |deadline| {
                    let expired = || Instant::now() >= deadline;
                    if let Some(request) = request.take().or(self.pressure_collection.take()) {
                        if arena.finish_cycle_until(expired) {
                            request.complete();
                            self.pressure_gc_pending = false;
                        } else {
                            self.pressure_collection = Some(request);
                        }
                    } else if self.unload_gc.is_some() {
                        // Honor the existing work grant even when natural debt
                        // has reached zero. Never block to finish a cycle here.
                        arena.finish_cycle_until(expired);
                    } else {
                        arena.collect_debt_until(expired);
                    }
                };
                if let Some(clock) = &self.frame_budget {
                    // Under sustained pressure, use spare time across multiple updates.
                    // Every individual visit still yields after one small slice.
                    let quota = match (urgent, pressure.level) {
                        (true, PressureLevel::Critical) => (clock.period() / 2).max(slice),
                        (true, PressureLevel::High) => (clock.period() / 3).max(slice),
                        _ => slice,
                    };
                    // A second visit uses only time before the ordinary work
                    // deadline. Each visit retains the same per-slice bound.
                    let quota = if sweep_floor.is_zero() {
                        quota
                    } else {
                        quota.max((clock.period() / 6).min(slice * 2))
                    };
                    let grant = if sweep_floor.is_zero() {
                        clock.grant(Work::Gc, started, quota)
                    } else {
                        clock.grant_sweep(started, quota, sweep_floor)
                    };
                    if let Some(grant) = grant {
                        if !sweep_floor.is_zero()
                            && grant.deadline() > clock.work_deadline().max(started)
                        {
                            self.feedback_grants += 1;
                        }
                        collect_until(grant.deadline().min(started + slice));
                        grant.finish(Instant::now());
                    }
                } else {
                    let deadline = self
                        .tick_deadline
                        .map_or(started + slice, |end| end.min(started + slice));
                    if started < deadline || !self.gc_serviced_this_tick {
                        collect_until(deadline);
                        self.gc_serviced_this_tick = true;
                    }
                }
            }
        }
        let cycle = arena.metrics().last_completed_cycle().number;
        if self.unload_gc.is_some_and(|target| cycle >= target) {
            self.unload_gc = None;
        }
        let completed = cycle != previous_cycle;
        // White weak references stop upgrading as soon as sweeping starts.
        // An explicit collection may start and finish the sweep in this call.
        let refresh_clocks = watch_clocks
            && (completed
                || (!was_sweeping && arena.collection_phase() == CollectionPhase::Sweeping));
        if completed || refresh_clocks {
            arena.mutate(|mc, root| {
                let mut data = root.data.borrow_mut(mc);
                if completed {
                    data.library.prune_dropped_movies();
                    data.avm2.pic_budget.prune_dropped_tables();
                }
                if refresh_clocks {
                    data.timers.refresh_weak_clocks(mc);
                }
            });
        }
        self.gc_memory
            .resize(arena.metrics().total_gc_bytes() as u64);
        if let Some((started, phase_before, objects_before, debt_before)) = before {
            ruffle_render::profile::record_gc(ruffle_render::profile::GcSample {
                nanos: started.elapsed().as_nanos() as u64,
                phase_before,
                phase_after: gc_phase_name(arena.collection_phase()),
                objects_before,
                objects_after: arena.metrics().total_gc_count(),
                debt_before,
                debt_after: arena.metrics().allocation_debt(),
            });
        }
    }

    pub fn flush_shared_objects(&mut self) {
        self.update(|context| {
            if let Some(mut avm1_activation) =
                Activation::try_from_stub(context, ActivationIdentifier::root("[Flush]"))
            {
                for so in avm1_activation.context.avm1_shared_objects.clone().values() {
                    if let Err(e) =
                        crate::avm1::globals::shared_object::flush(&mut avm1_activation, *so, &[])
                    {
                        tracing::error!("Error flushing AVM1 shared object `{:?}`: {:?}", so, e);
                    }
                }
            }

            let mut avm2_activation = Avm2Activation::from_nothing(context);
            for so in avm2_activation.context.avm2_shared_objects.clone().values() {
                if crate::avm2::globals::flash::net::shared_object::flush_impl(
                    &mut avm2_activation,
                    *so,
                    0,
                )
                .is_err()
                {
                    tracing::error!("Error flushing AVM2 shared object");
                }
            }
        });
    }

    /// Update all AVM-based timers (such as created via setInterval).
    /// Returns the approximate amount of time until the next timer tick.
    pub fn update_timers(&mut self, dt: FloatDuration) {
        self.time_til_next_timer =
            self.mutate_with_update_context(|context| Timers::update_timers(context, dt));
    }

    /// Update connected Sockets.
    pub fn update_sockets(&mut self) {
        self.mutate_with_update_context(|context| {
            Sockets::update_sockets(context);
        })
    }

    /// Update connected NetConnections.
    pub fn update_net_connections(&mut self) {
        self.mutate_with_update_context(|context| {
            NetConnections::update_connections(context);
        })
    }

    pub fn set_external_interface_provider(
        &mut self,
        provider: Option<Box<dyn ExternalInterfaceProvider>>,
    ) {
        self.mutate_with_update_context(|context| {
            context.external_interface.set_provider(provider)
        });
    }

    pub fn call_internal_interface(
        &mut self,
        name: &str,
        args: impl IntoIterator<Item = ExternalValue>,
    ) -> ExternalValue {
        self.mutate_with_update_context(|context| {
            if let Some(callback) = context.external_interface.get_callback(name) {
                callback.call(context, name, args)
            } else {
                tracing::warn!("Calling unknown internal interface: {}", name);
                ExternalValue::Null
            }
        })
    }

    pub fn spoofed_url(&self) -> Option<&str> {
        self.spoofed_url.as_deref()
    }

    pub fn compatibility_rules(&self) -> &CompatibilityRules {
        self.resources.rules()
    }

    pub fn log_backend(&self) -> &dyn LogBackend {
        &*self.log
    }

    pub fn max_execution_duration(&self) -> Duration {
        self.max_execution_duration
    }

    pub fn set_max_execution_duration(&mut self, max_execution_duration: Duration) {
        self.max_execution_duration = max_execution_duration
    }

    pub fn callstack(&self) -> StaticCallstack {
        StaticCallstack {
            arena: Rc::downgrade(&self.gc_arena),
        }
    }

    /// Eagerly load any device fonts.
    /// It's preferable to use [UiBackend::load_device_font] for lazy font loading,
    /// but this is for situations where you don't know the names of the fonts you're going to register.
    pub fn register_device_font(&mut self, definition: FontDefinition<'_>) {
        self.mutate_with_update_context(|context| {
            context
                .library
                .register_device_font(context.gc(), context.renderer, definition);
        });
    }

    pub fn set_default_font(&mut self, font: DefaultFont, names: Vec<String>) {
        self.mutate_with_update_context(|context| {
            context.library.set_default_font(font, names);
        });
    }

    pub fn fetch(
        &self,
        request: Request,
        reason: FetchReason,
    ) -> OwnedFuture<Box<dyn SuccessResponse>, ErrorResponse> {
        self.resources
            .fetch(self.navigator.as_ref(), request, reason)
    }

    pub fn fetch_buffered_sound(
        &self,
        request: Request,
    ) -> OwnedFuture<Box<dyn SuccessResponse>, ErrorResponse> {
        self.resources
            .buffered_sound(self.navigator.as_ref(), request)
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.flush_shared_objects();
    }
}

/// Player factory, which can be used to configure the aspects of a Ruffle player.
pub struct PlayerBuilder {
    memory_manager: ruffle_memory::MemoryManager,
    gc_object_allocator: gc_arena::ObjectAllocator,
    movie: Option<SwfMovieData>,

    // Backends
    audio: Option<Box<dyn AudioBackend>>,
    log: Option<Box<dyn LogBackend>>,
    navigator: Option<Box<dyn NavigatorBackend>>,
    renderer: Option<Box<dyn RenderBackend>>,
    storage: Option<Box<dyn StorageBackend>>,
    ui: Option<Box<dyn UiBackend>>,
    video: Option<Box<dyn VideoBackend>>,
    locale: Option<Box<dyn LocaleBackend>>,

    // Notifications
    notification_sender: Option<Sender<PlayerNotification>>,

    // Misc. player configuration
    autoplay: bool,
    align: StageAlign,
    forced_align: bool,
    scale_mode: StageScaleMode,
    forced_scale_mode: bool,
    allow_fullscreen: bool,
    fullscreen: bool,
    letterbox: Letterbox,
    max_execution_duration: Duration,
    viewport_width: u32,
    viewport_height: u32,
    viewport_scale_factor: f64,
    load_behavior: LoadBehavior,
    spoofed_url: Option<String>,
    compatibility_rules: CompatibilityRules,
    gamepad_button_mapping: HashMap<GamepadButton, KeyCode>,
    player_version: Option<u8>,
    player_runtime: PlayerRuntime,
    player_mode: PlayerMode,
    quality: StageQuality,
    page_url: Option<String>,
    frame_rate: Option<f64>,
    external_interface_provider: Option<Box<dyn ExternalInterfaceProvider>>,
    fs_command_provider: Box<dyn FsCommandProvider>,
    #[cfg(feature = "known_stubs")]
    stub_report_output: Option<std::path::PathBuf>,
    avm2_optimizer_enabled: bool,
    #[cfg(feature = "default_font")]
    default_font: bool,
}

impl PlayerBuilder {
    /// Generates the base configuration for creating a player.
    ///
    /// All settings will be at their defaults, and "null" backends will be used. The settings
    /// can be changed by chaining the configuration methods.
    #[inline]
    pub fn new() -> Self {
        Self {
            movie: None,
            memory_manager: ruffle_memory::MemoryManager::process().clone(),
            gc_object_allocator: Default::default(),

            audio: None,
            log: None,
            navigator: None,
            renderer: None,
            storage: None,
            ui: None,
            video: None,
            locale: None,

            notification_sender: None,

            autoplay: false,
            align: StageAlign::default(),
            forced_align: false,
            scale_mode: StageScaleMode::default(),
            forced_scale_mode: false,
            allow_fullscreen: true,
            fullscreen: false,
            // Disable script timeout in debug builds by default.
            letterbox: Letterbox::Fullscreen,
            max_execution_duration: Duration::from_secs(if cfg!(debug_assertions) {
                u64::MAX
            } else {
                15
            }),
            viewport_width: 550,
            viewport_height: 400,
            viewport_scale_factor: 1.0,
            load_behavior: LoadBehavior::Streaming,
            spoofed_url: None,
            compatibility_rules: CompatibilityRules::default(),
            gamepad_button_mapping: HashMap::new(),
            player_version: None,
            player_runtime: PlayerRuntime::default(),
            player_mode: PlayerMode::default(),
            quality: StageQuality::High,
            page_url: None,
            frame_rate: None,
            external_interface_provider: None,
            fs_command_provider: Box::new(NullFsCommandProvider),
            #[cfg(feature = "known_stubs")]
            stub_report_output: None,
            avm2_optimizer_enabled: true,
            #[cfg(feature = "default_font")]
            default_font: true,
        }
    }

    pub fn with_memory_manager(mut self, manager: ruffle_memory::MemoryManager) -> Self {
        self.memory_manager = manager;
        self
    }

    /// Supply the backing storage for this player's GC objects from creation
    /// through final release, including objects kept by weak references.
    #[cfg(feature = "gc_object_allocator")]
    pub fn with_gc_object_allocator(
        mut self,
        allocator: &'static (dyn std::alloc::GlobalAlloc + Sync),
    ) -> Self {
        self.gc_object_allocator = gc_arena::ObjectAllocator::custom(allocator);
        self
    }

    /// Configures the player to play an already-loaded movie.
    #[inline]
    pub fn with_movie(mut self, movie: SwfMovieData) -> Self {
        self.movie = Some(movie);
        self
    }

    /// Sets the audio backend of the player.
    #[inline]
    pub fn with_audio(mut self, audio: impl 'static + AudioBackend) -> Self {
        self.audio = Some(Box::new(audio));
        self
    }

    /// Sets the audio backend of the player.
    #[inline]
    pub fn with_boxed_audio(mut self, audio: Box<dyn AudioBackend>) -> Self {
        self.audio = Some(audio);
        self
    }

    /// Sets the logging backend of the player.
    #[inline]
    pub fn with_log(mut self, log: impl 'static + LogBackend) -> Self {
        self.log = Some(Box::new(log));
        self
    }

    /// Sets the navigator backend of the player.
    #[inline]
    pub fn with_navigator(mut self, navigator: impl 'static + NavigatorBackend) -> Self {
        self.navigator = Some(Box::new(navigator));
        self
    }

    /// Sets the rendering backend of the player.
    #[inline]
    pub fn with_renderer(mut self, renderer: impl 'static + RenderBackend) -> Self {
        self.renderer = Some(Box::new(renderer));
        self
    }

    /// Sets the rendering backend of the player.
    #[inline]
    pub fn with_boxed_renderer(mut self, renderer: Box<dyn RenderBackend>) -> Self {
        self.renderer = Some(renderer);
        self
    }

    /// Sets the storage backend of the player.
    #[inline]
    pub fn with_storage(mut self, storage: Box<dyn StorageBackend>) -> Self {
        self.storage = Some(storage);
        self
    }

    /// Sets the UI backend of the player.
    #[inline]
    pub fn with_ui(mut self, ui: impl 'static + UiBackend) -> Self {
        self.ui = Some(Box::new(ui));
        self
    }

    /// Sets the video backend of the player.
    #[inline]
    pub fn with_video(mut self, video: impl 'static + VideoBackend) -> Self {
        self.video = Some(Box::new(video));
        self
    }

    /// Sets the locale backend of the player.
    #[inline]
    pub fn with_locale(mut self, locale: impl 'static + LocaleBackend) -> Self {
        self.locale = Some(Box::new(locale));
        self
    }

    /// Sets the channel for player notifications.
    #[inline]
    pub fn with_notification_sender(mut self, sender: Sender<PlayerNotification>) -> Self {
        self.notification_sender = Some(sender);
        self
    }

    /// Sets the stage scale mode and optionally prevents movies from changing it.
    #[inline]
    pub fn with_align(mut self, align: StageAlign, force: bool) -> Self {
        self.align = align;
        self.forced_align = force;
        self
    }

    /// Sets whether the movie will start playing immediately upon load.
    #[inline]
    pub fn with_autoplay(mut self, autoplay: bool) -> Self {
        self.autoplay = autoplay;
        self
    }

    /// Sets the letterbox setting for the player.
    #[inline]
    pub fn with_letterbox(mut self, letterbox: Letterbox) -> Self {
        self.letterbox = letterbox;
        self
    }

    /// Sets the maximum execution time of ActionScript code.
    #[inline]
    pub fn with_max_execution_duration(mut self, duration: Duration) -> Self {
        self.max_execution_duration = duration;
        self
    }

    /// Sets the dimensions of the stage.
    #[inline]
    pub fn with_viewport_dimensions(
        mut self,
        width: u32,
        height: u32,
        dpi_scale_factor: f64,
    ) -> Self {
        self.viewport_width = width;
        self.viewport_height = height;
        self.viewport_scale_factor = dpi_scale_factor;
        self
    }

    /// Sets the stage scale mode and optionally prevents movies from changing it.
    #[inline]
    pub fn with_scale_mode(mut self, scale: StageScaleMode, force: bool) -> Self {
        self.scale_mode = scale;
        self.forced_scale_mode = force;
        self
    }

    /// Sets whether the stage is fullscreen.
    pub fn with_fullscreen(mut self, fullscreen: bool) -> Self {
        self.fullscreen = fullscreen;
        self
    }

    /// Sets the default stage quality
    pub fn with_quality(mut self, quality: StageQuality) -> Self {
        self.quality = quality;
        self
    }

    /// Configures how the root movie should be loaded.
    pub fn with_load_behavior(mut self, load_behavior: LoadBehavior) -> Self {
        self.load_behavior = load_behavior;
        self
    }

    /// Sets the root SWF URL provided to ActionScript.
    pub fn with_spoofed_url(mut self, url: Option<String>) -> Self {
        self.spoofed_url = url;
        self
    }

    /// Sets the compatibility rules to use with this movie.
    pub fn with_compatibility_rules(mut self, compatibility_rules: CompatibilityRules) -> Self {
        self.compatibility_rules = compatibility_rules;
        self
    }

    /// Configures the target player version.
    pub fn with_player_version(mut self, version: Option<u8>) -> Self {
        self.player_version = version;
        self
    }

    /// Configures the player runtime (default is `PlayerRuntime::FlashPlayer`)
    pub fn with_player_runtime(mut self, runtime: PlayerRuntime) -> Self {
        self.player_runtime = runtime;
        self
    }

    /// Configures the player mode (default is `PlayerMode::Release`)
    pub fn with_player_mode(mut self, mode: PlayerMode) -> Self {
        self.player_mode = mode;
        self
    }

    // Configure the embedding page's URL (if applicable)
    pub fn with_page_url(mut self, page_url: Option<String>) -> Self {
        self.page_url = page_url;
        self
    }

    /// Sets and locks the player's frame rate. If None is provided, this has no effect.
    pub fn with_frame_rate(mut self, frame_rate: Option<f64>) -> Self {
        self.frame_rate = frame_rate;
        self
    }

    /// Adds an External Interface provider for movies to communicate with
    pub fn with_external_interface(mut self, provider: Box<dyn ExternalInterfaceProvider>) -> Self {
        self.external_interface_provider = Some(provider);
        self
    }

    /// Adds an FSCommand implementation for movies to communicate with
    pub fn with_fs_commands(mut self, provider: Box<dyn FsCommandProvider>) -> Self {
        self.fs_command_provider = provider;
        self
    }

    pub fn with_gamepad_button_mapping(mut self, mapping: HashMap<GamepadButton, KeyCode>) -> Self {
        self.gamepad_button_mapping = mapping;
        self
    }

    #[cfg(feature = "known_stubs")]
    /// Sets the output path for the stub report. When set, the player
    /// will write the report to this path and exit the process.
    pub fn with_stub_report_output(mut self, output: std::path::PathBuf) -> Self {
        self.stub_report_output = Some(output);
        self
    }

    pub fn with_avm2_optimizer_enabled(mut self, value: bool) -> Self {
        self.avm2_optimizer_enabled = value;
        self
    }

    #[cfg(feature = "default_font")]
    pub fn with_default_font(mut self, value: bool) -> Self {
        self.default_font = value;
        self
    }

    fn create_gc_root<'gc>(
        gc_context: &'gc Mutation<'gc>,
        player_version: u8,
        player_runtime: PlayerRuntime,
        fullscreen: bool,
        external_interface_provider: Option<Box<dyn ExternalInterfaceProvider>>,
        fs_command_provider: Box<dyn FsCommandProvider>,
    ) -> GcRoot<'gc> {
        let mut interner = AvmStringInterner::new(gc_context);
        let (avm1, avm2) = {
            // SAFETY: Extending this borrow to `'gc` is sound, as the result of this
            // block implements `Collect`, preventing any `&'gc _` outliving it.
            let interner: &'gc mut _ = unsafe { &mut *(&mut interner as *mut _) };
            let mut init = StringContext::from_parts(gc_context, interner);
            (
                Avm1::new(&mut init, player_version),
                Avm2::new(&mut init, player_version, player_runtime),
            )
        };

        let fake_movie = SwfMovie::new(gc_context, SwfMovieData::empty(player_version, None));

        let data = GcRootData {
            audio_manager: AudioManager::new(),
            action_queue: ActionQueue::new(),
            avm1,
            avm2,
            interner,
            current_context_menu: None,
            drag_object: None,
            external_interface: ExternalInterface::new(
                external_interface_provider,
                fs_command_provider,
            ),
            library: Library::empty(),
            load_manager: LoadManager::new(),
            mouse_data: MouseData {
                custom_cursors: FnvHashSet::default(),
                current_custom_cursor: None,
                hovered: None,
                pressed: None,
                right_pressed: None,
                middle_pressed: None,
                forced_cursor: None,
                updating_drop_target: false,
            },
            avm1_shared_objects: HashMap::new(),
            avm2_shared_objects: HashMap::new(),
            stage: Stage::empty(gc_context, fullscreen, fake_movie),
            root_swf: fake_movie,
            timers: Timers::new(),
            unbound_text_fields: Vec::new(),
            stream_manager: StreamManager::new(),
            sockets: Sockets::empty(),
            net_connections: NetConnections::default(),
            local_connections: LocalConnections::empty(),
            orphan_manager: OrphanManager::default(),
            dynamic_root: DynamicRootSet::new(gc_context),
            post_frame_callbacks: Vec::new(),
            shader_job_queue: ShaderJobQueue::default(),
            pending_shader_jobs: VecDeque::new(),
            active_shader_jobs: VecDeque::new(),
        };

        GcRoot {
            avm2_callstack: data.avm2.call_stack(),
            data: GcRefLock::new(gc_context, data.into()),
        }
    }

    /// Builds the player, wiring up the backends and configuring the specified settings.
    pub fn build(self) -> PlayerSession {
        self.build_session()
    }

    /// A headless session owns its executor until the host drops the session.
    pub fn build_session(self) -> PlayerSession {
        self.build_session_with_executor(crate::backend::tasks::LocalExecutor::new())
    }

    /// Keeps navigator and VM futures on the host's single ordered local executor.
    pub fn build_session_with_executor(
        self,
        executor: crate::backend::tasks::LocalExecutor,
    ) -> PlayerSession {
        let player = self.build_with_spawner(executor.spawner());
        PlayerSession { player, executor }
    }

    pub fn build_with_spawner(
        self,
        spawner: impl crate::backend::tasks::TaskSpawner + 'static,
    ) -> Arc<Mutex<Player>> {
        let scope = self.memory_manager.player();
        scope.enter(|| self.build_in_scope(spawner, &scope))
    }

    fn build_in_scope(
        self,
        spawner: impl crate::backend::tasks::TaskSpawner + 'static,
        scope: &ruffle_memory::MemoryScope,
    ) -> Arc<Mutex<Player>> {
        use crate::backend::*;
        use ruffle_video::null;
        let audio = self
            .audio
            .unwrap_or_else(|| Box::new(audio::NullAudioBackend::new()));
        let log = self
            .log
            .unwrap_or_else(|| Box::new(log::NullLogBackend::new()));
        let mut navigator = self
            .navigator
            .unwrap_or_else(|| Box::new(navigator::FileNavigator::default()));
        navigator.set_memory_scope(scope);
        let renderer = self.renderer.unwrap_or_else(|| {
            Box::new(NullRenderer::new(ViewportDimensions {
                width: self.viewport_width,
                height: self.viewport_height,
                scale_factor: self.viewport_scale_factor,
            }))
        });
        if let Some(device) = renderer.memory_device() {
            self.memory_manager.register_device(device);
        }
        let storage = self
            .storage
            .unwrap_or_else(|| Box::new(storage::MemoryStorageBackend::new()));
        let ui = self
            .ui
            .unwrap_or_else(|| Box::new(ui::NullUiBackend::new()));
        let video = self
            .video
            .unwrap_or_else(|| Box::new(null::NullVideoBackend::new()));
        let locale = self
            .locale
            .unwrap_or_else(|| Box::new(locale::DefaultLocaleBackend::new()));

        let player_version = self.player_version.unwrap_or(DEFAULT_PLAYER_VERSION);
        let language = ui.language();

        // Instantiate the player.
        let frame_rate = self.frame_rate.unwrap_or(12.0);
        let forced_frame_rate = self.frame_rate.is_some();
        let player = Arc::new_cyclic(|self_ref| {
            Mutex::new(Player {
                gc_memory: scope.track(ruffle_memory::MemoryKind::GcHeap, 0),
                external_gc: ExternalGcPacing::default(),
                full_gc_requested: false,
                pressure_gc_pending: false,
                unload_gc: None,
                pressure_collection: None,
                tick_deadline: None,
                frame_budget: None,
                first_logic_start: None,
                gc_serviced_this_tick: false,
                sweep_feedback: false,
                feedback_grants: 0,
                idle_sweep_visits: 0,
                idle_sweep_time: Duration::ZERO,
                idle_sweep_freed: 0,
                render_epoch: 0,
                snapshots: Default::default(),
                // Backends
                audio,
                log,
                navigator,
                task_spawner: Box::new(spawner),
                renderer,
                storage,
                ui,
                video,
                locale,

                // SWF info
                current_frame: None,

                // Timing
                frame_rate,
                forced_frame_rate,
                frame_phase: Default::default(),
                frame_accumulator: FloatDuration::ZERO,
                recent_run_frame_timings: VecDeque::with_capacity(10),
                start_time: Instant::now(),
                playback: Default::default(),
                host_playback: Default::default(),
                time_offset: 0,
                time_til_next_timer: None,
                max_execution_duration: self.max_execution_duration,
                actions_since_timeout_check: 0,

                // Input
                input: InputManager::new(self.gamepad_button_mapping),
                mouse_in_stage: true,
                mouse_position: Point::ZERO,
                mouse_cursor: MouseCursor::Arrow,
                mouse_cursor_needs_check: false,

                // Misc. state
                // TODO: AVM1 and AVM2 use separate RNGs (though algorithm is same), so this is technically incorrect.
                // See: https://github.com/ruffle-rs/ruffle/issues/20244
                rng: AvmRng::default(),
                system: SystemProperties::new(language),
                page_url: self.page_url.clone(),
                transform_stack: TransformStack::new(),
                instance_counter: 0,
                player_version,
                player_runtime: self.player_runtime,
                player_mode: self.player_mode,
                cache_mouse_pick_masks: false,
                cache_pick_transforms: false,
                skip_redundant_place_notifications: std::env::var_os(
                    "RUFFLE_PLACEOBJECT_SAME_VALUE",
                )
                .as_deref()
                    == Some("1".as_ref()),
                run_state: if self.autoplay {
                    RunState::Playing
                } else {
                    RunState::Suspended
                },
                needs_render: true,
                self_reference: self_ref.clone(),
                load_behavior: self.load_behavior,
                spoofed_url: self.spoofed_url.clone(),
                resources: Resources::new(self.compatibility_rules.clone()),
                stub_tracker: StubCollection::new(),
                notification_sender: self.notification_sender,
                #[cfg(feature = "egui")]
                debug_ui: Default::default(),

                // GC data
                gc_arena: Rc::new(RefCell::new(GcArena::new_in(
                    self.gc_object_allocator,
                    |gc_context| {
                        // SWF loading creates large buffers outside the arena. Wake the incremental
                        // collector sooner instead of waiting for the number of small AVM objects to double.
                        gc_context.metrics().set_pacing(gc_arena::metrics::Pacing {
                            sleep_factor: 0.15,
                            ..Default::default()
                        });
                        Self::create_gc_root(
                            gc_context,
                            player_version,
                            self.player_runtime,
                            self.fullscreen,
                            self.external_interface_provider,
                            self.fs_command_provider,
                        )
                    },
                ))),
            })
        });

        // Finalize configuration and load the movie.
        let mut player_lock = player.lock().unwrap();

        #[cfg(feature = "default_font")]
        if self.default_font {
            use crate::font::FontFileData;
            use flate2::read::DeflateDecoder;
            use std::io::Read;

            let mut data = Vec::new();
            let mut decoder = DeflateDecoder::new(FALLBACK_DEVICE_FONT);
            decoder
                .read_to_end(&mut data)
                .expect("default font decompression must succeed");

            player_lock.register_device_font(FontDefinition::FontFile {
                name: "Noto Sans".into(),
                is_bold: false,
                is_italic: false,
                data: FontFileData::new(data),
                index: 0,
            });

            player_lock.set_default_font(DefaultFont::Sans, vec!["Noto Sans".to_string()]);
            player_lock.set_default_font(DefaultFont::Serif, vec!["Noto Sans".to_string()]);
            player_lock.set_default_font(DefaultFont::Typewriter, vec!["Noto Sans".to_string()]);
            player_lock.set_default_font(
                DefaultFont::JapaneseGothicMono,
                vec!["Noto Sans".to_string()],
            );
            player_lock
                .set_default_font(DefaultFont::JapaneseGothic, vec!["Noto Sans".to_string()]);
            player_lock
                .set_default_font(DefaultFont::JapaneseMincho, vec!["Noto Sans".to_string()]);
        }

        player_lock.mutate_with_update_context(|context| {
            if !self.avm2_optimizer_enabled {
                tracing::warn!(
                    "AVM2 optimizer disabled, some bytecode verification will be missing"
                );
            }

            context
                .avm2
                .set_optimizer_enabled(self.avm2_optimizer_enabled);
            Avm1::load_player_globals(context);
            Avm2::load_player_globals(context);

            let stage = context.stage;
            stage.set_align(context, self.align);
            stage.set_forced_align(self.forced_align);
            stage.set_scale_mode(context, self.scale_mode, false);
            stage.set_forced_scale_mode(self.forced_scale_mode);
            stage.set_allow_fullscreen(self.allow_fullscreen);
            stage.post_instantiation(context, None, Instantiator::Movie, false);
            stage.build_matrices(context);
            #[cfg(feature = "known_stubs")]
            if let Some(stub_path) = self.stub_report_output {
                crate::avm2::specification::capture_specification(context, &stub_path);
            }
        });
        player_lock.audio.set_frame_rate(frame_rate);
        player_lock.set_letterbox(self.letterbox);
        player_lock.set_quality(self.quality);
        player_lock.set_viewport_dimensions(ViewportDimensions {
            width: self.viewport_width,
            height: self.viewport_height,
            scale_factor: self.viewport_scale_factor,
        });
        if let Some(mut movie) = self.movie {
            if let Some(url) = self.spoofed_url.clone() {
                movie.set_url(url);
            }
            player_lock.mutate_with_update_context(|context| {
                context.set_root_movie(movie);
            });
        }
        drop(player_lock);
        player
    }
}

impl Default for PlayerBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Collect)]
#[collect(no_drop)]
pub struct DragObject<'gc> {
    /// The display object being dragged.
    pub display_object: DisplayObject<'gc>,

    /// The last seen mouse position.
    #[collect(require_static)]
    pub last_mouse_position: Point<Twips>,

    /// Whether the dragged object is locked to the center of the mouse position, or locked to the
    /// point where the user first clicked it.
    #[collect(require_static)]
    pub lock_center: bool,

    /// The bounding rectangle where the clip will be maintained.
    #[collect(require_static)]
    pub constraint: Rectangle<Twips>,
}

fn run_mouse_pick<'gc>(
    context: &mut UpdateContext<'gc>,
    require_button_mode: bool,
) -> Option<InteractiveObject<'gc>> {
    crate::display_object::snapshot::with_pick_transforms(context.cache_pick_transforms, || {
        context.stage.iter_render_list().rev().find_map(|level| {
            level.as_interactive().and_then(|l| {
                if l.as_displayobject().movie().is_action_script_3() {
                    let pick = l
                        .mouse_pick_avm2(context, *context.mouse_position, require_button_mode)
                        .combine_with_parent(context.stage.into());

                    if let Avm2MousePick::Hit(target) = pick {
                        if target == context.stage.into() {
                            // The caller does not expect the stage to be the target, instead return
                            // None. We can end up here because the root objects of stages and
                            // loaders do not accept hit events. (handled by combine_with_parent)
                            return None;
                        }
                        Some(target)
                    } else {
                        None
                    }
                } else {
                    l.mouse_pick_avm1(context, *context.mouse_position, require_button_mode)
                }
            })
        })
    })
}

#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub enum PlayerRuntime {
    #[default]
    FlashPlayer,
    AIR,
}

impl fmt::Display for PlayerRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PlayerRuntime::AIR => "air",
            PlayerRuntime::FlashPlayer => "flash_player",
        })
    }
}

pub struct ParseEnumError;

impl FromStr for PlayerRuntime {
    type Err = ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let player_runtime = match s {
            "air" => PlayerRuntime::AIR,
            "flash_player" => PlayerRuntime::FlashPlayer,
            _ => return Err(ParseEnumError),
        };
        Ok(player_runtime)
    }
}

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub enum PlayerMode {
    /// Represents the release version of Flash Player, i.e. flashplayer.
    #[default]
    Release,

    /// Represents the debug version of Flash Player, i.e. flashplayerdebugger.
    Debug,
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::error::{RenderFailure, RenderFailureKind};

    #[test]
    fn frame_scripts_survive_marking_and_release_only_unregistered_targets() {
        use crate::avm2::object::{ScriptObject, ScriptObjectData};
        use crate::display_object::MovieClip;
        use gc_arena::{Gc, GcWeak};

        let owner = PlayerBuilder::new().build();
        let mut player = owner.lock().unwrap();
        let clip = player.mutate_with_update_context(|ctx| {
            let mc = ctx.gc();
            let movie = SwfMovie::new(mc, SwfMovieData::empty(10, None));
            ctx.dynamic_root
                .stash::<Rootable![MovieClip<'_>]>(mc, Gc::new(mc, MovieClip::new(movie, mc)))
        });
        let mut targets = Vec::new();
        // Install after marking across the inline, pair, dense and sparse layouts.
        for frame in [1, 2, 3, 145] {
            assert!(player.gc_arena.borrow_mut().finish_marking().is_some());
            let weak = player.mutate_with_update_context(|ctx| {
                let mc = ctx.gc();
                let target = ScriptObject(Gc::new(
                    mc,
                    ScriptObjectData::new(ctx.avm2.classes().object),
                ));
                ctx.dynamic_root.fetch(&clip).register_frame_script(
                    frame,
                    Some(target.into()),
                    ctx,
                );
                ctx.dynamic_root
                    .stash::<Rootable![GcWeak<'_, ScriptObjectData<'_>>]>(
                        mc,
                        Gc::new(mc, Gc::downgrade(target.0)),
                    )
            });
            player.gc_arena.borrow_mut().finish_cycle();
            targets.push(weak);
            player.enter_arena(|mc, root, _| {
                assert!(
                    targets
                        .iter()
                        .all(|w| root.dynamic_root.fetch(w).upgrade(mc).is_some())
                );
            });
        }
        for (removed, frame) in [1, 2, 3, 145].into_iter().enumerate() {
            player.mutate_with_update_context(|ctx| {
                ctx.dynamic_root
                    .fetch(&clip)
                    .register_frame_script(frame, None, ctx);
            });
            player.gc_arena.borrow_mut().finish_cycle();
            player.enter_arena(|mc, root, _| {
                for (index, w) in targets.iter().enumerate() {
                    assert_eq!(
                        root.dynamic_root.fetch(w).upgrade(mc).is_some(),
                        index > removed
                    );
                }
            });
        }
    }

    #[test]
    fn writes_to_marked_display_slots_trace_only_the_current_target() {
        use crate::avm2::Value;
        use crate::avm2::object::{ScriptObject, ScriptObjectData, StageObject, TObject};
        use crate::display_object::Graphic;
        use gc_arena::{Gc, GcWeak};

        let owner = PlayerBuilder::new().build();
        let mut player = owner.lock().unwrap();
        let (receiver, id) = player.mutate_with_update_context(|ctx| {
            let class = ctx.avm2.classes().shape;
            let shape = Graphic::empty(ctx);
            let mc = ctx.gc();
            let receiver = StageObject::for_display_object(mc, shape.into(), class);
            let id = class
                .instance_vtable()
                .slot_table()
                .iter()
                .position(|slot| matches!(slot.default_value, Value::Null))
                .unwrap();
            (
                ctx.dynamic_root
                    .stash::<Rootable![StageObject<'_>]>(mc, Gc::new(mc, receiver)),
                id,
            )
        });
        // Exercise both the initial allocation and a write to the existing slot array.
        let mut targets = Vec::new();
        for _ in 0..2 {
            assert!(player.gc_arena.borrow_mut().finish_marking().is_some());
            let weak = player.enter_arena(|mc, root, _| {
                let target = ScriptObject(Gc::new(
                    mc,
                    ScriptObjectData::new(root.avm2.classes().object),
                ));
                root.dynamic_root.fetch(&receiver).base().set_slot(
                    id,
                    Value::Object(target.into()),
                    mc,
                );
                root.dynamic_root
                    .stash::<Rootable![GcWeak<'_, ScriptObjectData<'_>>]>(
                        mc,
                        Gc::new(mc, Gc::downgrade(target.0)),
                    )
            });
            player
                .gc_arena
                .borrow_mut()
                .finish_marking()
                .unwrap()
                .finalize(|fc, root| {
                    assert!(
                        !root.data.borrow().dynamic_root.fetch(&weak).is_dead(fc),
                        "the slot write must mark its new target during the same collection cycle"
                    );
                });
            player.gc_arena.borrow_mut().finish_cycle();
            targets.push(weak);
        }
        // The previous target may have already been marked before the overwrite.
        player.gc_arena.borrow_mut().finish_cycle();
        player.enter_arena(|mc, root, _| {
            assert!(root.dynamic_root.fetch(&targets[0]).upgrade(mc).is_none());
            let target = root.dynamic_root.fetch(&targets[1]).upgrade(mc).unwrap();
            assert!(
                matches!(root.dynamic_root.fetch(&receiver).base().get_slot(id),
                Value::Object(o) if Gc::ptr_eq(target,o.gc_base()))
            );
        });
    }

    #[test]
    fn sweep_feedback_only_addresses_large_numbers_of_post_cursor_allocations() {
        use gc_arena::metrics::CompletedCycle;
        let mut c = CompletedCycle {
            number: 4,
            objects: 3_000_000,
            remembered: 2_000_000,
            ..Default::default()
        };
        assert_eq!(sweep_minimum(c), Duration::ZERO);
        c.objects = 4_000_000;
        assert_eq!(sweep_minimum(c), Duration::from_micros(325));
        c.objects = 8_000_000;
        assert_eq!(sweep_minimum(c), Duration::from_micros(650));
        c.remembered = 3;
        assert_eq!(sweep_minimum(c), Duration::ZERO);
    }

    #[test]
    fn idle_sweep_does_not_start_marking_and_preserves_live_objects() {
        let mut arena =
            gc_arena::Arena::<gc_arena::Rootable![Option<gc_arena::Gc<'_, u64>>]>::new(|_| None);
        arena.mutate_root(|mc, root| {
            *root = Some(gc_arena::Gc::new(mc, 17));
            for _ in 0..32000 {
                gc_arena::Gc::new(mc, 1u64);
            }
        });
        assert!(!arena.sweep_until(|| false));
        arena.finish_marking().unwrap().start_sweeping();
        let before = arena.metrics().total_gc_count();
        assert!(!arena.sweep_until(|| true));
        assert_eq!(arena.metrics().total_gc_count(), before);
        let mut checks = 0;
        assert!(arena.sweep_until(|| {
            checks += 1;
            checks > 8
        }));
        let after = arena.metrics().total_gc_count();
        assert!(after < before && before - after <= 8);
        arena.finish_cycle();
        arena.mutate(|_, root| assert_eq!(**root.as_ref().unwrap(), 17));
        assert_eq!(arena.metrics().total_gc_count(), 1);
    }

    #[test]
    fn idle_time_releases_already_marked_garbage_after_allocation_stops() {
        use crate::avm2::{bytearray::ByteArrayStorage, object::ByteArrayObject};
        use gc_arena::arena::CollectionPhase;
        use ruffle_memory::{MemoryKind, MemoryManager};
        let manager = MemoryManager::new(128 << 20);
        let session = PlayerBuilder::new()
            .with_memory_manager(manager.clone())
            .build();
        let mut player = session.lock().unwrap();
        let byte_arrays = || {
            manager.snapshot().players[0]
                .active
                .get(&MemoryKind::ByteArray)
                .copied()
                .unwrap_or(0)
        };
        player.gc_arena.borrow_mut().finish_cycle();
        let baseline = byte_arrays();
        // The few GC headers do not incur debt proportional to their 8 MiB of
        // native backing. After a burst the movie can stop allocating entirely.
        player.mutate_with_update_context(|context| {
            for _ in 0..256 {
                let storage = ByteArrayStorage::from_vec(context, vec![42; 32 * 1024]);
                ByteArrayObject::from_storage(context, storage);
            }
        });
        assert_eq!(byte_arrays() - baseline, 8 << 20);
        let cycle = {
            let mut arena = player.gc_arena.borrow_mut();
            arena.finish_marking().unwrap().start_sweeping();
            assert_eq!(arena.metrics().allocation_debt(), 0.0);
            assert!(!arena.pay_sweep_debt_until(|| false));
            arena.metrics().last_completed_cycle().number
        };
        let period = Duration::from_millis(16);
        let start = Instant::now();
        let mut scheduler = ruffle_scheduler::FrameScheduler::new(period);
        let before = player.gc_object_count();
        // No available time must leave the sweep cursor in place.
        player.advance_idle_sweep(&scheduler.begin_wake(start), start, IdleSweep::FinishCycle);
        assert_eq!(player.gc_object_count(), before);
        // The default debt-driven policy still leaves zero-debt work for a later cycle.
        player.pay_idle_sweep(&scheduler.begin_wake(start), start + period);
        assert_eq!(player.gc_object_count(), before);
        for n in 1..=256 {
            let wake = start + period * n;
            let budget = scheduler.begin_wake(wake);
            player.advance_idle_sweep(&budget, wake + period, IdleSweep::FinishCycle);
            if player.gc_arena.borrow().collection_phase() == CollectionPhase::Sleeping {
                break;
            }
        }
        assert!(
            player.gc_object_count() <= before - 256,
            "idle waits left unreachable objects in an already marked heap"
        );
        assert_eq!(byte_arrays(), baseline);
        let finished = player.gc_arena.borrow().metrics().last_completed_cycle();
        assert_eq!(finished.number, cycle + 1);
        let wake = start + period * 257;
        player.advance_idle_sweep(
            &scheduler.begin_wake(wake),
            wake + period,
            IdleSweep::FinishCycle,
        );
        assert_eq!(
            player.gc_arena.borrow().collection_phase(),
            CollectionPhase::Sleeping
        );
        assert_eq!(
            player.gc_arena.borrow().metrics().last_completed_cycle(),
            finished
        );
    }

    #[test]
    fn completed_sweep_separates_newborn_objects_from_the_visited_heap() {
        let mut arena = gc_arena::Arena::<gc_arena::Rootable![gc_arena::Gc<'_, u32>]>::new(|mc| {
            gc_arena::Gc::new(mc, 17)
        });
        arena.mutate(|mc, _| {
            for _ in 0..40 {
                gc_arena::Gc::new(mc, 19u32);
            }
        });
        arena.finish_marking().unwrap().start_sweeping();
        arena.mutate(|mc, _| {
            for _ in 0..32 {
                gc_arena::Gc::new(mc, 21u32);
            }
        });
        arena.finish_cycle();
        let first = arena.metrics().last_completed_cycle();
        assert_eq!((first.remembered, first.objects, first.freed), (1, 33, 40));
        arena.finish_cycle();
        let next = arena.metrics().last_completed_cycle();
        assert_eq!((next.remembered, next.objects, next.freed), (1, 1, 32));
        arena.mutate(|_, root| assert_eq!(**root, 17));
    }

    #[test]
    fn cycle_sample_keeps_completed_sweep_separate_from_current_allocations() {
        let mut arena =
            gc_arena::Arena::<gc_arena::Rootable![Option<gc_arena::Gc<'_, u64>>]>::new(|_| None);
        assert_eq!(arena.metrics().last_completed_cycle().number, 0);
        arena.mutate_root(|mc, root| {
            *root = Some(gc_arena::Gc::new(mc, 7));
            gc_arena::Gc::new(mc, [3u8; 128]);
        });
        arena.finish_cycle();
        let sweep = arena.metrics().last_completed_cycle();
        assert_eq!(
            (sweep.number, sweep.objects, sweep.allocated, sweep.freed),
            (1, 1, 2, 1)
        );
        assert_eq!(sweep.bytes, arena.metrics().total_gc_bytes());
        arena.mutate(|mc, _| {
            gc_arena::Gc::new(mc, 1u32);
        });
        assert_eq!(arena.metrics().last_completed_cycle(), sweep);
        arena.mutate_root(|_, root| *root = None);
        arena.finish_cycle();
        let empty = arena.metrics().last_completed_cycle();
        assert_eq!(
            (
                empty.number,
                empty.objects,
                empty.bytes,
                empty.allocated,
                empty.freed
            ),
            (2, 0, 0, 1, 2)
        );
    }

    #[test]
    fn allocation_burst_leaves_work_for_later_updates_and_explicit_gc_can_finish() {
        let session = PlayerBuilder::new().build();
        let mut player = session.lock().unwrap();
        player.gc_arena.borrow_mut().finish_cycle();
        player.update(|context| {
            for _ in 0..32_768 {
                gc_arena::Gc::new(context.gc(), 42_u32);
            }
        });
        let debt = || player.gc_arena.borrow().metrics().allocation_debt();
        assert!(
            debt() > 0.0,
            "a burst consumed its entire GC debt in one update"
        );
        let initial = debt();
        player.update(|_| {});
        assert!(player.gc_arena.borrow().metrics().allocation_debt() < initial);

        player.request_full_gc();
        player.update(|_| {});
        assert_eq!(player.gc_arena.borrow().metrics().allocation_debt(), 0.0);
    }

    #[test]
    fn explicit_gc_rechecks_objects_marked_before_a_critical_pressure_hint() {
        use gc_arena::{Gc, GcWeak};
        let manager = ruffle_memory::MemoryManager::new(256 << 20);
        let session = PlayerBuilder::new()
            .with_memory_manager(manager.clone())
            .build();
        let mut player = session.lock().unwrap();
        player.gc_arena.borrow_mut().finish_cycle();
        let (strong, weak) = player.mutate_with_update_context(|c| {
            let gc = c.gc();
            let value = Gc::new(gc, 42_u32);
            (
                c.dynamic_root.stash::<Rootable![u32]>(gc, value),
                c.dynamic_root
                    .stash::<Rootable![GcWeak<'_, u32>]>(gc, Gc::new(gc, Gc::downgrade(value))),
            )
        });
        assert!(player.gc_arena.borrow_mut().finish_marking().is_some());
        drop(strong);
        manager.notify_pressure(ruffle_memory::PressureLevel::Critical);
        player.request_full_gc();
        player.update(|_| {});
        player.mutate_with_update_context(|c| {
            assert!(c.dynamic_root.fetch(&weak).upgrade(c.gc()).is_none());
        });
    }

    #[test]
    fn unload_finishes_a_fresh_cycle_without_debt_or_a_blocking_checkpoint() {
        use gc_arena::{Gc, GcWeak};
        let session = PlayerBuilder::new().build();
        let mut player = session.lock().unwrap();
        player.gc_arena.borrow_mut().finish_cycle();
        let (strong, weak) = player.mutate_with_update_context(|c| {
            let gc = c.gc();
            let value = Gc::new(gc, 42_u32);
            (
                c.dynamic_root.stash::<Rootable![u32]>(gc, value),
                c.dynamic_root
                    .stash::<Rootable![GcWeak<'_, u32>]>(gc, Gc::new(gc, Gc::downgrade(value))),
            )
        });
        assert!(player.gc_arena.borrow_mut().finish_marking().is_some());
        drop(strong);
        let period = Duration::from_millis(16);
        let mut scheduler = ruffle_scheduler::FrameScheduler::new(period);
        let start = Instant::now();
        let expired = scheduler.begin_wake(start - 2 * period);
        let target = player.unload_gc_target();
        player.request_unload_gc(target);
        player.set_frame_budget(expired.clone());
        player.collect_garbage();
        assert_eq!(expired.usage(Work::Gc).units, 0);
        assert!(!player.unload_gc_complete(target));
        for i in 1..=2000 {
            player.set_frame_budget(scheduler.begin_wake(start + i * period));
            {
                let arena = player.gc_arena.borrow();
                let metrics = arena.metrics();
                metrics.adjust_debt(-metrics.allocation_debt());
            }
            player.collect_garbage();
            if player.unload_gc_complete(target) {
                break;
            }
        }
        assert!(player.unload_gc_complete(target));
        player.mutate_with_update_context(|c| {
            assert!(c.dynamic_root.fetch(&weak).upgrade(c.gc()).is_none());
        });
        player.request_unload_gc(target);
        assert!(player.unload_gc.is_none());
    }

    #[test]
    fn a_critical_pressure_hint_completes_one_cycle_across_realtime_budgets_without_debt() {
        use gc_arena::{Gc, GcWeak, arena::CollectionPhase};
        let manager = ruffle_memory::MemoryManager::new(256 << 20);
        let session = PlayerBuilder::new()
            .with_memory_manager(manager.clone())
            .build();
        let mut player = session.lock().unwrap();
        player.gc_arena.borrow_mut().finish_cycle();
        let weak = player.mutate_with_update_context(|c| {
            let gc = c.gc();
            let value = Gc::new(gc, 42_u32);
            let weak = c
                .dynamic_root
                .stash::<Rootable![GcWeak<'_, u32>]>(gc, Gc::new(gc, Gc::downgrade(value)));
            for _ in 0..131_072 {
                Gc::new(gc, 0_u32);
            }
            gc.metrics().adjust_debt(-gc.metrics().allocation_debt());
            weak
        });
        assert_eq!(player.gc_arena.borrow().metrics().allocation_debt(), 0.0);
        manager.notify_pressure(ruffle_memory::PressureLevel::Critical);
        let period = Duration::from_millis(16);
        let mut scheduler = ruffle_scheduler::FrameScheduler::new(period);
        let start = Instant::now();
        let expired = scheduler.begin_wake(start - 2 * period);
        player.set_frame_budget(expired.clone());
        player.update(|_| {});
        player.mutate_with_update_context(|c| {
            assert!(
                c.dynamic_root.fetch(&weak).upgrade(c.gc()).is_some(),
                "critical pressure bypassed an exhausted frame budget"
            );
        });
        assert_eq!(expired.usage(Work::Gc).units, 0);
        for i in 1..=2000 {
            let budget = scheduler.begin_wake(start + i * period);
            player
                .tick_with_budget(FloatDuration::ZERO, budget.clone())
                .unwrap();
            assert!(
                budget.usage(Work::Gc).units > 0,
                "pressure collection stalled with zero allocation debt"
            );
            if player.gc_arena.borrow().collection_phase() == CollectionPhase::Sleeping {
                player.mutate_with_update_context(|c| {
                    assert!(c.dynamic_root.fetch(&weak).upgrade(c.gc()).is_none());
                });
                let next = scheduler.begin_wake(start + (i + 1) * period);
                player
                    .tick_with_budget(FloatDuration::ZERO, next.clone())
                    .unwrap();
                assert_eq!(next.usage(Work::Gc).units, 0);
                return;
            }
        }
        panic!("the forced pressure cycle never completed");
    }

    #[test]
    fn a_playing_arena_can_take_over_pressure_when_another_arena_stops() {
        use gc_arena::{Gc, GcWeak};
        for first_has_budget in [false, true] {
            let manager = ruffle_memory::MemoryManager::new(256 << 20);
            let first = PlayerBuilder::new()
                .with_memory_manager(manager.clone())
                .build();
            let second = PlayerBuilder::new()
                .with_memory_manager(manager.clone())
                .build();
            let mut first = first.lock().unwrap();
            first.set_is_playing(true);
            let mut second = second.lock().unwrap();
            first.gc_arena.borrow_mut().finish_cycle();
            second.gc_arena.borrow_mut().finish_cycle();
            first.mutate_with_update_context(|c| {
                for _ in 0..131_072 {
                    Gc::new(c.gc(), 42_u32);
                }
                c.gc()
                    .metrics()
                    .adjust_debt(-c.gc().metrics().allocation_debt());
            });
            let weak = second.mutate_with_update_context(|c| {
                let value = Gc::new(c.gc(), 42_u32);
                let weak = c.dynamic_root.stash::<Rootable![GcWeak<'_, u32>]>(
                    c.gc(),
                    Gc::new(c.gc(), Gc::downgrade(value)),
                );
                c.gc()
                    .metrics()
                    .adjust_debt(-c.gc().metrics().allocation_debt());
                weak
            });
            manager.notify_pressure(ruffle_memory::PressureLevel::Critical);
            let period = Duration::from_millis(16);
            let mut scheduler = ruffle_scheduler::FrameScheduler::new(period);
            let now = Instant::now();
            let first_budget = scheduler.begin_wake(if first_has_budget {
                now
            } else {
                now - 2 * period
            });
            first.set_frame_budget(first_budget.clone());
            first.update(|_| {});
            assert_eq!(first_budget.usage(Work::Gc).units > 0, first_has_budget);
            if first_has_budget {
                assert_ne!(
                    first.gc_arena.borrow().collection_phase(),
                    gc_arena::arena::CollectionPhase::Sleeping
                );
                first.set_is_playing(false);
            }
            // No more wakes for the first player. The second has no natural debt.
            for i in 1..=100 {
                let budget = scheduler.begin_wake(now + period * i);
                second.set_frame_budget(budget);
                second.update(|_| {});
                if second.mutate_with_update_context(|c| {
                    c.dynamic_root.fetch(&weak).upgrade(c.gc()).is_none()
                }) {
                    break;
                }
            }
            second.mutate_with_update_context(|c| assert!(
                c.dynamic_root.fetch(&weak).upgrade(c.gc()).is_none(),
                "an idle arena captured the process pressure request (granted={first_has_budget})"
            ));
        }
    }

    #[test]
    fn high_pressure_can_use_a_second_gc_slice_in_remaining_frame_time() {
        let manager = ruffle_memory::MemoryManager::new(256 << 20);
        let session = PlayerBuilder::new()
            .with_memory_manager(manager.clone())
            .build();
        let mut player = session.lock().unwrap();
        player.gc_arena.borrow_mut().finish_cycle();
        player.mutate_with_update_context(|c| {
            for _ in 0..262_144 {
                gc_arena::Gc::new(c.gc(), 42_u32);
            }
        });
        manager.notify_pressure(ruffle_memory::PressureLevel::High);
        let mut scheduler = ruffle_scheduler::FrameScheduler::new(Duration::from_millis(16));
        let now = Instant::now();
        let budget = scheduler.begin_wake(now);
        let slice = Duration::from_micros(1800);
        budget
            .grant(Work::Gc, now, slice)
            .unwrap()
            .finish(now + slice);
        let before = player.gc_arena.borrow().metrics().allocation_debt();
        player.set_frame_budget(budget.clone());
        player.update(|_| {});
        let after = player.gc_arena.borrow().metrics().allocation_debt();
        assert!(
            after > 0.0 && after < before,
            "remaining frame time did not service high-pressure debt"
        );
        assert_eq!(budget.usage(Work::Gc).units, 2);
    }

    #[test]
    fn high_pressure_keeps_the_realtime_gc_backlog_incremental() {
        let manager = ruffle_memory::MemoryManager::new(256 << 20);
        let session = PlayerBuilder::new()
            .with_memory_manager(manager.clone())
            .build();
        let mut player = session.lock().unwrap();
        player.gc_arena.borrow_mut().finish_cycle();
        player.mutate_with_update_context(|context| {
            for _ in 0..262_144 {
                gc_arena::Gc::new(context.gc(), 42_u32);
            }
        });
        manager.notify_pressure(ruffle_memory::PressureLevel::High);
        let mut scheduler = ruffle_scheduler::FrameScheduler::new(Duration::from_millis(16));
        let budget = scheduler.begin_wake(Instant::now());
        let before = player.gc_arena.borrow().metrics().allocation_debt();
        player.set_frame_budget(budget.clone());
        player.update(|_| {});
        let after = player.gc_arena.borrow().metrics().allocation_debt();
        assert!(
            after > 0.0 && after < before,
            "high-pressure debt {before} -> {after}"
        );
        assert_ne!(budget.usage(Work::Gc).units, 0);
    }

    #[test]
    fn late_realtime_tick_keeps_every_authored_frame_due() {
        let session = PlayerBuilder::new().with_frame_rate(Some(60.0)).build();
        let mut player = session.lock().unwrap();
        player.set_is_playing(true);
        let frame = player.frame_duration();
        let six = FloatDuration::from_millis(frame.as_millis() * 6.0 + 0.01);
        player.tick(six).unwrap();
        assert!(
            player.frame_accumulator >= FloatDuration::from_millis(frame.as_millis() * 3.99),
            "one overdue tick consumed or discarded more than two frames: {:?}",
            player.frame_accumulator
        );
        for _ in 0..6 {
            player.tick(FloatDuration::ZERO).unwrap();
        }
        assert!(player.frame_accumulator < frame);
    }

    #[test]
    fn ordinary_heap_sized_gc_debt_is_paid_in_slices() {
        let session = PlayerBuilder::new().build();
        let mut player = session.lock().unwrap();
        player.gc_arena.borrow_mut().finish_cycle();
        player.mutate_with_update_context(|context| {
            for _ in 0..100_000 {
                gc_arena::Gc::new(context.gc(), 42_u32);
            }
            let metrics = context.gc().metrics();
            // Replay the debt/object ratio observed just before the long sweep.
            metrics
                .adjust_debt(metrics.total_gc_count() as f64 + 100.0 - metrics.allocation_debt());
        });
        let initial = player.gc_arena.borrow().metrics().allocation_debt();
        player.update(|_| {});
        let remaining = player.gc_arena.borrow().metrics().allocation_debt();
        assert!(
            remaining > 0.0 && remaining < initial,
            "{initial} -> {remaining}"
        );
        for _ in 0..10_000 {
            player.update(|_| {});
            if player.gc_arena.borrow().metrics().allocation_debt() == 0.0 {
                return;
            }
        }
        panic!("incremental collection failed to settle the backlog");
    }

    #[test]
    fn sustained_external_growth_wakes_incremental_gc_over_multiple_updates() {
        use gc_arena::{arena::CollectionPhase, metrics::Pacing};
        use ruffle_memory::{MemoryKind, MemoryManager};

        let session = PlayerBuilder::new()
            .with_memory_manager(MemoryManager::new(256 << 20))
            .build();
        let mut player = session.lock().unwrap();
        player.gc_arena.borrow().metrics().set_pacing(Pacing {
            sleep_factor: 0.0,
            min_sleep: 3072,
            ..Pacing::default()
        });
        player.gc_arena.borrow_mut().finish_cycle();

        let scope = player.memory_scope().clone();
        let temporary = scope.track(MemoryKind::ByteArray, 8 << 20);
        player.update(|_| {});
        assert_eq!(
            player.gc_arena.borrow().collection_phase(),
            CollectionPhase::Sleeping
        );
        drop(temporary);
        for _ in 0..16 {
            player.update(|_| {});
            assert_eq!(
                player.gc_arena.borrow().collection_phase(),
                CollectionPhase::Sleeping
            );
        }

        player.gc_arena.borrow_mut().finish_cycle();
        let _live = scope.track(MemoryKind::ByteArray, 8 << 20);
        assert!(
            (0..2).any(|_| {
                player.update(|_| {});
                player.gc_arena.borrow().collection_phase() != CollectionPhase::Sleeping
            }),
            "retained external bytes should pay the sleep threshold before work is sliced"
        );
    }

    #[test]
    fn external_growth_survives_a_partial_release_and_pressure_change() {
        use gc_arena::metrics::Pacing;
        use ruffle_memory::PressureLevel;

        let session = PlayerBuilder::new().build();
        let player = session.lock().unwrap();
        let mut arena = player.gc_arena.borrow_mut();
        arena.metrics().set_pacing(Pacing {
            sleep_factor: 0.0,
            min_sleep: 256,
            ..Pacing::default()
        });
        arena.finish_cycle();
        let metrics = arena.metrics();
        let mut pacing = ExternalGcPacing::default();
        pacing.schedule(metrics, 2 << 20, PressureLevel::Normal);
        assert_eq!(metrics.allocation_debt(), 0.0);
        pacing.schedule(metrics, 1 << 20, PressureLevel::High);
        assert_eq!(metrics.allocation_debt(), 768.0);
    }

    #[test]
    fn default_session_retains_tasks_until_the_host_polls() {
        use std::rc::Rc;
        let mut session = PlayerBuilder::new().build();
        let player = session.player().clone();
        let weak = Arc::downgrade(&player);
        let flag = Rc::new(std::cell::Cell::new(false));
        let task_flag = flag.clone();
        player
            .lock()
            .unwrap()
            .mutate_with_update_context(|context| {
                context.spawn_future(Box::pin(async move {
                    assert!(weak.upgrade().unwrap().try_lock().is_ok());
                    task_flag.set(true);
                    Ok(())
                }));
            });
        assert_eq!(
            Rc::strong_count(&flag),
            2,
            "queued task was dropped before polling"
        );
        assert!(!flag.get());
        session.poll_tasks();
        assert!(flag.get());
    }

    #[test]
    fn rendering_a_headless_session_reports_no_output_and_finishes_the_redraw() {
        let session = PlayerBuilder::new().build();
        let mut player = session.lock().unwrap();
        assert!(player.needs_render());
        assert_eq!(
            player.render().unwrap(),
            ruffle_render::backend::FrameOutcome::NoOutput
        );
        assert!(!player.needs_render());
    }

    #[test]
    fn an_invalidation_between_opportunity_and_extraction_waits_for_the_next_opportunity() {
        let session = PlayerBuilder::new().build();
        let mut player = session.lock().unwrap();
        player.render_opportunity().unwrap();
        player.mutate_with_update_context(|ctx| ctx.stage.set_invalidated(true));
        player.render_stage().unwrap();
        assert!(player.mutate_with_update_context(|ctx| ctx.stage.invalidated()));
        player.render_opportunity().unwrap();
        assert!(!player.mutate_with_update_context(|ctx| ctx.stage.invalidated()));
        assert!(player.needs_render());
    }

    #[test]
    fn replacing_host_eligibility_while_accelerated_restores_normal_time() {
        use crate::playback::{PlaybackPolicy, PlaybackRate};
        struct Ineligible;
        impl PlaybackPolicy for Ineligible {
            fn allows_acceleration(&self) -> bool {
                false
            }
        }
        let session = PlayerBuilder::new().build_session();
        let mut player = session.player().lock().unwrap();
        player.set_sample_time(Duration::from_millis(750));
        player.set_playback_rate(PlaybackRate::Double);
        assert_eq!(player.playback_rate(), PlaybackRate::Double);
        player.set_playback_policy(std::rc::Rc::new(Ineligible));
        assert_eq!(player.playback_rate(), PlaybackRate::Normal);
        assert_eq!(player.playback_time_ms(), 750.0);
    }

    #[test]
    fn logical_frame_count_advances_without_rendering() {
        let player = PlayerBuilder::new().build();
        let mut player = player.lock().unwrap();
        let metrics = ruffle_render::profile::RenderMetrics::default();
        let _scope = ruffle_render::profile::enter(Some(&metrics));
        player.run_frame();
        player.run_frame();
        assert_eq!(metrics.logical_frames(), 2);
        player.render().unwrap();
        assert_eq!(metrics.snapshot().logical_frames, 2);
    }

    #[test]
    fn fatal_renderer_failure_stops_tick_and_frame_publication() {
        let player = PlayerBuilder::new().build();
        let mut player = player.lock().unwrap();
        player.set_is_playing(true);
        let frame = player.current_frame();
        player.mutate_with_update_context(|context| {
            assert!(context.renderer_health.check().is_ok());
            context.renderer.health().fail(RenderFailure::new(
                RenderFailureKind::DeviceLost,
                "injected loss",
            ));
            assert_eq!(
                context.renderer_health.check().unwrap_err().kind(),
                RenderFailureKind::DeviceLost,
                "an existing VM context must observe a newly recorded failure"
            );
        });
        assert!(player.tick(FloatDuration::from_millis(40.0)).is_err());
        assert!(player.render().is_err());
        assert!(!player.is_playing());
        assert!(!player.needs_render());
        assert_eq!(player.current_frame(), frame);
        player.set_is_playing(true);
        assert!(player.tick(FloatDuration::from_millis(40.0)).is_err());
        assert_eq!(player.render_failure().unwrap().message(), "injected loss");
    }
}
