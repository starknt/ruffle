//! Core event structure

use crate::avm2::Avm2;
use crate::avm2::activation::Activation;
use crate::avm2::function::FunctionArgs;
use crate::avm2::globals::slots::flash_events_event_dispatcher as slots;
use crate::avm2::object::{EventObject, FunctionObject, FunctionObjectWeak, Object, TObject as _};
use crate::display_object::TDisplayObject;
use crate::string::AvmString;
use crate::timer::TimerClock;
use either::Either;
use gc_arena::{Collect, Gc, GcWeak, Mutation};
use smallvec::SmallVec;
use std::cell::Ref;
use std::collections::{HashMap, hash_map::Entry};
use std::hash::{BuildHasher, Hash, Hasher};
use std::time::{Duration, Instant};

#[cfg(test)]
mod event_hash_tests {
    use super::{EventMapBuildHasher, hash_cached_event};
    use std::hash::{BuildHasher, Hash, Hasher};

    #[test]
    fn event_map_build_hasher_returns_cached_fnv_value() {
        let cached = 0x0102_0304_0506_0708;
        let actual = EventMapBuildHasher.hash_one(&CachedHash(cached));
        assert_eq!(actual, cached);
    }

    struct CachedHash(u64);

    impl Hash for CachedHash {
        fn hash<H: Hasher>(&self, state: &mut H) {
            hash_cached_event(self.0, state);
        }
    }
}

const SLOW_EVENT_HANDLER: Duration = Duration::from_millis(100);

#[inline]
fn hash_cached_event<H: Hasher>(cached: u64, state: &mut H) {
    state.write_u64(cached);
}

#[derive(Clone, Copy, Default)]
struct EventMapBuildHasher;

struct EventMapHasher {
    hash: u64,
}

impl Hasher for EventMapHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut hasher = fnv::FnvHasher::default();
        hasher.write(bytes);
        self.hash = hasher.finish();
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.hash = value;
    }
}

impl BuildHasher for EventMapBuildHasher {
    type Hasher = EventMapHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        EventMapHasher { hash: 0 }
    }
}

#[derive(Clone, Copy, Collect)]
#[collect(no_drop)]
struct EventMapKey<'gc>(AvmString<'gc>);

impl PartialEq for EventMapKey<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for EventMapKey<'_> {}

impl Hash for EventMapKey<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_cached_event(self.0.fnv_hash(), state);
    }
}

/// Which phase of event dispatch is currently occurring.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EventPhase {
    /// The event has yet to be fired on the target and is descending the
    /// ancestors of the event target.
    Capturing = 1,

    /// The event is currently firing on the target.
    AtTarget = 2,

    /// The event has already fired on the target and is ascending the
    /// ancestors of the event target.
    Bubbling = 3,
}

/// How this event is allowed to propagate.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PropagationMode {
    /// Propagate events normally.
    Allow,

    /// Stop capturing or bubbling events.
    Stop,

    /// Stop running event handlers altogether.
    StopImmediate,
}

/// Represents data fields of an event that can be fired on an object that
/// implements `IEventDispatcher`.
#[derive(Clone, Collect)]
#[collect(no_drop)]
pub struct Event<'gc> {
    /// Whether the event "bubbles" - fires on its parents after it
    /// fires on the child.
    bubbles: bool,

    /// Whether the event has a default response that an event handler
    /// can request to not occur.
    cancelable: bool,

    /// Whether the event's default response has been cancelled.
    cancelled: bool,

    /// Whether event propagation has stopped.
    #[collect(require_static)]
    propagation: PropagationMode,

    /// The object currently having its event handlers invoked.
    current_target: Option<Object<'gc>>,

    /// The current event phase.
    #[collect(require_static)]
    event_phase: EventPhase,

    /// The object this event was dispatched on.
    target: Option<Object<'gc>>,

    /// The name of the event being triggered.
    event_type: AvmString<'gc>,
}

impl<'gc> Event<'gc> {
    /// Construct a new event of a given type.
    pub fn new(event_type: AvmString<'gc>) -> Self {
        Event {
            bubbles: false,
            cancelable: false,
            cancelled: false,
            propagation: PropagationMode::Allow,
            current_target: None,
            event_phase: EventPhase::AtTarget,
            target: None,
            event_type,
        }
    }

    pub fn event_type(&self) -> AvmString<'gc> {
        self.event_type
    }

    pub fn set_event_type(&mut self, event_type: AvmString<'gc>) {
        self.event_type = event_type;
    }

    pub fn is_bubbling(&self) -> bool {
        self.bubbles
    }

    pub fn set_bubbles(&mut self, bubbling: bool) {
        self.bubbles = bubbling;
    }

    pub fn is_cancelable(&self) -> bool {
        self.cancelable
    }

    pub fn set_cancelable(&mut self, cancelable: bool) {
        self.cancelable = cancelable;
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    pub fn cancel(&mut self) {
        if self.cancelable {
            self.cancelled = true;
        }
    }

    pub fn is_propagation_stopped(&self) -> bool {
        self.propagation != PropagationMode::Allow
    }

    pub fn stop_propagation(&mut self) {
        if self.propagation != PropagationMode::StopImmediate {
            self.propagation = PropagationMode::Stop;
        }
    }

    pub fn is_propagation_stopped_immediately(&self) -> bool {
        self.propagation == PropagationMode::StopImmediate
    }

    pub fn stop_immediate_propagation(&mut self) {
        self.propagation = PropagationMode::StopImmediate;
    }

    pub fn phase(&self) -> EventPhase {
        self.event_phase
    }

    pub fn set_phase(&mut self, phase: EventPhase) {
        self.event_phase = phase;
    }

    pub fn target(&self) -> Option<Object<'gc>> {
        self.target
    }

    pub fn set_target(&mut self, target: Object<'gc>) {
        self.target = Some(target)
    }

    pub fn current_target(&self) -> Option<Object<'gc>> {
        self.current_target
    }

    pub fn set_current_target(&mut self, current_target: Object<'gc>) {
        self.current_target = Some(current_target)
    }
}

/// A set of handlers organized by event type, priority, and order added.
#[derive(Clone, Collect)]
#[collect(no_drop)]
pub struct DispatchList<'gc> {
    listeners: ListenerTypes<'gc>,
    timer: Option<(i32, bool)>,
    has_weak_listeners: bool,
}

type EventHandlers<'gc> = SmallVec<[EventHandler<'gc>; 1]>;

fn trim_listener_capacity(handlers: &mut EventHandlers<'_>) {
    // Leave small or frequently refilled groups alone.
    if handlers.capacity() >= 8 && handlers.len() <= handlers.capacity() / 4 {
        handlers.shrink_to_fit();
    }
}

#[derive(Clone, Collect)]
#[collect(no_drop)]
enum ListenerTypes<'gc> {
    Inline(Option<(EventMapKey<'gc>, EventHandlers<'gc>)>),
    Indexed(HashMap<EventMapKey<'gc>, EventHandlers<'gc>, EventMapBuildHasher>),
}

impl<'gc> DispatchList<'gc> {
    /// Construct a new dispatch list.
    pub fn new() -> Self {
        Self {
            listeners: ListenerTypes::Inline(None),
            timer: None,
            has_weak_listeners: false,
        }
    }

    /// Get all of the event handlers for a given event type, if such a type
    /// exists.
    fn get_event(&self, event: AvmString<'gc>) -> Option<&EventHandlers<'gc>> {
        let key = EventMapKey(event);
        match &self.listeners {
            ListenerTypes::Inline(entry) => {
                let (name, handlers) = entry.as_ref()?;
                (*name == key).then_some(handlers)
            }
            ListenerTypes::Indexed(map) => map.get(&key),
        }
    }

    fn event_types(&self) -> impl Iterator<Item = (&EventMapKey<'gc>, &EventHandlers<'gc>)> {
        match &self.listeners {
            ListenerTypes::Inline(entry) => Either::Left(entry.iter().map(|(k, v)| (k, v))),
            ListenerTypes::Indexed(map) => Either::Right(map.iter()),
        }
    }

    /// Add an event handler to this dispatch list.
    ///
    /// This enforces the invariant that an `EventHandler` must not appear at
    /// more than one priority (since we can't enforce that with clever-er data
    /// structure selection). If an event handler already exists, it will not
    /// be added again, and this function will silently fail.
    pub fn add_event_listener(
        &mut self,
        event: AvmString<'gc>,
        priority: i32,
        handler: FunctionObject<'gc>,
        use_capture: bool,
        wall_clock: bool,
        use_weak_reference: bool,
    ) {
        let key = EventMapKey(event);
        // Allocate the hash index only when a second distinct event name arrives.
        if let ListenerTypes::Inline(entry) = &mut self.listeners
            && let Some((old_name, handlers)) = entry.take_if(|(name, _)| *name != key)
        {
            let mut indexed = HashMap::default();
            indexed.insert(old_name, handlers);
            self.listeners = ListenerTypes::Indexed(indexed);
        }
        let handlers = match &mut self.listeners {
            ListenerTypes::Inline(entry) => {
                &mut entry.get_or_insert_with(|| (key, SmallVec::new())).1
            }
            ListenerTypes::Indexed(map) => map.entry(key).or_default(),
        };
        if handlers.iter().any(|h| h.matches(handler, use_capture)) {
            return;
        }
        // Equal-priority callbacks run in registration order.
        let flags = HandlerFlags {
            use_capture,
            wall_clock,
        };
        let entry = if use_weak_reference {
            self.has_weak_listeners = true;
            EventHandler::Weak(
                flags,
                priority,
                FunctionObjectWeak(Gc::downgrade(handler.0)),
            )
        } else {
            EventHandler::Strong(flags, priority, handler)
        };
        let index = handlers.partition_point(|h| h.priority() >= priority);
        handlers.insert(index, entry);
    }

    /// Remove an event handler from this dispatch list.
    ///
    /// Any listener that has the same handler and capture-phase flag will be
    /// removed from any priority in the list.
    pub fn remove_event_listener(
        &mut self,
        event: AvmString<'gc>,
        handler: FunctionObject<'gc>,
        use_capture: bool,
    ) {
        let key = EventMapKey(event);
        let remove = |handlers: &mut EventHandlers<'gc>| {
            if let Some(pos) = handlers
                .iter()
                .position(|h| h.matches(handler, use_capture))
            {
                handlers.remove(pos);
                trim_listener_capacity(handlers);
            }
            handlers.is_empty()
        };
        match &mut self.listeners {
            ListenerTypes::Inline(entry) => {
                entry.take_if(|(name, handlers)| *name == key && remove(handlers));
            }
            ListenerTypes::Indexed(map) => {
                if let Entry::Occupied(mut entry) = map.entry(key)
                    && remove(entry.get_mut())
                {
                    entry.remove();
                    if map.is_empty() {
                        self.listeners = ListenerTypes::Inline(None);
                    }
                }
            }
        }
    }

    /// Determine if there are any event listeners in this dispatch list.
    pub fn has_event_listener(&self, event: AvmString<'gc>, mc: &Mutation<'gc>) -> bool {
        self.get_event(event)
            .is_some_and(|handlers| handlers.iter().any(|h| h.resolve(mc).is_some()))
    }

    pub(super) fn prune_dropped_listeners(&mut self) {
        if !self.has_weak_listeners {
            return;
        }
        let mut has_weak = false;
        let mut prune = |handlers: &mut EventHandlers<'gc>| {
            let previous_len = handlers.len();
            handlers.retain(|handler| match handler {
                EventHandler::Weak(_, _, weak) if weak.0.is_dropped() => false,
                EventHandler::Weak(..) => {
                    has_weak = true;
                    true
                }
                EventHandler::Strong(..) => true,
            });
            if handlers.is_empty() {
                return false;
            }
            if handlers.len() != previous_len {
                trim_listener_capacity(handlers);
            }
            true
        };
        match &mut self.listeners {
            ListenerTypes::Inline(entry) => {
                entry.take_if(|(_, handlers)| !prune(handlers));
            }
            ListenerTypes::Indexed(map) => {
                map.retain(|_, handlers| prune(handlers));
                if map.is_empty() {
                    self.listeners = ListenerTypes::Inline(None);
                } else if map.len() == 1 && map.capacity() >= 8 {
                    let remaining = map.drain().next();
                    self.listeners = ListenerTypes::Inline(remaining);
                }
            }
        }
        self.has_weak_listeners = has_weak;
    }

    /// Timer.onUpdate is shared playerglobal code; inspect the listeners on this exact instance.
    pub fn bind_timer(&mut self, id: i32, origin: bool) {
        self.timer = Some((id, origin));
    }
    pub(crate) fn active_timer_clock(&self, mc: &Mutation<'gc>) -> Option<(i32, TimerClock)> {
        let (id, origin) = self.timer?;
        let mut wall = origin;
        let mut game = false;
        let mut has_weak = false;
        for (name, handlers) in self.event_types() {
            if name.0.as_wstr() != b"timer" && name.0.as_wstr() != b"timerComplete" {
                continue;
            }
            for handler in handlers {
                if handler.resolve(mc).is_none() {
                    continue;
                }
                has_weak |= matches!(handler, EventHandler::Weak(..));
                if handler.flags().wall_clock {
                    wall = true;
                } else {
                    game = true;
                }
            }
        }
        Some((
            id,
            TimerClock {
                wall,
                mixed: wall && game,
                has_weak,
            },
        ))
    }

    /// Yield the event handlers on this dispatch list for a given event.
    ///
    /// Event handlers will be yielded in the order they are intended to be
    /// executed.
    ///
    /// `use_capture` indicates if you want handlers that execute during the
    /// capture phase, or handlers that execute during the bubble and target
    /// phases.
    pub fn iter_event_handlers<'a>(
        &'a self,
        event: AvmString<'gc>,
        use_capture: bool,
        mc: &'a Mutation<'gc>,
    ) -> impl 'a + Iterator<Item = (FunctionObject<'gc>, bool)> {
        self.get_event(event)
            .into_iter()
            .flatten()
            .filter(move |eh| eh.flags().use_capture == use_capture)
            .filter_map(move |eh| Some((eh.resolve(mc)?, eh.flags().wall_clock)))
    }
}

impl Default for DispatchList<'_> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Collect)]
#[collect(no_drop)]
struct HandlerFlags {
    wall_clock: bool,
    use_capture: bool,
}

/// Placing the two flags beside the discriminant keeps both entries the size
/// of the original callback pointer, priority and flags.
#[derive(Clone, Copy, Collect)]
#[collect(no_drop)]
#[repr(u8)]
enum EventHandler<'gc> {
    Strong(HandlerFlags, i32, FunctionObject<'gc>),
    Weak(HandlerFlags, i32, FunctionObjectWeak<'gc>),
}

impl<'gc> EventHandler<'gc> {
    fn flags(&self) -> HandlerFlags {
        match self {
            Self::Strong(flags, ..) | Self::Weak(flags, ..) => *flags,
        }
    }

    fn priority(&self) -> i32 {
        match self {
            Self::Strong(_, priority, _) | Self::Weak(_, priority, _) => *priority,
        }
    }

    fn resolve(&self, mc: &Mutation<'gc>) -> Option<FunctionObject<'gc>> {
        match self {
            Self::Strong(_, _, listener) => Some(*listener),
            Self::Weak(_, _, listener) => listener.0.upgrade(mc).map(FunctionObject),
        }
    }

    fn matches(&self, handler: FunctionObject<'gc>, use_capture: bool) -> bool {
        self.flags().use_capture == use_capture
            && match self {
                Self::Strong(_, _, listener) => Gc::ptr_eq(listener.0, handler.0),
                Self::Weak(_, _, listener) => GcWeak::ptr_eq(listener.0, Gc::downgrade(handler.0)),
            }
    }
}

/// Retrieve the parent of a given `EventDispatcher`.
///
/// `EventDispatcher` does not provide a generic way for it's subclasses to
/// indicate ancestry. Instead, only specific event targets provide a hierarchy
/// to traverse. If no hierarchy is available, this returns `None`, as if the
/// target had no parent.
pub fn parent_of(target: Object<'_>) -> Option<Object<'_>> {
    if let Some(dobj) = target.as_display_object()
        && let Some(dparent) = dobj.parent()
        && let Some(parent) = dparent.object2()
    {
        return Some(parent.into());
    }

    None
}

fn listeners<'gc>(dispatcher: Object<'gc>) -> Option<Ref<'gc, DispatchList<'gc>>> {
    let object = dispatcher.get_slot(slots::DISPATCH_LIST).as_object()?;
    Some(
        object
            .as_dispatch_object()
            .expect("Invalid event dispatch list")
            .dispatch(),
    )
}

pub(super) fn has_listener<'gc>(
    dispatcher: Object<'gc>,
    name: AvmString<'gc>,
    mc: &Mutation<'gc>,
) -> bool {
    listeners(dispatcher).is_some_and(|list| list.has_event_listener(name, mc))
}

fn dispatch_target(dispatcher: Object<'_>) -> Object<'_> {
    dispatcher
        .get_slot(slots::TARGET)
        .as_object()
        .unwrap_or(dispatcher)
}

fn ancestors<'gc>(target: Object<'gc>) -> impl Iterator<Item = Object<'gc>> {
    // A button can already have a parent DisplayObject while that parent's
    // ActionScript object is still being constructed. Continue past it.
    let parent = target
        .as_display_object()
        .and_then(|object| object.parent());
    std::iter::successors(parent, |object| object.parent())
        .filter_map(|object| object.object2().map(Into::into))
}

/// Native display-list events have no script reference before dispatch.
/// Check the live hierarchy afresh, including possible capturing ancestors
/// of non-bubbling events. The ordinary dispatcher handles every callback.
pub(crate) fn dispatch_display_list_event<'gc>(
    context: &mut crate::context::UpdateContext<'gc>,
    dispatcher: Object<'gc>,
    name: AvmString<'gc>,
    bubbles: bool,
) {
    if context.avm2.show_debug_output()
        || has_listener(dispatcher, name, context.gc())
        || ancestors(dispatch_target(dispatcher))
            .any(|parent| has_listener(parent, name, context.gc()))
    {
        let event = EventObject::bare_event_with_type(context, name, bubbles, false);
        Avm2::dispatch_event(context, event, dispatcher);
    }
}

/// Call all of the event handlers on a given target.
///
/// The `target` is the current target of the `event`. `event` must be a valid
/// `EventObject`, or this function will panic. You must have already set the
/// event's phase to match what targets you are dispatching to, or you will
/// call the wrong handlers.
fn dispatch_event_to_target<'gc>(
    activation: &mut Activation<'_, 'gc>,
    dispatcher: Object<'gc>,
    real_target: Object<'gc>,
    current_target: Object<'gc>,
    event: EventObject<'gc>,
    simulate_dispatch: bool,
) {
    avm_debug!(
        activation.context.avm2,
        "Event dispatch: {} to {current_target:?}",
        event.event().event_type(),
    );

    let Some(list) = listeners(dispatcher) else {
        return;
    };
    let name = event.event().event_type();
    let use_capture = event.event().phase() == EventPhase::Capturing;
    let handlers: SmallVec<[_; 1]> = list
        .iter_event_handlers(name, use_capture, activation.gc())
        .collect();
    drop(list);
    if handlers.is_empty() {
        return;
    }
    let mut evtmut = event.event_mut(activation.gc());
    evtmut.set_target(real_target);
    evtmut.set_current_target(current_target);
    drop(evtmut);

    if simulate_dispatch {
        return;
    }

    for (handler, wall_clock) in handlers.iter() {
        let clock = activation.context.playback;
        if *wall_clock
            && clock.rate != crate::playback::PlaybackRate::Normal
            && !clock.wall_frame_due
            && name.as_wstr() == b"enterFrame"
        {
            continue;
        }

        if event.event().is_propagation_stopped_immediately() {
            break;
        }

        let global = activation.context.avm2.toplevel_global_object().unwrap();

        let args = &[event.into()];
        let previous = activation.context.playback.callback_clock.replace(Some((
            activation.context.avm2.call_stack().borrow().depth(),
            *wall_clock,
        )));
        let started = ruffle_render::profile::enabled().then(Instant::now);
        let result = handler.call(activation, global.into(), FunctionArgs::from_slice(args));
        if let Some(started) = started
            && started.elapsed() >= SLOW_EVENT_HANDLER
        {
            let handler_name = handler.executable().debug_full_name();
            eprintln!(
                "[render-profile] slow AVM2 event handler event={name} handler={handler_name} elapsed_ms={:.3}",
                started.elapsed().as_secs_f64() * 1000.0,
            );
        }
        activation.context.playback.callback_clock.set(previous);
        if let Err(err) = result {
            let event_name = event.event().event_type();

            Avm2::uncaught_error(
                activation,
                None, // TODO we need to set this, but how?
                err,
                &format!("Error dispatching event \"{}\"", event_name),
            );
        }
    }
}

pub fn dispatch_event<'gc>(
    activation: &mut Activation<'_, 'gc>,
    this: Object<'gc>,
    event: EventObject<'gc>,
    simulate_dispatch: bool,
) -> bool {
    let target = dispatch_target(this);
    let ancestor_list: Vec<_> = ancestors(target).collect();

    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::Capturing);

    for ancestor in ancestor_list.iter().rev() {
        if event.event().is_propagation_stopped() {
            break;
        }

        dispatch_event_to_target(
            activation,
            *ancestor,
            target,
            *ancestor,
            event,
            simulate_dispatch,
        );
    }

    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::AtTarget);

    if !event.event().is_propagation_stopped() {
        dispatch_event_to_target(activation, this, target, target, event, simulate_dispatch);
    }

    event
        .event_mut(activation.context.gc_context)
        .set_phase(EventPhase::Bubbling);

    if event.event().is_bubbling() {
        for ancestor in ancestor_list.iter() {
            if event.event().is_propagation_stopped() {
                break;
            }

            dispatch_event_to_target(
                activation,
                *ancestor,
                target,
                *ancestor,
                event,
                simulate_dispatch,
            );
        }
    }

    // If the target is set, the event was handled
    event.event().target.is_some()
}

/// Like `dispatch_event`, but does not run the Capturing and Bubbling phases,
/// and dispatches the event regardless of whether propagation has been stopped.
/// This matches FP's event broadcasting logic.
pub fn broadcast_event<'gc>(
    activation: &mut Activation<'_, 'gc>,
    this: Object<'gc>,
    event: EventObject<'gc>,
) {
    let target = this.get_slot(slots::TARGET).as_object().unwrap_or(this);

    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::AtTarget);

    dispatch_event_to_target(activation, this, target, target, event, false);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        PlayerBuilder, backend::log::LogBackend, limits::ExecutionLimit, tag_utils::SwfMovieData,
    };
    use std::{cell::RefCell, rc::Rc};

    fn prototype_handler<'gc>(activation: &mut Activation<'_, 'gc>) -> FunctionObject<'gc> {
        let method_name = AvmString::new_utf8(activation.gc(), "toString");
        let prototype = activation.avm2().classes().object.prototype();
        crate::avm2::Value::from(prototype)
            .get_public_property(method_name, activation)
            .unwrap()
            .as_object()
            .unwrap()
            .as_function_object()
            .unwrap()
    }

    #[test]
    fn weak_listeners_fit_the_existing_handler_slot() {
        assert_eq!(
            std::mem::size_of::<EventHandler<'static>>(),
            std::mem::size_of::<(FunctionObject<'static>, i32, bool, bool)>(),
        );
    }

    #[test]
    fn dormant_dispatcher_releases_capacity_after_a_weak_listener_burst() {
        use crate::avm2::object::DispatchObject;
        use gc_arena::{DynamicRoot, Gc, Rootable};

        let session = PlayerBuilder::new()
            .with_movie(SwfMovieData::empty(10, None))
            .build();
        let mut player = session.lock().unwrap();
        let list: DynamicRoot<Rootable![DispatchObject<'_>]> =
            player.mutate_with_update_context(|ctx| {
                let event = AvmString::new_utf8(ctx.gc(), "effect");
                let mut activation = Activation::from_nothing(ctx);
                let list = DispatchObject::empty_list(&mut activation)
                    .as_dispatch_object()
                    .unwrap();
                let handler = prototype_handler(&mut activation);
                let scope = activation.create_scopechain();
                let mut listeners = list.dispatch_mut(activation.gc());
                listeners.add_event_listener(event, 0, handler, false, false, false);
                for i in 0..128 {
                    let receiver = FunctionObject::from_method(
                        activation.context,
                        handler.executable().as_method(),
                        scope,
                        None,
                        None,
                    );
                    listeners.add_event_listener(event, 0, receiver, false, false, true);
                    let name = AvmString::new_utf8(activation.gc(), &format!("effect-{i}"));
                    listeners.add_event_listener(name, 0, receiver, false, false, true);
                }
                assert_eq!(listeners.get_event(event).unwrap().len(), 129);
                activation
                    .context
                    .dynamic_root
                    .stash(activation.gc(), Gc::new(activation.gc(), list))
            });
        for _ in 0..3 {
            player.request_full_gc();
            player.update(|_| {});
        }
        player.mutate_with_update_context(|ctx| {
            let list = ctx.dynamic_root.fetch(&list).dispatch();
            let event = AvmString::new_utf8(ctx.gc(), "effect");
            let remaining = list.get_event(event).unwrap();
            assert_eq!(remaining.len(), 1);
            assert!(
                remaining.capacity() <= 4,
                "expired weak handlers left {} allocated slots",
                remaining.capacity()
            );
            assert!(
                matches!(list.listeners, ListenerTypes::Inline(_)),
                "one surviving event name retained the index of the whole burst"
            );
        });
    }

    #[test]
    fn looking_up_unhandled_display_events_keeps_the_listener_map_empty() {
        gc_arena::arena::rootless_mutate(|mc| {
            let list = DispatchList::new();
            for event in ["added", "addedToStage", "removed", "removedFromStage"] {
                let name = AvmString::new_utf8(mc, event);
                assert_eq!(list.iter_event_handlers(name, true, mc).count(), 0);
                assert_eq!(list.iter_event_handlers(name, false, mc).count(), 0);
            }
            assert_eq!(
                list.event_types().count(),
                0,
                "dispatch retained unobserved event names"
            );
        });
    }

    #[test]
    fn one_event_type_keeps_its_listener_bucket_in_the_dispatch_list() {
        let player = PlayerBuilder::new()
            .with_movie(SwfMovieData::empty(10, None))
            .build();
        player.lock().unwrap().mutate_with_update_context(|ctx| {
            let name = AvmString::new_utf8(ctx.gc(), "timer");
            let complete = AvmString::new_utf8(ctx.gc(), "timerComplete");
            let mut activation = Activation::from_nothing(ctx);
            let handler = prototype_handler(&mut activation);
            let mc = activation.gc();

            let mut list = DispatchList::new();
            list.bind_timer(1, false);
            let wall_only = TimerClock {
                wall: true,
                mixed: false,
                has_weak: false,
            };
            list.add_event_listener(name, i32::MIN, handler, false, true, false);
            list.add_event_listener(name, i32::MAX, handler, false, false, false);
            let bucket = std::ptr::from_ref(list.get_event(name).unwrap()).addr();
            let start = std::ptr::from_ref(&list).addr();
            assert!(
                (start..start + std::mem::size_of_val(&list)).contains(&bucket),
                "one event type allocated an external listener bucket"
            );
            assert_eq!(list.iter_event_handlers(name, false, mc).count(), 1);
            assert_eq!(list.active_timer_clock(mc), Some((1, wall_only)));
            list.add_event_listener(name, i32::MAX, handler, true, false, false);
            list.add_event_listener(complete, 0, handler, false, false, false);
            assert_eq!(list.iter_event_handlers(name, true, mc).count(), 1);
            assert_eq!(
                list.active_timer_clock(mc),
                Some((
                    1,
                    TimerClock {
                        mixed: true,
                        ..wall_only
                    }
                ))
            );
            list.remove_event_listener(name, handler, true);
            list.remove_event_listener(complete, handler, false);
            assert_eq!(list.active_timer_clock(mc), Some((1, wall_only)));
            assert!(!list.has_event_listener(complete, mc));
            list.remove_event_listener(name, handler, false);
            assert!(!list.has_event_listener(name, mc));
        });
    }

    #[test]
    fn removing_temporary_listeners_releases_a_large_priority_group() {
        let player = PlayerBuilder::new()
            .with_movie(SwfMovieData::empty(10, None))
            .build();
        player.lock().unwrap().mutate_with_update_context(|ctx| {
            let name = AvmString::new_utf8(ctx.gc(), "timer");
            let other = AvmString::new_utf8(ctx.gc(), "timerComplete");
            let mut activation = Activation::from_nothing(ctx);
            let permanent = prototype_handler(&mut activation);
            let method = permanent.executable().as_method();
            let scope = activation.create_scopechain();
            let temporary: Vec<_> = (0..128)
                .map(|_| FunctionObject::from_method(activation.context, method, scope, None, None))
                .collect();
            for indexed in [false, true] {
                let mut list = DispatchList::new();
                list.add_event_listener(name, -1, permanent, false, true, false);
                if indexed {
                    list.add_event_listener(other, 0, permanent, true, true, false);
                }
                for &function in &temporary {
                    list.add_event_listener(name, 1, function, false, false, false);
                }
                for &function in &temporary {
                    list.remove_event_listener(name, function, false);
                }
                let remaining = list.get_event(name).unwrap();
                assert_eq!(remaining.len(), 1);
                assert!(remaining[0].matches(permanent, false));
                assert!(
                    remaining.capacity() <= 4,
                    "a persistent listener retained {} slots after the burst",
                    remaining.capacity(),
                );
            }
        });
    }

    #[test]
    fn unobserved_native_child_edits_allocate_no_event_objects() {
        struct Trace(Rc<RefCell<Vec<(String, usize)>>>);
        impl LogBackend for Trace {
            fn avm_trace(&self, message: &str) {
                self.0
                    .borrow_mut()
                    .push((message.into(), EventObject::bare_event_count()));
            }
            fn avm_warning(&self, _: &str) {}
        }
        let movie = SwfMovieData::from_data(
            include_bytes!(
                "../../../tests/tests/swfs/avm2/displaylist_event_ancestor_listener/test.swf"
            ),
            "file:///display-events.swf".into(),
            None,
            None,
        )
        .unwrap();
        let log = Rc::new(RefCell::new(Vec::new()));
        let player = PlayerBuilder::new()
            .with_movie(movie)
            .with_log(Trace(log.clone()))
            .with_autoplay(true)
            .build();
        let mut player = player.lock().unwrap();
        assert!(player.preload(&mut ExecutionLimit::none()));
        player.run_frame();
        let log = log.borrow();
        let count_at = |message: &str| {
            log.iter()
                .find(|(line, _)| line == message)
                .expect(message)
                .1
        };
        let start = count_at("before unobserved edits");
        assert_eq!(
            count_at("after unobserved edits"),
            start,
            "unobserved child edits allocated events"
        );
        assert_eq!(count_at("capture 1 false true"), start + 1);
        assert_eq!(count_at("target 2 true"), start + 1);
        assert_eq!(count_at("next 1 true false"), start + 2);
    }
}
