//! Management of async loaders

#[cfg(test)]
mod parse_tests;
#[cfg(test)]
mod root_task_tests;

mod movie;
pub(crate) mod resource;
use movie::{MovieBudgets, Preparation, PreparedContent, use_inline_movie_parse};
#[cfg(test)]
use movie::{prepare_swf_movie, prepare_swf_movie_data};

use crate::avm1::{Activation, ActivationIdentifier};
use crate::avm1::{Attribute, Avm1};
use crate::avm1::{ExecutionReason, NativeObject};
use crate::avm1::{Object, ObjectHandle, Value};
use crate::avm2::bytearray::ByteArrayStorage;
use crate::avm2::globals::flash::utils::byte_array::strip_bom;
use crate::avm2::object::{
    ByteArrayObject, EventObject as Avm2EventObject, FileReferenceObject,
    FileReferenceObjectHandle, LoaderInfoObject, LoaderStream, ScriptObject as Avm2ScriptObject,
    ScriptObjectHandle as Avm2ScriptObjectHandle, SoundLoadingState, SoundObject,
    SoundObjectHandle, TObject as _,
};
use crate::avm2::{
    Activation as Avm2Activation, Avm2, BitmapDataObject, Domain as Avm2Domain,
    Object as Avm2Object, Value as Avm2Value,
};
use crate::avm2_stub_method_context;
use crate::backend::navigator::{
    ErrorResponse, FetchReason, LoaderRequest, OwnedFuture, Request, SuccessResponse,
};
use crate::backend::tasks::{PlayerTask, TaskSpawner};
use crate::backend::ui::{
    DialogResultFuture, FileDialogResult, MultiDialogResultFuture, MultiFileDialogResult,
};
use crate::bitmap::bitmap_data::BitmapData;
use crate::context::{ActionQueue, ActionType, UpdateContext};
use crate::display_object::{
    DisplayObject, MovieClip, MovieClipHandle, TDisplayObject, TDisplayObjectContainer,
    TInteractiveObject,
};
use crate::events::ClipEvent;
use crate::limits::ExecutionLimit;
use crate::player::{Player, PostFrameCallback};
use crate::streams::{NetStream, NetStreamHandle};
use crate::string::{AvmString, StringContext};
use crate::tag_utils::{SwfMovie, SwfMovieData};
use crate::vminterface::Instantiator;
use chardetng::EncodingDetector;
use encoding_rs::{UTF_8, WINDOWS_1252};
use futures::{FutureExt, channel::oneshot, future::Shared};
use gc_arena::Collect;
use indexmap::IndexMap;
use ruffle_common::tag_utils::LoadBytesInfo;
use ruffle_macros::istr;
use ruffle_render::utils::{JpegTagFormat, determine_jpeg_tag_format};
use slotmap::{SlotMap, new_key_type};
use std::collections::VecDeque;
use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};
use swf::read::read_compression_type;
use thiserror::Error;
use url::{ParseError, Url, form_urlencoded};

new_key_type! {
    pub struct LoaderHandle;
}

/// The depth of AVM1 movies that AVM2 loads.
const LOADER_INSERTED_AVM1_DEPTH: i32 = -0xF000;

/// How Ruffle should load movies.
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadBehavior {
    /// Allow movies to execute before they have finished loading.
    ///
    /// Frames/bytes loaded values will tick up normally and progress events
    /// will be fired at regular intervals. Movie preload animations will play
    /// normally.
    Streaming,

    /// Delay execution of loaded movies until they have finished loading.
    ///
    /// Movies will see themselves load immediately. Preload animations will be
    /// skipped. This may break movies that depend on loading during execution.
    Delayed,

    /// Block Ruffle until movies have finished loading.
    ///
    /// This has the same implications as `Delay`, but tag processing will be
    /// done synchronously. Complex movies will visibly block the player from
    /// accepting user input and the application will appear to freeze.
    Blocking,
}

impl fmt::Display for LoadBehavior {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            LoadBehavior::Streaming => "streaming",
            LoadBehavior::Delayed => "delayed",
            LoadBehavior::Blocking => "blocking",
        })
    }
}

pub struct ParseEnumError;

impl FromStr for LoadBehavior {
    type Err = ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let behavior = match s {
            "streaming" => LoadBehavior::Streaming,
            "delayed" => LoadBehavior::Delayed,
            "blocking" => LoadBehavior::Blocking,
            _ => return Err(ParseEnumError),
        };
        Ok(behavior)
    }
}

/// Enumeration of all content types that `Loader` can handle.
///
/// This is a superset of `JpegTagFormat`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContentType {
    Swf,
    Jpeg,
    JpegXr,
    Png,
    Gif,
    Unknown,
}

impl From<JpegTagFormat> for ContentType {
    fn from(jtf: JpegTagFormat) -> Self {
        match jtf {
            JpegTagFormat::Jpeg => Self::Jpeg,
            JpegTagFormat::JpegXr => Self::JpegXr,
            JpegTagFormat::Png => Self::Png,
            JpegTagFormat::Gif => Self::Gif,
            JpegTagFormat::Unknown => Self::Unknown,
        }
    }
}

impl fmt::Display for ContentType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Swf => write!(f, "SWF"),
            Self::Jpeg => write!(f, "JPEG"),
            Self::JpegXr => write!(f, "JPEG-XR"),
            Self::Png => write!(f, "PNG"),
            Self::Gif => write!(f, "GIF"),
            Self::Unknown => write!(f, "Unknown"),
        }
    }
}

impl ContentType {
    fn is_image(self) -> bool {
        matches!(self, Self::Gif | Self::Jpeg | Self::JpegXr | Self::Png)
    }

    fn sniff(data: &[u8]) -> ContentType {
        if read_compression_type(data).is_ok() {
            ContentType::Swf
        } else {
            determine_jpeg_tag_format(data).into()
        }
    }
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("Load cancelled")]
    Cancelled,

    #[error("HTTP Status is not OK: {0} status: {1} redirected: {2} length: {3}")]
    HttpNotOk(String, u16, bool, u64),

    /// The domain could not be resolved, either because it is invalid or a DNS error occurred
    #[error("Domain resolution failure: {0}")]
    InvalidDomain(String),

    #[error("Blocked host: {0}")]
    BlockedHost(String),

    #[error("Invalid SWF: {0}")]
    InvalidSwf(#[from] swf::error::Error),

    #[error("Invalid bitmap")]
    InvalidBitmap(#[from] ruffle_render::error::Error),

    #[error("Invalid sound: {0}")]
    InvalidSound(#[from] crate::backend::audio::DecodeError),

    #[error("Unexpected content of type {1}, expected {0}")]
    UnexpectedData(ContentType, ContentType),

    #[error("Could not fetch: {0:?}")]
    FetchError(String),

    // TODO: We can't support lifetimes on this error object yet (or we'll need some backends inside
    // the GC arena). We're losing info here. How do we fix that?
    #[error("Error running avm1 script: {0}")]
    Avm1Error(String),

    #[error("System I/O error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Cannot parse integer value: {0}")]
    ParseIntError(#[from] std::num::ParseIntError),
}

impl From<crate::avm1::Error<'_>> for Error {
    fn from(error: crate::avm1::Error<'_>) -> Self {
        Error::Avm1Error(error.to_string())
    }
}

/// Holds all in-progress loads for the player.
#[derive(Collect)]
#[collect(no_drop)]
pub struct LoadManager<'gc> {
    movies: SlotMap<LoaderHandle, MovieLoader<'gc>>,
    pending_imports: VecDeque<MovieClip<'gc>>,
    active_reads: Vec<ActiveRead<'gc>>,
    next_read: u64,
    pub(crate) unloaded_movie_bytes: u64,
    session_generation: u64,
    #[collect(require_static)]
    root_tasks: RootTaskChannel,
    #[collect(require_static)]
    movie_budgets: MovieBudgets,
    #[collect(require_static)]
    root_read: Option<(futures::future::AbortHandle, Option<LoaderHandle>)>,
}

#[derive(Collect)]
#[collect(no_drop)]
struct ActiveRead<'gc> {
    owner: Avm2Object<'gc>,
    id: u64,
    #[collect(require_static)]
    movie: Option<LoaderHandle>,
    #[collect(require_static)]
    abort: futures::future::AbortHandle,
}

type RootTaskChannel = (oneshot::Sender<()>, Shared<oneshot::Receiver<()>>);

fn root_task_channel() -> RootTaskChannel {
    let (sender, receiver) = oneshot::channel();
    (sender, receiver.shared())
}

fn next_session_generation() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
    NEXT_SESSION.fetch_add(1, Ordering::Relaxed)
}

impl<'gc> LoadManager<'gc> {
    /// Construct a new `LoadManager`.
    pub fn new() -> Self {
        Self {
            session_generation: next_session_generation(),
            root_tasks: root_task_channel(),
            movies: SlotMap::with_key(),
            pending_imports: VecDeque::new(),
            active_reads: Vec::new(),
            next_read: 0,
            unloaded_movie_bytes: 0,
            movie_budgets: MovieBudgets::default(),
            root_read: None,
        }
    }

    pub fn set_movie_cache(&mut self, cache: ruffle_common::tag_utils::MovieCache) {
        self.movie_budgets.cache = Some(cache);
    }

    pub fn set_movie_cache_directory(&mut self, directory: &std::path::Path, budget: u64) {
        self.movie_budgets.cache =
            ruffle_common::tag_utils::MovieCache::open_with_budget(directory, budget).ok();
    }

    pub fn set_snapshot_directory(&mut self, directory: std::path::PathBuf) {
        self.movie_budgets.set_snapshot_directory(directory);
    }

    pub(crate) fn spawn_root_task(&self, spawner: &dyn TaskSpawner, task: PlayerTask) {
        let retired = self.root_tasks.1.clone();
        spawner.spawn(Box::pin(async move {
            futures::select_biased! {
                _ = retired.fuse() => Ok(()),
                result = task.fuse() => result,
            }
        }));
    }

    pub(crate) fn cancel_root_read(&mut self) {
        self.cancel_root_request();
        self.pending_imports.clear();
        // Dropping the old sender wakes every task queued by the previous root.
        self.root_tasks = root_task_channel();
        // set_root_movie retires reads belonging to the previous movie.
        self.session_generation = next_session_generation();
        self.movies.retain(|_, loader| loader.clip_read.is_none());
        for read in self.active_reads.drain(..) {
            read.abort.abort();
        }
    }

    fn cancel_root_request(&mut self) {
        if let Some((read, handle)) = self.root_read.take() {
            read.abort();
            if let Some(loader) = handle.and_then(|handle| self.get_loader_mut(handle)) {
                invalidate_generation(&mut loader.generation);
                loader.loader_status = LoaderStatus::Failed;
            }
        }
    }

    fn start_root_read(
        &mut self,
        loader: Option<LoaderHandle>,
    ) -> (
        futures::future::AbortHandle,
        futures::future::AbortRegistration,
    ) {
        self.cancel_root_request();
        let (abort, registration) = futures::future::AbortHandle::new_pair();
        self.root_read = Some((abort.clone(), loader));
        (abort, registration)
    }

    pub(crate) fn read_id(&self, owner: Avm2Object<'gc>) -> Option<u64> {
        self.active_reads
            .iter()
            .find(|read| read.owner == owner)
            .map(|read| read.id)
    }
    pub(crate) fn close_read(&mut self, owner: Avm2Object<'gc>) {
        if let Some(index) = self
            .active_reads
            .iter()
            .position(|read| read.owner == owner)
        {
            let read = self.active_reads.swap_remove(index);
            read.abort.abort();
            if let Some(movie) = read.movie {
                self.remove_loader(movie);
            }
        }
    }

    pub(crate) fn cancellable_read(
        &mut self,
        owner: Avm2Object<'gc>,
        player: &Arc<Mutex<Player>>,
        movie: Option<LoaderHandle>,
        future: OwnedFuture<(), Error>,
    ) -> OwnedFuture<(), Error> {
        let (id, registration) = self.start_read(owner, movie);
        Self::run_read(player, id, registration, future)
    }

    fn start_read(
        &mut self,
        owner: Avm2Object<'gc>,
        movie: Option<LoaderHandle>,
    ) -> (u64, futures::future::AbortRegistration) {
        self.close_read(owner);
        let (abort, registration) = futures::future::AbortHandle::new_pair();
        self.next_read += 1;
        let id = self.next_read;
        self.active_reads.push(ActiveRead {
            owner,
            id,
            movie,
            abort,
        });
        (id, registration)
    }

    fn start_movie_read(
        &mut self,
        handle: LoaderHandle,
        vm_data: MovieLoaderVMData<'gc>,
    ) -> (Option<LoaderRequest>, futures::future::AbortRegistration) {
        let (tag, registration) = if let MovieLoaderVMData::Avm2 { loader_info, .. } = vm_data
            && let Some(owner) = loader_info.loader()
        {
            let (id, registration) = self.start_read(owner.into(), Some(handle));
            (
                Some(LoaderRequest {
                    session_generation: self.session_generation,
                    request_id: id,
                    resource_version: loader_info.next_resource_version(),
                }),
                registration,
            )
        } else {
            (None, futures::future::AbortHandle::new_pair().1)
        };
        self.movies[handle].clip_read = Some(MovieRead(registration.handle()));
        (tag, registration)
    }

    fn run_read(
        player: &Arc<Mutex<Player>>,
        id: u64,
        registration: futures::future::AbortRegistration,
        future: OwnedFuture<(), Error>,
    ) -> OwnedFuture<(), Error> {
        let player = Arc::downgrade(player);
        Box::pin(async move {
            let result = futures::future::Abortable::new(future, registration)
                .await
                .unwrap_or(Ok(()));
            if let Some(player) = player.upgrade() {
                player.lock().unwrap().mutate_with_update_context(|ctx| {
                    ctx.load_manager.active_reads.retain(|read| read.id != id)
                });
            }
            result
        })
    }

    pub fn pending_counts(&self) -> (usize, usize) {
        (self.movies.len(), self.active_reads.len())
    }

    /// Add a new loader to the `LoadManager`.
    ///
    /// Returns the loader handle for later inspection. A loader handle is
    /// valid for as long as the load operation.
    ///
    /// After the load finishes, the loader should be removed (and the handle
    /// invalidated). This can be done with remove_loader.
    /// Movie loaders are removed automatically after the loader status is set
    /// accordingly.
    pub fn add_loader(&mut self, loader: MovieLoader<'gc>) -> LoaderHandle {
        let handle = self.movies.insert(loader);
        let loader = self.get_loader_mut(handle).unwrap();
        loader.self_handle = Some(handle);
        handle
    }

    /// Remove a completed loader.
    /// This is used to remove a loader after the loading or unloading process has completed.
    pub fn remove_loader(&mut self, handle: LoaderHandle) {
        self.movies.remove(handle);
        self.active_reads.retain(|read| read.movie != Some(handle));
    }

    /// Invalidate parses that target the same display object. The old future
    /// may finish naturally, but its generation check prevents installation or
    /// loader events after a replacement or unload.
    pub fn invalidate_target_loads(
        &mut self,
        target_clip: DisplayObject<'gc>,
        reason: TargetLoadChange,
    ) {
        for loader in self.movies.values_mut() {
            if DisplayObject::ptr_eq(loader.target_clip, target_clip) {
                invalidate_generation(&mut loader.generation);
                loader.loader_status = match (reason, loader.loader_status, loader.vm_data) {
                    (
                        TargetLoadChange::Unload,
                        LoaderStatus::BeforeStart | LoaderStatus::UnloadedBeforeStart,
                        MovieLoaderVMData::Avm1 {
                            broadcaster: Some(_),
                            ..
                        },
                    ) => LoaderStatus::UnloadedBeforeStart,
                    _ => LoaderStatus::Failed,
                };
                if loader.loader_status == LoaderStatus::Failed
                    && let Some(read) = &loader.clip_read
                {
                    read.0.abort();
                }
            }
        }
    }

    /// Retrieve a loader by handle.
    pub fn get_loader(&self, handle: LoaderHandle) -> Option<&MovieLoader<'gc>> {
        self.movies.get(handle)
    }

    /// Retrieve a loader by handle for mutation.
    pub fn get_loader_mut(&mut self, handle: LoaderHandle) -> Option<&mut MovieLoader<'gc>> {
        self.movies.get_mut(handle)
    }

    /// Checks if the target clip on the given handle's loader
    /// has been `avm1_removed()`. If so, it will set the `loader_status`
    /// to `Failed` and return `true`.
    /// This is used to prevent a loaded movie from executing
    /// if its target clip was removed before it finished loading.
    // TODO: Does this need adjusted for clip unloading?
    // (see the avm1/load_cancel_via_unloadclip and avm1/load_cancel_via_unloadmovie tests)
    pub fn load_cancelled_avm1(&mut self, handle: LoaderHandle) -> bool {
        match self.get_loader_mut(handle) {
            Some(MovieLoader {
                loader_status,
                target_clip,
                ..
            }) => {
                if target_clip.avm1_removed() {
                    *loader_status = LoaderStatus::Failed;
                    return true;
                }
            }
            _ => unreachable!(),
        }
        false
    }

    pub fn load_asset_movie(
        uc: &UpdateContext<'gc>,
        request: Request,
        importer_movie: MovieClip<'gc>,
    ) -> OwnedFuture<(), Error> {
        // TODO: Observe more closely how this should behave in AVM2.
        // It looks like AVM2 is more strict than AVM1 regarding when
        // something is not a valid import, and doesn't continue
        // executing when that is the case(?).
        let (registration, importer) = MovieClipHandle::start_import(uc, importer_movie);
        let abort = registration.handle();
        let player = uc.player.clone();
        let budgets = uc.load_manager.movie_budgets.clone();
        let address = uc.navigator.resolve_url(request.url());
        let read = resource::ReadTarget::new(uc, &registration);
        let fetch = read.fetch(move |player| player.fetch(request, FetchReason::LoadSwf));
        uc.resources.run_read(registration, async move {
            let address = address.as_ref().map_or("", Url::as_str);
            let preparation = Preparation::for_url(address, &budgets).await;
            let result: Result<_, Error> = async {
                let (mut body, url, _, _) =
                    budgets.fetch(address, fetch, None).await.map_err(|e| {
                        Error::FetchError(format!(
                            "Could not fetch: {:?} because {:?}",
                            e.url, e.error
                        ))
                    })?;
                body.abort = Some(abort);
                let content_type = ContentType::sniff(&body.bytes);
                let bytes_len = body.bytes.len();
                ruffle_render::profile::async_event("swfParseQueued", 0, 0, 0, bytes_len, None);
                let (parsed, elapsed) = preparation
                    .prepare(body, &budgets, url.clone(), Some(url.clone()), None)
                    .await;
                let (prepared, delivery) = parsed.map_err(|error| {
                    Error::FetchError(format!("Could not parse imported SWF: {error}"))
                })?;
                ruffle_render::profile::async_event(
                    "swfParseCompleted",
                    0,
                    0,
                    elapsed,
                    bytes_len,
                    None,
                );
                Ok((prepared, delivery, url, content_type))
            }
            .await;

            let Some(player) = player.upgrade() else {
                return Ok(());
            };
            player.lock().unwrap().mutate_with_update_context(|uc| {
                if importer.current(uc).is_none() {
                    return Ok(());
                }
                let (prepared, _delivery, url, content_type) = result?;
                if let PreparedContent::Movie(movie) = prepared {
                    let movie = SwfMovie::new(uc.gc(), movie);
                    let clip = MovieClip::new_import_assets(uc, movie, &importer);
                    clip.set_cur_preload_frame(0);
                    uc.library.library_for_movie_mut(movie, uc.gc_context);
                    tracing::info!("Loading imported movie: {:?}", url);
                    let finished = ExecutionLimit::for_preload(
                        uc.preload_budget,
                        ExecutionLimit::none(),
                        |limit| clip.preload(uc, limit),
                    );
                    if !finished && uc.preload_budget.is_some() {
                        if importer.current(uc).is_some() {
                            uc.load_manager.pending_imports.push_back(clip);
                        }
                        return Ok(());
                    }
                } else {
                    tracing::warn!(
                        "Unsupported content type for ImportAssets: {:?}",
                        content_type
                    );
                }
                // Library init actions may replace or unload their importer.
                if let Some(parent) = importer.current(uc) {
                    parent.finish_importing();
                }
                Ok(())
            })
        })
    }

    /// Kick off a movie clip load.
    ///
    /// Returns the loader's async process, which you will need to spawn.
    pub fn load_movie_into_clip_bytes(
        context: &mut UpdateContext<'gc>,
        target_clip: DisplayObject<'gc>,
        bytes: impl Into<bytes::Bytes>,
        loader_url: String,
        vm_data: MovieLoaderVMData<'gc>,
    ) -> Result<(), Error> {
        context
            .load_manager
            .invalidate_target_loads(target_clip, TargetLoadChange::Replacement);
        let loader = MovieLoader {
            self_handle: None,
            clip_read: None,
            generation: 0,
            target_clip,
            vm_data,
            loader_status: LoaderStatus::Pending,
            movie: None,
        };
        let handle = context.load_manager.add_loader(loader);
        let result = MovieLoader::movie_loader_bytes(handle, context, loader_url, bytes.into());
        if result.is_err() {
            context.load_manager.remove_loader(handle);
        }
        match result {
            Err(Error::Cancelled) => Ok(()),
            result => result,
        }
    }

    /// Fires the `onLoad` listener event for every MovieClip that has been
    /// initialized (ran its first frame).
    ///
    /// This also removes all movie loaders that have completed.
    pub fn movie_clip_on_load(
        &mut self,
        queue: &mut ActionQueue<'gc>,
        strings: &StringContext<'gc>,
    ) {
        // FIXME: This relies on the iteration order of the slotmap, which
        // is not defined. The container should be replaced with something
        // that preserves insertion order, such as `LinkedHashMap` -
        // unfortunately that doesn't provide automatic key generation.
        let mut loaders: Vec<_> = self.movies.keys().collect();
        // `SlotMap` doesn't provide reverse iteration, so reversing afterwards.
        loaders.reverse();

        // Removing the keys from `loaders` whose movie hasn't loaded yet.
        loaders.retain(|handle| {
            self.movies
                .get_mut(*handle)
                .expect("valid key")
                .movie_clip_loaded(queue, strings)
        });

        // Cleaning up the loaders that are done.
        for index in loaders {
            self.remove_loader(index);
        }
    }

    /// Imported libraries may themselves be waiting on another import. Advance
    /// each at most once before the root, including when the root is blocked.
    pub(crate) fn preload_imports(
        context: &mut UpdateContext<'gc>,
        limit: &mut ExecutionLimit,
    ) -> bool {
        for _ in 0..context.load_manager.pending_imports.len() {
            if limit.is_deferred() {
                break;
            }
            let Some(clip) = context.load_manager.pending_imports.pop_front() else {
                break;
            };
            if clip.current_importer(context).is_none() {
                continue;
            }
            let finished = clip.preload(context, limit);
            if let Some(importer) = clip.current_importer(context) {
                if finished {
                    importer.finish_importing();
                } else {
                    context.load_manager.pending_imports.push_back(clip);
                }
            }
        }
        context.load_manager.pending_imports.is_empty()
    }

    /// Process tags on all loaders in the Parsing phase.
    ///
    /// Returns true if *all* loaders finished preloading.
    pub fn preload_tick(context: &mut UpdateContext<'gc>, limit: &mut ExecutionLimit) -> bool {
        let mut did_finish = true;
        let handles: Vec<_> = context.load_manager.movies.iter().map(|(h, _)| h).collect();

        for handle in handles {
            if let Some(LoaderStatus::Parsing { status, redirected }) = context
                .load_manager
                .get_loader(handle)
                .map(|loader| loader.loader_status)
            {
                if limit.is_deferred() {
                    return false;
                }
                match MovieLoader::preload_tick(handle, context, limit, status, redirected) {
                    Ok(f) => did_finish = did_finish && f,
                    Err(e) => tracing::error!("Error encountered while preloading movie: {}", e),
                }
            }
        }

        did_finish
    }

    pub fn run_exit_frame(context: &mut UpdateContext<'gc>) {
        // The root movie might not have come from a loader, so check it separately.
        // `fire_init_and_complete_events` is idempotent, so we unconditionally call it here
        if let Some(movie) = context
            .stage
            .child_by_index(0)
            .and_then(|o| o.as_movie_clip())
        {
            movie.try_fire_loaderinfo_events(context);
        }
        let handles: Vec<_> = context.load_manager.movies.iter().map(|(h, _)| h).collect();
        for handle in handles {
            if let Some(MovieLoader { target_clip, .. }) = context.load_manager.get_loader(handle)
                && let Some(movie) = target_clip.as_movie_clip()
                && movie.try_fire_loaderinfo_events(context)
            {
                context.load_manager.remove_loader(handle)
            }
        }
    }
}

impl<'gc> UpdateContext<'gc> {
    /// Kick off a movie clip load.
    ///
    /// Returns the loader's async process, which you will need to spawn.
    pub fn load_movie_into_clip(
        &mut self,
        target_clip: DisplayObject<'gc>,
        mut request: Request,
        loader_url: Option<String>,
        vm_data: MovieLoaderVMData<'gc>,
    ) -> OwnedFuture<(), Error> {
        let player = self.player.clone();

        // When an AVM2 movie loads an AVM1 movie, that AVM1 movie cannot load
        // another movie over itself, as in loadMovie(..., _root). Attempts to
        // do so will be silently ignored.
        //
        // However, if the AVM1 movie uses MovieClipLoader.loadClip to load into
        // its _root, FP32 will segfault. We don't reproduce that behavior.
        if matches!(vm_data, MovieLoaderVMData::Avm1 { .. }) {
            // This check works because the only time AVM1 can access an MC with
            // `loader_info` set is when that MC is the root MC of an AVM1 movie
            // that was loaded by AVM2
            if target_clip
                .as_movie_clip()
                .and_then(|mc| mc.loader_info())
                .is_some()
            {
                // Return a future that does nothing
                return Box::pin(async move { Ok(()) });
            }
        }

        self.load_manager
            .invalidate_target_loads(target_clip, TargetLoadChange::Replacement);
        let replacing_root = self
            .stage
            .root_clip()
            .is_some_and(|root| DisplayObject::ptr_eq(target_clip, root));
        let loader = MovieLoader {
            self_handle: None,
            clip_read: None,
            generation: 0,
            target_clip,
            vm_data,
            loader_status: LoaderStatus::BeforeStart,
            movie: None,
        };
        let handle = self.load_manager.add_loader(loader);
        let budgets = self.load_manager.movie_budgets.clone();
        let registration = if replacing_root {
            self.load_manager.start_root_read(Some(handle)).1
        } else {
            let (tag, registration) = self.load_manager.start_movie_read(handle, vm_data);
            if let Some(tag) = tag {
                request.set_loader_request(tag);
            }
            registration
        };
        let loader = self.load_manager.get_loader_mut(handle).unwrap();
        let future = loader.movie_loader(
            player,
            request,
            loader_url,
            replacing_root,
            budgets,
            registration.handle(),
        );
        abortable_movie_read(future, registration)
    }
}

fn abortable_movie_read(
    future: OwnedFuture<(), Error>,
    registration: futures::future::AbortRegistration,
) -> OwnedFuture<(), Error> {
    Box::pin(async move {
        match futures::future::Abortable::new(future, registration).await {
            Err(_) | Ok(Err(Error::Cancelled)) => Ok(()),
            Ok(result) => result,
        }
    })
}

impl Default for LoadManager<'_> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
pub(crate) fn file_loader_fixture() -> crate::player::PlayerBuilder {
    // File reads reserve the entire input window. One poll must be able to
    // start this fixture's read while other loader tests run in parallel.
    let budget = ruffle_memory::MemoryManager::process().budget_bytes();
    crate::player::PlayerBuilder::new()
        .with_memory_manager(ruffle_memory::MemoryManager::new(budget))
}

#[cfg(test)]
mod generation_tests {
    #[test]
    fn newer_request_invalidates_previous_generation() {
        let mut generation = 0_u64;
        let first = super::next_generation(&mut generation);
        let second = super::next_generation(&mut generation);

        assert_ne!(first, second);
        assert!(!super::generation_is_current(generation, first));
        assert!(super::generation_is_current(generation, second));
    }

    #[test]
    fn invalidation_rejects_result_after_unload() {
        let mut generation = 0_u64;
        let request = super::next_generation(&mut generation);

        super::invalidate_generation(&mut generation);

        assert!(!super::generation_is_current(generation, request));
    }

    #[test]
    fn stale_load_bytes_parse_error_is_rejected_after_a_new_request() {
        let mut generation = 0_u64;
        let stale = super::next_generation(&mut generation);
        let _current = super::next_generation(&mut generation);

        assert!(!super::generation_is_current(generation, stale));
    }

    #[test]
    fn root_parse_rejects_non_swf_without_panicking() {
        let result = super::PreparedContent::Other(bytes::Bytes::new()).into_movie();
        assert!(matches!(
            result,
            Err(super::Error::UnexpectedData(
                super::ContentType::Swf,
                super::ContentType::Unknown
            ))
        ));
    }
}

fn next_generation(generation: &mut u64) -> u64 {
    *generation = generation.wrapping_add(1);
    *generation
}

fn invalidate_generation(generation: &mut u64) {
    let _ = next_generation(generation);
}

fn generation_is_current(current: u64, expected: u64) -> bool {
    current == expected
}

async fn wait_for_full_response(
    response: OwnedFuture<Box<dyn SuccessResponse>, ErrorResponse>,
) -> Result<(bytes::Bytes, String, u16, bool), ErrorResponse> {
    let response = response.await?;
    let url = response.url().to_string();
    let status = response.status();
    let redirected = response.redirected();
    let body = response.body_bytes().await;

    match body {
        Ok(body) => Ok((body, url, status, redirected)),
        Err(error) => Err(ErrorResponse { url, error }),
    }
}

#[derive(Clone, Copy)]
pub enum TargetLoadChange {
    Replacement,
    Unload,
}

/// The completion status of a `Loader` loading a movie.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoaderStatus {
    BeforeStart,
    /// Flash still sends one AVM1 onLoadStart after an explicit same-turn unload.
    UnloadedBeforeStart,
    /// The movie hasn't been loaded yet.
    Pending,
    /// The movie is currently being parsed (e.g. mc.preload)
    Parsing {
        status: u16,
        redirected: bool,
    },
    /// The movie loaded successfully.
    Succeeded,
    /// An error occurred while loading the movie.
    Failed,
}

#[derive(Collect, Clone, Copy)]
#[collect(no_drop)]
pub enum MovieLoaderVMData<'gc> {
    Avm1 {
        broadcaster: Option<Object<'gc>>,

        /// The clip that loads the movie.
        ///
        /// Used as base clip for invoking loader events.
        base_clip: DisplayObject<'gc>,
    },
    Avm2 {
        loader_info: LoaderInfoObject<'gc>,

        /// The context of the SWF being loaded.
        context: Option<Avm2Object<'gc>>,

        /// The default domain this SWF will use.
        default_domain: Avm2Domain<'gc>,

        /// Extra information; provided only if the SWF was loaded using
        /// `Loader.loadBytes`.
        #[collect(require_static)]
        load_bytes_info: Option<LoadBytesInfo>,
    },
}

impl<'gc> MovieLoaderVMData<'gc> {
    fn load_bytes_info(&self) -> Option<LoadBytesInfo> {
        match self {
            MovieLoaderVMData::Avm2 {
                load_bytes_info, ..
            } => *load_bytes_info,
            _ => None,
        }
    }
}

struct MovieRead(futures::future::AbortHandle);

impl Drop for MovieRead {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// A struct that holds the state for asynchronous movie loads.
#[derive(Collect)]
#[collect(no_drop)]
pub struct MovieLoader<'gc> {
    /// The handle to refer to this loader instance.
    #[collect(require_static)]
    self_handle: Option<LoaderHandle>,
    #[collect(require_static)]
    clip_read: Option<MovieRead>,

    /// Monotonically increasing request token. Results from older requests
    /// are discarded before they can touch AVM state.
    #[collect(require_static)]
    generation: u64,

    /// The target movie clip to load the movie into.
    target_clip: DisplayObject<'gc>,

    // Virtual-machine specific data (AVM1 or AVM2)
    vm_data: MovieLoaderVMData<'gc>,

    /// Indicates the completion status of this loader.
    ///
    /// This flag exists to prevent a situation in which loading a movie
    /// into a clip that has not yet fired its Load event causes the
    /// loader to be prematurely removed. This flag is only set when either
    /// the movie has been replaced (and thus Load events can be trusted)
    /// or an error has occurred (in which case we don't care about the
    /// loader anymore).
    #[collect(require_static)]
    loader_status: LoaderStatus,

    /// The SWF being loaded.
    ///
    /// This is only available if the asynchronous loader path has
    /// completed and we expect the Player to periodically tick preload
    /// until loading completes.
    movie: Option<SwfMovie<'gc>>,
}

impl<'gc> LoadManager<'gc> {
    fn generation_matches(&self, handle: LoaderHandle, generation: u64) -> bool {
        self.movies
            .get(handle)
            .map(|loader| generation_is_current(loader.generation, generation))
            .unwrap_or(false)
    }
}

impl<'gc> MovieLoader<'gc> {
    fn replace_root_movie(&mut self, new_root: DisplayObject<'gc>) {
        self.target_clip = new_root;
        if let MovieLoaderVMData::Avm1 { base_clip, .. } = &mut self.vm_data {
            *base_clip = new_root;
        }
    }

    /// Process tags on a loaded movie.
    ///
    /// Is only callable on Movie loaders, panics otherwise. Will
    /// do nothing unless the movie is ready to be preloaded. Movies which
    /// complete their preload will fire all events and be removed from the
    /// load manager queue.
    ///
    /// Returns true if the movie finished preloading.
    ///
    /// Returns any AVM errors encountered while sending events to user code.
    fn preload_tick(
        handle: LoaderHandle,
        context: &mut UpdateContext<'gc>,
        limit: &mut ExecutionLimit,
        status: u16,
        redirected: bool,
    ) -> Result<bool, Error> {
        let mc = match context.load_manager.get_loader(handle) {
            Some(Self {
                target_clip,
                movie,
                vm_data,
                ..
            }) => {
                let from_bytes = vm_data.load_bytes_info().is_some();

                if movie.is_none() {
                    //Non-SWF load or file not loaded yet
                    return Ok(false);
                }

                // Loader.loadBytes movies never participate in preloading
                if from_bytes {
                    return Ok(true);
                }

                if target_clip.as_movie_clip().is_none() {
                    // Non-movie-clip loads should not be handled in preload_tick
                    tracing::error!("Cannot preload non-movie-clip loader");
                    return Ok(false);
                }

                *target_clip
            }
            None => return Err(Error::Cancelled),
        };

        let mc = mc.as_movie_clip().unwrap();

        let did_finish = mc.preload(context, limit);

        MovieLoader::movie_loader_progress(
            handle,
            context,
            mc.compressed_loaded_bytes() as usize,
            mc.compressed_total_bytes() as usize,
        )?;

        if did_finish {
            MovieLoader::movie_loader_complete(
                handle,
                context,
                Some(mc.into()),
                status,
                redirected,
            )?;
        }

        Ok(did_finish)
    }

    /// Construct a future for the given movie loader.
    ///
    /// The given future should be passed immediately to an executor; it will
    /// take responsibility for running the loader to completion.
    ///
    /// If the loader is not a movie then the returned future will yield an
    /// error immediately once spawned.
    fn movie_loader(
        &mut self,
        player: Weak<Mutex<Player>>,
        request: Request,
        loader_url: Option<String>,
        replacing_root_movie: bool,
        budgets: MovieBudgets,
        abort: futures::future::AbortHandle,
    ) -> OwnedFuture<(), Error> {
        let handle = self.self_handle.expect("Loader not self-introduced");
        let generation = next_generation(&mut self.generation);

        Box::pin(async move {
            let Some(start_player) = player.upgrade() else {
                return Ok(());
            };
            let current = start_player.lock().unwrap().mutate_with_update_context(
                |uc| -> Result<bool, Error> {
                    let Some(loader) = uc.load_manager.get_loader_mut(handle) else {
                        return Ok(false);
                    };
                    if loader.generation != generation {
                        if loader.loader_status == LoaderStatus::UnloadedBeforeStart {
                            loader.loader_status = LoaderStatus::Failed;
                            MovieLoader::movie_loader_start(handle, uc)?;
                        }
                        return Ok(false);
                    }
                    loader.loader_status = LoaderStatus::Pending;
                    Ok(true)
                },
            )?;
            if !current {
                return Ok(());
            }
            let request_url = request.url().to_string();
            let resolved_url = start_player
                .lock()
                .unwrap()
                .navigator()
                .resolve_url(&request_url);

            let address = resolved_url
                .as_ref()
                .map_or_else(|_| request_url.clone(), ToString::to_string);

            start_player
                .lock()
                .unwrap()
                .update(|uc| -> Result<(), Error> {
                    let clip = match uc.load_manager.get_loader(handle) {
                        Some(MovieLoader { target_clip, .. }) => *target_clip,
                        None => return Err(Error::Cancelled),
                    };

                    if uc.load_manager.load_cancelled_avm1(handle) {
                        tracing::warn!("movie_loader: Target clip was already AVM1 removed");
                        return Err(Error::Cancelled);
                    }

                    if let Some(mc) = clip.as_movie_clip() {
                        if !mc.movie().is_action_script_3() {
                            mc.avm1_unload(uc);

                            // Clear deletable properties on the target before loading.
                            // Properties written during the subsequent onLoad events will persist.
                            // Note: skip this step when we can't execute code (swf_version is 0).
                            //   This will happen in case we're replacing an error movie.
                            if let Some(clip_object) = mc.object1()
                                && mc.swf_version() > 0
                            {
                                let mut activation = Activation::from_nothing(
                                    uc,
                                    ActivationIdentifier::root("unknown"),
                                    clip,
                                );

                                for key in clip_object.get_keys(&mut activation, true) {
                                    clip_object.delete(&mut activation, key);
                                }
                            }
                        }

                        // Before the actual SWF is loaded, an initial loading state is entered.
                        MovieLoader::load_initial_loading_swf(mc, uc, &request_url, resolved_url);
                    }

                    MovieLoader::movie_loader_start(handle, uc)
                })?;

            drop(start_player);
            if abort.is_aborted() {
                return Ok(());
            }
            let preparation = Preparation::for_url(&address, &budgets).await;
            let request_tag = request.loader_request();
            let Some(fetch_player) = player.upgrade() else {
                return Ok(());
            };
            let fetch = fetch_player
                .lock()
                .unwrap()
                .fetch(request, FetchReason::LoadSwf);
            drop(fetch_player);
            let response = budgets.fetch(&address, fetch, request_tag).await;
            match response {
                Ok((mut body, url, status, redirected)) => {
                    body.abort = Some(abort);
                    let body_len = body.bytes.len();
                    ruffle_render::profile::async_event(
                        "swfParseQueued",
                        generation,
                        0,
                        0,
                        body_len,
                        None,
                    );
                    let (parsed, elapsed) = preparation
                        .prepare(body, &budgets, url.clone(), loader_url.clone(), None)
                        .await;
                    let Some(player) = player.upgrade() else {
                        return Ok(());
                    };
                    let mut player = player.lock().unwrap();
                    if !player.mutate_with_update_context(|uc| {
                        uc.load_manager.generation_matches(handle, generation)
                    }) {
                        return Ok(());
                    }
                    let (prepared, delivery) = match parsed {
                        Ok(prepared) => prepared,
                        Err(_) => {
                            return player.mutate_with_update_context(|uc| {
                                MovieLoader::movie_loader_error(
                                    handle,
                                    uc,
                                    "Could not parse SWF",
                                    status,
                                    redirected,
                                    url,
                                )
                            });
                        }
                    };
                    if replacing_root_movie {
                        let movie = match prepared.into_movie() {
                            Ok(movie) => movie,
                            Err(error) => {
                                return player.mutate_with_update_context(|uc| {
                                    MovieLoader::movie_loader_error(
                                        handle,
                                        uc,
                                        &error.to_string(),
                                        status,
                                        redirected,
                                        url,
                                    )
                                });
                            }
                        };
                        Self::on_success_root_movie(
                            player, handle, generation, body_len, elapsed, movie, status,
                            redirected,
                        )?;
                    } else {
                        player.mutate_with_update_context(|uc| {
                            Self::on_success(
                                uc, handle, generation, loader_url, prepared, body_len, url,
                                status, redirected, elapsed, &delivery,
                            )
                        })?;
                    }
                }
                Err(response) => {
                    let Some(player) = player.upgrade() else {
                        return Ok(());
                    };
                    let mut player = player.lock().unwrap();
                    let mut current = false;
                    player.mutate_with_update_context(|uc| -> Result<(), Error> {
                        current = uc.load_manager.generation_matches(handle, generation);
                        if !current {
                            ruffle_render::profile::async_event(
                                "swfParseDropped",
                                generation,
                                0,
                                0,
                                0,
                                Some("stale-error"),
                            );
                        }
                        Ok(())
                    })?;
                    if current {
                        Self::on_error(player, handle, response)?;
                    }
                }
            }

            Ok(())
        })
    }

    fn on_success_root_movie(
        mut player: MutexGuard<'_, Player>,
        handle: LoaderHandle,
        generation: u64,
        body_len: usize,
        parse_duration_ns: u64,
        movie: SwfMovieData,
        status: u16,
        redirected: bool,
    ) -> Result<(), Error> {
        player.mutate_with_update_context(|uc| {
            if !uc.load_manager.generation_matches(handle, generation) {
                ruffle_render::profile::async_event(
                    "swfParseDropped",
                    generation,
                    0,
                    0,
                    body_len,
                    Some("stale"),
                );
                return Ok(());
            }
            ruffle_render::profile::async_event(
                "swfParseCompleted",
                generation,
                0,
                parse_duration_ns,
                body_len,
                None,
            );
            // Make a copy of the properties on the root, so we can put them back after replacing it
            let mut root_properties: IndexMap<AvmString, Value> = IndexMap::new();
            if let Some(root) = uc.stage.root_clip()
                && let Some(root_object) = root.object1()
            {
                let mut activation =
                    Activation::from_nothing(uc, ActivationIdentifier::root("unknown"), root);
                for key in root_object.get_keys(&mut activation, true) {
                    let val = root_object
                        .get_stored(key, &mut activation)
                        .unwrap_or(Value::Undefined);
                    root_properties.insert(key, val);
                }
            }

            if !uc.load_manager.generation_matches(handle, generation) {
                return Ok(());
            }
            uc.load_manager.root_read.take();
            uc.replace_root_movie(movie);

            if let Some(root_clip) = uc.stage.root_clip()
                && let Some(ml) = uc.load_manager.get_loader_mut(handle)
            {
                // Further AVM1 events are dispatched in relation to the new root.
                // TODO Maybe we could use a MCR here?
                ml.replace_root_movie(root_clip);
            }

            // Add the copied properties back onto the new root
            if !root_properties.is_empty()
                && let Some(root) = uc.stage.root_clip()
                && let Some(clip_object) = root.object1()
            {
                let mut activation =
                    Activation::from_nothing(uc, ActivationIdentifier::root("unknown"), root);
                for (key, val) in root_properties {
                    let _ = clip_object.set(key, val, &mut activation);
                }
            }

            // For some reason, progress event is dispatched twice here.
            MovieLoader::movie_loader_progress(handle, uc, body_len, body_len)?;
            MovieLoader::movie_loader_progress(handle, uc, body_len, body_len)?;

            MovieLoader::movie_loader_complete(handle, uc, None, status, redirected)
        })?;
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn on_success(
        uc: &mut UpdateContext<'_>,
        handle: LoaderHandle,
        generation: u64,
        loader_url: Option<String>,
        content: PreparedContent,
        body_len: usize,
        url: String,
        status: u16,
        redirected: bool,
        parse_duration_ns: u64,
        delivery: &movie::Delivery,
    ) -> Result<(), Error> {
        MovieLoader::movie_loader_data(
            handle,
            uc,
            body_len,
            url,
            status,
            redirected,
            loader_url,
            content,
            generation,
            parse_duration_ns,
            Some(delivery),
        )
    }

    fn on_error(
        mut player: MutexGuard<'_, Player>,
        handle: LoaderHandle,
        response: ErrorResponse,
    ) -> Result<(), Error> {
        tracing::error!(
            "Error during movie loading of {:?}: {:?}",
            response.url,
            response.error
        );
        player.update(|uc| -> Result<(), Error> {
            // FIXME - match Flash's error message

            let (status_code, redirected) =
                if let Error::HttpNotOk(_, status_code, redirected, _) = response.error {
                    (status_code, redirected)
                } else {
                    (0, false)
                };
            MovieLoader::movie_loader_error(
                handle,
                uc,
                "Movie loader error",
                status_code,
                redirected,
                response.url,
            )
        })?;
        Ok(())
    }

    pub fn movie_loader_bytes(
        handle: LoaderHandle,
        uc: &mut UpdateContext<'gc>,
        loader_url: String,
        bytes: bytes::Bytes,
    ) -> Result<(), Error> {
        use futures::FutureExt;
        let (generation, vm_data, clip) = match uc.load_manager.get_loader_mut(handle) {
            Some(loader) => (
                next_generation(&mut loader.generation),
                loader.vm_data,
                loader.target_clip,
            ),
            None => return Err(Error::Cancelled),
        };
        let local = use_inline_movie_parse(&loader_url);
        let (tag, registration) = uc.load_manager.start_movie_read(handle, vm_data);
        let abort = registration.handle();
        let player = uc.player.clone();
        if let Some(mc) = clip.as_movie_clip() {
            if !mc.movie().is_action_script_3() {
                mc.avm1_unload(uc);
            }
            mc.replace_with_movie(uc, None, false, None);
        }
        let generated_url = format!("{}/[[DYNAMIC]]/1", loader_url);
        let load_bytes_info = vm_data.load_bytes_info();
        let budgets = uc.load_manager.movie_budgets.clone();
        let len = bytes.len();
        let snapshot = budgets.capture_snapshot(bytes);
        let parse_url = generated_url.clone();
        let origin = loader_url.clone();
        let mut prepare = Box::pin(async move {
            let mut input = snapshot.await?;
            input.loader_request = tag;
            input.abort = Some(abort);
            let mode = if local {
                Preparation::Inline
            } else {
                Preparation::for_bytes(&budgets)
            };
            Ok::<_, std::io::Error>(
                mode.prepare(input, &budgets, parse_url, Some(origin), load_bytes_info)
                    .await,
            )
        });
        // Preserve synchronous local loadBytes progress whenever admitted.
        // On contention leave the player free to consume the earlier result.
        if local && let Some(result) = prepare.as_mut().now_or_never() {
            let (parsed, elapsed) = result?;
            let (content, delivery) = parsed?;
            return Self::on_success(
                uc,
                handle,
                generation,
                Some(loader_url),
                content,
                len,
                generated_url,
                0,
                false,
                elapsed,
                &delivery,
            );
        }
        let future = Box::pin(async move {
            ruffle_render::profile::async_event("swfParseQueued", generation, 0, 0, len, None);
            let (parsed, parse_duration_ns) = match prepare.await {
                Ok(prepared) => prepared,
                Err(error) => {
                    tracing::warn!("Could not retain Loader.loadBytes snapshot: {error}");
                    let Some(player) = player.upgrade() else {
                        return Ok(());
                    };
                    return player.lock().unwrap().mutate_with_update_context(|uc| {
                        if !uc.load_manager.generation_matches(handle, generation) {
                            return Ok(());
                        }
                        MovieLoader::movie_loader_error(
                            handle,
                            uc,
                            "Could not read movie bytes",
                            0,
                            false,
                            generated_url,
                        )
                    });
                }
            };
            let Some(player) = player.upgrade() else {
                return Ok(());
            };
            let mut player = player.lock().unwrap();
            match parsed {
                Ok((content, delivery)) => player.mutate_with_update_context(|uc| {
                    Self::on_success(
                        uc,
                        handle,
                        generation,
                        Some(loader_url),
                        content,
                        len,
                        generated_url,
                        0,
                        false,
                        parse_duration_ns,
                        &delivery,
                    )
                }),
                Err(_error) => player.mutate_with_update_context(|uc| {
                    MovieLoader::movie_loader_parse_error(handle, uc, generation, generated_url)
                }),
            }
        });
        let future = abortable_movie_read(future, registration);
        if !local {
            MovieLoader::movie_loader_start(handle, uc)?;
        }
        uc.spawn_future(future);
        Ok(())
    }
}

/// Replace any pending root request. Transport and preparation run outside the player lock.
pub fn load_root_movie(
    uc: &mut UpdateContext<'_>,
    request: Request,
    parameters: Vec<(String, String)>,
    on_metadata: Box<dyn FnOnce(&swf::HeaderExt)>,
) -> OwnedFuture<(), Error> {
    let (abort, registration) = uc.load_manager.start_root_read(None);
    let player = Arc::downgrade(&uc.player_handle());
    let address = uc
        .navigator
        .resolve_url(request.url())
        .map_or_else(|_| request.url().to_owned(), |url| url.to_string());
    let fetch = uc.resources.root_movie(uc.navigator, request);
    let budgets = uc.load_manager.movie_budgets.clone();
    let spoofed = uc.spoofed_url.map(str::to_owned);
    let load = async move {
        let prepared = async {
            let preparation = Preparation::for_url(&address, &budgets).await;
            let reservation = budgets.reserve_before_fetch(&address).await;
            let response = fetch.await.map_err(|e| (false, e.error))?;
            let url = spoofed.unwrap_or_else(|| response.url().into_owned());
            let input = budgets
                .read(response, reservation, None)
                .await
                .map_err(|e| (true, e))?;
            let (content, _) = preparation.prepare(input, &budgets, url, None, None).await;
            content
                .map_err(|e| Error::FetchError(format!("Could not parse root SWF: {e}")))
                .and_then(|(content, delivery)| Ok((content.into_movie()?, delivery)))
                .map_err(|e| (true, e))
        }
        .await;
        let Some(player) = player.upgrade().filter(|_| !abort.is_aborted()) else {
            return Ok(());
        };
        let (mut movie, _delivery) = match prepared {
            Ok(result) => result,
            Err((invalid, error)) => {
                player.lock().unwrap().mutate_with_update_context(|uc| {
                    uc.load_manager.root_read.take();
                    uc.ui
                        .display_root_movie_download_failed_message(invalid, error.to_string());
                });
                return Err(error);
            }
        };
        on_metadata(movie.header());
        // The host callback may start a different root request.
        if !abort.is_aborted() {
            movie.append_parameters(parameters);
            player.lock().unwrap().mutate_with_update_context(|uc| {
                uc.load_manager.root_read.take();
                if uc.stage.root_clip().is_some() {
                    uc.replace_root_movie(movie);
                } else {
                    uc.set_root_movie(movie);
                }
            });
        }
        Ok(())
    };
    Box::pin(async move {
        futures::future::Abortable::new(load, registration)
            .await
            .unwrap_or(Ok(()))
    })
}

/// Kick off a form data load into an AVM1 object.
///
/// Returns the loader's async process, which you will need to spawn.
pub fn load_form_into_object<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: Object<'gc>,
    request: Request,
) -> OwnedFuture<(), Error> {
    let registration = futures::future::AbortHandle::new_pair().1;
    let read = resource::ReadTarget::new(uc, &registration);
    let fetch = read.fetch(move |player| player.fetch(request, FetchReason::Other));
    let target_object = ObjectHandle::stash(uc, target_object);
    uc.resources.run_read(registration, async move {
        let response = fetch.await.map_err(|e| e.error)?;
        let response_encoding = response.text_encoding();
        let body = response.body_bytes().await?;

        // Fire the load handler.
        read.deliver(|uc| {
            let that = target_object.fetch(uc);

            let mut activation =
                Activation::from_stub(uc, ActivationIdentifier::root("[Form Loader]"));

            let utf8_string;
            let utf8_body = if activation.context.system.use_codepage {
                // Determine the encoding
                let encoding = if let Some(encoding) = response_encoding {
                    encoding
                } else {
                    let mut encoding_detector = EncodingDetector::new();
                    encoding_detector.feed(&body, true);
                    encoding_detector.guess(None, true)
                };

                // Convert the text into UTF-8
                utf8_string = encoding.decode(&body).0;
                utf8_string.as_bytes()
            } else if activation.context.root_swf.version() <= 5 {
                utf8_string = WINDOWS_1252.decode(&body).0;
                utf8_string.as_bytes()
            } else {
                &body
            };

            for (k, v) in form_urlencoded::parse(utf8_body) {
                let k = AvmString::new_utf8(activation.gc(), k);
                let v = AvmString::new_utf8(activation.gc(), v);
                that.set(k, v, &mut activation)?;
                if read.cancelled() {
                    return Ok(());
                }
            }

            // Fire the onData method and event.
            if let Some(display_object) = that.as_display_object()
                && let Some(movie_clip) = display_object.as_movie_clip()
            {
                activation.context.action_queue.queue_action(
                    movie_clip.into(),
                    ActionType::Method {
                        object: that,
                        name: istr!("onData"),
                        args: vec![],
                    },
                    false,
                );
                movie_clip.event_dispatch(activation.context, ClipEvent::Data);
            }

            Ok(())
        })
    })
}

/// Kick off a form data load into an `LoadVars` AVM1 object.
///
/// Returns the loader's async process, which you will need to spawn.
pub fn load_form_into_load_vars<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: Object<'gc>,
    request: Request,
) -> OwnedFuture<(), Error> {
    let registration = futures::future::AbortHandle::new_pair().1;
    let read = resource::ReadTarget::new(uc, &registration);
    let fetch = read.fetch(move |player| player.fetch(request, FetchReason::Other));
    let target_object = ObjectHandle::stash(uc, target_object);
    uc.resources.run_read(registration, async move {
        let response = wait_for_full_response(fetch).await;
        read.deliver(|uc| {
            let that = target_object.fetch(uc);

            let mut activation = Activation::from_stub(uc, ActivationIdentifier::root("[Loader]"));

            match response {
                Ok((body, _, status, _)) => {
                    let length = body.len();

                    // Set the properties used by the getBytesTotal and getBytesLoaded methods.
                    that.set(
                        istr!("_bytesTotal"),
                        Value::from_usize_lossy(length),
                        &mut activation,
                    )?;
                    if read.cancelled() {
                        return Ok(());
                    }
                    if length > 0 {
                        that.set(
                            istr!("_bytesLoaded"),
                            Value::from_usize_lossy(length),
                            &mut activation,
                        )?;
                        if read.cancelled() {
                            return Ok(());
                        }
                    }

                    let _ = that.call_method(
                        istr!("onHTTPStatus"),
                        &[status.into()],
                        &mut activation,
                        ExecutionReason::Special,
                    );

                    if read.cancelled() {
                        return Ok(());
                    }
                    // Fire the onData method with the loaded string.
                    // If the loaded data is an empty string, the load is considered unsuccessful.
                    let value_data = if length == 0 {
                        Value::Undefined
                    } else {
                        AvmString::new_utf8(activation.gc(), UTF_8.decode(&body).0).into()
                    };
                    let _ = that.call_method(
                        istr!("onData"),
                        &[value_data],
                        &mut activation,
                        ExecutionReason::Special,
                    );
                }
                Err(response) => {
                    tracing::error!(
                        "Error during LoadVars load of {:?}: {:?}",
                        response.url,
                        response.error
                    );

                    let status_code = if let Error::HttpNotOk(_, status_code, _, _) = response.error
                    {
                        status_code
                    } else {
                        0
                    };

                    let _ = that.call_method(
                        istr!("onHTTPStatus"),
                        &[status_code.into()],
                        &mut activation,
                        ExecutionReason::Special,
                    );

                    if read.cancelled() {
                        return Ok(());
                    }
                    // Fire the onData method with no data to indicate an unsuccessful load.
                    let _ = that.call_method(
                        istr!("onData"),
                        &[Value::Undefined],
                        &mut activation,
                        ExecutionReason::Special,
                    );
                }
            }

            Ok(())
        })
    })
}

/// Kick off an AVM1 StyleSheet load.
///
/// Returns the loader's async process, which you will need to spawn.
pub fn load_stylesheet<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: Object<'gc>,
    request: Request,
) -> OwnedFuture<(), Error> {
    let registration = futures::future::AbortHandle::new_pair().1;
    let read = resource::ReadTarget::new(uc, &registration);
    let fetch = read.fetch(move |player| player.fetch(request, FetchReason::Other));
    let target_object = ObjectHandle::stash(uc, target_object);
    uc.resources.run_read(registration, async move {
        let response = wait_for_full_response(fetch).await;
        read.deliver(|uc| {
            let that = target_object.fetch(uc);

            let mut activation = Activation::from_stub(uc, ActivationIdentifier::root("[Loader]"));

            match response {
                Ok((body, _, _, _)) => {
                    // Fire the parse & onLoad methods with the loaded string.
                    let css = AvmString::new_utf8(activation.gc(), UTF_8.decode(&body).0);
                    let success = that
                        .call_method(
                            istr!("parse"),
                            &[css.into()],
                            &mut activation,
                            ExecutionReason::Special,
                        )
                        .unwrap_or(Value::Bool(false));
                    if read.cancelled() {
                        return Ok(());
                    }
                    let _ = that.call_method(
                        istr!("onLoad"),
                        &[success],
                        &mut activation,
                        ExecutionReason::Special,
                    );
                }
                Err(response) => {
                    tracing::error!(
                        "Error during AVM1 stylesheet load of {:?}: {:?}",
                        response.url,
                        response.error
                    );

                    let _ = that.call_method(
                        istr!("onLoad"),
                        &[Value::Bool(false)],
                        &mut activation,
                        ExecutionReason::Special,
                    );
                }
            }

            Ok(())
        })
    })
}

/// Kick off a data load into a `URLLoader`, updating
/// its `data` property when the load completes.
///
/// Returns the loader's async process, which you will need to spawn.
pub fn load_data_into_url_loader<'gc>(
    uc: &mut UpdateContext<'gc>,
    target: Avm2ScriptObject<'gc>,
    request: Request,
) -> OwnedFuture<(), Error> {
    let (id, registration) = uc.load_manager.start_read(target.into(), None);
    let read = resource::ReadTarget::new(uc, &registration);
    let target = Avm2ScriptObjectHandle::stash(uc, target);
    let fetch = read.fetch(move |player| player.fetch(request, FetchReason::UrlLoader));
    let future = Box::pin(async move {
        let response = wait_for_full_response(fetch).await;
        read.deliver(|uc| {
            let target = Avm2Object::from(target.fetch(uc));
            if uc.load_manager.read_id(target) != Some(id) {
                return Ok(());
            }
            let mut activation = Avm2Activation::from_nothing(uc);

            fn set_data<'a, 'gc: 'a>(
                body: bytes::Bytes,
                activation: &mut Avm2Activation<'a, 'gc>,
                target: Avm2Object<'gc>,
            ) {
                use crate::avm2::globals::slots::flash_net_url_loader as url_loader_slots;

                let body_len = Avm2Value::from_usize_lossy(body.len());

                // TODO - update these as the download progresses
                target
                    .set_slot(url_loader_slots::BYTES_LOADED, body_len, activation)
                    .unwrap();
                target
                    .set_slot(url_loader_slots::BYTES_TOTAL, body_len, activation)
                    .unwrap();

                let data_format = target
                    .get_slot(url_loader_slots::DATA_FORMAT)
                    .coerce_to_string(activation)
                    .expect("The dataFormat field is typed String");

                let data_object = if &data_format == b"binary" {
                    let storage = ByteArrayStorage::from_vec(activation.context, body.into());
                    let bytearray = ByteArrayObject::from_storage(activation.context, storage);

                    Some(bytearray.into())
                } else if &data_format == b"variables" {
                    if body.is_empty() {
                        None
                    } else {
                        let string_value = strip_bom(activation, &body);

                        activation
                            .avm2()
                            .classes()
                            .urlvariables
                            .construct(activation, &[string_value.into()])
                            .ok()
                    }
                } else {
                    if &data_format != b"text" {
                        tracing::warn!("Invalid URLLoaderDataFormat: {}", data_format);
                    }

                    Some(strip_bom(activation, &body).into())
                };

                if let Some(data_object) = data_object {
                    target
                        .set_slot(url_loader_slots::DATA, data_object, activation)
                        .unwrap();
                }
            }

            match response {
                Ok((body, _, status, redirected)) => {
                    let total_len = body.len();

                    // FIXME - the "open" event should be fired earlier, just before
                    // we start to fetch the data.
                    // However, the "open" event should not be fired if an IO error
                    // occurs opening the connection (e.g. if a file does not exist on disk).
                    // We currently have no way of detecting this, so we settle for firing
                    // the event after the entire fetch is complete. This causes there
                    // to a longer delay between the initial load triggered by the script
                    // and the "load" event firing, but it ensures that we match
                    // the Flash behavior w.r.t when an event is fired vs not fired.
                    let open_evt = Avm2EventObject::bare_default_event(activation.context, "open");
                    Avm2::dispatch_event(activation.context, open_evt, target);
                    if activation.context.load_manager.read_id(target) != Some(id) {
                        return Ok(());
                    }
                    set_data(body, &mut activation, target);

                    // FIXME - we should fire "progress" events as we receive data, not
                    // just at the end
                    let progress_evt = Avm2EventObject::progress_event(
                        &mut activation,
                        "progress",
                        total_len,
                        total_len,
                    );

                    Avm2::dispatch_event(activation.context, progress_evt, target);
                    if activation.context.load_manager.read_id(target) != Some(id) {
                        return Ok(());
                    }

                    let http_status_evt =
                        Avm2EventObject::http_status_event(&mut activation, status, redirected);

                    Avm2::dispatch_event(activation.context, http_status_evt, target);
                    if activation.context.load_manager.read_id(target) != Some(id) {
                        return Ok(());
                    }

                    let complete_evt =
                        Avm2EventObject::bare_default_event(activation.context, "complete");
                    Avm2::dispatch_event(uc, complete_evt, target);
                }
                Err(response) => {
                    tracing::error!(
                        "Error during URLLoader load of {:?}: {:?}",
                        response.url,
                        response.error
                    );

                    // Testing with Flash shoes that the 'data' property is cleared
                    // when an error occurs

                    set_data(bytes::Bytes::new(), &mut activation, target);

                    let (status_code, redirected) =
                        if let Error::HttpNotOk(_, status_code, redirected, _) = response.error {
                            (status_code, redirected)
                        } else {
                            (0, false)
                        };
                    let http_status_evt = Avm2EventObject::http_status_event(
                        &mut activation,
                        status_code,
                        redirected,
                    );

                    Avm2::dispatch_event(activation.context, http_status_evt, target);
                    if activation.context.load_manager.read_id(target) != Some(id) {
                        return Ok(());
                    }

                    // FIXME - Match the exact error message generated by Flash
                    let io_error_evt = Avm2EventObject::io_error_event(
                        &mut activation,
                        "Error #2032: Stream Error",
                        2032,
                    );

                    Avm2::dispatch_event(uc, io_error_evt, target);
                }
            }

            Ok(())
        })
    });
    LoadManager::run_read(&uc.player_handle(), id, registration, future)
}

/// Kick off an AVM1 audio load.
///
/// Returns the loader's async process, which you will need to spawn.
pub fn load_sound_avm1<'gc>(
    uc: &UpdateContext<'gc>,
    sound_object: Object<'gc>,
    request: Request,
    registration: futures::future::AbortRegistration,
) -> OwnedFuture<(), Error> {
    let read = resource::ReadTarget::new(uc, &registration);
    let sound_object = ObjectHandle::stash(uc, sound_object);
    let fetch = read.fetch(move |player| player.fetch_buffered_sound(request));
    uc.resources.run_read(registration, async move {
        let response = wait_for_full_response(fetch).await;
        read.deliver(|uc| load_sound_avm1_data(uc, sound_object, response))
    })
}

/// Kick off a synchronous AVM1 audio load.
/// This will block execution until the sound has been loaded.
pub fn load_sound_avm1_blocking<'gc>(
    uc: &mut UpdateContext<'gc>,
    sound_object: Object<'gc>,
    request: Request,
) -> Result<(), Error> {
    let sound_object = ObjectHandle::stash(uc, sound_object);

    let fetch = uc.navigator.fetch(request);
    let response = futures::executor::block_on(wait_for_full_response(fetch));

    load_sound_avm1_data(uc, sound_object, response)
}

fn load_sound_avm1_data<'gc>(
    uc: &mut UpdateContext<'gc>,
    sound_object: ObjectHandle,
    response: Result<(bytes::Bytes, String, u16, bool), ErrorResponse>,
) -> Result<(), Error> {
    let sound_object = sound_object.fetch(uc);

    let NativeObject::Sound(sound) = sound_object.native() else {
        panic!("NativeObject must be Sound");
    };

    let mut activation = Activation::from_stub(uc, ActivationIdentifier::root("[Loader]"));

    let external = sound
        .external()
        .expect("Loaded sound should have external sound data");

    if external.read_cancelled() {
        return Ok(());
    }

    let success = response
        .map_err(|e| e.error)
        .and_then(|(body, _, _, _)| {
            let handle = activation.context.audio.register_mp3(&body)?;
            sound.set_sound(&mut activation, sound_object, Some(handle.clone()));
            sound.set_duration(Some(0));
            sound.load_id3(&mut activation, sound_object, &body)?;
            if external.read_cancelled() {
                return Ok(());
            }
            let duration = activation
                .context
                .audio
                .get_sound_duration(handle)
                .map(|d| d.as_millis().round() as u32);
            sound.set_duration(duration);
            Ok(())
        })
        .is_ok();

    if external.read_cancelled() {
        return Ok(());
    }
    external.set_is_loading(false);

    let _ = sound_object.call_method(
        istr!("onLoad"),
        &[success.into()],
        &mut activation,
        ExecutionReason::Special,
    );

    // Streaming sounds should auto-play,
    // unless stop() has been called before it finished loading.
    if !external.read_cancelled() && external.will_autoplay() {
        crate::avm1::start_sound(&mut activation, sound_object, &[])?;
    }

    Ok(())
}

/// Kick off an AVM2 audio load.
///
/// Returns the loader's async process, which you will need to spawn.
pub fn load_sound_avm2<'gc>(
    uc: &mut UpdateContext<'gc>,
    sound: SoundObject<'gc>,
    request: Request,
) -> OwnedFuture<(), Error> {
    let (id, registration) = uc.load_manager.start_read(sound.into(), None);
    let read = resource::ReadTarget::new(uc, &registration);
    let sound = SoundObjectHandle::stash(uc, sound);
    let fetch = read.fetch(move |player| player.fetch_buffered_sound(request));
    let future = Box::pin(async move {
        let response = wait_for_full_response(fetch).await;
        read.deliver(|uc| {
            let sound = sound.fetch(uc);
            let sound_object = Avm2Object::from(sound);
            if uc.load_manager.read_id(sound_object) != Some(id)
                || sound.loading_state() == SoundLoadingState::Loaded
            {
                return Ok(());
            }

            match response {
                Ok((body, _, _, _)) => {
                    let handle = uc.audio.register_mp3(&body)?;
                    sound.set_sound(uc, handle);

                    let total_len = body.len();

                    // FIXME - the "open" event should be fired earlier, and not fired in case of ioerror.
                    let mut activation = Avm2Activation::from_nothing(uc);
                    let open_evt = Avm2EventObject::bare_default_event(activation.context, "open");
                    Avm2::dispatch_event(activation.context, open_evt, sound_object);
                    if read.cancelled() {
                        return Ok(());
                    }

                    // FIXME - As in load_url_loader, we should fire "progress" events as we receive data,
                    // not just at the end
                    let progress_evt = Avm2EventObject::progress_event(
                        &mut activation,
                        "progress",
                        total_len,
                        total_len,
                    );

                    Avm2::dispatch_event(activation.context, progress_evt, sound_object);
                    if read.cancelled() {
                        return Ok(());
                    }

                    sound.read_and_call_id3_event(&mut activation, &body);
                    if read.cancelled() {
                        return Ok(());
                    }

                    let complete_evt =
                        Avm2EventObject::bare_default_event(activation.context, "complete");
                    Avm2::dispatch_event(activation.context, complete_evt, sound_object);
                }
                Err(response) => {
                    tracing::error!(
                        "Error during AVM2 sound load of {:?}: {:?}",
                        response.url,
                        response.error
                    );

                    let mut activation = Avm2Activation::from_nothing(uc);

                    // FIXME: Match the exact error message generated by Flash.
                    let io_error_evt = Avm2EventObject::io_error_event(
                        &mut activation,
                        "Error #2032: Stream Error",
                        2032,
                    );

                    Avm2::dispatch_event(uc, io_error_evt, sound_object);
                }
            }

            Ok(())
        })
    });
    LoadManager::run_read(&uc.player_handle(), id, registration, future)
}

/// Buffer video or audio into a NetStream.
pub fn load_netstream<'gc>(
    uc: &UpdateContext<'gc>,
    stream: NetStream<'gc>,
    request: Request,
    registration: futures::future::AbortRegistration,
) -> OwnedFuture<(), Error> {
    let read = resource::ReadTarget::new(uc, &registration);
    let stream = NetStreamHandle::stash(uc, stream);
    let fetch = read.fetch(move |player| player.fetch(request, FetchReason::Other));
    uc.resources.run_read(registration, async move {
        match fetch.await {
            Ok(mut response) => {
                let expected_length = response.expected_length();

                read.deliver(|uc| {
                    let stream = stream.fetch(uc);
                    if let Ok(Some(len)) = expected_length {
                        stream.set_expected_length(len as usize);
                    }

                    Ok(())
                })?;

                while !read.cancelled() {
                    let chunk = response.next_chunk_bytes().await;
                    let is_end = !matches!(chunk, Ok(Some(_)));
                    read.deliver(|uc| {
                        let stream = stream.fetch(uc);

                        match chunk {
                            Ok(Some(data)) => stream.load_buffer(uc, &data),
                            Ok(None) => stream.finish_buffer(),
                            Err(err) => stream.report_error(err),
                        }
                        Ok(())
                    })?;

                    if is_end {
                        break;
                    }
                }

                Ok(())
            }
            Err(response) => {
                tracing::error!(
                    "Error during netstream load of {:?}: {:?}",
                    response.url,
                    response.error
                );

                read.deliver(|uc| {
                    stream.fetch(uc).report_error(response.error);
                    Ok(())
                })
            }
        }
    })
}

impl<'gc> MovieLoader<'gc> {
    /// Report a movie loader start event to script code.
    fn movie_loader_start(handle: LoaderHandle, uc: &mut UpdateContext<'gc>) -> Result<(), Error> {
        let (clip, vm_data) = match uc.load_manager.get_loader(handle) {
            Some(Self {
                target_clip,
                vm_data,
                ..
            }) => (*target_clip, *vm_data),
            None => return Err(Error::Cancelled),
        };

        match vm_data {
            MovieLoaderVMData::Avm1 {
                broadcaster,
                base_clip,
            } => {
                if let Some(broadcaster) = broadcaster {
                    Avm1::run_stack_frame_for_method(
                        base_clip,
                        broadcaster,
                        istr!(uc, "broadcastMessage"),
                        &[istr!(uc, "onLoadStart").into(), clip.object1_or_undef()],
                        uc,
                    );
                }
            }
            MovieLoaderVMData::Avm2 { loader_info, .. } => {
                let activation = Avm2Activation::from_nothing(uc);

                let open_evt = Avm2EventObject::bare_default_event(activation.context, "open");
                Avm2::dispatch_event(uc, open_evt, loader_info.into());
            }
        }

        Ok(())
    }

    /// Load data into a movie loader.
    #[expect(clippy::too_many_arguments)]
    fn movie_loader_data(
        handle: LoaderHandle,
        uc: &mut UpdateContext<'gc>,
        body_len: usize,
        url: String,
        status: u16,
        redirected: bool,
        loader_url: Option<String>,
        prepared: PreparedContent,
        generation: u64,
        parse_duration_ns: u64,
        delivery: Option<&movie::Delivery>,
    ) -> Result<(), Error> {
        let length = body_len;
        let (clip, vm_data) = match uc.load_manager.get_loader(handle) {
            Some(Self {
                target_clip,
                vm_data,
                ..
            }) => (*target_clip, *vm_data),
            None => return Err(Error::Cancelled),
        };

        if !uc.load_manager.generation_matches(handle, generation) {
            ruffle_render::profile::async_event(
                "swfParseDropped",
                generation,
                0,
                parse_duration_ns,
                body_len,
                Some("stale"),
            );
            return Ok(());
        }
        ruffle_render::profile::async_event(
            "swfParseCompleted",
            generation,
            0,
            parse_duration_ns,
            body_len,
            None,
        );

        let load_bytes_info = vm_data.load_bytes_info();

        let from_bytes = load_bytes_info.is_some();

        if uc.load_manager.load_cancelled_avm1(handle) {
            tracing::warn!("movie_loader_data: Target clip was already avm1_removed");
            return Ok(());
        }

        let domain = if let MovieLoaderVMData::Avm2 {
            context,
            default_domain,
            ..
        } = vm_data
        {
            use crate::avm2::globals::slots::flash_system_loader_context as loader_context_slots;

            context
                .map(|o| o.get_slot(loader_context_slots::APPLICATION_DOMAIN))
                .and_then(|v| v.as_object())
                .and_then(|o| o.as_application_domain())
                .unwrap_or_else(|| {
                    let parent_domain = default_domain;
                    Avm2Domain::movie_domain(uc, parent_domain)
                })
        } else {
            // This is necessary when the MovieLoaderData is AVM1,
            // but loaded an AVM2 SWF (mixed AVM).
            uc.avm2.stage_domain()
        };

        let mut image = None;
        let mut data = bytes::Bytes::new();
        let (sniffed_type, movie) = match prepared {
            PreparedContent::Movie(mut movie) => {
                if matches!(vm_data, MovieLoaderVMData::Avm1 { .. }) {
                    // If AVM1 loads a SWF, that SWF is always interpreted as
                    // AVM1, regardless of what it declares in its header.
                    movie.set_force_avm1();
                }

                (ContentType::Swf, movie)
            }
            PreparedContent::Image { source, pixels } => {
                let (width, height) = pixels
                    .as_ref()
                    .map(|p| (p.width, p.height))
                    .unwrap_or((0, 0));
                image = Some(pixels);
                data = source;
                (
                    ContentType::sniff(&data),
                    SwfMovieData::from_loaded_image(url.clone(), from_bytes, length, width, height),
                )
            }
            PreparedContent::Other(_) => {
                (ContentType::Unknown, SwfMovieData::error_movie(url.clone()))
            }
        };
        let movie = SwfMovie::new(uc.gc(), movie);

        match uc.load_manager.get_loader_mut(handle) {
            Some(Self {
                movie: old,
                loader_status,
                ..
            }) => {
                *loader_status = LoaderStatus::Parsing { status, redirected };
                *old = Some(movie)
            }
            _ => unreachable!(),
        };

        if let MovieLoaderVMData::Avm2 { loader_info, .. } = vm_data {
            loader_info.set_content_type(sniffed_type);

            let fake_movie = SwfMovie::new(
                uc.gc(),
                SwfMovieData::fake_with_compressed_len(
                    uc.root_swf.version(),
                    loader_url.clone(),
                    length,
                ),
            );

            // Expose 'bytesTotal' (via the fake movie) during the first 'progress' event,
            // but nothing else (in particular, the `parameters` and `url` properties are not set
            // to their real values)
            loader_info.set_loader_stream(
                LoaderStream::NotYetLoaded(fake_movie, Some(clip), false),
                uc.gc(),
            );

            // Flash always fires an initial 'progress' event with
            // bytesLoaded=0 and bytesTotal set to the proper value.
            // This only seems to happen for an AVM2 event handler
            MovieLoader::movie_loader_progress(handle, uc, 0, length)?;

            // Update the LoaderStream - we now have a real SWF movie and a real target clip
            // This is intentionally set *after* the first 'progress' event, to match Flash's behavior
            // (`LoaderInfo.parameters` is always empty during the first 'progress' event)
            loader_info.set_loader_stream(
                LoaderStream::NotYetLoaded(movie, Some(clip), false),
                uc.gc(),
            );
        }

        match sniffed_type {
            ContentType::Swf => {
                uc.library
                    .library_for_movie_mut(movie, uc.gc_context)
                    .set_avm2_domain(domain);

                if let Some(mc) = clip.as_movie_clip() {
                    let loader_info = if let MovieLoaderVMData::Avm2 { loader_info, .. } = vm_data {
                        Some(loader_info)
                    } else {
                        None
                    };

                    // Store our downloaded `SwfMovie` into our target `MovieClip`,
                    // and initialize it.

                    mc.replace_with_movie(uc, Some(movie), true, loader_info);

                    // Update the MovieClip's script object prototype to match the new movie's version.
                    // This is needed because the level clip may have been created by a loader with
                    // a different SWF version, and its script object was set up with the wrong prototype.
                    if !movie.is_action_script_3()
                        && let Some(object) = mc.object1()
                    {
                        let id = ActivationIdentifier::root("[Resolve]");
                        let activation = Activation::from_nothing(uc, id, mc.into());
                        let new_proto = activation.resolve_prototype([istr!("MovieClip")]);

                        if let Some(new_proto) = new_proto {
                            object.define_value(
                                activation.gc(),
                                istr!("__proto__"),
                                new_proto,
                                Attribute::DONT_ENUM | Attribute::DONT_DELETE,
                            );
                        }
                    }

                    // Loaded movies are considered to be timeline-instantiated
                    mc.set_instantiated_by_timeline(true);

                    if matches!(vm_data, MovieLoaderVMData::Avm2 { .. })
                        && !movie.is_action_script_3()
                    {
                        // When an AVM2 movie loads an AVM1 movie, we need to call `post_instantiation` here.
                        mc.post_instantiation(uc, None, Instantiator::Movie, false);

                        mc.set_depth(LOADER_INSERTED_AVM1_DEPTH);

                        // We also need to create its AVM2-side object, the `AVM1Movie`.
                        mc.set_avm1movie(uc);
                    }

                    if from_bytes {
                        mc.preload(uc, &mut ExecutionLimit::none());
                        MovieLoader::movie_loader_progress(
                            handle,
                            uc,
                            mc.compressed_loaded_bytes() as usize,
                            mc.compressed_total_bytes() as usize,
                        )?;
                        Self::queue_bytes_complete(uc, handle, generation, false);
                    }
                }

                // NOTE: Certain tests specifically expect small files to preload immediately
                if !from_bytes {
                    ExecutionLimit::for_preload(
                        uc.preload_budget,
                        ExecutionLimit::with_max_ops_and_time(10000, Duration::from_millis(1)),
                        |limit| {
                            if limit.is_deferred() {
                                return Ok(false);
                            }
                            MovieLoader::preload_tick(handle, uc, limit, status, redirected)
                        },
                    )?;
                };

                return Ok(());
            }
            ContentType::Gif | ContentType::Jpeg | ContentType::JpegXr | ContentType::Png => {
                let mut activation = Avm2Activation::from_nothing(uc);

                activation
                    .context
                    .library
                    .library_for_movie_mut(movie, activation.context.gc_context)
                    .set_avm2_domain(domain);

                // This will construct AVM2-side objects even under AVM1, but it doesn't matter,
                // since Bitmap and BitmapData never have AVM1-side objects.
                // Local loadBytes exposes its progress during the call. URL loads
                // and deferred loadBytes already prepared these pixels outside the VM.
                let pixels = match image.expect("prepared image") {
                    Ok(pixels) => pixels,
                    Err(error) => {
                        return Self::movie_loader_error(
                            handle,
                            activation.context,
                            &error,
                            status,
                            redirected,
                            url,
                        );
                    }
                };
                let bitmapdata = BitmapData::from_loaded_image(
                    activation.gc(),
                    pixels.width,
                    pixels.height,
                    pixels.transparency,
                    pixels.colors.into_vec(),
                    pixels.loader_request,
                );

                let bitmapdata_avm2 =
                    BitmapDataObject::from_bitmap_data(activation.context, bitmapdata);

                let bitmap_avm2 = activation
                    .avm2()
                    .classes()
                    .bitmap
                    .construct(&mut activation, &[bitmapdata_avm2.into()])
                    .unwrap()
                    .as_object()
                    .unwrap();

                let bitmap_dobj = bitmap_avm2.as_display_object().unwrap();

                if let MovieLoaderVMData::Avm2 { loader_info, .. } = vm_data {
                    let fake_movie = SwfMovie::new(
                        activation.gc(),
                        SwfMovieData::fake_with_compressed_len(
                            activation.context.root_swf.version(),
                            loader_url.clone(),
                            length,
                        ),
                    );

                    loader_info.set_loader_stream(
                        LoaderStream::NotYetLoaded(fake_movie, Some(bitmap_dobj), false),
                        activation.gc(),
                    );
                    // The initial progress handler can close or replace this load.
                    if let (Some(tag), Some(permit)) = (pixels.loader_request, delivery)
                        && activation
                            .context
                            .load_manager
                            .generation_matches(handle, generation)
                    {
                        tracing::debug!(target: "ruffle_loader", stage = "vm_commit",
                            session_generation = tag.session_generation, request_id = tag.request_id,
                            resource_version = tag.resource_version,
                            decoded_credit_bytes = permit.decode_peak, pending_vm_credit_bytes = permit.pending.bytes);
                    }
                }

                MovieLoader::movie_loader_progress(handle, activation.context, length, length)?;

                if let MovieLoaderVMData::Avm2 { loader_info, .. } = vm_data {
                    let fake_movie = SwfMovie::new(
                        activation.gc(),
                        SwfMovieData::fake_with_compressed_data(
                            activation.context.root_swf.version(),
                            loader_url,
                            data.to_vec(),
                        ),
                    );

                    loader_info.set_loader_stream(
                        LoaderStream::NotYetLoaded(fake_movie, Some(bitmap_dobj), false),
                        activation.gc(),
                    );
                }

                if from_bytes {
                    // Note - flash player seems to delay this for *two* frames for some reason
                    Self::queue_bytes_complete(uc, handle, generation, true);
                } else {
                    MovieLoader::movie_loader_complete(
                        handle,
                        activation.context,
                        Some(bitmap_dobj),
                        status,
                        redirected,
                    )?;
                }
            }
            ContentType::Unknown => {
                match vm_data {
                    MovieLoaderVMData::Avm1 { .. } => {
                        // If the file is no valid supported file, the MovieClip enters the error state
                        if let Some(mc) = clip.as_movie_clip() {
                            MovieLoader::load_error_swf(mc, uc, url);
                        }

                        // AVM1 fires the event with the current and total length as 0
                        MovieLoader::movie_loader_progress(handle, uc, 0, 0)?;
                        MovieLoader::movie_loader_complete(handle, uc, None, status, redirected)?;
                    }
                    MovieLoaderVMData::Avm2 { loader_info, .. } => {
                        let fake_movie = SwfMovie::new(
                            uc.gc(),
                            SwfMovieData::fake_with_compressed_len(
                                uc.root_swf.version(),
                                loader_url,
                                length,
                            ),
                        );

                        loader_info.set_errored(true);

                        loader_info.set_loader_stream(
                            LoaderStream::NotYetLoaded(fake_movie, None, false),
                            uc.gc(),
                        );

                        MovieLoader::movie_loader_progress(handle, uc, length, length)?;
                        let mut error = "Error #2124: Loaded file is an unknown type.".to_string();
                        if !from_bytes {
                            error += &format!(" URL: {url}");
                        }

                        MovieLoader::movie_loader_error(
                            handle, uc, &error, status, redirected, url,
                        )?;
                    }
                }
            }
        }

        //TODO: content sniffing errors need to be reported somehow
        Ok(())
    }

    fn queue_bytes_complete(
        uc: &mut UpdateContext<'gc>,
        handle: LoaderHandle,
        generation: u64,
        wait_another_frame: bool,
    ) {
        uc.post_frame_callbacks.push(PostFrameCallback {
            // The handle owns the pending load. Queuing its bitmap here would retain stale pixels after close.
            data: uc.stage.into(),
            callback: Box::new(move |uc, _| {
                if !uc.load_manager.generation_matches(handle, generation) {
                    return;
                }
                if wait_another_frame {
                    MovieLoader::queue_bytes_complete(uc, handle, generation, false);
                    return;
                }
                let loader = &uc.load_manager.movies[handle];
                if let MovieLoaderVMData::Avm2 { loader_info, .. } = loader.vm_data
                    && let LoaderStream::NotYetLoaded(_, Some(content), _) =
                        loader_info.loader_stream()
                    && let Err(error) =
                        MovieLoader::movie_loader_complete(handle, uc, Some(content), 0, false)
                {
                    tracing::error!("Error finishing Loader.loadBytes: {error}");
                }
            }),
        });
    }

    /// Report a movie loader progress event to script code.
    ///
    /// The current and total length are always reported as compressed lengths.
    fn movie_loader_progress(
        handle: LoaderHandle,
        uc: &mut UpdateContext<'gc>,
        cur_len: usize,
        total_len: usize,
    ) -> Result<(), Error> {
        let (target_clip, vm_data, generation) = match uc.load_manager.get_loader(handle) {
            Some(Self {
                target_clip,
                vm_data,
                generation,
                ..
            }) => (*target_clip, *vm_data, *generation),
            None => return Err(Error::Cancelled),
        };

        match vm_data {
            MovieLoaderVMData::Avm1 {
                broadcaster,
                base_clip,
            } => {
                if let Some(broadcaster) = broadcaster {
                    Avm1::run_stack_frame_for_method(
                        base_clip,
                        broadcaster,
                        istr!(uc, "broadcastMessage"),
                        &[
                            istr!(uc, "onLoadProgress").into(),
                            target_clip.object1_or_undef(),
                            Value::from_usize_lossy(cur_len),
                            Value::from_usize_lossy(total_len),
                        ],
                        uc,
                    );
                }
            }
            MovieLoaderVMData::Avm2 { loader_info, .. } => {
                let mut activation = Avm2Activation::from_nothing(uc);

                let progress_evt = Avm2EventObject::progress_event(
                    &mut activation,
                    "progress",
                    cur_len,
                    total_len,
                );

                Avm2::dispatch_event(uc, progress_evt, loader_info.into());
            }
        }

        if !uc.load_manager.generation_matches(handle, generation) {
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    /// Report a movie loader completion to script code.
    fn movie_loader_complete(
        handle: LoaderHandle,
        uc: &mut UpdateContext<'gc>,
        dobj: Option<DisplayObject<'gc>>,
        status: u16,
        redirected: bool,
    ) -> Result<(), Error> {
        let (target_clip, vm_data, movie, generation) = match uc.load_manager.get_loader(handle) {
            Some(Self {
                target_clip,
                movie,
                vm_data,
                generation,
                ..
            }) => (*target_clip, *vm_data, *movie, *generation),
            None => return Err(Error::Cancelled),
        };

        let loader_info = if let MovieLoaderVMData::Avm2 { loader_info, .. } = vm_data {
            Some(loader_info)
        } else {
            None
        };

        if let Some(loader_info) = loader_info {
            // Store the real movie into the `LoaderStream`, so that
            // 'bytesTotal' starts returning the correct value
            // (we previously had a fake empty SwfMovie).
            // However, we still use `LoaderStream::NotYetLoaded`, since
            // the actual MovieClip display object has not run its first
            // frame yet.
            loader_info.set_loader_stream(
                LoaderStream::NotYetLoaded(movie.unwrap(), Some(dobj.unwrap()), false),
                uc.gc(),
            );
        }

        if let Some(mc) = dobj.and_then(|dobj| dobj.as_movie_clip()) {
            // We call these methods after we initialize the `LoaderInfo`, but before
            // we add the loaded clip as a child. The frame constructor should see
            // 'this.parent == null' and 'this.stage == null'
            mc.post_instantiation(uc, None, Instantiator::Movie, false);

            if mc.movie().is_action_script_3() {
                mc.enter_frame(uc);
                mc.construct_frame(uc);
            }

            // Movie clips created from ActionScript (including from a Loader) skip the next enterFrame,
            // and consequently are observed to have their currentFrame lag one
            // frame behind objects placed by the timeline (even if they were
            // both placed in the same frame to begin with).
            mc.base().set_skip_next_enter_frame(true);

            let movie = movie.unwrap();
            let flashvars = movie.parameters();

            if let Some(object) = mc.object1() {
                for (key, value) in flashvars {
                    object.define_value(
                        uc.gc(),
                        AvmString::new_utf8(uc.gc(), key),
                        AvmString::new_utf8(uc.gc(), value).into(),
                        Attribute::empty(),
                    );
                }
            }
        }

        if let MovieLoaderVMData::Avm2 { loader_info, .. } = vm_data {
            if !uc.load_manager.generation_matches(handle, generation) {
                return Ok(());
            }
            let dobj = dobj.unwrap();

            let mut loader = loader_info
                .loader()
                .expect("Loader should be Some")
                .display_object()
                .as_container()
                .unwrap();

            // If the AS3 constructor for the movie clip threw an error, Flash
            // doesn't add the movie clip to the loader, and doesn't expose
            // properties of the loaded child (doesn't call its equivalent of
            // `set_expose_content`).
            let constructor_errored = dobj
                .as_movie_clip()
                .is_some_and(|m| m.avm2_constructor_failed());

            if !constructor_errored {
                // This isn't completely correct - the 'large_preload' test observes
                // the child being set after an 'enterFrame' call. However, our
                // current logic should hopefully be good enough.
                avm2_stub_method_context!(
                    uc,
                    "flash.display.Loader",
                    "load",
                    "addChild at the correct time"
                );

                loader_info.set_expose_content();

                // Note that we do *not* use the 'addChild' method here:
                // Per the flash docs, our implementation always throws
                // an 'unsupported' error. Also, the AVM2 side of our movie
                // clip does not yet exist. Any children added inside the movie
                // frame constructor will see an 'added' event immediately, and
                // an 'addedToStage' event *after* the constructor finishes
                // when we add the movie as a child of the loader.
                loader.insert_at_index(uc, dobj, 0);
                if !uc.load_manager.generation_matches(handle, generation) {
                    return Ok(());
                }

                if !movie.unwrap().is_action_script_3() {
                    loader.insert_child_into_depth_list(uc, LOADER_INSERTED_AVM1_DEPTH, dobj);
                }
            }
        } else if let Some(dobj) = dobj {
            // This is a load of an image into AVM1 - add it as a child of the target clip.
            if dobj.as_movie_clip().is_none() {
                let mc = target_clip.as_movie_clip().unwrap();
                mc.replace_with_movie(uc, Some(movie.unwrap()), true, None);
                mc.replace_at_depth(uc, dobj, 1);

                // This sets the MovieClip image state correctly.
                mc.set_current_frame(1);
                mc.set_cur_preload_frame(2);
            }
        }

        match vm_data {
            MovieLoaderVMData::Avm1 {
                broadcaster,
                base_clip,
            } => {
                if let Some(broadcaster) = broadcaster {
                    Avm1::run_stack_frame_for_method(
                        base_clip,
                        broadcaster,
                        istr!(uc, "broadcastMessage"),
                        // TODO: Pass an actual httpStatus argument instead of 0.
                        &[
                            istr!(uc, "onLoadComplete").into(),
                            target_clip.object1_or_undef(),
                            status.into(),
                        ],
                        uc,
                    );
                }
            }
            // This is fired after we process the movie's first frame,
            // in `MovieClip.on_exit_frame`
            MovieLoaderVMData::Avm2 { loader_info, .. } => {
                let current_movie = loader_info.loader_stream().movie();

                loader_info
                    .set_loader_stream(LoaderStream::Swf(current_movie, dobj.unwrap()), uc.gc());

                if let Some(dobj) = dobj
                    && dobj.as_movie_clip().is_none()
                {
                    loader_info.fire_init_and_complete_events(uc, status, redirected);
                    uc.load_manager.remove_loader(handle);
                    return Ok(());
                }
            }
        }

        if let Some(loader) = uc.load_manager.get_loader_mut(handle)
            && loader.generation == generation
        {
            loader.loader_status = LoaderStatus::Succeeded;
        }

        Ok(())
    }

    fn movie_loader_parse_error(
        handle: LoaderHandle,
        uc: &mut UpdateContext<'gc>,
        generation: u64,
        swf_url: String,
    ) -> Result<(), Error> {
        if !uc.load_manager.generation_matches(handle, generation) {
            ruffle_render::profile::async_event(
                "swfParseDropped",
                generation,
                0,
                0,
                0,
                Some("stale-parse"),
            );
            return Ok(());
        }
        ruffle_render::profile::async_event("swfParseDropped", generation, 0, 0, 0, Some("parse"));
        Self::movie_loader_error(handle, uc, "Could not parse SWF", 0, false, swf_url)
    }

    /// Report a movie loader error to script code.
    ///
    /// This is an associated function because we cannot borrow both the update
    /// context and one of it's loaders.
    fn movie_loader_error(
        handle: LoaderHandle,
        uc: &mut UpdateContext<'gc>,
        msg: &str,
        status: u16,
        redirected: bool,
        swf_url: String,
    ) -> Result<(), Error> {
        //TODO: Inspect the fetch error.
        //This requires cooperation from the backend to send abstract
        //error types we can actually inspect.
        //This also can get errors from decoding an invalid SWF file,
        //too. We should distinguish those to player code.
        let (clip, vm_data, generation) = match uc.load_manager.get_loader(handle) {
            Some(Self {
                target_clip,
                vm_data,
                generation,
                ..
            }) => (*target_clip, *vm_data, *generation),
            None => return Err(Error::Cancelled),
        };

        // If the SWF can't be loaded, the MovieClip enters the error state
        if let Some(mc) = clip.as_movie_clip() {
            MovieLoader::load_error_swf(mc, uc, swf_url);
        }

        match vm_data {
            MovieLoaderVMData::Avm1 {
                broadcaster,
                base_clip,
            } => {
                if let Some(broadcaster) = broadcaster {
                    let error_message = AvmString::new_ascii_static(uc.gc(), b"LoadNeverCompleted");

                    Avm1::run_stack_frame_for_method(
                        base_clip,
                        broadcaster,
                        istr!(uc, "broadcastMessage"),
                        &[
                            istr!(uc, "onLoadError").into(),
                            clip.object1_or_undef(),
                            error_message.into(),
                        ],
                        uc,
                    );
                }
            }
            MovieLoaderVMData::Avm2 { loader_info, .. } => {
                let mut activation = Avm2Activation::from_nothing(uc);

                let http_status_evt =
                    Avm2EventObject::http_status_event(&mut activation, status, redirected);

                Avm2::dispatch_event(activation.context, http_status_evt, loader_info.into());

                if !activation
                    .context
                    .load_manager
                    .generation_matches(handle, generation)
                {
                    return Ok(());
                }

                // FIXME - Match the exact error message and code generated by Flash
                let io_error_evt = Avm2EventObject::io_error_event(&mut activation, msg, 0);

                Avm2::dispatch_event(uc, io_error_evt, loader_info.into());
            }
        }

        if let Some(loader) = uc.load_manager.get_loader_mut(handle)
            && loader.generation == generation
        {
            loader.loader_status = LoaderStatus::Failed;
        }

        Ok(())
    }

    /// This makes the MovieClip enter the initial loading state in which some
    /// attributes have certain initial loading values to signal that the file is
    /// currently being loaded and neither an error has occurred nor the first frame
    /// has been successfully loaded yet.
    fn load_initial_loading_swf(
        mc: MovieClip<'gc>,
        uc: &mut UpdateContext<'gc>,
        request_url: &str,
        resolved_url: Result<Url, ParseError>,
    ) {
        match resolved_url {
            Err(_) => {
                MovieLoader::load_error_swf(mc, uc, request_url.to_string());
            }
            Ok(url) => {
                // Replacing the movie sets total_frames and frames_loaded correctly.
                // The movie just needs to be the default empty movie with the correct URL.

                let mut initial_loading_movie = SwfMovieData::empty(mc.swf_version(), None);
                initial_loading_movie.set_url(url.to_string());
                let initial_loading_movie = SwfMovie::new(uc.gc(), initial_loading_movie);

                mc.replace_with_movie(uc, Some(initial_loading_movie), true, None);

                if let Some(root) = uc.stage.root_clip()
                    && DisplayObject::ptr_eq(mc.into(), root)
                {
                    // Looks like replacing the root movie also resets its name here.
                    mc.set_default_root_name(uc);
                }
            }
        }
    }

    /// This makes the MovieClip enter the error state in which some attributes have
    /// certain error values to signal that no valid file could be loaded.
    /// An error state movie stub which provides the correct values is created and
    /// loaded.
    ///
    /// This happens if no file could be loaded or if the loaded content is no valid
    /// supported content.
    ///
    /// swf_url is always the final URL obtained after any redirects.
    fn load_error_swf(mc: MovieClip<'gc>, uc: &mut UpdateContext<'gc>, swf_url: String) {
        let error_movie = SwfMovie::new(uc.gc(), SwfMovieData::error_movie(swf_url));
        // This also sets total_frames correctly
        mc.replace_with_movie(uc, Some(error_movie), true, None);
        mc.set_cur_preload_frame(0);
    }

    /// Event handler morally equivalent to `onLoad` on a movie clip.
    ///
    /// Returns `true` if the loader has completed and should be removed.
    ///
    /// Used to fire listener events on clips and terminate completed loaders.
    fn movie_clip_loaded(
        &mut self,
        queue: &mut ActionQueue<'gc>,
        strings: &StringContext<'gc>,
    ) -> bool {
        match self.loader_status {
            LoaderStatus::BeforeStart
            | LoaderStatus::UnloadedBeforeStart
            | LoaderStatus::Pending => false,
            LoaderStatus::Parsing { .. } => false,
            LoaderStatus::Failed => true,
            LoaderStatus::Succeeded => {
                // AVM2 is handled separately
                if let MovieLoaderVMData::Avm1 {
                    broadcaster: Some(broadcaster),
                    base_clip,
                } = self.vm_data
                {
                    queue.queue_action(
                        base_clip,
                        ActionType::Method {
                            object: broadcaster,
                            name: istr!(strings, "broadcastMessage"),
                            args: vec![
                                istr!(strings, "onLoadInit").into(),
                                self.target_clip.object1_or_undef(),
                            ],
                        },
                        false,
                    );
                }
                // If the movie was loaded from avm1, clean it up now. If a movie (including an AVM1 movie)
                // was loaded from avm2, clean it up in `run_exit_frame`, after we have a chance to fire
                // the AVM2-side events
                matches!(self.vm_data, MovieLoaderVMData::Avm1 { .. })
            }
        }
    }
}

fn run_file_dialog<D: 'static>(
    uc: &UpdateContext<'_>,
    dialog: OwnedFuture<D, Error>,
    on_result: impl for<'gc> FnOnce(&mut UpdateContext<'gc>, Result<D, Error>) -> Result<(), Error>
    + 'static,
) -> OwnedFuture<(), Error> {
    let player = uc.player_handle();

    Box::pin(async move {
        let dialog_result = dialog.await;

        // Dialog is done, allow opening new dialogs.
        let mut player = player.lock().unwrap();

        player.ui_mut().close_file_dialog();

        player.update(|uc| on_result(uc, dialog_result))
    })
}

fn broadcast_avm1_file_event<'gc>(
    target: Object<'gc>,
    event: AvmString<'gc>,
    activation: &mut Activation<'_, 'gc>,
) -> Result<bool, crate::avm1::Error<'gc>> {
    crate::avm1::globals::object::broadcast_internal(target, &[target.into()], event, activation)
}

/// Display a dialog allowing a user to select a file from an AVM1 scope.
///
/// Returns a future that will be resolved when a file is selected.
pub fn select_file_dialog_avm1<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: Object<'gc>,
    dialog: DialogResultFuture,
) -> OwnedFuture<(), Error> {
    let handle = ObjectHandle::stash(uc, target_object);

    run_file_dialog(uc, dialog, move |uc, dialog_result| {
        let target_object = handle.fetch(uc);

        let file_ref = match target_object.native() {
            NativeObject::FileReference(fr) => fr,
            _ => panic!("NativeObject must be FileReference"),
        };

        let mut activation = Activation::from_stub(uc, ActivationIdentifier::root("[File Dialog]"));

        match dialog_result {
            Ok(FileDialogResult::Selection(selection)) => {
                file_ref.init_from_file_selection(&mut activation, &*selection);
                broadcast_avm1_file_event(target_object, istr!("onSelect"), &mut activation)?;
            }
            Ok(FileDialogResult::Canceled) => {
                broadcast_avm1_file_event(target_object, istr!("onCancel"), &mut activation)?;
            }
            Err(err) => {
                tracing::warn!("Error on file dialog: {:?}", err);
            }
        }

        Ok(())
    })
}

/// Display a multi-file selection dialog from an AVM1 scope (`FileReferenceList.browse`).
///
/// Returns a future that will be resolved when files are selected or the dialog is canceled.
pub fn select_multi_file_dialog_avm1<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: Object<'gc>,
    dialog: MultiDialogResultFuture,
) -> OwnedFuture<(), Error> {
    let handle = ObjectHandle::stash(uc, target_object);

    run_file_dialog(uc, dialog, move |uc, dialog_result| {
        let target_object = handle.fetch(uc);

        let mut activation = Activation::from_stub(uc, ActivationIdentifier::root("[File Dialog]"));

        match dialog_result {
            Ok(MultiFileDialogResult::Selection(selections)) => {
                let file_list = crate::avm1::globals::file_reference_list::build_file_list(
                    &mut activation,
                    &selections,
                );
                target_object.define_value(
                    activation.gc(),
                    istr!("fileList"),
                    file_list.into(),
                    Attribute::DONT_ENUM | Attribute::DONT_DELETE | Attribute::READ_ONLY,
                );

                broadcast_avm1_file_event(target_object, istr!("onSelect"), &mut activation)?;
            }
            Ok(MultiFileDialogResult::Canceled) => {
                broadcast_avm1_file_event(target_object, istr!("onCancel"), &mut activation)?;
            }
            Err(err) => {
                tracing::warn!("Error on file dialog: {:?}", err);
            }
        }

        Ok(())
    })
}

/// Display a dialog allowing a user to select a file from an AVM2 scope.
///
/// Returns a future that will be resolved when a file is selected.
pub fn select_file_dialog_avm2<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: FileReferenceObject<'gc>,
    dialog: DialogResultFuture,
) -> OwnedFuture<(), Error> {
    let handle = FileReferenceObjectHandle::stash(uc, target_object);

    run_file_dialog(uc, dialog, move |uc, dialog_result| {
        let target_object = handle.fetch(uc);

        match dialog_result {
            Ok(FileDialogResult::Selection(selection)) => {
                target_object.init_from_file_selection(selection);

                let select_event = Avm2EventObject::bare_default_event(uc, "select");
                Avm2::dispatch_event(uc, select_event, target_object.into());
            }
            Ok(FileDialogResult::Canceled) => {
                let cancel_event = Avm2EventObject::bare_default_event(uc, "cancel");
                Avm2::dispatch_event(uc, cancel_event, target_object.into());
            }
            Err(err) => {
                tracing::warn!("Error on file dialog: {:?}", err);
            }
        }

        Ok(())
    })
}

/// Display a dialog allowing a user to save a file to disk from an AVM2 scope.
pub fn save_file_dialog<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: FileReferenceObject<'gc>,
    dialog: DialogResultFuture,
    data: Vec<u8>,
) -> OwnedFuture<(), Error> {
    let handle = FileReferenceObjectHandle::stash(uc, target_object);

    run_file_dialog(uc, dialog, move |uc, dialog_result| {
        let target_object = handle.fetch(uc);

        match dialog_result {
            Ok(FileDialogResult::Selection(mut selection)) => {
                selection.write_and_refresh(&data);
                target_object.init_from_file_selection(selection);

                let mut activation = Avm2Activation::from_nothing(uc);

                let select_event =
                    Avm2EventObject::bare_default_event(activation.context, "select");
                Avm2::dispatch_event(activation.context, select_event, target_object.into());

                let open_event = Avm2EventObject::bare_default_event(activation.context, "open");
                Avm2::dispatch_event(activation.context, open_event, target_object.into());

                let progress_evt = Avm2EventObject::progress_event(
                    &mut activation,
                    "progress",
                    data.len(),
                    data.len(),
                );
                Avm2::dispatch_event(activation.context, progress_evt, target_object.into());

                let complete_event =
                    Avm2EventObject::bare_default_event(activation.context, "complete");
                Avm2::dispatch_event(activation.context, complete_event, target_object.into());
            }
            Ok(FileDialogResult::Canceled) => {
                let cancel_event = Avm2EventObject::bare_default_event(uc, "cancel");
                Avm2::dispatch_event(uc, cancel_event, target_object.into());
            }
            Err(err) => {
                tracing::warn!("Save dialog had an error {:?}", err);
            }
        }

        Ok(())
    })
}

/// Display a dialog allowing a user to download a file.
///
/// Fetches the data from `url`, saves the data to the selected destination and processes callbacks
/// by calling methods on the provided AVM1 `FileReference` object.
///
/// Returns a future that will be resolved when a file is selected and the download has completed.
pub fn download_file_dialog<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: Object<'gc>,
    dialog: DialogResultFuture,
    url: String,
) -> OwnedFuture<(), Error> {
    let player = uc.player_handle();
    let target_object = ObjectHandle::stash(uc, target_object);

    Box::pin(async move {
        let dialog_result = dialog.await;

        // Dialog is done, allow opening new dialogs
        player.lock().unwrap().ui_mut().close_file_dialog();

        // Download the data
        let req = Request::get(url.clone());
        // Doing this in two steps to prevent holding the player lock during fetch
        let future = player.lock().unwrap().fetch(req, FetchReason::Other);
        let download_res = wait_for_full_response(future).await;

        // Fire the load handler.
        player.lock().unwrap().update(|uc| -> Result<(), Error> {
            let target_object = target_object.fetch(uc);

            let file_ref = match target_object.native() {
                NativeObject::FileReference(fr) => fr,
                _ => panic!("NativeObject must be FileReference"),
            };

            let mut activation =
                Activation::from_stub(uc, ActivationIdentifier::root("[File Dialog]"));
            use crate::avm1::globals::object::broadcast_internal;

            match dialog_result {
                Ok(FileDialogResult::Selection(mut selection)) => {
                    // onSelect and onOpen should be called before the download begins
                    // We simulate this by using the initial dialog result
                    file_ref.init_from_file_selection(&mut activation, &*selection);

                    broadcast_internal(
                        target_object,
                        &[target_object.into()],
                        istr!("onSelect"),
                        &mut activation,
                    )?;

                    match download_res {
                        Ok((body, _, _, _)) => {
                            broadcast_internal(
                                target_object,
                                &[target_object.into()],
                                istr!("onOpen"),
                                &mut activation,
                            )?;

                            // onProgress and onComplete expect to receive the current state
                            // of the file, as we simulate an instant 100% download from the
                            // perspective of AS, we want to refresh the file_ref internal data
                            // before invoking the callbacks

                            selection.write_and_refresh(&body);
                            file_ref.init_from_file_selection(&mut activation, &*selection);

                            let total_bytes = body.len();

                            broadcast_internal(
                                target_object,
                                &[
                                    target_object.into(),
                                    Value::from_usize_lossy(total_bytes),
                                    Value::from_usize_lossy(total_bytes),
                                ],
                                istr!("onProgress"),
                                &mut activation,
                            )?;

                            broadcast_internal(
                                target_object,
                                &[target_object.into()],
                                istr!("onComplete"),
                                &mut activation,
                            )?;
                        }
                        Err(err) => {
                            match err.error {
                                Error::InvalidDomain(_) => {
                                    activation
                                        .context
                                        .avm_trace(&format!("Error opening URL '{url}'"));

                                    broadcast_internal(
                                        target_object,
                                        &[target_object.into()],
                                        istr!("onIOError"),
                                        &mut activation,
                                    )?;
                                }
                                Error::HttpNotOk(_, _, _, body_len) => {
                                    // If the error happens before the connection is
                                    // established, then don't invoke onOpen
                                    broadcast_internal(
                                        target_object,
                                        &[target_object.into()],
                                        istr!("onOpen"),
                                        &mut activation,
                                    )?;

                                    activation
                                        .context
                                        .avm_trace(&format!("Error opening URL '{url}'"));

                                    broadcast_internal(
                                        target_object,
                                        &[target_object.into()],
                                        istr!("onIOError"),
                                        &mut activation,
                                    )?;

                                    // Flash still executes the onProgress callback, even after an error
                                    // However it should only be called if the error occurred after the connection was established
                                    broadcast_internal(
                                        target_object,
                                        &[
                                            target_object.into(),
                                            Value::from_u64_lossy(body_len),
                                            Value::from_u64_lossy(body_len),
                                        ],
                                        istr!("onProgress"),
                                        &mut activation,
                                    )?;
                                }
                                Error::FetchError(_) => {
                                    // If the error happens before the connection is
                                    // established, then don't invoke onOpen
                                    broadcast_internal(
                                        target_object,
                                        &[target_object.into()],
                                        istr!("onOpen"),
                                        &mut activation,
                                    )?;

                                    activation
                                        .context
                                        .avm_trace(&format!("Error opening URL '{url}'"));

                                    broadcast_internal(
                                        target_object,
                                        &[target_object.into()],
                                        istr!("onIOError"),
                                        &mut activation,
                                    )?;
                                }
                                _ => {
                                    tracing::warn!(
                                        "Unhandled non-fetch error on download: {:?}",
                                        err.error
                                    );
                                }
                            }
                        }
                    }
                }
                Ok(FileDialogResult::Canceled) => {
                    broadcast_internal(
                        target_object,
                        &[target_object.into()],
                        istr!("onCancel"),
                        &mut activation,
                    )?;
                }
                Err(err) => {
                    tracing::warn!("Download dialog had an error {:?}", err);
                }
            }

            Ok(())
        })
    })
}

/// Uploads the given `data` to the provided `url`.
/// `file_name` is sent along with the data, as part of the multipart/form-data body.
///
/// `target_object` is the AVM1 `FileReference` object which initialized the upload.
///
/// Returns a future that will be resolved when the file upload has completed.
pub fn upload_file<'gc>(
    uc: &UpdateContext<'gc>,
    target_object: Object<'gc>,
    url: String,
    data: Vec<u8>,
    file_name: String,
) -> OwnedFuture<(), Error> {
    let player = uc.player_handle();
    let target_object = ObjectHandle::stash(uc, target_object);

    Box::pin(async move {
        let total_size_bytes = data.len();

        //FIXME: The code below won't work if the payload contains the boundary separator
        if file_name.contains("------------BOUNDARY")
            || data.windows(20).any(|b| b == b"------------BOUNDARY")
        {
            tracing::error!("File upload data contains boundary separator, request cannot be sent");
            return Err(Error::Cancelled);
        }

        // Format the data into multipart/form-data
        let mut out_data = Vec::new();
        out_data.extend_from_slice(b"------------BOUNDARY\n");
        out_data.extend_from_slice(b"Content-Disposition: form-data; name=\"Filename\"\n\n");
        out_data.extend_from_slice(file_name.as_bytes());
        out_data.extend_from_slice(b"\n------------BOUNDARY\n");
        out_data
            .extend_from_slice(b"Content-Disposition: form-data; name=\"Filedata\"; filename=\"");
        out_data.extend_from_slice(file_name.as_bytes());
        out_data.extend_from_slice(b"\"\n");
        out_data.extend_from_slice(b"Content-Type: application/octet-stream\n\n");
        out_data.extend_from_slice(&data);
        out_data.extend_from_slice(b"\n------------BOUNDARY\n");
        out_data.extend_from_slice(b"Content-Disposition: form-data; name=\"Upload\"\n\n");
        out_data.extend_from_slice(b"Submit Query");
        out_data.extend_from_slice(b"\n------------BOUNDARY\n");

        // Upload the data
        let req = Request::post(
            url,
            Some((
                out_data,
                "multipart/form-data; boundary=------------BOUNDARY".to_string(),
            )),
        );
        // Doing this in two steps to prevent holding the player lock during fetch
        let future = player.lock().unwrap().fetch(req, FetchReason::Other);
        let result = future.await;

        // Fire the load handler.
        player.lock().unwrap().update(|uc| -> Result<(), Error> {
            let target_object = target_object.fetch(uc);

            let mut activation =
                Activation::from_stub(uc, ActivationIdentifier::root("[File Dialog]"));

            use crate::avm1::globals::object::broadcast_internal;
            broadcast_internal(
                target_object,
                &[target_object.into()],
                istr!("onOpen"),
                &mut activation,
            )?;

            match result {
                Ok(_) => {
                    broadcast_internal(
                        target_object,
                        &[
                            target_object.into(),
                            Value::from_usize_lossy(total_size_bytes),
                            Value::from_usize_lossy(total_size_bytes),
                        ],
                        istr!("onProgress"),
                        &mut activation,
                    )?;

                    broadcast_internal(
                        target_object,
                        &[target_object.into()],
                        istr!("onComplete"),
                        &mut activation,
                    )?;
                }
                Err(err) => {
                    // If the error was due to the domain not existing, then this should call
                    // onIoError only
                    // If the error was instead due to the server returning a non successful response code,
                    // this should call onProgress with the size of the error response body,
                    // then should call onHTTPError

                    match err.error {
                        Error::InvalidDomain(_) => {
                            broadcast_internal(
                                target_object,
                                &[target_object.into()],
                                istr!("onIOError"),
                                &mut activation,
                            )?;
                        }
                        Error::HttpNotOk(_, _, _, _) => {
                            broadcast_internal(
                                target_object,
                                &[
                                    target_object.into(),
                                    Value::from_usize_lossy(total_size_bytes),
                                    Value::from_usize_lossy(total_size_bytes),
                                ],
                                istr!("onProgress"),
                                &mut activation,
                            )?;

                            broadcast_internal(
                                target_object,
                                &[target_object.into()],
                                istr!("onHTTPError"),
                                &mut activation,
                            )?;
                        }
                        Error::FetchError(msg) => {
                            tracing::warn!("Unhandled fetch error: {:?}", msg);
                            // For now we will just handle this like a dns error
                            broadcast_internal(
                                target_object,
                                &[target_object.into()],
                                istr!("onIOError"),
                                &mut activation,
                            )?;
                        }
                        _ => {
                            // We got something other than a FetchError from calling fetch, this should be unlikely
                            tracing::warn!("Unhandled non-fetch error on upload: {:?}", err.error);
                        }
                    }
                }
            }

            Ok(())
        })
    })
}
