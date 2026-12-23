use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use iced::advanced::image as core_image;
use iced::advanced::{
    self, layout,
    renderer::{self},
    widget::Tree,
    Layout, Shell, Widget,
};
use iced::keyboard;
use iced::mouse::{self, Interaction};
use iced::{Element, Point, Size, Task};
use iced::{Event, Length, Rectangle};

use crate::webview::{is_touch_release, touch_to_mouse};
use url::Url;

use crate::engines::EvalResult;
use crate::{engines, ImageInfo, PageType, ViewId};

#[allow(missing_docs)]
#[derive(Debug, Clone, PartialEq)]
/// Handles Actions for Basic webview
pub enum Action {
    /// Changes view to the desired view index
    ChangeView(u32),
    /// Closes current window & makes last used view the current one
    CloseCurrentView,
    /// Closes specific view index
    CloseView(u32),
    /// Creates a new view and makes its index view + 1
    CreateView(PageType),
    GoBackward,
    GoForward,
    GoToUrl(Url),
    Refresh,
    SendKeyboardEvent(keyboard::Event),
    SendMouseEvent(mouse::Event, Point, keyboard::Modifiers),
    /// A touch on the view, at a point in its own coordinates. See
    /// [`Engine::handle_touch_event`](crate::Engine::handle_touch_event).
    SendTouchEvent(iced::touch::Event, Point, keyboard::Modifiers),
    /// Give the page the keyboard, as a click in it does — for a host that
    /// moves focus onto the view with the keyboard instead.
    Focus,
    /// Take the keyboard away from the page.
    Unfocus,
    /// Allows users to control when the browser engine proccesses interactions in subscriptions
    Update,
    Resize(Size<u32>),
    /// Copy the current text selection to clipboard
    CopySelection,
    /// Suspend the current view — close its browser but keep the engine alive.
    /// The view ID is preserved for later `Resume`.
    Suspend,
    /// Resume the current (suspended) view, recreating its browser with the
    /// given content.
    Resume(PageType),
    /// Internal: carries the result of a URL fetch for engines without native URL support.
    /// On success returns `(html, css_cache)`.
    FetchComplete(
        ViewId,
        String,
        Result<(String, HashMap<String, String>), String>,
    ),
    /// Internal: carries the result of an image fetch.
    /// The bool is `redraw_on_ready` — when true, the image doesn't affect
    /// layout so `doc.render()` can be skipped (redraw only).
    /// The u64 is the navigation epoch — stale results are discarded.
    ImageFetchComplete(ViewId, String, Result<Vec<u8>, String>, bool, u64),
    /// Execute JavaScript code in the current view's main frame.
    ExecuteJavaScript(String),
}

/// The Basic WebView widget that creates and shows webview(s)
pub struct WebView<Engine, Message>
where
    Engine: engines::Engine,
{
    engine: Engine,
    view_size: Size<u32>,
    scale_factor: f32,
    current_view_index: Option<usize>, // the index corresponding to the view_ids list of ViewIds
    view_ids: Vec<ViewId>, // allow users to index by simple id like 0 or 1 instead of a true id
    on_close_view: Option<Message>,
    on_create_view: Option<Message>,
    on_url_change: Option<Box<dyn Fn(String) -> Message>>,
    url: String,
    on_popup_request: Option<Box<dyn Fn(String) -> Message>>,
    on_title_change: Option<Box<dyn Fn(String) -> Message>>,
    title: String,
    on_console_message: Option<Box<dyn Fn(engines::ConsoleMessage) -> Message>>,
    on_page_loaded: Option<Box<dyn Fn() -> Message>>,
    on_copy: Option<Box<dyn Fn(String) -> Message>>,
    action_mapper: Option<Arc<dyn Fn(Action) -> Message + Send + Sync>>,
    /// Number of image fetches currently in flight. Staged images are only
    /// flushed (triggering an expensive redraw) once this reaches zero, so
    /// a burst of images causes only one redraw instead of one per image.
    inflight_images: usize,
    /// Per-view navigation epoch. Incremented on `GoToUrl` so that image
    /// fetches spawned for a previous page are discarded when they complete.
    nav_epochs: HashMap<ViewId, u64>,
    /// Shared atomic for auto-detecting display scale factor from the GPU viewport.
    detected_scale: Arc<AtomicU32>,
    /// Counter handing out ids for `evaluate_javascript` round trips.
    next_eval_id: u32,
    /// How the view shows it has the keyboard; see [`WebView::focus_ring`].
    #[cfg(any(feature = "servo", feature = "cef"))]
    focus_ring: Option<crate::webview::focus::FocusRing>,
    /// How the view holds the keyboard; see [`WebView::keyboard`].
    #[cfg(any(feature = "servo", feature = "cef"))]
    keyboard: crate::webview::focus::Keyboard,
    /// How round the page's corners are; see [`WebView::corner_radius`].
    #[cfg(any(feature = "servo", feature = "cef"))]
    corner_radius: iced::border::Radius,
}

impl<Engine: engines::Engine + Default, Message: Send + Clone + 'static> WebView<Engine, Message> {
    /// The current view, or `None` when there isn't one.
    ///
    /// The non-panicking counterpart to `get_current_view_id`, for callers that
    /// can be reached before a view exists or after the last one closed.
    fn current_view_id(&self) -> Option<ViewId> {
        self.view_ids.get(self.current_view_index?).copied()
    }

    fn get_current_view_id(&self) -> ViewId {
        *self
            .view_ids
            .get(self.current_view_index.expect(
                "The current view index is not currently set. Ensure you call the Action prior",
            ))
            .expect("Could find view index for current view. Maybe its already been closed?")
    }

    /// Re-point `current_view_index` after the view at `removed` was dropped.
    ///
    /// A dangling index is a latent panic: later lookups (and `view()`, which
    /// only checks `is_some()`) would index an entry that no longer exists.
    /// Closing the last view clears it entirely.
    fn select_view_after_close(&mut self, removed: usize) {
        self.current_view_index = match self.current_view_index {
            _ if self.view_ids.is_empty() => None,
            Some(current) if current > removed => Some(current - 1),
            Some(current) if current == removed => Some(current.min(self.view_ids.len() - 1)),
            other => other,
        };
    }
}

impl<Engine: engines::Engine + Default, Message: Send + Clone + 'static> Default
    for WebView<Engine, Message>
{
    fn default() -> Self {
        WebView {
            engine: Engine::default(),
            view_size: Size {
                width: 1920,
                height: 1080,
            },
            scale_factor: 1.0,
            current_view_index: None,
            view_ids: Vec::new(),
            on_close_view: None,
            on_create_view: None,
            on_url_change: None,
            url: String::new(),
            on_popup_request: None,
            on_title_change: None,
            title: String::new(),
            on_console_message: None,
            on_page_loaded: None,
            on_copy: None,
            action_mapper: None,
            inflight_images: 0,
            nav_epochs: HashMap::new(),
            detected_scale: Arc::new(AtomicU32::new(0)),
            next_eval_id: 0,
            #[cfg(any(feature = "servo", feature = "cef"))]
            focus_ring: None,
            #[cfg(any(feature = "servo", feature = "cef"))]
            keyboard: crate::webview::focus::Keyboard::default(),
            #[cfg(any(feature = "servo", feature = "cef"))]
            corner_radius: iced::border::Radius::default(),
        }
    }
}

impl<Engine: engines::Engine + Default, Message: Send + Clone + 'static> WebView<Engine, Message> {
    /// Create new basic WebView widget
    pub fn new() -> Self {
        Self::default()
    }

    /// Show keyboard focus on the view with the host's own ring.
    ///
    /// The view is a focus stop either way — Tab reaches it, and while it has
    /// the keyboard the page does (see [`crate::webview::focus`]) — but without
    /// a ring nothing on screen says so.
    #[cfg(any(feature = "servo", feature = "cef"))]
    #[must_use]
    pub fn focus_ring(mut self, ring: crate::webview::focus::FocusRing) -> Self {
        self.focus_ring = Some(ring);
        self
    }

    /// How the view holds the keyboard: from the moment it appears, and with
    /// Tab kept for the page, as a view that is the whole screen wants.
    #[cfg(any(feature = "servo", feature = "cef"))]
    #[must_use]
    pub fn keyboard(mut self, keyboard: crate::webview::focus::Keyboard) -> Self {
        self.keyboard = keyboard;
        self
    }

    /// Round the page's corners, for a view that reaches the edge of a rounded
    /// card: a container's clip cuts it only to a rectangle.
    #[cfg(any(feature = "servo", feature = "cef"))]
    #[must_use]
    pub fn corner_radius(mut self, radius: impl Into<iced::border::Radius>) -> Self {
        self.corner_radius = radius.into();
        self
    }

    /// Set the display scale factor for HiDPI rendering.
    /// The engine will render at `logical_size * scale_factor` pixels.
    ///
    /// Worth calling with the window's own scale factor *before* creating a
    /// view. The scale is otherwise learned from the first rendered frame, so
    /// a view created before then is built at 1x and re-rasterizes a frame or
    /// two later — briefly visible as the page snapping into focus.
    pub fn set_scale_factor(&mut self, scale: f32) {
        self.scale_factor = scale;
        self.engine.set_scale_factor(scale);
    }

    /// Set the default background color for new browser views.
    /// Color is in ARGB u32 format (e.g. `0xFF1A1A1A` for opaque dark gray).
    /// Call this before creating any views.
    pub fn set_background_color(&mut self, color: u32) {
        self.engine.set_background_color(color);
    }

    /// Block top-level navigation away from the loaded document. Intended for
    /// single-document viewers (e.g. an email renderer) that must never follow
    /// links in place: a clicked link is cancelled and surfaced through
    /// `on_popup_request` instead, so the host can open it externally.
    /// Navigation is allowed by default. Call this before creating any views.
    pub fn block_navigation(mut self) -> Self {
        self.engine.set_block_navigation(true);
        self
    }

    /// Keep the page on screen while the next one loads, and swap to it in
    /// one frame once its content is laid out: no empty view in between.
    /// For a viewer whose host draws something with each page (a title, a
    /// toolbar), [`Self::showing_previous_page`] says which page is up.
    pub fn hold_on_navigation(mut self) -> Self {
        self.engine.set_hold_on_navigation(true);
        self
    }

    /// Whether the view still shows the page from before the last
    /// [`Action::GoToUrl`], held by [`Self::hold_on_navigation`].
    pub fn showing_previous_page(&self) -> bool {
        self.current_view_id()
            .is_some_and(|view_id| self.engine.showing_previous_page(view_id))
    }

    /// Present `user_agent` instead of the engine default.
    ///
    /// Applies to views created afterwards, so it can be changed between flows
    /// — call it before `CreateView`. Some provider login portals gate on the
    /// UA (Epic Games only reaches its completion redirect for
    /// `EpicGamesLauncher`), which is why this is per view rather than a
    /// process-wide setting.
    pub fn set_user_agent(&mut self, user_agent: Option<String>) {
        self.engine.set_user_agent(user_agent);
    }

    /// Draw no error page for a failed load whose URL `quiet` accepts; the
    /// address is still reported through `on_url_change`. For a failure the
    /// host expects, as an OAuth sign-in's redirect to `localhost`. `None`
    /// draws one for every failure.
    ///
    /// Applies to views created afterwards — call it before `CreateView`.
    pub fn set_quiet_failures(&mut self, quiet: Option<impl Fn(&str) -> bool + 'static>) {
        self.engine
            .set_quiet_failures(quiet.map(|quiet| std::rc::Rc::new(quiet) as _));
    }

    /// Give each view created afterwards a profile of its own, kept in memory:
    /// it finds no cookies or storage from earlier views, and leaves none. For
    /// a sign-in that must not reuse the account the last one signed in to.
    ///
    /// Applies to views created afterwards — call it before `CreateView`.
    pub fn set_private(&mut self, private: bool) {
        self.engine.set_private(private);
    }

    /// Request `locale` from sites via `Accept-Language`.
    ///
    /// Process-wide for CEF and fixed once the browser starts, so call it
    /// before the first view is created.
    pub fn set_locale(&mut self, locale: Option<String>) {
        self.engine.set_locale(locale);
    }

    /// Run `script` in the current view and get its value back.
    ///
    /// Returns the id to match against
    /// [`take_eval_results`](Self::take_eval_results); the value arrives on a
    /// later update, not from this call. `None` when no view is open.
    pub fn evaluate_javascript(&mut self, script: &str) -> Option<u32> {
        let view_id = self.current_view_id()?;
        self.next_eval_id = self.next_eval_id.wrapping_add(1);
        let id = self.next_eval_id;
        self.engine.evaluate_javascript(view_id, script, id);
        Some(id)
    }

    /// Take the eval results that have arrived since the last call.
    pub fn take_eval_results(&mut self) -> Vec<EvalResult> {
        let Some(view_id) = self.current_view_id() else {
            return Vec::new();
        };
        self.engine.take_eval_results(view_id)
    }

    /// Draws the window only when the page has something to show.
    ///
    /// Run the task once the view is created. It lasts as long as the webview, lets the browser
    /// work when the browser asks to, on `window`'s thread and without a message, and sends
    /// [`Action::Update`] through [`Self::on_action`] when a frame, a title or an answer is there
    /// for the host. A host that runs it pumps on no clock and on no window frame of its own.
    #[cfg(feature = "cef")]
    pub fn follow(&self, window: iced::window::Id) -> Task<Message> {
        let (Some(clock), Some(mapper)) = (self.engine.page_clock(), self.action_mapper.clone())
        else {
            log::warn!("iced_webview: a page is only followed with on_action() set");
            return Task::none();
        };
        clock.follow(window, crate::engines::cef_engine::work, move || {
            mapper(Action::Update)
        })
    }

    /// Whether the engine is still owed a frame — resized, and not yet painted
    /// at its new size. [`Action::Update`] is what collects it: pump that on a
    /// clock while this holds, not only on the window's frames, which a
    /// compositor may deliver once a second to a window it is not showing.
    pub fn owes_frame(&self) -> bool {
        self.engine.owes_frame()
    }

    /// Whether the current view is still being laid out away from the window
    /// (a long litehtml page). Pump [`Action::Update`] on a clock while this
    /// holds, so the rest of the page lands without waiting for input.
    pub fn layout_pending(&self) -> bool {
        self.current_view_id()
            .is_some_and(|view_id| self.engine.layout_pending(view_id))
    }

    /// Why the engine could not start, once it has tried: CEF starts with the
    /// first view. Its views then stay blank, so show this instead.
    pub fn initialization_error(&self) -> Option<&str> {
        self.engine.initialization_error()
    }

    /// Whether the focused element in the current view accepts text.
    pub fn has_editable_focus(&self) -> bool {
        self.current_view_id()
            .is_some_and(|view_id| self.engine.has_editable_focus(view_id))
    }

    /// Reads the scale factor detected by the shader viewport and applies it
    /// to the engine if it differs from the current value.
    fn apply_detected_scale(&mut self) {
        let bits = self.detected_scale.load(Ordering::Relaxed);
        if bits == 0 {
            return;
        }
        let detected = f32::from_bits(bits);
        if detected > 0.0 && (detected - self.scale_factor).abs() > 0.01 {
            log::info!(
                "iced_webview: auto-detected display scale {:.2} (was {:.2})",
                detected,
                self.scale_factor
            );
            self.set_scale_factor(detected);
        }
    }

    /// subscribe to create view events
    pub fn on_create_view(mut self, on_create_view: Message) -> Self {
        self.on_create_view = Some(on_create_view);
        self
    }

    /// subscribe to close view events
    pub fn on_close_view(mut self, on_close_view: Message) -> Self {
        self.on_close_view = Some(on_close_view);
        self
    }

    /// subscribe to url change events
    pub fn on_url_change(mut self, on_url_change: impl Fn(String) -> Message + 'static) -> Self {
        self.on_url_change = Some(Box::new(on_url_change));
        self
    }

    /// Subscribe to popup request events.
    ///
    /// Called when the web content attempts to open a popup (e.g. `target="_blank"` links,
    /// `window.open()`). The callback receives the target URL and should return a Message.
    /// In OSR mode, popups are always cancelled at the engine level — this callback lets
    /// the client decide what to do with the URL (open in system browser, ignore, etc.).
    ///
    /// If not set, popup URLs are silently discarded.
    pub fn on_popup_request(
        mut self,
        on_popup_request: impl Fn(String) -> Message + 'static,
    ) -> Self {
        self.on_popup_request = Some(Box::new(on_popup_request));
        self
    }

    /// subscribe to title change events
    pub fn on_title_change(
        mut self,
        on_title_change: impl Fn(String) -> Message + 'static,
    ) -> Self {
        self.on_title_change = Some(Box::new(on_title_change));
        self
    }

    /// Subscribe to console messages (`console.log`/`warn`/`error`/…) emitted
    /// by pages in the current view. The consumer decides how to handle them
    /// (log, forward to a tracing span, ignore, etc.).
    pub fn on_console_message(
        mut self,
        on_console_message: impl Fn(engines::ConsoleMessage) -> Message + 'static,
    ) -> Self {
        self.on_console_message = Some(Box::new(on_console_message));
        self
    }

    /// Subscribe to page load completion events.
    /// Fires each time a page finishes loading in the current view.
    pub fn on_page_loaded(mut self, on_page_loaded: impl Fn() -> Message + 'static) -> Self {
        self.on_page_loaded = Some(Box::new(on_page_loaded));
        self
    }

    /// Subscribe to copy events (text selection copied via Ctrl+C / Cmd+C)
    pub fn on_copy(mut self, on_copy: impl Fn(String) -> Message + 'static) -> Self {
        self.on_copy = Some(Box::new(on_copy));
        self
    }

    /// Provide a mapper from Action to Message so the webview can spawn async
    /// tasks (e.g. URL fetches) that route back through the update loop.
    /// Required for URL navigation on engines that don't handle URLs natively.
    pub fn on_action(mut self, mapper: impl Fn(Action) -> Message + Send + Sync + 'static) -> Self {
        self.action_mapper = Some(Arc::new(mapper));
        self
    }

    /// Passes update to webview
    pub fn update(&mut self, action: Action) -> Task<Message> {
        let mut tasks = Vec::new();

        if self.current_view_index.is_some() {
            // Check for intercepted popup URLs (separate from navigation)
            if let Some(on_popup_request) = &self.on_popup_request {
                let view_id = self.get_current_view_id();
                if let Some(popup_url) = self.engine.take_popup_url(view_id) {
                    tasks.push(Task::done(on_popup_request(popup_url)));
                }
            }
            if let Some(on_url_change) = &self.on_url_change {
                // Each address in turn: a redirect that fails to load is
                // replaced by the error page before the next poll, and the
                // host may be waiting for exactly that redirect.
                let view_id = self.get_current_view_id();
                let mut changes = self.engine.take_url_changes(view_id);
                if changes.is_empty() {
                    changes.push(self.engine.get_url(view_id));
                }
                for url in changes {
                    if self.url != url {
                        self.url = url.clone();
                        tasks.push(Task::done(on_url_change(url)));
                    }
                }
            }
            if let Some(on_title_change) = &self.on_title_change {
                let title = self.engine.get_title(self.get_current_view_id());
                if self.title != title {
                    self.title = title.clone();
                    tasks.push(Task::done(on_title_change(title)))
                }
            }
            if let Some(on_console_message) = &self.on_console_message {
                let view_id = self.get_current_view_id();
                for msg in self.engine.take_console_messages(view_id) {
                    tasks.push(Task::done(on_console_message(msg)));
                }
            }
            if let Some(on_page_loaded) = &self.on_page_loaded {
                if self.engine.take_page_loaded(self.get_current_view_id()) {
                    tasks.push(Task::done(on_page_loaded()));
                }
            }
        }

        match action {
            Action::ChangeView(index) => {
                // Hosts drive this from their own state, so the index can name
                // a view that never existed or has since closed. Storing it
                // regardless left `current_view_index` dangling, which panicked
                // here and again in every later lookup that trusts it.
                let Some(id) = self.view_ids.get(index as usize).copied() else {
                    log::warn!(
                        "iced_webview: ignoring ChangeView({index}); {} view(s) open",
                        self.view_ids.len()
                    );
                    return Task::batch(tasks);
                };
                self.current_view_index = Some(index as usize);
                self.engine.request_render(id, self.view_size);
            }
            Action::CloseCurrentView => {
                // A no-op rather than a panic: closing twice is an
                // ordinary race for a host driving this from app state.
                let Some(index) = self.current_view_index else {
                    return Task::batch(tasks);
                };
                if let Some(id) = self.view_ids.get(index).copied() {
                    self.engine.remove_view(id);
                    self.view_ids.remove(index);
                }
                self.select_view_after_close(index);
                if let Some(on_view_close) = &self.on_close_view {
                    tasks.push(Task::done(on_view_close.clone()));
                }
            }
            Action::CloseView(index) => {
                let index = index as usize;
                if let Some(id) = self.view_ids.get(index).copied() {
                    self.engine.remove_view(id);
                    self.view_ids.remove(index);
                }
                self.select_view_after_close(index);

                if let Some(on_view_close) = &self.on_close_view {
                    tasks.push(Task::done(on_view_close.clone()))
                }
            }
            Action::CreateView(page_type) => {
                if let PageType::Url(url) = page_type {
                    if !self.engine.handles_urls() {
                        let id = self.engine.new_view(self.view_size, None);
                        self.view_ids.push(id);
                        self.engine.goto(id, PageType::Url(url.clone()));

                        #[cfg(any(feature = "litehtml", feature = "blitz"))]
                        if let Some(mapper) = &self.action_mapper {
                            let mapper = mapper.clone();
                            let url_clone = url.clone();
                            tasks.push(Task::perform(
                                crate::fetch::fetch_html(url),
                                move |result| mapper(Action::FetchComplete(id, url_clone, result)),
                            ));
                        } else {
                            eprintln!("iced_webview: on_action() mapper required for URL navigation with this engine");
                        }

                        #[cfg(not(any(feature = "litehtml", feature = "blitz")))]
                        eprintln!("iced_webview: on_action() mapper required for URL navigation with this engine");
                    } else {
                        let id = self
                            .engine
                            .new_view(self.view_size, Some(PageType::Url(url)));
                        self.view_ids.push(id);
                    }
                } else {
                    let id = self.engine.new_view(self.view_size, Some(page_type));
                    self.view_ids.push(id);
                }

                // Auto-select the newly created view so that view() and
                // subsequent actions don't panic on a missing index.
                self.current_view_index = Some(self.view_ids.len() - 1);

                if let Some(on_view_create) = &self.on_create_view {
                    tasks.push(Task::done(on_view_create.clone()))
                }
            }
            Action::GoBackward => {
                self.engine.go_back(self.get_current_view_id());
            }
            Action::GoForward => {
                self.engine.go_forward(self.get_current_view_id());
            }
            Action::GoToUrl(url) => {
                self.inflight_images = 0;
                let view_id = self.get_current_view_id();
                let epoch = self.nav_epochs.entry(view_id).or_insert(0);
                *epoch = epoch.wrapping_add(1);
                let url_str = url.to_string();
                self.engine.goto(view_id, PageType::Url(url_str.clone()));

                #[cfg(any(feature = "litehtml", feature = "blitz"))]
                if !self.engine.handles_urls() {
                    if let Some(mapper) = &self.action_mapper {
                        let mapper = mapper.clone();
                        let fetch_url = url_str.clone();
                        tasks.push(Task::perform(
                            crate::fetch::fetch_html(fetch_url),
                            move |result| mapper(Action::FetchComplete(view_id, url_str, result)),
                        ));
                    } else {
                        eprintln!("iced_webview: on_action() mapper required for URL navigation with this engine");
                    }
                }

                #[cfg(not(any(feature = "litehtml", feature = "blitz")))]
                if !self.engine.handles_urls() {
                    eprintln!("iced_webview: on_action() mapper required for URL navigation with this engine");
                }
            }
            Action::Refresh => {
                self.engine.refresh(self.get_current_view_id());
            }
            Action::SendKeyboardEvent(event) => {
                self.engine
                    .handle_keyboard_event(self.get_current_view_id(), event);
            }
            Action::SendTouchEvent(event, point, modifiers) => {
                let view_id = self.get_current_view_id();
                self.engine
                    .handle_touch_event(view_id, point, event, modifiers);
            }
            Action::Focus => self.engine.focus(),
            Action::Unfocus => self.engine.unfocus(),
            Action::SendMouseEvent(event, point, modifiers) => {
                let view_id = self.get_current_view_id();
                self.engine
                    .handle_mouse_event(view_id, point, event, modifiers);

                // Check if the click triggered an anchor navigation
                if let Some(href) = self.engine.take_anchor_click(view_id) {
                    let current = self.engine.get_url(view_id);
                    let base = Url::parse(&current).ok();
                    match Url::parse(&href).or_else(|_| {
                        base.as_ref()
                            .ok_or(url::ParseError::RelativeUrlWithoutBase)
                            .and_then(|b| b.join(&href))
                    }) {
                        Ok(resolved) => {
                            let scheme = resolved.scheme();
                            if scheme == "http" || scheme == "https" {
                                let is_same_page = base
                                    .as_ref()
                                    .is_some_and(|cur| crate::util::is_same_page(&resolved, cur));
                                if is_same_page {
                                    if let Some(fragment) = resolved.fragment() {
                                        self.engine.scroll_to_fragment(view_id, fragment);
                                    }
                                } else {
                                    tasks.push(self.update(Action::GoToUrl(resolved)));
                                }
                            }
                        }
                        Err(e) => {
                            eprintln!("iced_webview: failed to resolve anchor URL '{href}': {e}");
                        }
                    }
                }

                // Don't request_render here — the periodic Update tick handles
                // it. Re-rendering inline on every mouse event (especially
                // scroll) creates a new image Handle each time, causing GPU
                // texture churn and visible gray flashes.
                return Task::batch(tasks);
            }
            Action::Update => {
                // Auto-detect display scale from the GPU viewport.
                self.apply_detected_scale();

                self.engine.update();
                if self.current_view_index.is_some() {
                    let view_id = self.get_current_view_id();
                    self.engine.request_render(view_id, self.view_size);

                    // Flush staged images only when all fetches are done,
                    // so the entire batch is drawn in one pass.
                    if self.inflight_images == 0 {
                        self.engine.flush_staged_images(view_id, self.view_size);
                    }
                }

                // Discover images that need fetching after layout
                #[cfg(any(feature = "litehtml", feature = "blitz"))]
                if let Some(mapper) = &self.action_mapper {
                    let pending = self.engine.take_pending_images();
                    for (view_id, src, baseurl, redraw_on_ready) in pending {
                        let page_url = self.engine.get_url(view_id);
                        // Resolve against the baseurl context (e.g. stylesheet URL),
                        // falling back to the page URL.
                        let resolved = crate::util::resolve_url(&src, &baseurl, &page_url);
                        let resolved = match resolved {
                            Ok(u) => u,
                            Err(_) => continue,
                        };
                        let scheme = resolved.scheme();
                        if scheme != "http" && scheme != "https" {
                            continue;
                        }
                        self.inflight_images += 1;
                        let mapper = mapper.clone();
                        let raw_src = src.clone();
                        let epoch = *self.nav_epochs.get(&view_id).unwrap_or(&0);
                        tasks.push(Task::perform(
                            crate::fetch::fetch_image(resolved.to_string()),
                            move |result| {
                                mapper(Action::ImageFetchComplete(
                                    view_id,
                                    raw_src,
                                    result,
                                    redraw_on_ready,
                                    epoch,
                                ))
                            },
                        ));
                    }
                }

                return Task::batch(tasks);
            }
            Action::Resize(size) => {
                if self.view_size != size {
                    self.view_size = size;
                    self.engine.resize(size);
                } else {
                    // No-op resize (published every frame because the widget
                    // is recreated with bounds 0,0). Skip request_render to
                    // avoid texture churn during scrolling.
                    return Task::batch(tasks);
                }
            }
            Action::CopySelection => {
                if self.current_view_index.is_some() {
                    if let Some(text) = self.engine.get_selected_text(self.get_current_view_id()) {
                        if let Some(on_copy) = &self.on_copy {
                            tasks.push(Task::done((on_copy)(text)));
                        }
                    }
                }
                return Task::batch(tasks);
            }
            Action::Suspend => {
                if self.current_view_index.is_some() {
                    let id = self.get_current_view_id();
                    self.engine.suspend_view(id);
                }
            }
            Action::Resume(content) => {
                if self.current_view_index.is_some() {
                    let id = self.get_current_view_id();
                    self.engine.resume_view(id, self.view_size, Some(content));
                }
            }
            Action::FetchComplete(view_id, url, result) => {
                if !self.engine.has_view(view_id) {
                    return Task::batch(tasks);
                }
                match result {
                    Ok((html, css_cache)) => {
                        self.engine.set_css_cache(view_id, css_cache);
                        self.engine.goto(view_id, PageType::Html(html));
                    }
                    Err(e) => {
                        let error_html = format!(
                            "<html><body><h1>Failed to load</h1><p>{}</p><p>{}</p></body></html>",
                            crate::util::html_escape(&url),
                            crate::util::html_escape(&e),
                        );
                        self.engine.goto(view_id, PageType::Html(error_html));
                    }
                }
            }
            Action::ImageFetchComplete(view_id, src, result, redraw_on_ready, epoch) => {
                self.inflight_images = self.inflight_images.saturating_sub(1);
                let current_epoch = *self.nav_epochs.get(&view_id).unwrap_or(&0);
                if epoch != current_epoch {
                    // Stale fetch from a previous navigation — discard.
                    return Task::batch(tasks);
                }
                if self.engine.has_view(view_id) {
                    match &result {
                        Ok(bytes) => {
                            self.engine.load_image_from_bytes(
                                view_id,
                                &src,
                                bytes,
                                redraw_on_ready,
                            );
                        }
                        Err(e) => {
                            eprintln!("iced_webview: failed to fetch image '{}': {}", src, e);
                        }
                    }
                }
                // Don't call request_render here — the periodic Update tick
                // picks up staged images via request_render's staged check.
                return Task::batch(tasks);
            }
            Action::ExecuteJavaScript(code) => {
                if self.current_view_index.is_some() {
                    let id = self.get_current_view_id();
                    self.engine.execute_javascript(id, &code);
                }
            }
        };

        if self.current_view_index.is_some() {
            self.engine
                .request_render(self.get_current_view_id(), self.view_size);
        }

        Task::batch(tasks)
    }

    /// Returns webview widget for the current view
    pub fn view<'a, T: 'a>(&'a self) -> Element<'a, Action, T> {
        let id = self.get_current_view_id();
        let content_height = self.engine.get_content_height(id);

        if content_height > 0.0 {
            // Engines that render a full-document buffer (blitz, litehtml):
            // use the image Handle widget with y-offset scrolling.
            WebViewWidget::new(
                self.engine.get_view(id),
                self.engine.get_cursor(id),
                self.engine.get_selection_rects(id),
                self.engine.get_scroll_y(id),
                self.engine.get_frame_rect(id),
            )
            .into()
        } else {
            // Engines that manage their own scrolling and produce a viewport-
            // sized frame each tick (servo): use the shader widget for direct
            // GPU texture updates, avoiding Handle cache churn.
            #[cfg(any(feature = "servo", feature = "cef"))]
            {
                use crate::webview::shader_widget::WebViewShaderProgram;
                let page: Element<'a, Action, T> = iced::widget::Shader::new(
                    WebViewShaderProgram::new(
                        self.engine.get_view(id),
                        self.engine.get_cursor(id),
                        self.detected_scale.clone(),
                    )
                    .clock(self.engine.page_clock())
                    .radius(self.corner_radius),
                )
                .width(Length::Fill)
                .height(Length::Fill)
                .into();
                crate::webview::focus::KeyboardFrame::new(page, self.focus_ring, self.keyboard)
                    .into()
            }
            #[cfg(not(any(feature = "servo", feature = "cef")))]
            {
                WebViewWidget::new(
                    self.engine.get_view(id),
                    self.engine.get_cursor(id),
                    self.engine.get_selection_rects(id),
                    0.0,
                    (0.0, 0.0),
                )
                .into()
            }
        }
    }

    /// Says that the window drew the current frame, for a host that follows the page
    /// ([`Self::follow`]) and draws [`Self::current_image`] itself. [`Self::view`] says so alone.
    #[cfg(feature = "cef")]
    pub fn page_drawn(&self) {
        if let Some(clock) = self.engine.page_clock() {
            clock.drawn();
        }
    }

    /// Get the current view's image info for direct rendering
    pub fn current_image(&self) -> &crate::ImageInfo {
        self.engine.get_view(self.get_current_view_id())
    }
}

struct WebViewWidget<'a> {
    handle: core_image::Handle,
    cursor: Interaction,
    bounds: Size<u32>,
    selection_rects: &'a [[f32; 4]],
    scroll_y: f32,
    /// The part of the page the image holds, `(top, height)`.
    frame: (f32, f32),
}

impl<'a> WebViewWidget<'a> {
    fn new(
        image_info: &ImageInfo,
        cursor: Interaction,
        selection_rects: &'a [[f32; 4]],
        scroll_y: f32,
        frame: (f32, f32),
    ) -> Self {
        Self {
            handle: image_info.as_handle(),
            cursor,
            bounds: Size::new(0, 0),
            selection_rects,
            scroll_y,
            frame,
        }
    }
}

impl<'a, Renderer, Theme> Widget<Action, Theme, Renderer> for WebViewWidget<'a>
where
    Renderer: iced::advanced::Renderer
        + iced::advanced::image::Renderer<Handle = iced::advanced::image::Handle>,
{
    fn size(&self) -> Size<Length> {
        Size {
            width: Length::Fill,
            height: Length::Fill,
        }
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(limits.max())
    }

    fn draw(
        &self,
        _tree: &Tree,
        renderer: &mut Renderer,
        _theme: &Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();

        let (frame_top, frame_height) = self.frame;
        if frame_height > 0.0 {
            // Document buffer (all of it, or a long page's part around the
            // window): drawn where it sits in the page, offset by the scroll
            // and clipped to the widget. The Handle stays stable while the
            // window stays inside it.
            renderer.with_layer(bounds, |renderer| {
                let image_bounds = Rectangle {
                    x: bounds.x,
                    y: bounds.y + frame_top - self.scroll_y,
                    width: bounds.width,
                    height: frame_height,
                };
                renderer.draw_image(
                    core_image::Image::new(self.handle.clone()),
                    image_bounds,
                    *viewport,
                );
            });
        } else {
            renderer.draw_image(
                core_image::Image::new(self.handle.clone()),
                bounds,
                *viewport,
            );
        }

        // Selection highlights — stored in document coordinates,
        // offset by scroll_y to match the scrolled content image.
        if !self.selection_rects.is_empty() {
            let rects = self.selection_rects;
            let scroll_y = self.scroll_y;
            renderer.with_layer(bounds, |renderer| {
                let highlight = iced::Color::from_rgba(0.26, 0.52, 0.96, 0.3);
                for rect in rects {
                    let quad_bounds = Rectangle {
                        x: bounds.x + rect[0],
                        y: bounds.y + rect[1] - scroll_y,
                        width: rect[2],
                        height: rect[3],
                    };
                    renderer.fill_quad(
                        renderer::Quad {
                            bounds: quad_bounds,
                            ..renderer::Quad::default()
                        },
                        highlight,
                    );
                }
            });
        }
    }

    fn update(
        &mut self,
        _state: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _renderer: &Renderer,
        shell: &mut Shell<'_, Action>,
        _viewport: &Rectangle,
    ) {
        let size = Size::new(layout.bounds().width as u32, layout.bounds().height as u32);
        if self.bounds != size {
            self.bounds = size;
            shell.publish(Action::Resize(size));
        }

        match event {
            Event::Keyboard(event) => {
                if let keyboard::Event::KeyPressed {
                    key: keyboard::Key::Character(c),
                    modifiers,
                    ..
                } = event
                {
                    if modifiers.command() && c.as_str() == "c" {
                        shell.publish(Action::CopySelection);
                    }
                }
                shell.publish(Action::SendKeyboardEvent(event.clone()));
            }
            Event::Mouse(event) => {
                if let Some(point) = cursor.position_in(layout.bounds()) {
                    shell.publish(Action::SendMouseEvent(
                        *event,
                        point,
                        keyboard::Modifiers::empty(),
                    ));
                } else if matches!(event, mouse::Event::CursorLeft) {
                    shell.publish(Action::SendMouseEvent(
                        *event,
                        Point::ORIGIN,
                        keyboard::Modifiers::empty(),
                    ));
                }
            }
            Event::Touch(touch_event) => {
                // Emulate mouse input for the engine (tap = click, drag = move).
                let synthetic = touch_to_mouse(touch_event);
                if let Some(point) = cursor.position_in(layout.bounds()) {
                    shell.publish(Action::SendMouseEvent(
                        synthetic,
                        point,
                        keyboard::Modifiers::empty(),
                    ));
                } else if is_touch_release(touch_event) {
                    shell.publish(Action::SendMouseEvent(
                        synthetic,
                        Point::ORIGIN,
                        keyboard::Modifiers::empty(),
                    ));
                }
            }
            _ => (),
        }
    }

    fn mouse_interaction(
        &self,
        _state: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _viewport: &Rectangle,
        _renderer: &Renderer,
    ) -> mouse::Interaction {
        if cursor.is_over(layout.bounds()) {
            self.cursor
        } else {
            mouse::Interaction::Idle
        }
    }
}

impl<'a, Message: 'a, Renderer, Theme> From<WebViewWidget<'a>>
    for Element<'a, Message, Theme, Renderer>
where
    Renderer: advanced::Renderer + advanced::image::Renderer<Handle = advanced::image::Handle>,
    WebViewWidget<'a>: Widget<Message, Theme, Renderer>,
{
    fn from(widget: WebViewWidget<'a>) -> Self {
        Self::new(widget)
    }
}
