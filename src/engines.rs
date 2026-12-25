use std::collections::HashMap;

use crate::ImageInfo;
use iced::keyboard;
use iced::mouse::{self, Interaction};
use iced::Point;
use iced::Size;

/// Which failed loads draw no error page; see [`Engine::set_quiet_failures`].
pub type QuietFailures = std::rc::Rc<dyn Fn(&str) -> bool>;

/// A completed `eval` requested by the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalResult {
    /// Matches the id returned by `Engine::evaluate_javascript`.
    pub id: u32,
    /// The value as a string, or the exception message when `ok` is false.
    pub value: String,
    /// Whether the script ran without throwing.
    pub ok: bool,
}

/// A Blitz implementation of Engine (Stylo + Taffy + Vello)
#[cfg(feature = "blitz")]
pub mod blitz;

/// A litehtml implementation of Engine for HTML rendering
#[cfg(feature = "litehtml")]
pub mod litehtml;

/// A Servo implementation of Engine (full browser: HTML5, CSS3, JS)
#[cfg(feature = "servo")]
pub mod servo;

/// Zero-copy delivery of rendered frames as GPU textures (dmabuf import)
#[cfg(feature = "cef")]
pub mod accelerated;

/// Which GPU draws the screens, for choosing how CEF hands over frames
#[cfg(feature = "cef")]
pub mod display_gpu;

/// CEF file dialog handler (zenity-based native file picker)
#[cfg(feature = "cef")]
mod cef_dialog;

/// A CEF/Chromium implementation of Engine (full browser via cef-rs)
#[cfg(feature = "cef")]
pub mod cef_engine;

/// The browser's files, read before it starts
#[cfg(feature = "cef")]
pub(crate) mod cef_files;

/// Who owns a CEF profile, and clearing what a dead browser left in it
#[cfg(feature = "cef")]
mod cef_profile;

/// Creation of new pages to be of a html type or a url
#[derive(Clone, Debug, Eq, PartialEq, PartialOrd, Ord)]
pub enum PageType {
    /// Allows visiting Url web pages
    Url(String),
    /// Allows custom html web pages
    Html(String),
}

/// A console message (`console.log`/`warn`/`error`/…) emitted by a page,
/// surfaced to the consumer via `WebView::on_console_message`.
#[derive(Clone, Debug)]
pub struct ConsoleMessage {
    /// Raw CEF log severity level (higher is more severe).
    pub level: i32,
    /// The logged message text.
    pub message: String,
    /// Source location (script URL) the message originated from.
    pub source: String,
    /// Line number within the source.
    pub line: i32,
}

/// Enables browser engines to display their images in different formats
#[derive(Clone, Debug)]
pub enum PixelFormat {
    /// RGBA
    Rgba,
    /// BGRA
    Bgra,
}

/// Alias of usize used for controlling specific views
/// Only used by advanced to get views, basic simply uses u32
pub type ViewId = usize;

/// Trait to handle multiple browser engines
/// Currently only supports cpu renders via pixel_buffer
/// Passing a View id that does not exist will cause a panic
pub trait Engine {
    /// Used to do work in the actual browser engine
    fn update(&mut self);
    /// What tells the host when a page changed, for an engine whose pages do so by themselves.
    #[cfg(feature = "cef")]
    fn page_clock(&self) -> Option<&crate::clock::PageClock> {
        None
    }

    /// Whether a view is still owed a frame — resized, and not yet painted at
    /// its new size. Only [`Self::update`] collects it, so a host that pumps
    /// the engine less often than it redraws (on the window's frames, say,
    /// which a compositor throttles for a window it is not showing) should
    /// pump on a clock while this holds.
    fn owes_frame(&self) -> bool {
        false
    }
    /// Request a new render pass from the engine
    fn render(&mut self, size: Size<u32>);
    /// Flush a pending render for a specific view, if one is needed.
    ///
    /// This does **not** force an unconditional render. It only performs the
    /// (potentially expensive) render work when the view has been marked dirty
    /// by a prior state change (`goto`, `resize`, `refresh`, `update`, etc.).
    /// Callers should treat this as a "render-if-dirty" flush point, not a
    /// "render right now regardless" command.
    fn request_render(&mut self, id: ViewId, size: Size<u32>);
    /// Creates new a new (possibly blank) view and returns the ViewId to interact with it
    fn new_view(&mut self, size: Size<u32>, content: Option<PageType>) -> ViewId;
    /// Removes desired view
    fn remove_view(&mut self, id: ViewId);
    /// Whether a view with this id currently exists.
    fn has_view(&self, _id: ViewId) -> bool {
        false
    }

    /// Suspend a view — release its browser resources but keep the view ID
    /// reserved and the engine alive. Call `resume_view` to recreate the
    /// browser later. No-op on engines without expensive per-view resources.
    fn suspend_view(&mut self, _id: ViewId) {}

    /// Resume a previously suspended view, recreating its browser with the
    /// given content and size. No-op if the view was not suspended.
    fn resume_view(&mut self, _id: ViewId, _size: Size<u32>, _content: Option<PageType>) {}

    /// Focuses webview
    fn focus(&mut self);
    /// Unfocuses webview
    fn unfocus(&self);
    /// Resizes webview
    fn resize(&mut self, size: Size<u32>);

    /// Resize a single view.
    ///
    /// Views can be shown at different sizes at the same time — one per
    /// display, say — in which case resizing all of them together makes each
    /// surface fight the others for the size. Engines that cannot do this
    /// fall back to resizing everything.
    fn resize_view(&mut self, _id: ViewId, size: Size<u32>) {
        self.resize(size);
    }
    /// Set the display scale factor for HiDPI rendering. Default is no-op.
    fn set_scale_factor(&mut self, _scale: f32) {}

    /// Set the scale factor of a single view.
    ///
    /// Views can be on displays with different scale factors at the same time,
    /// in which case one engine-wide value cannot be right for both: each
    /// surface overwrites the other's and every view is re-rasterized at the
    /// wrong size. Engines without per-view scaling fall back to setting it
    /// for everything.
    fn set_view_scale_factor(&mut self, _id: ViewId, scale: f32) {
        self.set_scale_factor(scale);
    }

    /// Set the default background color for new views. The color is in ARGB
    /// u32 format (e.g. 0xFF1A1A1A for opaque dark gray). Default is no-op.
    fn set_background_color(&mut self, _color: u32) {}

    /// Block top-level navigations away from the loaded document. When enabled,
    /// link clicks are cancelled and surfaced through the popup-url channel
    /// (`on_popup_request`) instead of navigating the view in place — intended
    /// for single-document viewers such as an email renderer. Disabled by
    /// default so views navigate like a normal browser. Default is no-op for
    /// engines that don't support it.
    fn set_block_navigation(&mut self, _block: bool) {}

    /// Keep a view's page on screen while the next one the host asks for
    /// loads, and swap to it in one frame once its content is laid out (or
    /// after a second, if it never says so). Off by default: a view shows
    /// each frame the browser paints, the new page's empty ones included.
    /// Default is no-op for engines that don't support it.
    fn set_hold_on_navigation(&mut self, _hold: bool) {}

    /// Whether a view still shows the page from before the host's last
    /// navigation, held by [`Self::set_hold_on_navigation`].
    fn showing_previous_page(&self, _id: ViewId) -> bool {
        false
    }

    /// Override the `User-Agent` for views created from now on.
    ///
    /// Some sites gate their flow on the UA — Epic Games' account portal only
    /// reaches its completion redirect for `EpicGamesLauncher`, so a consumer
    /// driving an OAuth login has to be able to present the UA the provider
    /// expects. `None` restores the engine default.
    ///
    /// Applies per view rather than per process: CEF's global
    /// `Settings.user_agent` is fixed at `initialize()`, which is too early —
    /// the required UA isn't known until a specific flow starts, and different
    /// flows in one session need different values.
    fn set_user_agent(&mut self, _user_agent: Option<String>) {}

    /// Draw no error page for a failed load whose URL `quiet` accepts; its
    /// address is still reported. For a failure the host expects, as an OAuth
    /// sign-in's redirect to `localhost`, which it takes the view down on.
    /// `None`, the default, draws one for every failure.
    ///
    /// Applies to views created afterwards, as [`Engine::set_user_agent`] does.
    fn set_quiet_failures(&mut self, _quiet: Option<QuietFailures>) {}

    /// Give each view created afterwards a profile of its own, kept in memory:
    /// no cookies or storage from earlier views, and none left behind. For a
    /// sign-in that must not find the account the last one used.
    fn set_private(&mut self, _private: bool) {}

    /// Set the language to request from sites (`Accept-Language`, and the
    /// browser UI locale where the engine has one).
    ///
    /// For CEF this is process-wide and fixed when the browser starts, so
    /// set it before creating the first view.
    fn set_locale(&mut self, _locale: Option<String>) {}

    /// Run `code` and deliver its value back through
    /// [`take_eval_results`](Self::take_eval_results), tagged with `request_id`.
    ///
    /// Unlike [`execute_javascript`](Self::execute_javascript), which is
    /// fire-and-forget. Only the render process has a JS context, so the value
    /// crosses IPC and arrives on a later update. Everything comes back as a
    /// string — `JSON.stringify` in the script if you need structure.
    fn evaluate_javascript(&mut self, _id: ViewId, _code: &str, _request_id: u32) {}

    /// Take any results that have arrived since the last call.
    fn take_eval_results(&mut self, _id: ViewId) -> Vec<EvalResult> {
        Vec::new()
    }

    /// Whether the focused element accepts text.
    ///
    /// The cue for raising an on-screen keyboard — there is otherwise no way
    /// to know the user entered a text field.
    fn has_editable_focus(&self, _id: ViewId) -> bool {
        false
    }

    /// Whether this engine can fetch and render URLs natively.
    /// Engines that return `false` rely on the webview layer to fetch HTML.
    fn handles_urls(&self) -> bool {
        true
    }

    /// lets the engine handle keyboard events
    fn handle_keyboard_event(&mut self, id: ViewId, event: keyboard::Event);
    /// lets the engine handle mouse events
    fn handle_mouse_event(
        &mut self,
        id: ViewId,
        point: Point,
        event: mouse::Event,
        modifiers: keyboard::Modifiers,
    );
    /// Handles a touch on the view, at `point` in its own coordinates.
    ///
    /// Engines with no touch input of their own get it as the mouse: a finger
    /// down is a press, a drag is a move with the button held. That selects
    /// text where a finger means to scroll, so an engine that can take real
    /// touches should.
    fn handle_touch_event(
        &mut self,
        id: ViewId,
        point: Point,
        event: iced::touch::Event,
        modifiers: keyboard::Modifiers,
    ) {
        self.handle_mouse_event(id, point, crate::webview::touch_to_mouse(&event), modifiers);
    }
    /// Handles scrolling on view
    fn scroll(&mut self, id: ViewId, point: Point, delta: mouse::ScrollDelta);

    /// Go to a specific page type
    fn goto(&mut self, id: ViewId, page_type: PageType);
    /// Refresh specific view
    fn refresh(&mut self, id: ViewId);
    /// Moves forward on view
    fn go_forward(&mut self, id: ViewId);
    /// Moves back on view
    fn go_back(&mut self, id: ViewId);

    /// Gets current url from view
    fn get_url(&self, id: ViewId) -> String;
    /// Gets current title from view
    fn get_title(&self, id: ViewId) -> String;
    /// Gets current cursor status from view
    fn get_cursor(&self, id: ViewId) -> Interaction;
    /// Gets CPU-rendered webview
    fn get_view(&self, id: ViewId) -> &ImageInfo;

    /// Current vertical scroll offset (logical pixels).
    fn get_scroll_y(&self, _id: ViewId) -> f32 {
        0.0
    }

    /// Total content height (logical pixels). Zero means the engine manages scrolling.
    fn get_content_height(&self, _id: ViewId) -> f32 {
        0.0
    }

    /// The part of the page the view's frame holds, as `(top, height)` in
    /// logical pixels: all of it, unless the engine draws a long page a
    /// window at a time.
    fn get_frame_rect(&self, id: ViewId) -> (f32, f32) {
        (0.0, self.get_content_height(id))
    }

    /// Whether the view is still being laid out away from the window. A host
    /// keeps sending `Action::Update` until it is not, so the rest lands.
    fn layout_pending(&self, _id: ViewId) -> bool {
        false
    }

    /// Gets the currently selected text from a view, if any.
    fn get_selected_text(&self, _id: ViewId) -> Option<String> {
        None
    }

    /// Selection highlight rectangles for overlay rendering.
    /// Returns `[x, y, width, height]` in logical coordinates, scroll-adjusted.
    fn get_selection_rects(&self, _id: ViewId) -> &[[f32; 4]] {
        &[]
    }

    /// Take the last anchor click URL from a view, if any.
    /// Called after mouse events to detect link navigation.
    fn take_anchor_click(&mut self, _id: ViewId) -> Option<String> {
        None
    }

    /// Scroll to a named fragment (e.g. `"section2"` for `#section2`).
    /// Returns `true` if the fragment was found and the view scrolled.
    fn scroll_to_fragment(&mut self, _id: ViewId, _fragment: &str) -> bool {
        false
    }

    /// Return image URLs discovered during layout that still need fetching.
    /// Each entry is `(view_id, raw_src, baseurl, redraw_on_ready)` — the
    /// consumer resolves URLs against baseurl and threads `redraw_on_ready`
    /// back through `load_image_from_bytes`.
    fn take_pending_images(&mut self) -> Vec<(ViewId, String, String, bool)> {
        Vec::new()
    }

    /// Pre-load a CSS cache into a view's container so `import_css` can
    /// resolve stylesheets without network access during parsing.
    fn set_css_cache(&mut self, _id: ViewId, _cache: HashMap<String, String>) {}

    /// Inject fetched image bytes into a view's container, keyed by the
    /// raw `src` value from the HTML. When `redraw_on_ready` is true, the
    /// image doesn't affect layout (CSS background or `<img>` with explicit
    /// dimensions) so `doc.render()` can be skipped — only a redraw is needed.
    fn load_image_from_bytes(
        &mut self,
        _id: ViewId,
        _url: &str,
        _bytes: &[u8],
        _redraw_on_ready: bool,
    ) {
    }

    /// Flush all staged images into the document and redraw.
    /// Called when all in-flight image fetches have completed so the
    /// full batch is processed in a single redraw.
    fn flush_staged_images(&mut self, _id: ViewId, _size: Size<u32>) {}

    /// Return all active view IDs.
    fn view_ids(&self) -> Vec<ViewId> {
        Vec::new()
    }

    /// Execute JavaScript code in a view's main frame.
    /// No-op on engines that do not support script execution.
    fn execute_javascript(&mut self, _id: ViewId, _code: &str) {}

    /// Returns `true` (once) when a page finishes loading in the given view.
    /// Resets the flag so subsequent calls return `false` until the next load.
    fn take_page_loaded(&mut self, _id: ViewId) -> bool {
        false
    }

    /// Drain console messages emitted by a view since the last call.
    /// No-op on engines that do not capture console output.
    fn take_console_messages(&mut self, _id: ViewId) -> Vec<ConsoleMessage> {
        Vec::new()
    }

    /// Take every address a view moved through since the last call, oldest
    /// first. An engine that only knows its latest address returns nothing,
    /// and the webview layer polls [`get_url`](Self::get_url) instead.
    fn take_url_changes(&mut self, _id: ViewId) -> Vec<String> {
        Vec::new()
    }

    /// Take a pending popup URL from a view, if any.
    ///
    /// Called by the webview layer each update tick to detect popup requests.
    /// Returns `Some(url)` when a popup was intercepted (e.g. by
    /// `on_before_popup` in CEF/OSR mode which cannot display popups).
    /// The consumer decides what to do: open in external browser, ignore, etc.
    fn take_popup_url(&mut self, _id: ViewId) -> Option<String> {
        None
    }

    /// Return an initialization error message, if any.
    ///
    /// When the engine failed to initialize (missing runtime, bad config,
    /// etc.), this returns a human-readable error string. Consumers can
    /// check this after construction to display a fallback UI.
    fn initialization_error(&self) -> Option<&str> {
        None
    }
}
