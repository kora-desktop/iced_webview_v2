use std::cell::RefCell;
use std::os::raw::c_int;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use iced::keyboard;
use iced::mouse::{self, Interaction};
use iced::{Point, Size};
use rand::Rng;

use super::accelerated::{AcceleratedSurface, DmabufFrame, GpuSurvey};
use super::{ConsoleMessage, Engine, PageType, PixelFormat, ViewId};
use crate::clock::PageClock;
use crate::engines::EvalResult;
use crate::ImageInfo;

// Pull in all CEF types, traits, and macros. The wrap_*! macros reference
// ImplClient, WrapClient, Client, etc. by unqualified name, so a glob
// import is the simplest way to satisfy them.
use cef::args::Args;
use cef::*;

/// Whether to take frames as GPU buffers instead of reading them back to the
/// CPU (see `super::accelerated`).
///
/// On wherever it can work, because the alternative is markedly worse: the CPU
/// path also forces Chromium's compositor into software, so the page is both
/// rasterized and composited without the GPU and then copied across the bus
/// twice per frame.
///
/// The decision is made once, before any browser exists, because it cannot be
/// revisited: a browser created to deliver GPU frames stops emitting CPU ones
/// entirely, so a wrong answer here shows an empty view rather than a slow one.
/// Hence the two preconditions below are checked up front rather than
/// discovered on the first frame.
///
/// `ICED_WEBVIEW_ACCELERATED=0` forces the CPU path; `=1` forces the GPU path
/// even if the capability check says no, which is only useful for working out
/// why the check disagrees with reality.
fn accelerated_paint_enabled() -> bool {
    *ACCELERATED.get_or_init(|| {
        let (enabled, why) = decide_accelerated_paint();
        // Always say which path was taken and why, at the moment it is decided.
        // The alternative is silence when the GPU path is chosen but no frame
        // ever arrives — precisely the case worth diagnosing.
        log::info!(
            "iced_webview: using the {} rendering path ({why})",
            if enabled { "GPU" } else { "CPU" }
        );
        enabled
    })
}

/// What [`accelerated_paint_enabled`] settled on. Helper processes set it from
/// [`PAINT_SWITCH`] instead of deciding again.
static ACCELERATED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Carries the browser's decision to every helper it launches, as `gpu` or `cpu`.
const PAINT_SWITCH: &str = "iced-webview-paint";

/// The decision behind [`accelerated_paint_enabled`], and a phrase explaining it.
fn decide_accelerated_paint() -> (bool, &'static str) {
    if let Some(decided) = forced_or_unavailable() {
        return decided;
    }
    match gpu_survey(GPU_SURVEY_WAIT) {
        Some(survey) if survey.shares_frames => (
            true,
            "Wayland session with a GPU that can import browser frames",
        ),
        Some(survey) if survey.nvidia_display => (
            false,
            "NVIDIA's driver draws the screens and cannot share browser frames",
        ),
        Some(survey) if survey.nvidia_driver => {
            (false, "NVIDIA's driver cannot share browser frames")
        }
        Some(_) => (false, "no GPU here can import browser frames"),
        None => (false, "the GPU probe did not answer in time"),
    }
}

/// The decision when it does not need the GPU probe.
fn forced_or_unavailable() -> Option<(bool, &'static str)> {
    match std::env::var("ICED_WEBVIEW_ACCELERATED") {
        Ok(v) if matches!(v.trim(), "0" | "false" | "no") => {
            return Some((false, "forced by ICED_WEBVIEW_ACCELERATED=0"));
        }
        Ok(v) if matches!(v.trim(), "1" | "true" | "yes") => {
            return Some((true, "forced by ICED_WEBVIEW_ACCELERATED=1"));
        }
        _ => {}
    }

    // Only the Wayland ozone platform allocates the buffers this path needs —
    // headless hands out a stub with no memory behind it, and x11 hands out
    // buffers whose layout it declines to describe. And ozone wayland needs a
    // compositor to talk to.
    if std::env::var_os("WAYLAND_DISPLAY").is_none() {
        return Some((false, "not a Wayland session"));
    }
    None
}

/// How ANGLE, which Chromium draws everything through, reaches the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AngleBackend {
    /// The GPU's OpenGL, over EGL.
    GlEgl,
    Vulkan,
}

impl AngleBackend {
    /// The Chromium switch that picks the backend.
    const SWITCH: &str = "use-angle";

    /// The value [`Self::SWITCH`] takes for this backend.
    fn as_str(self) -> &'static str {
        match self {
            Self::GlEgl => "gl-egl",
            Self::Vulkan => "vulkan",
        }
    }

    /// The backend to ask Chromium for, or `None` to leave it its own choice.
    ///
    /// `survey` is what the GPU probe found, when frames come the CPU way.
    fn wanted(accelerated: bool, survey: Option<GpuSurvey>) -> Option<Self> {
        if accelerated {
            // ANGLE must go through EGL for the dmabuf export to work. The
            // fallback path uses X11 pixmaps, which only Mesa implements —
            // CEF makes the same choice for its own shared-texture sample.
            return Some(Self::GlEgl);
        }
        // Left alone on the headless platform, ANGLE reaches for GLX, which
        // NVIDIA's driver refuses under Xwayland (`BadMatch`), and for EGL it
        // is handed Mesa's software renderer. Either way the page has no
        // WebGL, and sign-in pages that fingerprint the browser (Epic's)
        // answer every attempt with a captcha they then reject.
        survey
            .is_some_and(|survey| survey.nvidia_driver)
            .then_some(Self::Vulkan)
    }
}

/// How long CEF startup waits for the GPU probe before taking CPU frames.
///
/// Enumerating GPUs can wait on the compositor and Xwayland (Mesa's
/// device-select layer asks both). The probe starts with the process and is
/// normally done long before the first view; waiting past this would freeze
/// the host's window instead.
const GPU_SURVEY_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

static GPU_SURVEY: std::sync::LazyLock<(std::sync::Mutex<Option<GpuSurvey>>, std::sync::Condvar)> =
    std::sync::LazyLock::new(Default::default);

/// Run [`super::accelerated::survey_gpus`] once, off the calling thread.
fn start_gpu_survey() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let finish = |found: GpuSurvey| {
            let (result, done) = &*GPU_SURVEY;
            *result.lock().unwrap_or_else(|e| e.into_inner()) = Some(found);
            done.notify_all();
        };
        let spawned = std::thread::Builder::new()
            .name("webview-gpu".into())
            .spawn(move || finish(super::accelerated::survey_gpus()));
        if let Err(e) = spawned {
            log::warn!("iced_webview: probing the GPU inline, no thread for it: {e}");
            finish(super::accelerated::survey_gpus());
        }
    });
}

/// The probe's answer, waiting up to `wait` for it; `None` if it has not come.
fn gpu_survey(wait: std::time::Duration) -> Option<GpuSurvey> {
    start_gpu_survey();
    let (result, done) = &*GPU_SURVEY;
    let pending = result.lock().unwrap_or_else(|e| e.into_inner());
    let (answer, _) = done
        .wait_timeout_while(pending, wait, |r| r.is_none())
        .unwrap_or_else(|e| e.into_inner());
    *answer
}

/// `url` up to its `#`, so a document and its anchors compare equal.
fn without_fragment(url: &str) -> &str {
    url.split_once('#').map_or(url, |(document, _)| document)
}

/// `url` up to its query, which is what a log may show of it: a sign-in's
/// redirect carries its authorization code there.
fn without_query(url: &str) -> &str {
    let document = without_fragment(url);
    document.split_once('?').map_or(document, |(path, _)| path)
}

/// Shared mutable state populated by CEF handler callbacks and drained
/// each `update()` tick.
struct SharedState {
    /// New frame ready for consumption by `update()`. The `Arc` is shared
    /// with the shader pipeline so no copy is needed.
    frame_buffer: Option<(Arc<Vec<u8>>, u32, u32)>,
    /// Frames delivered as GPU textures, when the accelerated path is on.
    /// Populated by `on_accelerated_paint` instead of `frame_buffer`.
    accelerated: Arc<AcceleratedSurface>,
    /// Size of the last accelerated frame, so `update()` can report the view
    /// dimensions without touching the texture.
    accelerated_size: (u32, u32),
    /// Frame count already published to the view, so `update()` can tell a new
    /// GPU frame from an unchanged one without comparing pixels.
    accelerated_seen: u64,
    /// Pixel size CEF still owes us a frame at, and how long to keep asking.
    ///
    /// CEF holds a resize until a painted frame comes back at exactly the new
    /// size, and on the GPU path the capturer's resolution deliberately lags
    /// the view by a frame — so the first capture after a resize usually still
    /// carries the old size, the hold never lifts, and every later resize is
    /// swallowed. On a static page nothing else paints, so the view freezes
    /// until unrelated damage (a scroll) happens to shake it loose. We break
    /// that by asking for frames until one arrives at the size CEF expects.
    expected_pixels: Option<(u32, u32)>,
    expect_until: Option<std::time::Instant>,
    /// Whether the frame on show is one recalled for `expected_pixels` — the
    /// page as it last stood at that size — rather than the last one painted.
    /// See `AcceleratedSurface::recall`.
    standing_in: bool,
    /// Persistent pixel buffer reused across on_paint calls. Dirty rects
    /// are blitted into it via `Arc::make_mut` (copy-on-write: only copies
    /// if the shader still holds a reference to the previous frame).
    persistent_buffer: Arc<Vec<u8>>,
    persistent_size: (u32, u32),
    url: Option<String>,
    /// Every address the page took since the host last asked, in order:
    /// a redirect the next load replaces within one tick still reaches it.
    url_changes: Vec<String>,
    /// Failed loads to draw no error page for; see `Engine::set_quiet_failures`.
    quiet_failures: Option<crate::engines::QuietFailures>,
    popup_url: Option<String>,
    title: Option<String>,
    cursor_type: CursorType,
    size: Size<u32>,
    scale_factor: f32,
    /// Set to `true` by the load handler when a page finishes loading.
    page_loaded: bool,
    /// Console messages emitted by the page, drained by the webview layer.
    console_messages: Vec<ConsoleMessage>,
    /// When `true`, the request handler cancels top-level navigations away
    /// from the loaded document and surfaces them via `popup_url` instead.
    /// Opt-in; off by default so the view behaves like a normal browser.
    block_navigation: bool,
    /// The document the host itself loaded with `PageType::Url`, without its
    /// fragment. A blocked view still navigates there, and to its anchors.
    host_document: Option<String>,
    /// Where the native popup (a `<select>` list, autofill menu) sits, in view
    /// coordinates, while it is showing.
    popup_rect: Option<(u32, u32, u32, u32)>,
    /// Completed `evaluate_javascript` results, drained by the webview layer.
    eval_results: Vec<EvalResult>,
    /// Whether the focused DOM node accepts text — the cue a host needs to
    /// raise an on-screen keyboard.
    editable_focus: bool,
    /// Whether a page the host navigates to waits for its content before it
    /// replaces the one on screen. See `Engine::set_hold_on_navigation`.
    hold_on_navigation: bool,
    /// The navigation the page on screen is waiting for, while it waits.
    hold: Option<Hold>,
    /// Numbers each hold, so a late signal from an earlier page is ignored.
    holds: u64,
    /// Told of everything `update()` has to take over.
    clock: PageClock,
}

/// The page on screen, kept while the next one the host asked for loads.
///
/// A navigation commits, then the new document paints its bare background,
/// then its content. Shown frame by frame, every switch blinks: the old page
/// under whatever the host drew for the new one, then an empty view, then the
/// new page. Held, the view goes from one page to the next in a single frame.
#[derive(Debug)]
struct Hold {
    /// Identifies this hold's "content is up" signal from the page.
    id: u64,
    /// The address asked for, to tell its load from one it replaced.
    url: String,
    /// When the new page said its content is laid out: its next frame ends
    /// the hold.
    ready_at: Option<std::time::Instant>,
    /// When to stop waiting and show whatever the browser paints.
    until: std::time::Instant,
}

impl Hold {
    /// How long a page that never says it is ready keeps the old one up.
    const TIMEOUT: std::time::Duration = std::time::Duration::from_millis(1000);

    /// How long after the page is ready to wait for its frame before asking
    /// for one. Asked at once, the browser may draw the frame before it.
    const NUDGE: std::time::Duration = std::time::Duration::from_millis(32);

    /// What the page logs once its content has been laid out and painted.
    const READY_PREFIX: &str = "iced_webview:painted:";

    fn new(id: u64, url: String, now: std::time::Instant) -> Self {
        Self {
            id,
            url,
            ready_at: None,
            until: now + Self::TIMEOUT,
        }
    }

    /// Whether a frame painted at `now` may replace the page on screen.
    fn lets_frames_through(&self, now: std::time::Instant) -> bool {
        self.ready_at.is_some() || now >= self.until
    }

    /// Whether a page that is ready has had time to paint without being asked:
    /// a still page sends no frame of its own once it has painted.
    fn wants_nudge(&self, now: std::time::Instant) -> bool {
        self.ready_at
            .is_some_and(|ready| now >= ready + Self::NUDGE)
    }

    /// Script run in the new document as it commits: once the DOM is parsed
    /// and two frames have been laid out, it logs this hold's signal. Images
    /// still loading do not delay it, unlike the load event.
    fn ready_script(&self) -> String {
        format!(
            "(function(){{var go=function(){{requestAnimationFrame(function(){{\
             requestAnimationFrame(function(){{console.log('{}{}');}});}});}};\
             if(document.readyState==='loading'){{document.addEventListener(\
             'DOMContentLoaded',go);}}else{{go();}}}})();",
            Self::READY_PREFIX,
            self.id
        )
    }

    /// Whether `message` is this hold's signal. Any hold's signal is
    /// swallowed rather than shown to the host, see `is_ready_signal`.
    fn is_signalled_by(&self, message: &str) -> bool {
        message
            .strip_prefix(Self::READY_PREFIX)
            .and_then(|id| id.parse::<u64>().ok())
            == Some(self.id)
    }

    /// Whether `message` is a hold's signal at all, current or not.
    fn is_ready_signal(message: &str) -> bool {
        message.starts_with(Self::READY_PREFIX)
    }
}

impl SharedState {
    /// The page wants `url` opened outside this view.
    fn ask_for(&mut self, url: String) {
        self.popup_url = Some(url);
        self.clock.tell();
    }

    /// Stops waiting for a frame at the new size once it is painted on the CPU path, or is late.
    fn size_painted(&mut self) {
        let late = (self.expect_until).is_none_or(|until| std::time::Instant::now() >= until);
        if late || self.expected_pixels == Some(self.persistent_size) {
            self.expected_pixels = None;
            self.expect_until = None;
        }
    }

    /// When the view must be looked at again, though the page may not have changed by then.
    fn look_again(&self, now: std::time::Instant) -> Option<std::time::Instant> {
        let soon = now + Self::ASK_AGAIN;
        let surface = &self.accelerated;
        let owed = accelerated_paint_enabled()
            && surface.has_gpu()
            && !surface.is_dead()
            && (self.expected_pixels.is_some()
                || surface.frame_count() == 0
                || !(surface.is_settled() || surface.settle_deadline_passed()));
        let hold = (self.hold.as_ref()).map(|hold| match hold.ready_at {
            Some(ready) => soon.max(ready + Hold::NUDGE),
            None => soon.max(hold.until),
        });
        owed.then_some(soon).into_iter().chain(hold).min()
    }

    /// How long to wait for a frame that is owed before asking for it again.
    const ASK_AGAIN: std::time::Duration = std::time::Duration::from_millis(16);

    /// Start holding the page on screen until `url` is ready.
    fn hold_for(&mut self, url: String) {
        if !self.hold_on_navigation {
            return;
        }
        self.holds = self.holds.wrapping_add(1);
        self.hold = Some(Hold::new(self.holds, url, std::time::Instant::now()));
    }

    /// Whether a frame painted now must wait, the page on screen being held.
    fn holding_frames(&self) -> bool {
        self.hold
            .as_ref()
            .is_some_and(|hold| !hold.lets_frames_through(std::time::Instant::now()))
    }

    /// How long to keep asking CEF for a correctly-sized frame.
    ///
    /// Long enough to cover the capturer catching up (measured at 10-30ms),
    /// short enough that a size which can never be satisfied stops rather than
    /// invalidating forever.
    const EXPECT_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);

    /// Note that CEF owes us a frame at the pixel size implied by `size`.
    ///
    /// Mirrors `CefRenderWidgetHostViewOSR::SizeInPixels()`, which is what CEF
    /// compares the delivered frame against when deciding to lift a resize hold.
    fn expect_frame_at(&mut self, size: Size<u32>) {
        let pixels = |v: u32| ((v as f32) * self.scale_factor).ceil() as u32;
        self.expected_pixels = Some((pixels(size.width), pixels(size.height)));
        self.expect_until = Some(std::time::Instant::now() + Self::EXPECT_TIMEOUT);
        // Until CEF paints this size, show the page as it last stood at it,
        // if it has been this size before — a panel under it opening and
        // closing again — rather than a frame of the size in between.
        self.standing_in = self
            .expected_pixels
            .is_some_and(|size| self.accelerated.recall(size));
    }

    /// Whether to ask CEF for another frame this tick.
    ///
    /// Clears the expectation once met, so a settled view stops asking.
    fn wants_repaint(&mut self) -> bool {
        let Some(expected) = self.expected_pixels else {
            // Nothing pending, but a view that has never painted still needs
            // one frame to get started.
            return self.accelerated.frame_count() == 0;
        };
        if self.accelerated_size == expected {
            self.expected_pixels = None;
            self.expect_until = None;
            self.standing_in = false;
            return false;
        }
        match self.expect_until {
            Some(until) if std::time::Instant::now() < until => true,
            _ => {
                // Gave up. Leaving the expectation set would make every later
                // tick re-check a size that is never going to arrive.
                self.expected_pixels = None;
                self.expect_until = None;
                self.standing_in = false;
                false
            }
        }
    }
}

impl OsrRenderHandler {
    /// Composite a `PET_POPUP` pass over the page buffer at the popup's rect.
    ///
    /// The popup buffer is its own small BGRA image; the page buffer is
    /// untouched underneath, so closing the popup (which clears `popup_rect`)
    /// lets the next page paint restore what was covered.
    fn blit_popup(&self, buffer: *const u8, width: c_int, height: c_int) {
        let (pw, ph) = (width.max(0) as usize, height.max(0) as usize);
        if buffer.is_null() || pw == 0 || ph == 0 {
            return;
        }
        let mut shared = self.shared.borrow_mut();
        let Some((px, py, _, _)) = shared.popup_rect else {
            return; // no rect yet — nothing to place it against
        };
        let (vw, vh) = shared.persistent_size;
        let (vw, vh) = (vw as usize, vh as usize);
        if vw == 0 || vh == 0 {
            return;
        }

        let src = unsafe { std::slice::from_raw_parts(buffer, pw * ph * 4) };
        let dst = Arc::make_mut(&mut shared.persistent_buffer);
        let (px, py) = (px as usize, py as usize);

        for row in 0..ph {
            let dy = py + row;
            if dy >= vh {
                break;
            }
            let copy_w = pw.min(vw.saturating_sub(px));
            if copy_w == 0 {
                break;
            }
            let s0 = row * pw * 4;
            let d0 = (dy * vw + px) * 4;
            dst[d0..d0 + copy_w * 4].copy_from_slice(&src[s0..s0 + copy_w * 4]);
        }
    }
}

/// Process-message names for the browser↔renderer bridge.
///
/// CEF's `ExecuteJavaScript` is fire-and-forget: only the render process has a
/// V8 context, so getting a *value* back means asking it over IPC. The same
/// channel carries the focused-node signal, which likewise only the renderer
/// can see.
mod ipc {
    /// browser → renderer: `[request_id, script]`
    pub const EVAL: &str = "iced_webview.eval";
    /// renderer → browser: `[request_id, ok, value_or_error]`
    pub const EVAL_RESULT: &str = "iced_webview.eval_result";
    /// renderer → browser: `[is_editable]`
    pub const FOCUS: &str = "iced_webview.focus_changed";
}

/// Flatten a JS value to a string for the trip across IPC.
///
/// Strings, numbers and bools survive; anything structured has no faithful
/// string form and is the caller's job to `JSON.stringify` in-script.
fn v8_value_to_string(value: V8Value) -> String {
    if value.is_string() != 0 {
        CefString::from(&value.string_value()).to_string()
    } else if value.is_bool() != 0 {
        (value.bool_value() != 0).to_string()
    } else if value.is_int() != 0 {
        value.int_value().to_string()
    } else if value.is_uint() != 0 {
        value.uint_value().to_string()
    } else if value.is_double() != 0 {
        value.double_value().to_string()
    } else if value.is_null() != 0 || value.is_undefined() != 0 {
        String::new()
    } else {
        // Objects/arrays/functions: `string_value()` is empty for these, so say
        // so rather than returning a silent empty string.
        "[unserializable value \u{2014} JSON.stringify in the script]".to_owned()
    }
}

wrap_render_process_handler! {
    struct OsrRenderProcessHandler;

    impl RenderProcessHandler {
        // Runs in the *render* process, which is the only place a V8 context
        // exists. Evaluates the script and ships the result back.
        fn on_process_message_received(
            &self,
            _browser: Option<&mut Browser>,
            frame: Option<&mut Frame>,
            _source_process: ProcessId,
            message: Option<&mut ProcessMessage>,
        ) -> c_int {
            let Some(message) = message else { return 0 };
            if CefString::from(&message.name()).to_string() != ipc::EVAL {
                return 0;
            }
            let Some(args) = message.argument_list() else { return 0 };
            let id = args.int(0);
            let script = CefString::from(&args.string(1)).to_string();
            let Some(frame) = frame else { return 0 };

            // The frame's own context, not `v8_context_get_current_context()`:
            // that one is only non-null while JS is on the stack, and an IPC
            // callback is not.
            let (ok, value) = match frame.v8_context().filter(|ctx| ctx.is_valid() != 0) {
                Some(ctx) => {
                    let mut retval = None;
                    let mut exception = None;
                    let ran = ctx.eval(
                        Some(&CefString::from(script.as_str())),
                        None,
                        0,
                        Some(&mut retval),
                        Some(&mut exception),
                    );
                    if ran == 0 {
                        let msg = exception
                            .map(|e| CefString::from(&e.message()).to_string())
                            .filter(|m| !m.is_empty())
                            .unwrap_or_else(|| "script raised an exception".to_owned());
                        (false, msg)
                    } else {
                        (true, retval.map(v8_value_to_string).unwrap_or_default())
                    }
                }
                None => (false, "no V8 context in this frame".to_owned()),
            };

            if let Some(mut reply) =
                process_message_create(Some(&CefString::from(ipc::EVAL_RESULT)))
            {
                if let Some(out) = reply.argument_list() {
                    out.set_int(0, id);
                    out.set_bool(1, i32::from(ok));
                    out.set_string(2, Some(&CefString::from(value.as_str())));
                }
                frame.send_process_message(ProcessId::BROWSER, Some(&mut reply));
            }
            1
        }

        // The host needs this to know when to raise an on-screen keyboard:
        // on a gamepad-only device there is no other way to tell that the user
        // just focused a text field.
        fn on_focused_node_changed(
            &self,
            _browser: Option<&mut Browser>,
            frame: Option<&mut Frame>,
            node: Option<&mut Domnode>,
        ) {
            let editable = node.is_some_and(|n| n.is_editable() != 0);
            if let (Some(frame), Some(mut msg)) = (
                frame,
                process_message_create(Some(&CefString::from(ipc::FOCUS))),
            ) {
                if let Some(args) = msg.argument_list() {
                    args.set_bool(0, i32::from(editable));
                }
                frame.send_process_message(ProcessId::BROWSER, Some(&mut msg));
            }
        }
    }
}

// -- CEF browser-process handler --

wrap_browser_process_handler! {
    struct OsrBrowserProcessHandler;

    impl BrowserProcessHandler {
        // Asked from any thread, and for one turn each time.
        fn on_schedule_message_pump_work(&self, delay_ms: i64) {
            let delay = u64::try_from(delay_ms).unwrap_or(0);
            crate::clock::work_in(std::time::Duration::from_millis(delay));
        }

        fn on_before_child_process_launch(&self, command_line: Option<&mut CommandLine>) {
            let Some(cmd) = command_line else { return };
            let paint = if accelerated_paint_enabled() { "gpu" } else { "cpu" };
            cmd.append_switch_with_value(
                Some(&CefString::from(PAINT_SWITCH)),
                Some(&CefString::from(paint)),
            );
        }

        // Another process started on this profile. Left to CEF, it opens a
        // free-standing Chrome window with that process's arguments as tabs.
        fn on_already_running_app_relaunch(
            &self,
            command_line: Option<&mut CommandLine>,
            _current_directory: Option<&CefString>,
        ) -> c_int {
            let args = command_line
                .map(|cmd| CefString::from(&cmd.command_line_string()).to_string())
                .unwrap_or_default();
            log::warn!("iced_webview: ignoring a second browser on this profile: {args}");
            1
        }
    }
}

// -- CEF App handler --

wrap_app! {
    struct OsrApp;

    impl App {
        // CEF instantiates the app in every process; this one is only consulted
        // in the render process, where the V8 context lives.
        fn render_process_handler(&self) -> Option<RenderProcessHandler> {
            Some(OsrRenderProcessHandler::new())
        }

        fn browser_process_handler(&self) -> Option<BrowserProcessHandler> {
            Some(OsrBrowserProcessHandler::new())
        }

        fn on_before_command_line_processing(
            &self,
            process_type: Option<&CefString>,
            command_line: Option<&mut CommandLine>,
        ) {
            let Some(cmd) = command_line else { return };

            // A helper takes the browser's decision instead of probing the GPU
            // again: the browser's UI thread waits for the zygotes to start.
            let is_browser_process = process_type.is_none_or(|t| t.to_string().is_empty());
            if !is_browser_process {
                let paint = CefString::from(&cmd.switch_value(Some(&CefString::from(PAINT_SWITCH))))
                    .to_string();
                match paint.as_str() {
                    "gpu" => _ = ACCELERATED.set(true),
                    "cpu" => _ = ACCELERATED.set(false),
                    _ => {}
                }
            }

            // Which ozone platform to run depends on how frames are delivered.
            //
            // Headless is the safe default: it never brings up a real windowing
            // platform, so it cannot conflict with the host iced app's display
            // connection, and it keeps HiDPI working. A real platform makes
            // Chromium take the device scale factor from the *platform screen*
            // (1x under XWayland) and ignore the one `GetScreenInfo` reports
            // below, so the page rasterizes at 1x and gets upscaled into the
            // widget — visibly blurry on every scaled display.
            //
            // But headless cannot hand over GPU frames at all: its
            // `CreateNativePixmap` returns a stub with no buffer behind it
            // (chromium `ui/ozone/platform/headless/headless_surface_factory.cc`),
            // so `on_accelerated_paint` never fires and OSR is stuck reading
            // pixels back through the CPU. Wayland allocates real GBM buffers,
            // which is what the zero-copy path needs.
            if accelerated_paint_enabled() {
                cmd.append_switch_with_value(
                    Some(&CefString::from("ozone-platform")),
                    Some(&CefString::from("wayland")),
                );

                // Wayland ozone is the only platform that advertises
                // per-window scaling, and that is what silently throws away
                // the scale factor `screen_info` reports below: Chromium's
                // `RenderWidgetHostViewBase::UpdateScreenInfo` overwrites the
                // client's value with the scale of the window the view lives
                // in — and an off-screen view has no window, so the lookup
                // yields nothing and falls back to 1.0. The page then
                // rasterizes at 1x and the shader upscales it: visibly blurry
                // on every scaled display.
                //
                // The property is only set when `wp_fractional_scale_manager_v1`
                // is bound, which this feature gates, so turning it off puts
                // us back on the code path headless and x11 already take.
                // Verified not to affect dmabuf delivery.
                disable_features(cmd, &["WaylandFractionalScaleV1"]);
            } else {
                cmd.append_switch_with_value(
                    Some(&CefString::from("ozone-platform")),
                    Some(&CefString::from("headless")),
                );
            }

            // A backend the host asked for on its own command line stands,
            // and so does the one a helper inherits from the browser.
            let use_angle = CefString::from(AngleBackend::SWITCH);
            if cmd.has_switch(Some(&use_angle)) == 0 {
                // Only the browser looks at the GPUs; see `PAINT_SWITCH`. The
                // decision above already waited for them unless it was forced.
                let wait = if forced_or_unavailable().is_some() {
                    GPU_SURVEY_WAIT
                } else {
                    std::time::Duration::ZERO
                };
                let survey = (is_browser_process && !accelerated_paint_enabled())
                    .then(|| gpu_survey(wait))
                    .flatten();
                if let Some(backend) = AngleBackend::wanted(accelerated_paint_enabled(), survey) {
                    if is_browser_process {
                        log::info!("iced_webview: ANGLE draws through {}", backend.as_str());
                    }
                    cmd.append_switch_with_value(
                        Some(&use_angle),
                        Some(&CefString::from(backend.as_str())),
                    );
                }
            }

            // Headless ozone still reaches the GPU through EGL surfaceless, so
            // WebGL stays hardware-accelerated. `ICED_WEBVIEW_DISABLE_GPU=1`
            // forces SwiftShader for hosts where the GL context still conflicts.
            let disable_gpu = std::env::var("ICED_WEBVIEW_DISABLE_GPU")
                .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "yes"));

            if disable_gpu {
                cmd.append_switch(Some(&CefString::from("disable-gpu")));
                cmd.append_switch(Some(&CefString::from("in-process-gpu")));
            }

            // Don't probe the system keyring (gnome-keyring / kwallet) over
            // D-Bus during browser-process startup.
            cmd.append_switch_with_value(
                Some(&CefString::from("password-store")),
                Some(&CefString::from("basic")),
            );

            // Chromium's own view of what it was asked to do, which is the
            // only place switches added after this handler show up.
            log::debug!(
                "iced_webview: chromium cmdline ({}): {}",
                process_type
                    .map(|t| t.to_string())
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| "browser".to_string()),
                CefString::from(&cmd.command_line_string())
            );

            // The rest are browser-process only.
            if !is_browser_process {
                return;
            }

            // Keeps the OSR texture from glitching on resize — this is
            // what actually fixes the context conflict.
            //
            // It also puts Chromium's compositor entirely in software: with it
            // set, `chrome://gpu` reports "Compositing: Software only" even
            // though Canvas and rasterization stay hardware accelerated. That
            // is survivable for the CPU path, which reads pixels back anyway,
            // but it is fatal for GPU frame delivery — CEF only builds the
            // capturer behind `on_accelerated_paint` when GPU compositing is
            // live (`render_widget_host_view_osr.cc`, `Show()`), so leaving
            // this on makes the accelerated path silently do nothing.
            if !accelerated_paint_enabled() {
                cmd.append_switch(Some(&CefString::from("disable-gpu-compositing")));
            }
            cmd.append_switch(Some(&CefString::from("disable-gpu-shader-disk-cache")));
            // Chrome's WebUSB detector opens every USB 2.1+ device at startup
            // to read its landing page, for a notification a webview never
            // shows. Pages can still ask for USB through `navigator.usb`.
            disable_features(cmd, &["WebUsbDeviceDetection"]);
            // Chromium's own services call Google on their own: the component
            // updater, Safe Browsing lists, network time, domain reliability
            // reports, translate, preconnects to the search engine, AI Mode
            // eligibility. A webview makes only its pages' requests.
            for switch in QUIET_SWITCHES {
                cmd.append_switch(Some(&CefString::from(*switch)));
            }
            disable_features(cmd, QUIET_FEATURES);
            cmd.append_switch_with_value(
                Some(&CefString::from("gaia-url")),
                Some(&CefString::from(UNREACHABLE_GAIA_URL)),
            );
            cmd.append_switch(Some(&CefString::from("enable-accelerated-2d-canvas")));
            cmd.append_switch_with_value(
                Some(&CefString::from("enable-features")),
                Some(&CefString::from(
                    "CanvasOopRasterization,UserAgentClientHints,GreaseUACH",
                )),
            );
        }
    }
}

/// Switches that stop the browser process's background requests.
const QUIET_SWITCHES: &[&str] = &[
    "disable-background-networking",
    "disable-component-update",
    "disable-domain-reliability",
    "disable-sync",
    "disable-client-side-phishing-detection",
    "safebrowsing-disable-auto-update",
    "metrics-recording-only",
    "no-pings",
];

/// Where Chromium's Google account service sends its requests. At startup it
/// asks `accounts.google.com/ListAccounts` which Google accounts are signed in,
/// and CEF 145 has no switch or pref that stops it (CEF 157 skips it when
/// sign-in is off, chromiumembedded/cef#4276). Port 9 is on Chromium's
/// restricted list, so the request fails before a socket opens. Pages that
/// open `accounts.google.com` themselves are not affected.
const UNREACHABLE_GAIA_URL: &str = "https://127.0.0.1:9/";

/// Features whose requests `QUIET_SWITCHES` leave on.
const QUIET_FEATURES: &[&str] = &[
    "Translate",
    "OptimizationHints",
    "OptimizationHintsFetching",
    "OptimizationGuideModelDownloading",
    "MediaRouter",
    "DialMediaRouteProvider",
    "CertificateTransparencyComponentUpdater",
    "AutofillServerCommunication",
    "NetworkTimeServiceQuerying",
    "PreconnectToSearch",
    "AimEnabled",
    "AimServerEligibilityEnabled",
    "AimServerRequestOnStartupEnabled",
];

/// Adds `features` to Chromium's `disable-features` switch. Merged rather than
/// replaced: CEF has already put its own entries there, and clobbering them
/// would turn back on features it deliberately turned off.
fn disable_features(cmd: &mut CommandLine, features: &[&str]) {
    let name = CefString::from("disable-features");
    let current = CefString::from(&cmd.switch_value(Some(&name))).to_string();
    let merged = merge_feature_list(&current, features);
    cmd.append_switch_with_value(Some(&name), Some(&CefString::from(merged.as_str())));
}

/// `current`, a comma-separated feature list, with `features` appended once.
fn merge_feature_list(current: &str, features: &[&str]) -> String {
    let mut list: Vec<&str> = current.split(',').filter(|f| !f.is_empty()).collect();
    for feature in features {
        if !list.contains(feature) {
            list.push(feature);
        }
    }
    list.join(",")
}

// -- CEF handler implementations via wrap macros --

wrap_render_handler! {
    struct OsrRenderHandler {
        shared: Rc<RefCell<SharedState>>,
    }

    impl RenderHandler {
        fn view_rect(&self, _browser: Option<&mut Browser>, rect: Option<&mut Rect>) {
            if let Some(rect) = rect {
                let shared = self.shared.borrow();
                rect.x = 0;
                rect.y = 0;
                rect.width = shared.size.width as c_int;
                rect.height = shared.size.height as c_int;
            }
        }

        fn screen_info(
            &self,
            _browser: Option<&mut Browser>,
            screen_info: Option<&mut ScreenInfo>,
        ) -> c_int {
            if let Some(info) = screen_info {
                let shared = self.shared.borrow();
                info.device_scale_factor = shared.scale_factor;
                return 1;
            }
            0
        }

        // Track where a native popup (a `<select>` list, autofill menu) sits,
        // and whether it is up. CEF paints those in a *separate* `PET_POPUP`
        // pass with its own small buffer, so `on_paint` needs both to composite
        // rather than treat it as a new page.
        fn on_popup_show(&self, _browser: Option<&mut Browser>, show: c_int) {
            if show == 0 {
                self.shared.borrow_mut().popup_rect = None;
            }
        }

        fn on_popup_size(&self, _browser: Option<&mut Browser>, rect: Option<&Rect>) {
            if let Some(r) = rect {
                let clamp = |v: c_int| u32::try_from(v.max(0)).unwrap_or(0);
                self.shared.borrow_mut().popup_rect =
                    Some((clamp(r.x), clamp(r.y), clamp(r.width), clamp(r.height)));
            }
        }

        fn on_paint(
            &self,
            _browser: Option<&mut Browser>,
            type_: PaintElementType,
            dirty_rects: Option<&[Rect]>,
            buffer: *const u8,
            width: c_int,
            height: c_int,
        ) {
            // A popup pass carries only the dropdown's own pixels, at its own
            // size. Blitting it over the page keeps both; treating it as the
            // page (what happened before) replaced the whole texture with the
            // dropdown, so opening a `<select>` made the page vanish.
            if type_ == PaintElementType::POPUP {
                self.blit_popup(buffer, width, height);
                return;
            }

            if accelerated_paint_enabled() {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    log::warn!(
                        "iced_webview: GPU frame delivery was enabled, but the browser \
                         is still painting through the CPU"
                    );
                }
            }

            // CEF owns this buffer. A null pointer or a non-positive size
            // would turn the slice below into a read of arbitrary memory —
            // negative dimensions sign-extend into enormous lengths.
            if buffer.is_null() || width <= 0 || height <= 0 {
                return;
            }
            let w = width as u32;
            let h = height as u32;
            let stride = (w as usize) * 4;
            let total = stride * h as usize;
            let src = unsafe { std::slice::from_raw_parts(buffer, total) };

            let mut shared = self.shared.borrow_mut();

            // Resize persistent buffer when dimensions change.
            if shared.persistent_size != (w, h) {
                shared.persistent_buffer = Arc::new(src.to_vec());
                shared.persistent_size = (w, h);
            } else if let Some(rects) = dirty_rects {
                // Copy only dirty regions. `Arc::make_mut` gives us
                // exclusive write access — if the shader still holds a
                // reference to the previous frame, this triggers a CoW
                // copy; otherwise we mutate in-place with zero allocation.
                let dst = Arc::make_mut(&mut shared.persistent_buffer);
                for rect in rects {
                    let rx = (rect.x as usize).min(w as usize);
                    let ry = (rect.y as usize).min(h as usize);
                    let rw = (rect.width as usize).min(w as usize - rx);
                    let rh = (rect.height as usize).min(h as usize - ry);
                    for row in 0..rh {
                        let y = ry + row;
                        let offset = y * stride + rx * 4;
                        let len = rw * 4;
                        dst[offset..offset + len].copy_from_slice(&src[offset..offset + len]);
                    }
                }
            } else {
                // No dirty rects — full copy fallback.
                Arc::make_mut(&mut shared.persistent_buffer).copy_from_slice(src);
            }

            // The buffer keeps up with the new page, copy-on-write, while the
            // frame on show stays the old page's until the new one is ready.
            if shared.holding_frames() {
                return;
            }
            shared.hold = None;
            shared.frame_buffer = Some((Arc::clone(&shared.persistent_buffer), w, h));
            shared.clock.painted();
        }

        fn on_accelerated_paint(
            &self,
            _browser: Option<&mut Browser>,
            type_: PaintElementType,
            _dirty_rects: Option<&[Rect]>,
            info: Option<&AcceleratedPaintInfo>,
        ) {
            let Some(info) = info else { return };

            static ANNOUNCED: AtomicBool = AtomicBool::new(false);
            if !ANNOUNCED.swap(true, Ordering::Relaxed) {
                log::info!(
                    "iced_webview: browser frames are being delivered on the GPU \
                     ({} plane(s), modifier {:#x})",
                    info.plane_count,
                    info.modifier
                );
            }

            // A popup pass is a separate little surface for a `<select>` list
            // or autofill menu. Compositing it would mean a second import and
            // a partial blit; until that is worth doing, let the page keep
            // showing underneath rather than replacing it with the dropdown.
            if type_ == PaintElementType::POPUP {
                return;
            }

            if info.plane_count < 1 {
                return;
            }
            let plane = &info.planes[0];

            // Three rects, and the difference matters:
            //   coded_size   — the whole buffer
            //   visible_rect — the part holding image data
            //   content_rect — the part holding the *page*, the rest of the
            //                  frame having been letterboxed
            // While the capture resolution catches up with a resize the
            // content is letterboxed inside the frame, so taking `visible_rect`
            // from the origin copies the bars: black gaps along the top and
            // left. Keep the content and nothing else.
            let coded = &info.extra.coded_size;
            let content = &info.extra.content_rect;
            let width = content.width.max(0) as u32;
            let height = content.height.max(0) as u32;

            let frame = DmabufFrame {
                fd: plane.fd,
                stride: plane.stride,
                offset: plane.offset as u32,
                src_x: content.x.max(0) as u32,
                src_y: content.y.max(0) as u32,
                modifier: info.modifier,
                buffer_width: coded.width.max(0) as u32,
                buffer_height: coded.height.max(0) as u32,
                width,
                height,
                // CEF reports the browser's own format; the renderer decides
                // what our copy is sampled as.
                format: if info.format == ColorType::RGBA_8888 {
                    iced::wgpu::TextureFormat::Rgba8Unorm
                } else {
                    iced::wgpu::TextureFormat::Bgra8Unorm
                },
            };

            // A recalled frame standing in for the size CEF owes is the right
            // picture. The first capture after a resize usually still carries
            // the old size, letterboxed — accepting it would swap the page for
            // a thumbnail of itself until the frame that is owed arrives.
            {
                let shared = self.shared.borrow();
                if shared.standing_in && shared.expected_pixels != Some((width, height)) {
                    return;
                }
                // The page on show is held: this frame would replace it.
                if shared.holding_frames() {
                    return;
                }
            }

            // Take the surface out from under the borrow: importing blocks on
            // the GPU, and holding the `RefCell` across that would deadlock
            // any handler that runs in the meantime.
            let surface = {
                let shared = self.shared.borrow();
                Arc::clone(&shared.accelerated)
            };

            if surface.accept_frame(&frame) {
                let mut shared = self.shared.borrow_mut();
                shared.accelerated_size = (width, height);
                shared.hold = None;
                shared.clock.painted();
            }
        }
    }
}

wrap_display_handler! {
    struct OsrDisplayHandler {
        shared: Rc<RefCell<SharedState>>,
    }

    impl DisplayHandler {
        fn on_address_change(
            &self,
            _browser: Option<&mut Browser>,
            _frame: Option<&mut Frame>,
            url: Option<&CefString>,
        ) {
            if let Some(url) = url {
                let mut shared = self.shared.borrow_mut();
                shared.url = Some(url.to_string());
                shared.url_changes.push(url.to_string());
                shared.clock.tell();
            }
        }

        fn on_title_change(
            &self,
            _browser: Option<&mut Browser>,
            title: Option<&CefString>,
        ) {
            if let Some(title) = title {
                let mut shared = self.shared.borrow_mut();
                shared.title = Some(title.to_string());
                shared.clock.tell();
            }
        }

        // Capture page `console.log`/`warn`/`error` output into the shared
        // queue. The webview layer drains it each tick and hands each message
        // to the consumer's `on_console_message` callback.
        fn on_console_message(
            &self,
            _browser: Option<&mut Browser>,
            level: LogSeverity,
            message: Option<&CefString>,
            source: Option<&CefString>,
            line: c_int,
        ) -> c_int {
            let message = message.map(|m| m.to_string()).unwrap_or_default();
            if Hold::is_ready_signal(&message) {
                let mut shared = self.shared.borrow_mut();
                if let Some(hold) = shared.hold.as_mut().filter(|h| h.is_signalled_by(&message)) {
                    hold.ready_at = Some(std::time::Instant::now());
                }
                shared.clock.tell();
                return 1; // the host's console never sees it
            }
            let mut shared = self.shared.borrow_mut();
            shared.clock.tell();
            shared.console_messages.push(ConsoleMessage {
                level: level.get_raw() as i32,
                message,
                source: source.map(|s| s.to_string()).unwrap_or_default(),
                line: line as i32,
            });
            0 // allow default handling
        }

        fn on_cursor_change(
            &self,
            _browser: Option<&mut Browser>,
            _cursor: std::os::raw::c_ulong,
            type_: CursorType,
            _custom_cursor_info: Option<&CursorInfo>,
        ) -> c_int {
            let mut shared = self.shared.borrow_mut();
            shared.cursor_type = type_;
            shared.clock.tell();
            0
        }
    }
}

wrap_life_span_handler! {
    struct OsrLifeSpanHandler {
        shared: Rc<RefCell<SharedState>>,
    }

    impl LifeSpanHandler {
        fn on_after_created(&self, _browser: Option<&mut Browser>) {}
        fn on_before_close(&self, _browser: Option<&mut Browser>) {}
        fn on_before_popup(
            &self,
            browser: Option<&mut Browser>,
            _frame: Option<&mut Frame>,
            _popup_id: c_int,
            target_url: Option<&CefString>,
            _target_frame_name: Option<&CefString>,
            _target_disposition: WindowOpenDisposition,
            _user_gesture: c_int,
            _popup_features: Option<&PopupFeatures>,
            _window_info: Option<&mut WindowInfo>,
            _client: Option<&mut Option<Client>>,
            _settings: Option<&mut BrowserSettings>,
            _extra_info: Option<&mut Option<DictionaryValue>>,
            _no_javascript_access: Option<&mut c_int>,
        ) -> c_int {
            let Some(url) = target_url else {
                return 1; // nothing to open
            };

            // Single-document viewers opt out of navigating at all: hand the
            // URL to the host so it can open it externally.
            if self.shared.borrow().block_navigation {
                self.shared.borrow_mut().ask_for(url.to_string());
                return 1;
            }

            // Otherwise load the target here rather than dropping it: a
            // cancelled popup with no follow-up makes every `window.open` /
            // `target="_blank"` control a dead button. Opener semantics
            // (`window.close()`, `postMessage`) are not preserved.
            //
            // Deliberately not also setting `popup_url` — that is the host's
            // "open this elsewhere" channel, and doing both loads the page
            // twice.
            match browser.and_then(|b| b.main_frame()) {
                Some(frame) => {
                    log::debug!(
                        "iced_webview: popup navigated in place: {}",
                        without_query(&url.to_string())
                    );
                    frame.load_url(Some(url));
                }
                // No frame to navigate — fall back to handing it to the host
                // rather than silently dropping it.
                None => self.shared.borrow_mut().ask_for(url.to_string()),
            }
            1 // the popup itself is cancelled; we handled the URL
        }
    }
}

wrap_load_handler! {
    struct OsrLoadHandler {
        shared: Rc<RefCell<SharedState>>,
    }

    impl LoadHandler {
        fn on_loading_state_change(
            &self,
            _browser: Option<&mut Browser>,
            is_loading: c_int,
            _can_go_back: c_int,
            _can_go_forward: c_int,
        ) {
            if is_loading == 0 {
                let mut shared = self.shared.borrow_mut();
                shared.page_loaded = true;
                shared.clock.tell();
            } else {
                // A new page: the frame kept for `recall` shows the old one.
                let mut shared = self.shared.borrow_mut();
                shared.accelerated.forget_previous();
                shared.standing_in = false;
            }
        }

        // The held-for page has committed: have it say when its content is up.
        fn on_load_start(
            &self,
            _browser: Option<&mut Browser>,
            frame: Option<&mut Frame>,
            _transition_type: TransitionType,
        ) {
            let Some(frame) = frame.filter(|f| f.is_main() != 0) else {
                return;
            };
            let script = {
                let shared = self.shared.borrow();
                let Some(hold) = shared.hold.as_ref() else {
                    return;
                };
                if !held_page_is(hold, frame) {
                    return;
                }
                hold.ready_script()
            };
            frame.execute_java_script(Some(&CefString::from(script.as_str())), None, 0);
        }

        // Off-screen rendering has no window manager handing focus back, so
        // without this a page reached by redirect drops keystrokes until the
        // user clicks inside it.
        fn on_load_end(
            &self,
            browser: Option<&mut Browser>,
            _frame: Option<&mut Frame>,
            _http_status_code: c_int,
        ) {
            if let Some(host) = browser.and_then(|b| b.host()) {
                host.set_focus(1);
            }
        }

        // Render the error inline; otherwise a failed load is a blank
        // rectangle with nothing to retry.
        fn on_load_error(
            &self,
            _browser: Option<&mut Browser>,
            frame: Option<&mut Frame>,
            error_code: Errorcode,
            error_text: Option<&CefString>,
            failed_url: Option<&CefString>,
        ) {
            // ERR_ABORTED is not a failure: it is what a navigation reports
            // when a newer one superseded it — the page asked for twice in a
            // row, the second with its images in. Chromium shows nothing for
            // it, and neither may we. Loading an error page here NAVIGATES,
            // which aborts the load that superseded ours, which lands back in
            // this handler for that one — and again for each error page after
            // it, every ~30ms and each embedding the last failed URL, while
            // the view goes on showing whatever committed before the loop.
            if error_code == Errorcode::ABORTED {
                return;
            }

            let text = error_text.map(ToString::to_string).unwrap_or_default();
            let url = failed_url.map(ToString::to_string).unwrap_or_default();
            // The held-for page will not come: show what the browser paints.
            {
                let mut shared = self.shared.borrow_mut();
                if shared.hold.as_ref().is_some_and(|hold| hold.url == url) {
                    shared.hold = None;
                }
                shared.clock.tell();
            }
            log::warn!(
                "iced_webview: load failed ({error_code:?}) for {}: {text}",
                without_query(&url).chars().take(160).collect::<String>()
            );

            // Never cover a failed error page with another: that is a loop by
            // another route, with the page doubling in size each turn.
            if url.starts_with(ERROR_PAGE_PREFIX) {
                return;
            }

            let Some(frame) = frame else { return };
            // A redirect that cannot load, such as an OAuth flow's to
            // `localhost`, never commits, so no address change reports it;
            // the error page below replaces it first. The host may be waiting
            // for exactly that address.
            if frame.is_main() != 0 && !url.is_empty() {
                let mut shared = self.shared.borrow_mut();
                shared.url_changes.push(url.clone());
                shared.clock.tell();
            }
            // A failure the host expects, such as a sign-in's redirect to
            // `localhost`: it takes the view down on seeing the address, and an
            // error page would only flash in between.
            let quiet = self.shared.borrow().quiet_failures.clone();
            if quiet.is_some_and(|quiet| quiet(&url)) {
                return;
            }
            let body = format!(
                "{ERROR_PAGE_HEAD}\
                 <h2>Failed to load</h2><p>{}</p><p style=\"color:#666\">{}</p></body></html>",
                html_escape(&url.chars().take(512).collect::<String>()),
                html_escape(&text),
            );
            let data_url = format!(
                "data:text/html;charset=utf-8,{}",
                urlencoding::encode(&body)
            );
            frame.load_url(Some(&CefString::from(data_url.as_str())));
        }
    }
}

/// Whether `frame` holds the page `hold` waits for, rather than one it
/// replaced whose load is reported late.
fn held_page_is(hold: &Hold, frame: &Frame) -> bool {
    let url = CefString::from(&frame.url()).to_string();
    let same = url == hold.url;
    if !same {
        log::debug!(
            "iced_webview: a load of {}… ({}B) while holding for {}… ({}B)",
            url.chars().take(48).collect::<String>(),
            url.len(),
            hold.url.chars().take(48).collect::<String>(),
            hold.url.len()
        );
    }
    same
}

/// The start of the inline error page `on_load_error` renders.
const ERROR_PAGE_HEAD: &str = "<html><body style=\"font-family:sans-serif;padding:2rem\">";

/// How the error page's own URL begins once it is a `data:` URL, so a failure
/// of the error page itself is recognised rather than answered with another.
const ERROR_PAGE_PREFIX: &str =
    "data:text/html;charset=utf-8,%3Chtml%3E%3Cbody%20style%3D%22font-family%3Asans-serif";

/// Minimal HTML escaping for text interpolated into the error page.
fn html_escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

wrap_request_handler! {
    struct OsrRequestHandler {
        shared: Rc<RefCell<SharedState>>,
        // `User-Agent` to send, or `None` for the engine default.
        //
        // Snapshotted on the UI thread at view creation, and deliberately NOT
        // stored in `SharedState`: the only consumer is
        // `OsrResourceRequestHandler`, whose callbacks CEF makes on the
        // browser-process IO thread. `SharedState` lives behind an
        // `Rc<RefCell<_>>` owned by the UI/pump thread, so reading it from
        // there raced `Engine::update`'s `borrow_mut`. An `Arc<str>` is
        // `Send + Sync` and costs one atomic bump per request to hand across.
        //
        // Snapshot-at-creation is exactly the previous semantics:
        // `Engine::set_user_agent` never propagated to live views either.
        user_agent: Option<Arc<str>>,
    }

    impl RequestHandler {
        // Optionally prevent the view from navigating away from its loaded
        // document. This is opt-in per view (see `Engine::set_block_navigation`)
        // and is meant for single-document viewers such as an email renderer:
        // the page is loaded as a `data:` URL, and any other top-level
        // navigation (a clicked link) is cancelled here and routed to the host
        // via `popup_url`, which the consumer typically opens in the external
        // browser — matching how `on_before_popup` handles `target="_blank"`.
        //
        // When the flag is unset (the default) this is a no-op and the view
        // navigates like a normal browser, so other consumers are unaffected.
        fn resource_request_handler(
            &self,
            _browser: Option<&mut Browser>,
            _frame: Option<&mut Frame>,
            _request: Option<&mut Request>,
            _is_navigation: c_int,
            _is_download: c_int,
            _request_initiator: Option<&CefString>,
            _disable_default_handling: Option<&mut c_int>,
        ) -> Option<ResourceRequestHandler> {
            // CEF calls this on the browser-process IO thread, so it must not
            // touch `self.shared` — cloning the `Rc` here was a non-atomic
            // refcount bump racing the UI thread. `Option<Arc<str>>` is the
            // whole payload the resource handler needs.
            Some(OsrResourceRequestHandler::new(self.user_agent.clone()))
        }

        fn on_before_browse(
            &self,
            _browser: Option<&mut Browser>,
            frame: Option<&mut Frame>,
            request: Option<&mut Request>,
            _user_gesture: c_int,
            _is_redirect: c_int,
        ) -> c_int {
            if !self.shared.borrow().block_navigation {
                return 0; // navigation allowed (default browser behavior)
            }

            // Only constrain the main frame. Sub-frames (e.g. an iframe
            // embedded in the document) are allowed to load their own content.
            let is_main = frame.map(|f| f.is_main() != 0).unwrap_or(true);
            if !is_main {
                return 0; // allow sub-frame navigation
            }

            let Some(request) = request else {
                return 0;
            };
            let url = CefString::from(&request.url()).to_string();

            // The document itself is a `data:` URL — allow it (and in-page
            // anchor jumps, which keep the same `data:` prefix). `about:blank`
            // is the browser's initial placeholder document.
            if url.is_empty() || url.starts_with("data:") || url == "about:blank" {
                return 0; // allow
            }
            // Or the URL the host loaded itself, such as a page written to a
            // file because it is too long for a `data:` URL, and its anchors.
            if self.shared.borrow().host_document.as_deref() == Some(without_fragment(&url)) {
                return 0; // allow
            }

            // A real navigation (link click). Cancel it and hand the URL to
            // the host to open externally.
            self.shared.borrow_mut().ask_for(url);
            1 // non-zero cancels the navigation
        }
    }
}

wrap_resource_request_handler! {
    struct OsrResourceRequestHandler {
        // Owned snapshot — see `OsrRequestHandler::user_agent`. Every method
        // on this handler runs on the IO thread, so it must hold no `Rc` and
        // no reference into `SharedState`.
        user_agent: Option<Arc<str>>,
    }

    impl ResourceRequestHandler {
        // Set the User-Agent as a genuine request header, on every request.
        //
        // DevTools `Emulation.setUserAgentOverride` also works, but drives
        // Chromium's *emulation* path: it leaves `navigator.userAgentData` /
        // Sec-CH-UA reporting the real browser while the UA string claims
        // otherwise, and it needs the DevTools protocol attached.
        fn on_before_resource_load(
            &self,
            _browser: Option<&mut Browser>,
            _frame: Option<&mut Frame>,
            request: Option<&mut Request>,
            _callback: Option<&mut Callback>,
        ) -> ReturnValue {
            if let (Some(request), Some(ua)) = (request, self.user_agent.as_deref()) {
                let name = CefString::from("User-Agent");
                let value = CefString::from(ua);
                // `overwrite = 1`: replace Chromium's own header rather than
                // appending a second one.
                request.set_header_by_name(Some(&name), Some(&value), 1);
            }
            ReturnValue::CONTINUE
        }
    }
}

use super::cef_dialog::OsrDialogHandler;

wrap_client! {
    struct OsrClient {
        render_handler: RenderHandler,
        display_handler: DisplayHandler,
        life_span_handler: LifeSpanHandler,
        load_handler: LoadHandler,
        request_handler: RequestHandler,
        dialog_handler: DialogHandler,
        shared: Rc<RefCell<SharedState>>,
    }

    impl Client {
        // Receives what the render process sends back: eval results and the
        // focused-node signal.
        fn on_process_message_received(
            &self,
            _browser: Option<&mut Browser>,
            _frame: Option<&mut Frame>,
            _source_process: ProcessId,
            message: Option<&mut ProcessMessage>,
        ) -> c_int {
            let Some(message) = message else { return 0 };
            let name = CefString::from(&message.name()).to_string();
            let Some(args) = message.argument_list() else { return 0 };

            match name.as_str() {
                ipc::EVAL_RESULT => {
                    let id = u32::try_from(args.int(0)).unwrap_or(0);
                    let ok = args.bool(1) != 0;
                    let value = CefString::from(&args.string(2)).to_string();
                    let mut shared = self.shared.borrow_mut();
                    shared.eval_results.push(EvalResult { id, value, ok });
                    shared.clock.tell();
                    1
                }
                ipc::FOCUS => {
                    let mut shared = self.shared.borrow_mut();
                    shared.editable_focus = args.bool(0) != 0;
                    shared.clock.tell();
                    1
                }
                _ => 0,
            }
        }

        fn render_handler(&self) -> Option<RenderHandler> {
            Some(self.render_handler.clone())
        }

        fn display_handler(&self) -> Option<DisplayHandler> {
            Some(self.display_handler.clone())
        }

        fn life_span_handler(&self) -> Option<LifeSpanHandler> {
            Some(self.life_span_handler.clone())
        }

        fn load_handler(&self) -> Option<LoadHandler> {
            Some(self.load_handler.clone())
        }

        fn request_handler(&self) -> Option<RequestHandler> {
            Some(self.request_handler.clone())
        }

        fn dialog_handler(&self) -> Option<DialogHandler> {
            Some(self.dialog_handler.clone())
        }
    }
}

struct CefView {
    id: ViewId,
    browser: Browser,
    shared: Rc<RefCell<SharedState>>,
    url: String,
    title: String,
    cursor: Interaction,
    last_frame: ImageInfo,
    needs_render: bool,
    size: Size<u32>,
    /// Last click position + timestamp for multi-click detection.
    last_click: Option<(Point, std::time::Instant)>,
    click_count: c_int,
    /// CEF event-flag bitmask for currently held mouse buttons.
    pressed_buttons: u32,
    /// Whether `last_frame` is still the page from before a held navigation.
    showing_previous: bool,
}

/// Minimal state kept for a suspended view so it can be resumed later
/// without tearing down the entire CEF engine.
struct ParkedView {
    id: ViewId,
    last_frame: ImageInfo,
}

/// Full browser engine backed by [CEF/Chromium](https://github.com/tauri-apps/cef-rs)
/// (HTML5, CSS3, JS).
///
/// CEF handles its own networking, scrolling, and JavaScript execution.
/// Rendering is off-screen (windowless), producing BGRA pixel buffers that
/// are uploaded to a persistent GPU texture via iced's shader widget.
///
/// ## Subprocess requirement
///
/// CEF uses multi-process mode — helper sub-processes (renderer, GPU,
/// utility) are spawned from the same binary. Call [`cef_subprocess_check`]
/// at the very top of `main()` — if it returns `true`, the process is a
/// CEF subprocess and should exit immediately.
///
/// On non-FHS systems (Guix, Nix), run inside an FHS-emulated container
/// so subprocesses can discover `.pak` resources, `icudtl.dat`, and shared
/// libraries at standard paths.
///
/// ```rust,ignore
/// fn main() -> iced::Result {
///     if iced_webview::cef_subprocess_check() {
///         return Ok(());
///     }
///     // ... iced application setup ...
/// }
/// ```
/// Global flag: CEF has been successfully initialized in this process.
/// CEF does not support being initialized more than once per process,
/// nor re-initialization after `shutdown()`. This flag ensures we call
/// `initialize()` exactly once and never call `shutdown()`.
static CEF_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Stores the initialization error from the first (and only) attempt.
static CEF_INIT_ERROR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

/// Run CEF global initialization exactly once. Returns `(success, error)`.
/// Locale requested before CEF starts, read once by [`ensure_cef_initialized`].
///
/// `Accept-Language` and the UI locale live on `CefSettings` and are fixed at
/// `initialize()`, so this is process-wide rather than per view. Init is
/// deferred to the first view so a host can learn the user's language first.
static PENDING_LOCALE: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn ensure_cef_initialized() -> (bool, Option<&'static str>) {
    let error = CEF_INIT_ERROR.get_or_init(|| {
        let _ = api_hash(cef::sys::CEF_API_VERSION_LAST, 0);
        let args = Args::new();

        let cache_dir = std::env::var("XDG_CACHE_HOME").unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
            format!("{home}/.cache")
        });
        // Per application, not per crate. Chromium treats a profile directory
        // as belonging to one running instance, so when several apps embedding
        // this crate shared one directory the second to start would report
        // "Something went wrong when opening your profile" and then fight the
        // first over every database in it.
        let app = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "default".to_string());
        // And per running instance: a second one on a held profile would hand
        // its launch to the first, which opens it as a Chrome window.
        let root = std::path::PathBuf::from(format!("{cache_dir}/iced_webview_cef/{app}"));
        let Some(profile) = super::cef_profile::claim_free(&root) else {
            let msg = format!("every CEF profile next to {} is in use", root.display());
            log::error!("iced_webview: {msg}");
            return Some(msg);
        };
        let cef_cache = profile.to_string_lossy().into_owned();

        let cef_dir = match cef::sys::get_cef_dir() {
            Some(dir) => dir,
            None => {
                log::error!(
                    "iced_webview: CEF distribution directory not found. \
                     Webview will be unavailable."
                );
                return Some("CEF distribution directory not found".to_string());
            }
        };
        let cef_dir_str = cef_dir.to_string_lossy();

        let locales_dir = cef_dir.join("locales");
        let locales_str = locales_dir.to_string_lossy();

        let requested_locale = PENDING_LOCALE
            .lock()
            .ok()
            .and_then(|l| l.clone())
            .unwrap_or_default();
        let accept_language = if requested_locale.is_empty() {
            String::new()
        } else {
            format!("{requested_locale},en")
        };

        let settings = Settings {
            locale: CefString::from(requested_locale.as_str()),
            accept_language_list: CefString::from(accept_language.as_str()),
            windowless_rendering_enabled: 1,
            external_message_pump: 1,
            no_sandbox: 1,
            root_cache_path: CefString::from(cef_cache.as_str()),
            framework_dir_path: CefString::from(cef_dir_str.as_ref()),
            resources_dir_path: CefString::from(cef_dir_str.as_ref()),
            locales_dir_path: CefString::from(locales_str.as_ref()),
            ..Default::default()
        };

        let mut app = OsrApp::new();

        // CEF's initialize() replaces the process's SIGINT and SIGTERM
        // handlers. Keep the ones the app had, so an app that saves its work
        // on SIGTERM still does once a webview exists.
        let kept = [libc::SIGINT, libc::SIGTERM].map(|signal| {
            let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
            let read = unsafe { libc::sigaction(signal, std::ptr::null(), &mut action) };
            (signal, (read == 0).then_some(action))
        });

        let result = initialize(
            Some(args.as_main_args()),
            Some(&settings),
            Some(&mut app),
            std::ptr::null_mut(),
        );

        if result != 1 {
            let msg = format!(
                "CEF initialize() returned {result} (expected 1). \
                 cef_dir={cef_dir_str}, cache={cef_cache}"
            );
            log::error!("iced_webview: {msg}");
            return Some(msg);
        }

        // CEF's handlers swallow SIGINT. Put back what was there before, the
        // default unless the app set its own, so one Ctrl+C still ends it.
        for (signal, action) in kept {
            match action {
                Some(action) => unsafe {
                    libc::sigaction(signal, &action, std::ptr::null_mut());
                },
                None => unsafe {
                    libc::signal(signal, libc::SIG_DFL);
                },
            }
        }

        CEF_INITIALIZED.store(true, Ordering::Release);
        log::info!("iced_webview: CEF initialized successfully");
        None // no error
    });

    let ok = CEF_INITIALIZED.load(Ordering::Acquire);
    (ok, error.as_deref())
}

pub struct Cef {
    views: Vec<CefView>,
    parked_views: Vec<ParkedView>,
    scale_factor: f32,
    initialized: bool,
    init_error: Option<String>,
    /// Default background color for new browser views (ARGB u32, CEF format).
    /// If `None`, CEF uses its default (opaque white with alpha=0 → black on
    /// windowless). Set via `Engine::set_background_color`.
    background_color: Option<u32>,
    /// When `true`, new views block top-level navigation away from their
    /// loaded document (see `set_block_navigation`). Off by default.
    block_navigation: bool,
    /// When `true`, views keep their page on screen while the next one the
    /// host asks for loads (see `set_hold_on_navigation`). Off by default.
    hold_on_navigation: bool,
    /// `User-Agent` to present, or `None` for the CEF default.
    /// Applied per view (see `Engine::set_user_agent`).
    user_agent: Option<String>,
    /// Failed loads new views draw no error page for.
    quiet_failures: Option<crate::engines::QuietFailures>,
    /// Whether new views start with a profile of their own, kept in memory.
    private: bool,
    /// BCP-47 language for `Accept-Language`, or `None` for the CEF default.
    /// Process-wide, so it must be set before the first view is created.
    locale: Option<String>,
    /// When the host is to call `update()`; see [`crate::clock`].
    clock: PageClock,
    /// Whether the views were told to paint once a second.
    paints_slowly: bool,
}

impl Default for Cef {
    fn default() -> Self {
        // NB: do NOT initialize CEF here. The engine struct may be constructed on
        // a different thread (iced's `boot()` on the main thread) than the one
        // that pumps CEF (`update()` on the render worker thread under
        // `off-thread-render`). Init is deferred to first use via
        // `ensure_initialized()` so it lands on the pump thread.
        Self {
            views: Vec::new(),
            parked_views: Vec::new(),
            scale_factor: 1.0,
            initialized: false,
            init_error: None,
            background_color: None,
            block_navigation: false,
            hold_on_navigation: false,
            user_agent: None,
            quiet_failures: None,
            private: false,
            locale: None,
            clock: PageClock::default(),
            paints_slowly: false,
        }
    }
}

/// Ensure the CEF distribution directory is on `LD_LIBRARY_PATH` so that
/// subprocesses (GPU, renderer, utility) can find `libEGL.so`,
/// `libGLESv2.so`, and other CEF shared libraries at runtime.
fn ensure_cef_lib_path() {
    if let Some(cef_dir) = cef::sys::get_cef_dir() {
        let cef_dir_str = cef_dir.to_string_lossy().to_string();
        let ld_path = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        if !ld_path.contains(&cef_dir_str) {
            let new_path = if ld_path.is_empty() {
                cef_dir_str
            } else {
                format!("{cef_dir_str}:{ld_path}")
            };
            unsafe { std::env::set_var("LD_LIBRARY_PATH", new_path) };
        }
    }
}

/// Check if the current process is a CEF subprocess.
///
/// Must be called at the very top of `main()`. Returns `true` if this
/// process is a CEF helper (renderer, GPU, utility) — in that case,
/// exit immediately without starting the iced application.
///
/// In the host process it also starts the GPU probe on a thread of its own,
/// so set any environment the process needs before calling this.
pub fn cef_subprocess_check() -> bool {
    ensure_cef_lib_path();
    let _ = api_hash(cef::sys::CEF_API_VERSION_LAST, 0);
    let args = Args::new();

    let cmd_line = args.as_cmd_line();
    let is_browser = if let Some(cmd) = &cmd_line {
        let switch = CefString::from("type");
        cmd.has_switch(Some(&switch)) != 1
    } else {
        true
    };

    // Browser process — no subprocess work needed. Return immediately
    // without calling execute_process(), which would set up CEF global
    // state that interferes with the later initialize() call.
    if is_browser {
        start_gpu_survey();
        return false;
    }

    let mut app = OsrApp::new();
    let ret = execute_process(
        Some(args.as_main_args()),
        Some(&mut app),
        std::ptr::null_mut(),
    );

    ret >= 0
}

/// The most frames a page paints in a second.
const FRAME_RATE: c_int = 60;

/// One turn of the browser's message loop, on the thread that started it.
pub(crate) fn work() {
    if CEF_INITIALIZED.load(Ordering::Relaxed) {
        crate::clock::work_begins();
        do_message_loop_work();
    }
}

impl Cef {
    /// Lazily run CEF global initialization on the *current* thread — the one
    /// that pumps the message loop (`update`) and makes all browser calls.
    ///
    /// CEF requires `CefInitialize`, `CefDoMessageLoopWork` and every browser API
    /// call to happen on a single, consistent thread. With iced's
    /// `off-thread-render`, the engine struct is constructed during `boot()` on
    /// the main thread but `update()`/`new_view()` run on the render worker
    /// thread — so initializing in `Default` would bind CEF to the wrong thread.
    /// Deferring init to first use keeps it on the pump thread. Idempotent and
    /// cheap after the first call (the global init is `OnceLock`-guarded).
    fn ensure_initialized(&mut self) {
        if self.initialized || self.init_error.is_some() {
            return;
        }
        let (initialized, init_error) = ensure_cef_initialized();
        self.initialized = initialized;
        self.init_error = init_error.map(|s| s.to_string());
    }

    /// Has pages paint once a second while the window draws none of what they paint. Not
    /// hidden, which would stop a page that has yet to load.
    fn set_frame_rate(&mut self) {
        let slow = self.clock.is_out_of_sight();
        if std::mem::replace(&mut self.paints_slowly, slow) == slow {
            return;
        }
        for host in self.views.iter().filter_map(|view| view.browser.host()) {
            host.set_windowless_frame_rate(if slow { 1 } else { FRAME_RATE });
        }
    }

    fn find_view(&self, id: ViewId) -> Option<&CefView> {
        self.views.iter().find(|v| v.id == id)
    }

    fn find_view_mut(&mut self, id: ViewId) -> Option<&mut CefView> {
        self.views.iter_mut().find(|v| v.id == id)
    }

    /// Create a browser and its CefView, returning None if CEF isn't
    /// initialized or browser creation fails. Optionally reuses a previous
    /// frame so the view doesn't flash to blank on resume.
    fn create_browser_view(
        &self,
        id: ViewId,
        size: Size<u32>,
        last_frame: Option<ImageInfo>,
    ) -> Option<CefView> {
        if !self.initialized {
            return None;
        }

        let w = size.width.max(1);
        let h = size.height.max(1);
        let size = Size::new(w, h);

        let shared = Rc::new(RefCell::new(SharedState {
            frame_buffer: None,
            accelerated: Arc::new(AcceleratedSurface::new()),
            accelerated_size: (0, 0),
            accelerated_seen: 0,
            expected_pixels: None,
            expect_until: None,
            standing_in: false,
            persistent_buffer: Arc::new(Vec::new()),
            persistent_size: (0, 0),
            url: None,
            url_changes: Vec::new(),
            quiet_failures: self.quiet_failures.clone(),
            popup_url: None,
            title: None,
            cursor_type: CursorType::POINTER,
            size,
            scale_factor: self.scale_factor,
            page_loaded: false,
            console_messages: Vec::new(),
            block_navigation: self.block_navigation,
            host_document: None,
            popup_rect: None,
            eval_results: Vec::new(),
            editable_focus: false,
            hold_on_navigation: self.hold_on_navigation,
            hold: None,
            holds: 0,
            clock: self.clock.clone(),
        }));

        // The first update hands the renderer the view's surface.
        self.clock.tell();
        let render_handler = OsrRenderHandler::new(Rc::clone(&shared));
        let display_handler = OsrDisplayHandler::new(Rc::clone(&shared));
        let life_span_handler = OsrLifeSpanHandler::new(Rc::clone(&shared));
        let load_handler = OsrLoadHandler::new(Rc::clone(&shared));
        let request_handler = OsrRequestHandler::new(
            Rc::clone(&shared),
            self.user_agent.as_deref().map(Arc::from),
        );
        let dialog_handler = OsrDialogHandler::new();
        let mut client = OsrClient::new(
            render_handler,
            display_handler,
            life_span_handler,
            load_handler,
            request_handler,
            dialog_handler,
            Rc::clone(&shared),
        );

        // `shared_texture_enabled` is what switches CEF from `on_paint` to
        // `on_accelerated_paint`; the two are mutually exclusive.
        let window_info = WindowInfo {
            shared_texture_enabled: i32::from(accelerated_paint_enabled()),
            ..WindowInfo::default().set_as_windowless(0)
        };
        let background = self.background_color.unwrap_or(0xFFFFFFFF);
        let browser_settings = BrowserSettings {
            windowless_frame_rate: FRAME_RATE,
            background_color: background,
            ..Default::default()
        };

        // No cache path: a context of its own that lives in memory, so the
        // view starts with no cookies from earlier ones and leaves none.
        let mut context = self
            .private
            .then(|| request_context_create_context(Some(&RequestContextSettings::default()), None))
            .flatten();
        let initial_url = CefString::from("about:blank");
        let browser = browser_host_create_browser_sync(
            Some(&window_info),
            Some(&mut client),
            Some(&initial_url),
            Some(&browser_settings),
            None,
            context.as_mut(),
        )?;

        // Give the new browser host focus immediately. Off-screen rendering has
        // no window manager to do it, so without this the renderer discards
        // every key event until the user physically clicks inside the view —
        // i.e. a portal you are supposed to type an email into looks dead.
        if let Some(host) = browser.host() {
            host.set_focus(1);
            // Off-screen there is no window to become visible, so the view has
            // to be told. It matters beyond bookkeeping: CEF only builds the
            // capturer that delivers GPU frames when the view is shown
            // (`render_widget_host_view_osr.cc`, `Show()`).
            host.was_hidden(0);
        }

        Some(CefView {
            id,
            browser,
            shared,
            url: String::new(),
            title: String::new(),
            cursor: Interaction::Idle,
            last_frame: last_frame.unwrap_or_else(|| ImageInfo::filled(w, h, background)),
            needs_render: true,
            size,
            last_click: None,
            click_count: 0,
            pressed_buttons: 0,
            showing_previous: false,
        })
    }
}

fn cursor_type_to_interaction(cursor: CursorType) -> Interaction {
    match cursor {
        CursorType::POINTER => Interaction::Idle,
        CursorType::IBEAM => Interaction::Text,
        CursorType::CROSS => Interaction::Crosshair,
        CursorType::HAND => Interaction::Pointer,
        CursorType::GRAB => Interaction::Grab,
        CursorType::GRABBING => Interaction::Grabbing,
        CursorType::NOTALLOWED => Interaction::NotAllowed,
        CursorType::EASTWESTRESIZE
        | CursorType::EASTRESIZE
        | CursorType::WESTRESIZE
        | CursorType::COLUMNRESIZE => Interaction::ResizingHorizontally,
        CursorType::NORTHSOUTHRESIZE
        | CursorType::NORTHRESIZE
        | CursorType::SOUTHRESIZE
        | CursorType::ROWRESIZE => Interaction::ResizingVertically,
        CursorType::ZOOMIN => Interaction::ZoomIn,
        CursorType::ZOOMOUT => Interaction::ZoomOut,
        _ => Interaction::Idle,
    }
}

impl Engine for Cef {
    fn handles_urls(&self) -> bool {
        true
    }

    fn page_clock(&self) -> Option<&PageClock> {
        Some(&self.clock)
    }

    fn owes_frame(&self) -> bool {
        self.views
            .iter()
            .any(|view| view.shared.borrow().expected_pixels.is_some())
    }

    fn update(&mut self) {
        // First use pumps init onto the pump thread (see `ensure_initialized`).
        self.ensure_initialized();
        self.clock.update_begins();
        if !self.initialized {
            return;
        }

        work();

        let mut look_again = None;
        let mut handed = false;
        for view in &mut self.views {
            let mut shared = view.shared.borrow_mut();

            let mut needs_repaint = false;
            if accelerated_paint_enabled() {
                if view.last_frame.accelerated().is_none() {
                    // The surface has to reach the renderer before the first
                    // frame: the renderer is the only thing that knows which
                    // GPU device exists, and until it has told the surface,
                    // every frame the browser paints is dropped. Publishing an
                    // empty one (which draws nothing) breaks that circle.
                    view.last_frame =
                        ImageInfo::from_accelerated(Arc::clone(&shared.accelerated), 0, 0);
                } else if shared.accelerated.has_gpu() {
                    // Ask for a frame, but not from here: `invalidate` can
                    // paint synchronously, and the handler it calls wants this
                    // same `RefCell`.
                    needs_repaint = shared.wants_repaint();
                }
            } else {
                shared.size_painted();
            }

            // A held-for page that is ready shows on its next frame, asked for
            // if it does not come. One that never got ready shows whatever the
            // browser has painted by now.
            let now = std::time::Instant::now();
            if shared
                .hold
                .as_ref()
                .is_some_and(|hold| hold.wants_nudge(now))
            {
                needs_repaint = true;
            } else if shared
                .hold
                .as_ref()
                .is_some_and(|hold| hold.ready_at.is_none() && hold.lets_frames_through(now))
            {
                log::debug!("iced_webview: the next page never said it was ready");
                shared.hold = None;
                needs_repaint = true;
                let (w, h) = shared.persistent_size;
                if !accelerated_paint_enabled() && w > 0 && h > 0 {
                    shared.frame_buffer = Some((Arc::clone(&shared.persistent_buffer), w, h));
                }
            }

            // Ask before handing frames over: `invalidate` can paint at once,
            // and that frame belongs with this tick, not the next. The handler
            // it calls wants this same `RefCell`.
            if needs_repaint {
                drop(shared);
                if let Some(host) = view.browser.host() {
                    host.invalidate(PaintElementType::VIEW);
                }
                shared = view.shared.borrow_mut();
            }

            // On the accelerated path the frame is already a texture, so there
            // is nothing to hand over but the surface itself — republished
            // only when the browser has actually painted since last time.
            let delivered = shared.accelerated.frame_count();
            if delivered > shared.accelerated_seen {
                shared.accelerated_seen = delivered;
                let (w, h) = shared.accelerated_size;
                view.last_frame =
                    ImageInfo::from_accelerated(Arc::clone(&shared.accelerated), w, h);
                view.needs_render = false;
                handed = true;
            }

            if let Some((pixels, w, h)) = shared.frame_buffer.take() {
                let t0 = std::time::Instant::now();
                view.last_frame = ImageInfo::from_arc(pixels, PixelFormat::Bgra, w, h);
                view.needs_render = false;
                handed = true;
                let elapsed = t0.elapsed();
                if elapsed.as_millis() > 2 {
                    log::debug!(
                        "iced_webview: slow CPU frame {}×{} took {}ms",
                        w,
                        h,
                        elapsed.as_millis()
                    );
                }
            }
            if let Some(url) = shared.url.take() {
                view.url = url;
            }
            if let Some(title) = shared.title.take() {
                view.title = title;
            }
            view.cursor = cursor_type_to_interaction(shared.cursor_type);
            // A CPU frame is on show once handed over here, so the held page
            // gives way with it, not when the browser painted.
            view.showing_previous = shared.hold.is_some();
            let again = shared.look_again(std::time::Instant::now());
            look_again = look_again.into_iter().chain(again).min();
        }

        self.clock.frames_taken();
        if handed {
            self.clock.handed();
        }
        if let Some(at) = look_again {
            self.clock.look_at(at);
        }
        self.set_frame_rate();
    }

    fn render(&mut self, _size: Size<u32>) {
        // CEF renders asynchronously via on_paint — nothing to do here.
    }

    fn request_render(&mut self, _id: ViewId, _size: Size<u32>) {
        // CEF renders asynchronously via on_paint — nothing to do here.
    }

    fn new_view(&mut self, size: Size<u32>, content: Option<PageType>) -> ViewId {
        // A browser may be created before the first `update()`; make sure CEF is
        // initialized on this (the pump) thread first.
        self.ensure_initialized();
        let id = rand::thread_rng().gen();

        if let Some(view) = self.create_browser_view(id, size, None) {
            self.views.push(view);
            if let Some(page_type) = content {
                self.goto(id, page_type);
            }
        }

        id
    }

    fn remove_view(&mut self, id: ViewId) {
        if let Some(pos) = self.views.iter().position(|v| v.id == id) {
            let view = &self.views[pos];
            if let Some(host) = view.browser.host() {
                host.close_browser(1);
            }
            self.views.remove(pos);
            // Pump the message loop so CEF processes the close and
            // renderer subprocesses can terminate.
            for _ in 0..10 {
                work();
            }
        }
    }

    fn has_view(&self, id: ViewId) -> bool {
        self.views.iter().any(|v| v.id == id) || self.parked_views.iter().any(|v| v.id == id)
    }

    fn suspend_view(&mut self, id: ViewId) {
        if let Some(pos) = self.views.iter().position(|v| v.id == id) {
            let view = self.views.remove(pos);
            let parked = ParkedView {
                id: view.id,
                last_frame: view.last_frame,
            };
            if let Some(host) = view.browser.host() {
                host.close_browser(1);
            }
            self.parked_views.push(parked);
            // Pump the message loop so CEF processes the close and
            // renderer subprocesses can terminate.
            for _ in 0..10 {
                work();
            }
        }
    }

    fn resume_view(&mut self, id: ViewId, size: Size<u32>, content: Option<PageType>) {
        let last_frame = if let Some(pos) = self.parked_views.iter().position(|v| v.id == id) {
            Some(self.parked_views.remove(pos).last_frame)
        } else {
            None
        };

        if let Some(view) = self.create_browser_view(id, size, last_frame) {
            self.views.push(view);
            if let Some(page_type) = content {
                self.goto(id, page_type);
            }
        }
    }

    fn view_ids(&self) -> Vec<ViewId> {
        self.views.iter().map(|v| v.id).collect()
    }

    fn focus(&mut self) {
        if let Some(view) = self.views.last() {
            if let Some(host) = view.browser.host() {
                host.set_focus(1);
            }
        }
    }

    fn unfocus(&self) {
        if let Some(view) = self.views.last() {
            if let Some(host) = view.browser.host() {
                host.set_focus(0);
            }
        }
    }

    fn resize_view(&mut self, id: ViewId, size: Size<u32>) {
        let w = size.width.max(1);
        let h = size.height.max(1);
        let new_size = Size::new(w, h);
        let Some(view) = self.views.iter_mut().find(|v| v.id == id) else {
            return;
        };
        view.size = new_size;
        {
            let mut shared = view.shared.borrow_mut();
            shared.size = new_size;
            shared.expect_frame_at(new_size);
        }
        if let Some(host) = view.browser.host() {
            host.was_resized();
        }
        view.needs_render = true;
    }

    fn resize(&mut self, size: Size<u32>) {
        let w = size.width.max(1);
        let h = size.height.max(1);
        let new_size = Size::new(w, h);
        for view in &mut self.views {
            view.size = new_size;
            {
                let mut shared = view.shared.borrow_mut();
                shared.size = new_size;
                shared.expect_frame_at(new_size);
            }
            if let Some(host) = view.browser.host() {
                host.was_resized();
            }
            view.needs_render = true;
        }
    }

    fn set_view_scale_factor(&mut self, id: ViewId, scale: f32) {
        let Some(view) = self.views.iter_mut().find(|v| v.id == id) else {
            return;
        };
        {
            let mut shared = view.shared.borrow_mut();
            if (shared.scale_factor - scale).abs() < f32::EPSILON {
                return;
            }
            shared.scale_factor = scale;
            let size = shared.size;
            shared.expect_frame_at(size);
        }
        if let Some(host) = view.browser.host() {
            host.notify_screen_info_changed();
            host.was_resized();
        }
        view.needs_render = true;
    }

    fn set_scale_factor(&mut self, scale: f32) {
        if (self.scale_factor - scale).abs() < f32::EPSILON {
            return;
        }
        self.scale_factor = scale;
        for view in &mut self.views {
            {
                // Changing the scale changes the pixel size CEF paints at, so
                // it takes the same resize hold as a bounds change.
                let mut shared = view.shared.borrow_mut();
                shared.scale_factor = scale;
                let size = shared.size;
                shared.expect_frame_at(size);
            }
            if let Some(host) = view.browser.host() {
                host.notify_screen_info_changed();
                host.was_resized();
            }
            view.needs_render = true;
        }
    }

    fn set_background_color(&mut self, color: u32) {
        self.background_color = Some(color);
    }

    fn set_user_agent(&mut self, user_agent: Option<String>) {
        self.user_agent = user_agent;
    }

    fn set_quiet_failures(&mut self, quiet: Option<crate::engines::QuietFailures>) {
        self.quiet_failures = quiet;
    }

    fn set_private(&mut self, private: bool) {
        self.private = private;
    }

    fn set_locale(&mut self, locale: Option<String>) {
        if CEF_INITIALIZED.load(std::sync::atomic::Ordering::Relaxed) {
            log::warn!(
                "iced_webview: locale set after CEF started; \
                 Accept-Language is fixed at init and will not change"
            );
        }
        if let Ok(mut pending) = PENDING_LOCALE.lock() {
            *pending = locale.clone();
        }
        self.locale = locale;
    }

    fn set_hold_on_navigation(&mut self, hold: bool) {
        self.hold_on_navigation = hold;
        for view in &mut self.views {
            let mut shared = view.shared.borrow_mut();
            shared.hold_on_navigation = hold;
            if !hold {
                shared.hold = None;
            }
        }
    }

    fn showing_previous_page(&self, id: ViewId) -> bool {
        // A GPU frame lands in the texture on show as the browser paints it;
        // a CPU one only when `update` hands it over.
        self.find_view(id).is_some_and(|view| {
            if accelerated_paint_enabled() {
                view.shared.borrow().hold.is_some()
            } else {
                view.showing_previous
            }
        })
    }

    fn set_block_navigation(&mut self, block: bool) {
        self.block_navigation = block;
        // Propagate to any already-created views so the flag can be toggled
        // after construction, not just at view-creation time.
        for view in &mut self.views {
            view.shared.borrow_mut().block_navigation = block;
        }
    }

    fn handle_keyboard_event(&mut self, id: ViewId, event: keyboard::Event) {
        let Some(view) = self.find_view_mut(id) else {
            return;
        };
        let Some(host) = view.browser.host() else {
            return;
        };

        match &event {
            keyboard::Event::KeyPressed {
                key,
                text,
                modifiers,
                physical_key,
                location,
                repeat,
                ..
            } => {
                let cef_modifiers =
                    iced_modifiers_to_cef_key(*modifiers) | key_location_flags(*location, *repeat);
                let native = physical_key_to_x11(physical_key);
                // Send RAWKEYDOWN with the unmodified key's virtual key code
                if let Some((vk, unmod_char)) = iced_key_to_cef(key) {
                    let ke = KeyEvent {
                        size: std::mem::size_of::<KeyEvent>(),
                        type_: KeyEventType::RAWKEYDOWN,
                        modifiers: cef_modifiers,
                        windows_key_code: vk as c_int,
                        native_key_code: native,
                        is_system_key: 0,
                        character: unmod_char,
                        unmodified_character: unmod_char,
                        focus_on_editable_field: 0,
                    };
                    host.send_key_event(Some(&ke));
                }
                // Send CHAR event with the actual text character produced.
                //
                // Fall back to the key's own character when iced reports no
                // text: numpad digits arrive that way, and without a CHAR event
                // nothing is inserted — the key looks dead while the top-row
                // digits work fine.
                let char_code = text
                    .as_ref()
                    .and_then(|t| t.chars().next())
                    .map(|c| c as u16)
                    .or_else(|| {
                        iced_key_to_cef(key)
                            .map(|(_, ch)| ch)
                            .filter(|ch| *ch >= 0x20)
                    });
                if let Some(ch) = char_code {
                    let char_event = KeyEvent {
                        size: std::mem::size_of::<KeyEvent>(),
                        type_: KeyEventType::CHAR,
                        modifiers: cef_modifiers,
                        windows_key_code: ch as c_int,
                        native_key_code: native,
                        is_system_key: 0,
                        character: ch,
                        unmodified_character: ch,
                        focus_on_editable_field: 0,
                    };
                    host.send_key_event(Some(&char_event));
                }
            }
            keyboard::Event::KeyReleased {
                key,
                modifiers,
                physical_key,
                location,
                ..
            } => {
                // A keyup whose `code`/location disagrees with its keydown is
                // itself anomalous, so mirror them here.
                let cef_modifiers =
                    iced_modifiers_to_cef_key(*modifiers) | key_location_flags(*location, false);
                let native = physical_key_to_x11(physical_key);
                if let Some((vk, character)) = iced_key_to_cef(key) {
                    let ke = KeyEvent {
                        size: std::mem::size_of::<KeyEvent>(),
                        type_: KeyEventType::KEYUP,
                        modifiers: cef_modifiers,
                        windows_key_code: vk as c_int,
                        native_key_code: native,
                        is_system_key: 0,
                        character,
                        unmodified_character: character,
                        focus_on_editable_field: 0,
                    };
                    host.send_key_event(Some(&ke));
                }
            }
            _ => {}
        }
    }

    fn handle_mouse_event(
        &mut self,
        id: ViewId,
        point: Point,
        event: mouse::Event,
        modifiers: keyboard::Modifiers,
    ) {
        let Some(view) = self.find_view_mut(id) else {
            return;
        };
        let Some(host) = view.browser.host() else {
            return;
        };

        let cef_modifiers = iced_modifiers_to_cef(modifiers) | view.pressed_buttons;

        match event {
            mouse::Event::ButtonPressed(button) => {
                // Notify CEF that the browser has host-level focus (required
                // for input fields to activate in OSR mode).
                host.set_focus(1);

                // Set the button flag *before* building MouseEvent so the
                // press itself already carries the held-button flag.
                view.pressed_buttons |= mouse_button_event_flag(button);
                let cef_modifiers = cef_modifiers | view.pressed_buttons;
                let me = MouseEvent {
                    x: point.x as c_int,
                    y: point.y as c_int,
                    modifiers: cef_modifiers,
                };
                // Multi-click detection: same button within 500ms and 4px radius
                let now = std::time::Instant::now();
                let is_repeat = view
                    .last_click
                    .as_ref()
                    .is_some_and(|(prev_pt, prev_time)| {
                        now.duration_since(*prev_time).as_millis() < 500
                            && (point.x - prev_pt.x).abs() < 4.0
                            && (point.y - prev_pt.y).abs() < 4.0
                    });
                view.click_count = if is_repeat {
                    (view.click_count % 3) + 1 // cycle 1 → 2 → 3 → 1
                } else {
                    1
                };
                view.last_click = Some((point, now));

                if let Some(cef_btn) = iced_button_to_cef(button) {
                    host.send_mouse_click_event(Some(&me), cef_btn, 0, view.click_count);
                }
            }
            mouse::Event::ButtonReleased(button) => {
                // Clear the button flag *after* sending the release event
                // so the release itself still carries the button flag.
                let me = MouseEvent {
                    x: point.x as c_int,
                    y: point.y as c_int,
                    modifiers: cef_modifiers,
                };
                if let Some(cef_btn) = iced_button_to_cef(button) {
                    host.send_mouse_click_event(Some(&me), cef_btn, 1, view.click_count.max(1));
                }
                view.pressed_buttons &= !mouse_button_event_flag(button);
            }
            mouse::Event::CursorMoved { .. } => {
                let me = MouseEvent {
                    x: point.x as c_int,
                    y: point.y as c_int,
                    modifiers: cef_modifiers,
                };
                host.send_mouse_move_event(Some(&me), 0);
            }
            mouse::Event::WheelScrolled { delta } => {
                drop(host);
                self.scroll(id, point, delta);
            }
            mouse::Event::CursorLeft => {
                let me = MouseEvent {
                    x: point.x as c_int,
                    y: point.y as c_int,
                    modifiers: cef_modifiers,
                };
                host.send_mouse_move_event(Some(&me), 1);
            }
            _ => {}
        }
    }

    // Real touches, not the mouse: Chromium turns a finger dragged over the
    // page into a scroll — with its own fling — and a tap into a click, where
    // the mouse emulation this replaced turned every drag into a text
    // selection and left a page on a touch screen unscrollable.
    fn handle_touch_event(
        &mut self,
        id: ViewId,
        point: Point,
        event: iced::touch::Event,
        modifiers: keyboard::Modifiers,
    ) {
        let Some(view) = self.find_view_mut(id) else {
            return;
        };
        let Some(host) = view.browser.host() else {
            return;
        };
        let (finger, type_) = match event {
            iced::touch::Event::FingerPressed { id, .. } => {
                // As a click does: the page takes the keyboard where it is touched.
                host.set_focus(1);
                (id, TouchEventType::PRESSED)
            }
            iced::touch::Event::FingerMoved { id, .. } => (id, TouchEventType::MOVED),
            iced::touch::Event::FingerLifted { id, .. } => (id, TouchEventType::RELEASED),
            iced::touch::Event::FingerLost { id, .. } => (id, TouchEventType::CANCELLED),
        };
        let touch = TouchEvent {
            // Chromium tracks each finger by this id across the gesture; iced's
            // are unique per contact, which is all that is needed of them.
            id: (finger.0 % i32::MAX as u64) as i32,
            x: point.x,
            y: point.y,
            radius_x: 0.0,
            radius_y: 0.0,
            rotation_angle: 0.0,
            pressure: 0.0,
            type_,
            modifiers: iced_modifiers_to_cef(modifiers),
            pointer_type: PointerType::TOUCH,
        };
        host.send_touch_event(Some(&touch));
    }

    fn scroll(&mut self, id: ViewId, point: Point, delta: mouse::ScrollDelta) {
        let Some(view) = self.find_view_mut(id) else {
            return;
        };
        let Some(host) = view.browser.host() else {
            return;
        };

        let me = MouseEvent {
            x: point.x as c_int,
            y: point.y as c_int,
            modifiers: 0,
        };

        let (dx, dy) = match delta {
            mouse::ScrollDelta::Lines { x, y } => ((x * 53.0) as c_int, (y * 53.0) as c_int),
            mouse::ScrollDelta::Pixels { x, y } => (x as c_int, y as c_int),
        };

        host.send_mouse_wheel_event(Some(&me), dx, dy);
    }

    fn goto(&mut self, id: ViewId, page_type: PageType) {
        let Some(view) = self.find_view_mut(id) else {
            return;
        };
        let Some(frame) = view.browser.main_frame() else {
            return;
        };

        match page_type {
            PageType::Url(url) => {
                view.url = url.clone();
                {
                    let mut shared = view.shared.borrow_mut();
                    shared.host_document = Some(without_fragment(&url).to_owned());
                    shared.hold_for(url.clone());
                }
                let cef_url = CefString::from(url.as_str());
                frame.load_url(Some(&cef_url));
            }
            PageType::Html(html) => {
                let data_url = format!(
                    "data:text/html;charset=utf-8,{}",
                    urlencoding::encode(&html)
                );
                view.shared.borrow_mut().hold_for(data_url.clone());
                let cef_url = CefString::from(data_url.as_str());
                frame.load_url(Some(&cef_url));
            }
        }
        view.showing_previous = view.shared.borrow().hold.is_some();
    }

    fn execute_javascript(&mut self, id: ViewId, code: &str) {
        let Some(view) = self.find_view_mut(id) else {
            return;
        };
        let Some(frame) = view.browser.main_frame() else {
            return;
        };
        let cef_code = CefString::from(code);
        frame.execute_java_script(Some(&cef_code), None, 0);
    }

    fn evaluate_javascript(&mut self, id: ViewId, code: &str, request_id: u32) {
        let Some(view) = self.find_view_mut(id) else {
            return;
        };
        let Some(frame) = view.browser.main_frame() else {
            return;
        };
        let Some(mut msg) = process_message_create(Some(&CefString::from(ipc::EVAL))) else {
            return;
        };
        if let Some(args) = msg.argument_list() {
            args.set_int(0, i32::try_from(request_id).unwrap_or(0));
            args.set_string(1, Some(&CefString::from(code)));
        }
        frame.send_process_message(ProcessId::RENDERER, Some(&mut msg));
    }

    fn take_eval_results(&mut self, id: ViewId) -> Vec<EvalResult> {
        self.find_view_mut(id)
            .map(|view| std::mem::take(&mut view.shared.borrow_mut().eval_results))
            .unwrap_or_default()
    }

    fn has_editable_focus(&self, id: ViewId) -> bool {
        self.find_view(id)
            .is_some_and(|view| view.shared.borrow().editable_focus)
    }

    fn refresh(&mut self, id: ViewId) {
        if let Some(view) = self.find_view(id) {
            view.browser.reload();
        }
    }

    fn go_forward(&mut self, id: ViewId) {
        if let Some(view) = self.find_view(id) {
            view.browser.go_forward();
        }
    }

    fn go_back(&mut self, id: ViewId) {
        if let Some(view) = self.find_view(id) {
            view.browser.go_back();
        }
    }

    fn get_url(&self, id: ViewId) -> String {
        let Some(view) = self.find_view(id) else {
            return "about:blank".to_string();
        };
        // Use view.url which is kept up-to-date by on_address_change callback.
        // Avoids expensive frame.url() UTF-16→UTF-8 conversion every tick.
        if view.url.is_empty() {
            "about:blank".to_string()
        } else {
            view.url.clone()
        }
    }

    fn take_url_changes(&mut self, id: ViewId) -> Vec<String> {
        self.find_view(id)
            .map(|view| std::mem::take(&mut view.shared.borrow_mut().url_changes))
            .unwrap_or_default()
    }

    fn take_popup_url(&mut self, id: ViewId) -> Option<String> {
        self.find_view(id)
            .and_then(|view| view.shared.borrow_mut().popup_url.take())
    }

    fn take_page_loaded(&mut self, id: ViewId) -> bool {
        self.find_view(id)
            .map(|view| {
                let mut shared = view.shared.borrow_mut();
                let loaded = shared.page_loaded;
                shared.page_loaded = false;
                loaded
            })
            .unwrap_or(false)
    }

    fn take_console_messages(&mut self, id: ViewId) -> Vec<ConsoleMessage> {
        self.find_view(id)
            .map(|view| std::mem::take(&mut view.shared.borrow_mut().console_messages))
            .unwrap_or_default()
    }

    fn get_title(&self, id: ViewId) -> String {
        self.find_view(id)
            .map(|v| v.title.clone())
            .unwrap_or_default()
    }

    fn get_cursor(&self, id: ViewId) -> Interaction {
        self.find_view(id)
            .map(|v| v.cursor)
            .unwrap_or(Interaction::Idle)
    }

    fn get_view(&self, id: ViewId) -> &ImageInfo {
        static BLANK: std::sync::LazyLock<ImageInfo> =
            std::sync::LazyLock::new(|| ImageInfo::blank(1, 1));
        self.find_view(id)
            .map(|v| &v.last_frame)
            .or_else(|| {
                self.parked_views
                    .iter()
                    .find(|v| v.id == id)
                    .map(|v| &v.last_frame)
            })
            .unwrap_or(&BLANK)
    }

    fn initialization_error(&self) -> Option<&str> {
        self.init_error.as_deref()
    }
}

impl Drop for Cef {
    fn drop(&mut self) {
        // Close all open browsers so CEF subprocesses can exit cleanly.
        for view in &self.views {
            if let Some(host) = view.browser.host() {
                host.close_browser(1);
            }
        }
        self.views.clear();

        // Pump the message loop to let close events propagate.
        // We intentionally never call shutdown() — CEF does not support
        // re-initialization after shutdown, and multiple Cef instances
        // share the same global engine. The OS reclaims all resources
        // when the process exits.
        if self.initialized {
            for _ in 0..10 {
                work();
            }
        }
    }
}

fn iced_button_to_cef(button: mouse::Button) -> Option<MouseButtonType> {
    match button {
        mouse::Button::Left => Some(MouseButtonType::LEFT),
        mouse::Button::Middle => Some(MouseButtonType::MIDDLE),
        mouse::Button::Right => Some(MouseButtonType::RIGHT),
        _ => None,
    }
}

/// Map a physical key to the X11 hardware keycode CEF expects in
/// `native_key_code` on Linux.
///
/// Chromium derives `KeyboardEvent.code` — the *physical* key, independent of
/// layout — from this field. Sending 0 leaves `event.code` empty on every
/// keystroke, which breaks sites that bind to physical keys and is an obvious
/// automation signal: real Chrome never reports an empty code.
///
/// Values are standard X11 keycodes (evdev scancode + 8) for a PC105 layout.
/// Unknown keys fall back to 0, i.e. exactly the previous behaviour.
fn physical_key_to_x11(physical: &keyboard::key::Physical) -> c_int {
    use keyboard::key::{Code, Physical};
    let Physical::Code(code) = physical else {
        return 0;
    };
    match code {
        Code::Escape => 9,
        Code::Digit1 => 10,
        Code::Digit2 => 11,
        Code::Digit3 => 12,
        Code::Digit4 => 13,
        Code::Digit5 => 14,
        Code::Digit6 => 15,
        Code::Digit7 => 16,
        Code::Digit8 => 17,
        Code::Digit9 => 18,
        Code::Digit0 => 19,
        Code::Minus => 20,
        Code::Equal => 21,
        Code::Backspace => 22,
        Code::Tab => 23,
        Code::KeyQ => 24,
        Code::KeyW => 25,
        Code::KeyE => 26,
        Code::KeyR => 27,
        Code::KeyT => 28,
        Code::KeyY => 29,
        Code::KeyU => 30,
        Code::KeyI => 31,
        Code::KeyO => 32,
        Code::KeyP => 33,
        Code::BracketLeft => 34,
        Code::BracketRight => 35,
        Code::Enter => 36,
        Code::ControlLeft => 37,
        Code::KeyA => 38,
        Code::KeyS => 39,
        Code::KeyD => 40,
        Code::KeyF => 41,
        Code::KeyG => 42,
        Code::KeyH => 43,
        Code::KeyJ => 44,
        Code::KeyK => 45,
        Code::KeyL => 46,
        Code::Semicolon => 47,
        Code::Quote => 48,
        Code::Backquote => 49,
        Code::ShiftLeft => 50,
        Code::Backslash => 51,
        Code::KeyZ => 52,
        Code::KeyX => 53,
        Code::KeyC => 54,
        Code::KeyV => 55,
        Code::KeyB => 56,
        Code::KeyN => 57,
        Code::KeyM => 58,
        Code::Comma => 59,
        Code::Period => 60,
        Code::Slash => 61,
        Code::ShiftRight => 62,
        Code::NumpadMultiply => 63,
        Code::AltLeft => 64,
        Code::Space => 65,
        Code::CapsLock => 66,
        Code::F1 => 67,
        Code::F2 => 68,
        Code::F3 => 69,
        Code::F4 => 70,
        Code::F5 => 71,
        Code::F6 => 72,
        Code::F7 => 73,
        Code::F8 => 74,
        Code::F9 => 75,
        Code::F10 => 76,
        Code::NumLock => 77,
        Code::ScrollLock => 78,
        Code::Numpad7 => 79,
        Code::Numpad8 => 80,
        Code::Numpad9 => 81,
        Code::NumpadSubtract => 82,
        Code::Numpad4 => 83,
        Code::Numpad5 => 84,
        Code::Numpad6 => 85,
        Code::NumpadAdd => 86,
        Code::Numpad1 => 87,
        Code::Numpad2 => 88,
        Code::Numpad3 => 89,
        Code::Numpad0 => 90,
        Code::NumpadDecimal => 91,
        Code::F11 => 95,
        Code::F12 => 96,
        Code::NumpadEnter => 104,
        Code::ControlRight => 105,
        Code::NumpadDivide => 106,
        Code::AltRight => 108,
        Code::Home => 110,
        Code::ArrowUp => 111,
        Code::PageUp => 112,
        Code::ArrowLeft => 113,
        Code::ArrowRight => 114,
        Code::End => 115,
        Code::ArrowDown => 116,
        Code::PageDown => 117,
        Code::Insert => 118,
        Code::Delete => 119,
        Code::SuperLeft => 133,
        Code::SuperRight => 134,
        Code::ContextMenu => 135,
        _ => 0,
    }
}

/// Extra CEF event flags describing *where* a key is, and whether it repeated.
///
/// Without these, numpad digits report `KeyboardEvent.location === 0` instead of
/// 3, left and right modifiers are indistinguishable, and a held key reports
/// `event.repeat === false` forever.
fn key_location_flags(location: keyboard::Location, repeat: bool) -> u32 {
    let mut flags = 0;
    match location {
        keyboard::Location::Numpad => flags |= 1 << 9, // EVENTFLAG_IS_KEY_PAD
        keyboard::Location::Left => flags |= 1 << 10,  // EVENTFLAG_IS_LEFT
        keyboard::Location::Right => flags |= 1 << 11, // EVENTFLAG_IS_RIGHT
        keyboard::Location::Standard => {}
    }
    if repeat {
        flags |= 1 << 13; // EVENTFLAG_IS_REPEAT
    }
    flags
}

/// Return the CEF event-flag bit for a held mouse button.
///
/// Values are `cef_event_flags_t` from CEF's `internal/cef_types.h`. They were
/// previously each one bit too high, so a left press arrived as
/// `EVENTFLAG_MIDDLE_MOUSE_BUTTON`: the page saw `event.button === 0` (left)
/// together with `event.buttons === 4` (middle), a combination no real mouse
/// can produce and a cheap automation signal for bot detection.
fn mouse_button_event_flag(button: mouse::Button) -> u32 {
    match button {
        mouse::Button::Left => 1 << 4,   // EVENTFLAG_LEFT_MOUSE_BUTTON
        mouse::Button::Middle => 1 << 5, // EVENTFLAG_MIDDLE_MOUSE_BUTTON
        mouse::Button::Right => 1 << 6,  // EVENTFLAG_RIGHT_MOUSE_BUTTON
        _ => 0,
    }
}

/// Convert iced keyboard modifiers to CEF event flag bitmask.
fn iced_modifiers_to_cef(modifiers: keyboard::Modifiers) -> u32 {
    let mut flags: u32 = 0;
    if modifiers.shift() {
        flags |= 2; // EVENTFLAG_SHIFT_DOWN
    }
    if modifiers.control() {
        flags |= 4; // EVENTFLAG_CONTROL_DOWN
    }
    if modifiers.alt() {
        flags |= 8; // EVENTFLAG_ALT_DOWN
    }
    flags
}

fn iced_modifiers_to_cef_key(modifiers: keyboard::Modifiers) -> u32 {
    let mut flags: u32 = 0;
    if modifiers.shift() {
        flags |= 2; // EVENTFLAG_SHIFT_DOWN
    }
    if modifiers.control() {
        flags |= 4; // EVENTFLAG_CONTROL_DOWN
    }
    if modifiers.alt() {
        flags |= 8; // EVENTFLAG_ALT_DOWN
    }
    flags
}

fn iced_key_to_cef(key: &keyboard::Key) -> Option<(i32, u16)> {
    use keyboard::key::Named;

    match key {
        keyboard::Key::Character(s) => {
            let ch = s.chars().next()?;
            let vk = if ch.is_ascii_alphabetic() {
                ch.to_ascii_uppercase() as i32
            } else if ch.is_ascii_digit() {
                ch as i32 // 0x30..=0x39 — same as VK_0..VK_9
            } else {
                // Map punctuation to Windows OEM VK codes to avoid
                // collisions with control keys (e.g. '.'=46=VK_DELETE).
                match ch {
                    '.' | '>' => 0xBE,  // VK_OEM_PERIOD
                    ',' | '<' => 0xBC,  // VK_OEM_COMMA
                    ';' | ':' => 0xBA,  // VK_OEM_1
                    '/' | '?' => 0xBF,  // VK_OEM_2
                    '`' | '~' => 0xC0,  // VK_OEM_3
                    '[' | '{' => 0xDB,  // VK_OEM_4
                    '\\' | '|' => 0xDC, // VK_OEM_5
                    ']' | '}' => 0xDD,  // VK_OEM_6
                    '\'' | '"' => 0xDE, // VK_OEM_7
                    '-' | '_' => 0xBD,  // VK_OEM_MINUS
                    '=' | '+' => 0xBB,  // VK_OEM_PLUS
                    ' ' => 0x20,        // VK_SPACE
                    _ => ch as i32,     // fallback for other chars
                }
            };
            Some((vk, ch as u16))
        }
        keyboard::Key::Named(named) => {
            let (vk, ch) = match named {
                Named::Enter => (0x0D, 0x0D),
                Named::Tab => (0x09, 0x09),
                Named::Space => (0x20, 0x20),
                Named::Backspace => (0x08, 0x08),
                Named::Delete => (0x2E, 0),
                Named::Escape => (0x1B, 0x1B),
                Named::Insert => (0x2D, 0),
                Named::Home => (0x24, 0),
                Named::End => (0x23, 0),
                Named::PageUp => (0x21, 0),
                Named::PageDown => (0x22, 0),
                Named::ArrowUp => (0x26, 0),
                Named::ArrowDown => (0x28, 0),
                Named::ArrowLeft => (0x25, 0),
                Named::ArrowRight => (0x27, 0),
                Named::F1 => (0x70, 0),
                Named::F2 => (0x71, 0),
                Named::F3 => (0x72, 0),
                Named::F4 => (0x73, 0),
                Named::F5 => (0x74, 0),
                Named::F6 => (0x75, 0),
                Named::F7 => (0x76, 0),
                Named::F8 => (0x77, 0),
                Named::F9 => (0x78, 0),
                Named::F10 => (0x79, 0),
                Named::F11 => (0x7A, 0),
                Named::F12 => (0x7B, 0),
                Named::Shift => (0x10, 0),
                Named::Control => (0x11, 0),
                Named::Alt => (0x12, 0),
                Named::Super => (0x5B, 0),
                Named::CapsLock => (0x14, 0),
                _ => return None,
            };
            Some((vk, ch))
        }
        _ => None,
    }
}

#[cfg(test)]
mod feature_list_tests {
    use super::merge_feature_list;

    #[test]
    fn keeps_what_is_already_disabled() {
        assert_eq!(
            merge_feature_list("BackForwardCache,Translate", &["WebUsbDeviceDetection"]),
            "BackForwardCache,Translate,WebUsbDeviceDetection"
        );
    }

    #[test]
    fn starts_a_list_and_adds_each_feature_once() {
        assert_eq!(merge_feature_list("", &["A"]), "A");
        assert_eq!(merge_feature_list("A", &["A", "B"]), "A,B");
    }

    #[test]
    fn quiet_switches_are_bare_names() {
        // `append_switch` adds the dashes, and a value would need its own call.
        for switch in super::QUIET_SWITCHES {
            assert!(
                !switch.starts_with('-') && !switch.contains('='),
                "{switch}"
            );
        }
        let features = merge_feature_list("", super::QUIET_FEATURES);
        assert_eq!(features.split(',').count(), super::QUIET_FEATURES.len());
    }
}

#[cfg(test)]
mod angle_backend_tests {
    use super::{AngleBackend, GpuSurvey};

    const NVIDIA: GpuSurvey = GpuSurvey {
        shares_frames: false,
        nvidia_driver: true,
        nvidia_display: false,
    };

    #[test]
    fn gpu_frames_go_through_egl() {
        assert_eq!(AngleBackend::wanted(true, None), Some(AngleBackend::GlEgl));
    }

    #[test]
    fn cpu_frames_on_nvidias_driver_go_through_vulkan() {
        assert_eq!(
            AngleBackend::wanted(false, Some(NVIDIA)),
            Some(AngleBackend::Vulkan)
        );
    }

    #[test]
    fn cpu_frames_elsewhere_keep_chromiums_choice() {
        assert_eq!(
            AngleBackend::wanted(false, Some(GpuSurvey::default())),
            None
        );
        assert_eq!(AngleBackend::wanted(false, None), None);
    }
}

#[cfg(test)]
mod logged_url_tests {
    use super::without_query;

    #[test]
    fn a_logged_address_leaves_out_what_follows_the_path() {
        assert_eq!(
            without_query("https://localhost/launcher/authorized?code=secret#top"),
            "https://localhost/launcher/authorized"
        );
        assert_eq!(
            without_query("https://example.com/a#b?c"),
            "https://example.com/a"
        );
        assert_eq!(
            without_query("https://example.com/a"),
            "https://example.com/a"
        );
    }
}

#[cfg(test)]
mod hold_tests {
    use super::Hold;
    use std::time::{Duration, Instant};

    #[test]
    fn frames_wait_until_the_page_is_ready() {
        let now = Instant::now();
        let mut hold = Hold::new(7, "data:text/html,b".into(), now);
        assert!(!hold.lets_frames_through(now), "the old page stays up");
        hold.ready_at = Some(now);
        assert!(
            hold.lets_frames_through(now),
            "the new page's next frame shows"
        );
    }

    #[test]
    fn a_ready_page_is_asked_for_a_frame_only_if_none_comes() {
        let now = Instant::now();
        let mut hold = Hold::new(3, String::new(), now);
        assert!(
            !hold.wants_nudge(now + Hold::TIMEOUT),
            "not before it is ready"
        );
        hold.ready_at = Some(now);
        assert!(!hold.wants_nudge(now), "its own frame may be on the way");
        assert!(hold.wants_nudge(now + Hold::NUDGE));
    }

    #[test]
    fn a_page_that_never_says_so_shows_after_the_timeout() {
        let now = Instant::now();
        let hold = Hold::new(1, String::new(), now);
        assert!(!hold.lets_frames_through(now + Hold::TIMEOUT - Duration::from_millis(1)));
        assert!(hold.lets_frames_through(now + Hold::TIMEOUT));
    }

    #[test]
    fn only_this_holds_signal_ends_it() {
        let hold = Hold::new(12, String::new(), Instant::now());
        assert!(hold.ready_script().contains("iced_webview:painted:12"));
        assert!(hold.is_signalled_by("iced_webview:painted:12"));
        assert!(
            !hold.is_signalled_by("iced_webview:painted:11"),
            "an earlier page's"
        );
        assert!(!hold.is_signalled_by("iced_webview:painted:120"));
        assert!(Hold::is_ready_signal("iced_webview:painted:11"));
        assert!(!Hold::is_ready_signal("mailattachment:4"));
    }
}
