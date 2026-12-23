//! Counts the updates a followed page asks its host for: each one draws the window.
//!
//! It is its own program, since the browser starts its helpers from the program that runs it.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;
use std::time::{Duration, Instant};

use iced::futures::stream::{BoxStream, SelectAll};
use iced::futures::Stream;
use iced::window::raw_window_handle as handle;
use iced_test::runtime::{self, task, Action as Runtime};
use iced_webview::{Action, Cef, PageType, WebView};

/// The test server's port, set in the process that holds the browser.
const PORT: &str = "PAGE_FRAMES_PORT";
const LESS_MOTION: &str = "--force-prefers-reduced-motion";
/// Set for the run on a computer that has no processor to spare.
const BUSY: &str = "PAGE_FRAMES_BUSY";
const GIF: &[u8] = include_bytes!("assets/moving.gif");
const PICTURE: &[u8] = include_bytes!("assets/late.png");
/// How long the server keeps the late picture.
const LATE: Duration = Duration::from_millis(900);

const STILL: &str = "<p>Dear reader,</p><p>nothing here moves.</p>";
const RED: &str = "<div style='width:200px;height:200px;background:#da2324'></div>";
const BOX: &str = "<style>div{width:80px;height:80px;background:#2563eb;\
    transition:transform .6s linear}.there{transform:translateX(200px)}\
    @media(prefers-reduced-motion:reduce){div{transition:none}}</style><div id=box></div>";

fn main() {
    if iced_webview::cef_subprocess_check() {
        return;
    }
    let less_motion = std::env::args().any(|arg| arg == LESS_MOTION);
    if std::env::var_os(PORT).is_none() {
        for (less_motion, busy) in [(false, true), (false, false), (true, false)] {
            let name = format!("page-frames-{}-{less_motion}-{busy}", std::process::id());
            let home = std::env::temp_dir().join(name);
            std::fs::create_dir_all(&home).expect("a home for the browser");
            let port = TcpListener::bind("127.0.0.1:0")
                .and_then(|listener| listener.local_addr())
                .expect("a port for the test server")
                .port();
            let mut run = std::process::Command::new(std::env::current_exe().expect("this test"));
            // Chromium keeps a page away from this computer's own servers.
            run.arg(format!(
                "--ip-address-space-overrides=127.0.0.1:{port}=public"
            ))
            .env(PORT, port.to_string())
            .env("HOME", &home)
            .env("XDG_CACHE_HOME", &home)
            .env("XDG_CONFIG_HOME", &home)
            .env("XDG_RUNTIME_DIR", &home)
            .env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent")
            .env("DBUS_SYSTEM_BUS_ADDRESS", "unix:path=/nonexistent")
            .env_remove("WAYLAND_DISPLAY")
            .env_remove("DISPLAY")
            .env("ICED_WEBVIEW_ACCELERATED", "0")
            .env("ICED_WEBVIEW_DISABLE_GPU", "1");
            if less_motion {
                run.arg(LESS_MOTION);
            }
            if busy {
                run.env(BUSY, "1");
            }
            let passed = run.status().expect("the run starts").success();
            let _ = std::fs::remove_dir_all(&home);
            assert!(
                passed,
                "failed with less_motion = {less_motion}, busy = {busy}"
            );
        }
        return;
    }

    if std::env::var_os(BUSY).is_some() {
        every_page_shows_on_a_busy_computer();
        return;
    }
    let served = serve();
    let mut host = Host::new();

    host.load(STILL);
    let still = host.count(Duration::from_secs(5));
    println!("still: {still:?}");

    host.load(&format!("<img src='{}/moving.gif'>", served.address));
    let gif = host.count(Duration::from_secs(4));
    println!("gif, 10 pictures a second for 4 s: {gif:?}");

    host.load(BOX);
    host.run("document.getElementById('box').className='there'");
    let moving = host.count(Duration::from_millis(600));
    host.count(Duration::from_millis(300));
    let moved = host.count(Duration::from_secs(1));
    println!("transition of 0.6 s: {moving:?}, then {moved:?}");

    host.load("<input autofocus>");
    host.run("document.querySelector('input').focus()");
    let caret = host.count(Duration::from_secs(4));
    println!("caret for 4 s: {caret:?}");

    host.load(&format!(
        "<img src='{}/late.png' width=96 height=48>",
        served.address
    ));
    let shown = host.until_red();
    let sent = served
        .sent
        .lock()
        .expect("the server")
        .expect("it was sent");
    let wait = shown.saturating_duration_since(sent);
    println!("late picture: shown {wait:?} after it was sent");

    host.draws = false;
    host.load(&format!("<img src='{}/moving.gif'>", served.address));
    host.count(Duration::from_secs(2));
    let unseen = host.count(Duration::from_secs(3));
    println!("gif in a window that draws nothing: {unseen:?}");
    host.draws = true;
    host.webview.page_drawn();
    let seen = host.count(Duration::from_secs(2));
    println!("gif once it draws again: {seen:?}");

    assert_eq!(still.updates, 0, "a still page asks for nothing");
    assert!(
        (30..=48).contains(&gif.updates),
        "a moving picture keeps its own time"
    );
    if less_motion {
        assert!(moving.updates <= 4, "one step, no motion");
    } else {
        assert!(moving.updates >= 20, "a transition moves on every frame");
    }
    assert_eq!(moved.updates, 0, "and asks for nothing once it ended");
    assert!(
        (6..=10).contains(&caret.updates),
        "a caret blinks twice a second"
    );
    assert!(
        wait < Duration::from_millis(100),
        "a late picture shows as it arrives"
    );
    assert_eq!(
        unseen.updates, 0,
        "nothing is handed to a window that draws nothing"
    );
    assert!(seen.updates >= 12, "and it goes on where it is seen again");
}

/// The browser's turns end with work left when it hardly gets the processor, and it does not say so.
fn every_page_shows_on_a_busy_computer() {
    let threads = 4 * std::thread::available_parallelism().map_or(4, usize::from);
    for _ in 0..threads {
        std::thread::spawn(|| loop {
            std::hint::spin_loop();
        });
    }
    let mut host = Host::new();
    for page in 1..=5 {
        let began = Instant::now();
        host.load(RED);
        let shown = host.until_red();
        println!("busy, page {page}: shown after {:?}", shown - began);
    }
}

/// What a page asked for: updates draw the window, turns only let the browser work.
#[derive(Debug, Clone, Copy, Default)]
struct Count {
    updates: usize,
    #[allow(dead_code)] // printed
    turns: usize,
}

/// The least of an app: it runs the page's task, and draws the window at each update.
struct Host {
    webview: WebView<Cef, Action>,
    tasks: SelectAll<BoxStream<'static, Runtime<Action>>>,
    wake: Waker,
    counted: Count,
    draws: bool,
}

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

impl Host {
    fn new() -> Self {
        let mut host = Self {
            webview: WebView::new().on_action(|action| action),
            tasks: SelectAll::new(),
            wake: Arc::new(Unpark(std::thread::current())).into(),
            counted: Count::default(),
            draws: true,
        };
        host.webview.set_background_color(0xffff_ffff);
        host.act(Action::Resize(iced::Size::new(480, 320)));
        host.act(Action::CreateView(PageType::Html(String::new())));
        host.start(host.webview.follow(iced::window::Id::unique()));
        host
    }

    fn start(&mut self, task: iced::Task<Action>) {
        self.tasks.extend(task::into_stream(task));
    }

    fn act(&mut self, action: Action) {
        let task = self.webview.update(action);
        self.start(task);
    }

    /// Shows `body`, and lets it come to rest.
    fn load(&mut self, body: &str) {
        let page = format!("<!doctype html><html><body>{body}</body></html>");
        // The page before goes first: it would go on moving beside this one.
        self.act(Action::CloseCurrentView);
        let open = self.webview.evaluate_javascript("0").is_some();
        assert!(!open, "an earlier page is still open and would be counted");
        self.act(Action::CreateView(PageType::Html(page)));
        self.count(Duration::from_millis(if body.contains("late.png") {
            0
        } else {
            1500
        }));
    }

    fn run(&mut self, script: &str) {
        self.act(Action::ExecuteJavaScript(script.into()));
    }

    fn count(&mut self, time: Duration) -> Count {
        self.counted = Count::default();
        let until = Instant::now() + time;
        while Instant::now() < until {
            self.step(until);
        }
        self.counted
    }

    /// When the middle of the late picture is first on screen.
    fn until_red(&mut self) -> Instant {
        // A busy computer takes a while; a page left waiting never shows.
        let until = Instant::now() + Duration::from_secs(60);
        while Instant::now() < until {
            self.step(until);
            let image = self.webview.current_image();
            let at = (30 * image.image_width() as usize + 50) * 4;
            if image
                .pixels()
                .get(at..at + 3)
                .is_some_and(|c| c[2] > 180 && c[0] < 80)
            {
                return Instant::now();
            }
        }
        panic!("the late picture never showed");
    }

    fn step(&mut self, until: Instant) {
        let wake = self.wake.clone();
        let next = std::pin::Pin::new(&mut self.tasks).poll_next(&mut Context::from_waker(&wake));
        match next {
            Poll::Ready(Some(Runtime::Window(runtime::window::Action::Run(_, turn)))) => {
                self.counted.turns += 1;
                turn(&NoWindow);
            }
            Poll::Ready(Some(Runtime::Output(action))) => {
                self.counted.updates += 1;
                self.act(action);
                if self.draws {
                    self.webview.page_drawn();
                }
            }
            Poll::Ready(Some(_)) => {}
            Poll::Ready(None) | Poll::Pending => {
                std::thread::park_timeout(until.saturating_duration_since(Instant::now()));
            }
        }
    }
}

/// The page's turns ask for the window's thread, not for the window.
struct NoWindow;

impl handle::HasWindowHandle for NoWindow {
    fn window_handle(&self) -> Result<handle::WindowHandle<'_>, handle::HandleError> {
        Err(handle::HandleError::Unavailable)
    }
}

impl handle::HasDisplayHandle for NoWindow {
    fn display_handle(&self) -> Result<handle::DisplayHandle<'_>, handle::HandleError> {
        Err(handle::HandleError::Unavailable)
    }
}

struct Served {
    address: String,
    /// When the late picture was last sent.
    sent: Arc<Mutex<Option<Instant>>>,
}

/// A mail's pictures, from this computer: the moving one at once, the other late.
fn serve() -> Served {
    let listener = {
        let port = std::env::var(PORT).expect("the port");
        TcpListener::bind(format!("127.0.0.1:{port}")).expect("the port is free")
    };
    let address = format!("http://{}", listener.local_addr().expect("its address"));
    let sent = Arc::new(Mutex::new(None));
    let told = Arc::clone(&sent);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let told = Arc::clone(&told);
            std::thread::spawn(move || {
                let mut asked = [0; 2048];
                let read = stream.read(&mut asked).unwrap_or(0);
                let late = String::from_utf8_lossy(&asked[..read]).starts_with("GET /late");
                let (kind, body) = if late { ("png", PICTURE) } else { ("gif", GIF) };
                if late {
                    std::thread::sleep(LATE);
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: image/{kind}\r\nContent-Length: {}\r\n\
                     Cache-Control: no-store\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(&[head.as_bytes(), body].concat());
                if late {
                    *told.lock().expect("the time") = Some(Instant::now());
                }
            });
        }
    });
    Served { address, sent }
}
