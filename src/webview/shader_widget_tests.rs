//! Two views in one window, drawn by the real wgpu renderer: each shows its own page, whatever
//! happens to the other.

use iced::advanced::renderer::{Headless, Style};
use iced::widget::{container, stack, Shader};
use iced::{Color, Element, Length, Theme};
use iced_test::runtime::user_interface::{Cache, UserInterface};

use super::*;

const WINDOW: Size = Size::new(800.0, 600.0);
const PANEL: Size = Size::new(480.0, 400.0);
const PANEL_AT: Point = Point::new(160.0, 100.0);
const RED: [u8; 4] = [200, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 220, 255];
const GREEN: [u8; 4] = [0, 180, 0, 255];

fn wait<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
        std::thread::yield_now();
    }
}

/// A page of `color` and white columns one pixel wide, which any scaling would blur or drop.
fn columns(color: [u8; 4], (width, height): (u32, u32)) -> Vec<u8> {
    let row = (0..width).flat_map(|x| if x % 2 == 0 { color } else { [255; 4] });
    row.collect::<Vec<u8>>().repeat(height as usize)
}

/// How a view's frames reach the renderer.
#[derive(Clone, Copy, Debug)]
enum Frames {
    Cpu,
    #[cfg(feature = "cef")]
    Gpu,
}

#[cfg(feature = "cef")]
const BOTH: [Frames; 2] = [Frames::Cpu, Frames::Gpu];
#[cfg(not(feature = "cef"))]
const BOTH: [Frames; 1] = [Frames::Cpu];

/// One webview: its last frame, and the scale handle it has for life.
struct View {
    color: [u8; 4],
    image: ImageInfo,
    scale: Arc<AtomicU32>,
    radius: Radius,
    #[cfg(feature = "cef")]
    surface: Arc<crate::engines::accelerated::AcceleratedSurface>,
}

impl View {
    /// A view that has not painted, as an engine first shows it.
    fn new(color: [u8; 4], frames: Frames) -> Self {
        #[cfg(feature = "cef")]
        let surface = Arc::default();
        let image = match frames {
            Frames::Cpu => ImageInfo::new(Vec::new(), PixelFormat::Rgba, 0, 0),
            #[cfg(feature = "cef")]
            Frames::Gpu => ImageInfo::from_accelerated(Arc::clone(&surface), 0, 0),
        };
        Self {
            color,
            image,
            scale: Arc::default(),
            radius: Radius::default(),
            #[cfg(feature = "cef")]
            surface,
        }
    }

    /// The browser paints the page at `size`.
    fn paint(&mut self, frames: Frames, size: (u32, u32)) {
        let pixels = columns(self.color, size);
        self.image = match frames {
            Frames::Cpu => ImageInfo::new(pixels, PixelFormat::Rgba, size.0, size.1),
            #[cfg(feature = "cef")]
            Frames::Gpu => {
                self.surface.accept_pixels(&pixels, size);
                ImageInfo::from_accelerated(Arc::clone(&self.surface), size.0, size.1)
            }
        };
    }

    fn widget(&self, size: Size) -> Element<'_, Action, Theme, iced::Renderer> {
        Shader::new(
            WebViewShaderProgram::new(&self.image, Interaction::None, Arc::clone(&self.scale))
                .radius(self.radius),
        )
        .width(Length::Fixed(size.width))
        .height(Length::Fixed(size.height))
        .into()
    }
}

fn physical(size: Size, scale: f32) -> (u32, u32) {
    (
        (size.width * scale).round() as u32,
        (size.height * scale).round() as u32,
    )
}

struct Window {
    renderer: iced::Renderer,
    scale: f32,
    width: usize,
    pixels: Vec<u8>,
}

impl Window {
    fn new(scale: f32) -> Self {
        let renderer = <iced::Renderer as Headless>::new(
            iced::Font::default(),
            iced::Pixels(16.0),
            Some("wgpu"),
        );
        Self {
            renderer: wait(renderer).expect("a wgpu renderer"),
            scale,
            width: physical(WINDOW, scale).0 as usize,
            pixels: Vec::new(),
        }
    }

    /// One frame: `main` over the window, and `panel` floating over it at its size.
    fn draw(&mut self, main: &View, panel: Option<(&View, Size)>) {
        self.draw_at(main, panel, PANEL_AT);
    }

    fn draw_at(&mut self, main: &View, panel: Option<(&View, Size)>, at: Point) {
        let mut layers = stack![main.widget(WINDOW)];
        if let Some((panel, size)) = panel {
            layers = layers.push(
                container(panel.widget(size))
                    .padding(iced::Padding::default().left(at.x).top(at.y)),
            );
        }
        let mut ui = UserInterface::<Action, Theme, iced::Renderer>::build(
            layers,
            WINDOW,
            Cache::default(),
            &mut self.renderer,
        );
        let style = Style {
            text_color: Color::BLACK,
        };
        ui.draw(
            &mut self.renderer,
            &Theme::Light,
            &style,
            mouse::Cursor::Unavailable,
        );
        let (width, height) = physical(WINDOW, self.scale);
        let size = Size::new(width, height);
        self.pixels = Headless::screenshot(&mut self.renderer, size, self.scale, Color::BLACK);
    }

    fn at(&self, x: usize, y: usize) -> [u8; 4] {
        let start = 4 * (y * self.width + x);
        self.pixels[start..start + 4].try_into().expect("a pixel")
    }

    /// Asserts the page of `color` is drawn pixel for pixel in the `area` whose top left corner is
    /// at `at`, apart from the part `covered` by what is over it.
    fn shows(&self, color: [u8; 4], at: Point, area: Size, covered: Option<Rectangle>, when: &str) {
        let physical_at = |v: f32| (v * self.scale).round() as usize;
        let (left, top) = (physical_at(at.x), physical_at(at.y));
        let (width, height) = physical(area, self.scale);
        for y in (0..height as usize).step_by(7) {
            for x in 0..width as usize {
                let logical = Point::new(
                    (left + x) as f32 / self.scale,
                    (top + y) as f32 / self.scale,
                );
                if covered.is_some_and(|covered| covered.contains(logical)) {
                    continue;
                }
                let want = if x % 2 == 0 { color } else { [255; 4] };
                let got = self.at(left + x, top + y);
                let near = got.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1);
                assert!(near, "{when}: {x},{y} is {got:?}, not {want:?}");
            }
        }
    }
}

fn panel_area(size: Size) -> Option<Rectangle> {
    Some(Rectangle::new(PANEL_AT, size))
}

/// Opening, resizing and closing a panel over a page, as a mail floated over its own thread.
fn a_panel_comes_and_goes(frames: Frames, scale: f32) {
    let case = |step: &str| format!("{frames:?} at {scale}: {step}");
    let mut window = Window::new(scale);
    let mut main = View::new(RED, frames);
    window.draw(&main, None);
    main.paint(frames, physical(WINDOW, scale));
    window.draw(&main, None);
    window.shows(RED, Point::ORIGIN, WINDOW, None, &case("alone"));

    let mut panel = View::new(BLUE, frames);
    window.draw(&main, Some((&panel, PANEL)));
    let when = case("the panel has no frame yet");
    window.shows(RED, Point::ORIGIN, WINDOW, None, &when);

    panel.paint(frames, physical(PANEL, scale));
    for frame in ["the panel's first frame", "nothing new"] {
        window.draw(&main, Some((&panel, PANEL)));
        let when = case(frame);
        window.shows(RED, Point::ORIGIN, WINDOW, panel_area(PANEL), &when);
        window.shows(BLUE, PANEL_AT, PANEL, None, &when);
    }

    let small = Size::new(240.0, 200.0);
    panel.paint(frames, physical(small, scale));
    window.draw(&main, Some((&panel, small)));
    let when = case("the panel is smaller");
    window.shows(RED, Point::ORIGIN, WINDOW, panel_area(small), &when);
    window.shows(BLUE, PANEL_AT, small, None, &when);

    main.color = GREEN;
    main.paint(frames, physical(WINDOW, scale));
    window.draw(&main, Some((&panel, small)));
    let when = case("the page under it changes");
    window.shows(GREEN, Point::ORIGIN, WINDOW, panel_area(small), &when);
    window.shows(BLUE, PANEL_AT, small, None, &when);

    drop(panel);
    window.draw(&main, None);
    window.shows(GREEN, Point::ORIGIN, WINDOW, None, &case("closed"));
}

#[test]
fn two_views_in_one_window_each_show_their_own_page() {
    for frames in BOTH {
        for scale in [1.0, 1.25, 2.0] {
            a_panel_comes_and_goes(frames, scale);
        }
    }
}

/// A closed view's texture goes at the end of the next frame, and an open one's stays through the
/// frames of a window it is not in.
#[test]
fn a_views_resources_live_as_long_as_the_view() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = wait(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .expect("an adapter");
    let (device, queue) =
        wait(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("a device");
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut pipeline = <WebViewPipeline as shader::Pipeline>::new(&device, &queue, format);
    let viewport = shader::Viewport::with_physical_size(Size::new(8, 8), 1.0);
    let bounds = Rectangle::with_size(Size::new(8.0, 8.0));

    let mut views = vec![View::new(RED, Frames::Cpu), View::new(BLUE, Frames::Cpu)];
    for view in &mut views {
        view.paint(Frames::Cpu, (8, 8));
        let program = WebViewShaderProgram::new(&view.image, Interaction::None, view.scale.clone());
        let state = ShaderState::default();
        let primitive = shader::Program::draw(&program, &state, mouse::Cursor::Unavailable, bounds);
        shader::Primitive::prepare(
            &primitive,
            &mut pipeline,
            &device,
            &queue,
            &bounds,
            &viewport,
        );
    }
    assert_eq!(pipeline.views.len(), 2);

    for _ in 0..3 {
        shader::Pipeline::trim(&mut pipeline);
    }
    assert_eq!(pipeline.views.len(), 2, "both are open, drawn or not");

    views.pop();
    shader::Pipeline::trim(&mut pipeline);
    assert_eq!(pipeline.views.len(), 1, "the closed one is freed");
}

/// A page at the foot of a rounded card keeps the card's corners, and all of its own middle.
#[test]
fn a_rounded_page_shows_what_is_behind_its_corners() {
    let mut main = View::new(RED, Frames::Cpu);
    let mut window = Window::new(2.0);
    main.paint(Frames::Cpu, physical(WINDOW, 2.0));
    main.radius = Radius::default().bottom(12.0);
    window.draw(&main, None);
    let (right, bottom) = (2 * 800 - 1, 2 * 600 - 1);
    let behind = [0, 0, 0, 255];
    assert_eq!(window.at(0, bottom), behind, "bottom left");
    assert_eq!(window.at(right, bottom), behind, "bottom right");
    assert_eq!(window.at(0, 0), RED, "the top is square");
    assert_eq!(window.at(right, 0), [255; 4], "the top is square");
    assert_eq!(window.at(24, bottom), RED, "past the corner");
    assert_eq!(window.at(0, bottom - 24), RED, "above the corner");
}

/// A panel centred in a window of odd width starts half a pixel in: its page stays sharp.
#[test]
fn a_page_between_two_pixels_is_not_blurred() {
    let sizes = [PANEL, Size::new(480.5, 400.2)];
    for (scale, off) in [(1.0, 0.5), (1.25, 0.2), (1.25, 0.6), (2.0, 0.25)] {
        for size in sizes {
            let mut window = Window::new(scale);
            let mut main = View::new(RED, Frames::Cpu);
            let mut panel = View::new(BLUE, Frames::Cpu);
            main.paint(Frames::Cpu, physical(WINDOW, scale));
            panel.paint(Frames::Cpu, physical(size, scale));
            let at = PANEL_AT + iced::Vector::new(off, off);
            window.draw_at(&main, Some((&panel, size)), at);
            let left = (at.x * scale) as usize + 2;
            let y = (at.y * scale) as usize + 9;
            let blue_first = window.at(left, y) == BLUE;
            for x in 0..(size.width * scale) as usize - 4 {
                let want = if blue_first == (x % 2 == 0) {
                    BLUE
                } else {
                    [255; 4]
                };
                let got = window.at(left + x, y);
                assert_eq!(got, want, "{size:?} {off} in at {scale}: column {x}");
            }
        }
    }
}
