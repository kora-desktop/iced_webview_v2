use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Weak};

use iced::border::Radius;
use iced::mouse::{self, Interaction};
use iced::wgpu;
use iced::widget::shader;
use iced::{keyboard, touch, Event, Point, Rectangle, Size};

#[cfg(feature = "cef")]
use crate::clock::PageClock;
use crate::engines::PixelFormat;
use crate::webview::basic::Action;
use crate::webview::is_touch_release;
use crate::ImageInfo;

/// Shader-based rendering for servo webview content.
///
/// Uses direct GPU texture updates (`queue.write_texture()`) instead of iced's
/// image Handle cache, avoiding the texture allocation churn and visible
/// flickering that happens during rapid frame updates (e.g. scrolling).
pub struct WebViewShaderProgram<'a> {
    image_info: &'a ImageInfo,
    cursor: Interaction,
    detected_scale: Arc<AtomicU32>,
    radius: Radius,
    #[cfg(feature = "cef")]
    clock: Option<PageClock>,
}

impl<'a> WebViewShaderProgram<'a> {
    pub fn new(
        image_info: &'a ImageInfo,
        cursor: Interaction,
        detected_scale: Arc<AtomicU32>,
    ) -> Self {
        Self {
            image_info,
            cursor,
            detected_scale,
            radius: Radius::default(),
            #[cfg(feature = "cef")]
            clock: None,
        }
    }

    /// Tells `clock` when the window draws the page.
    #[cfg(feature = "cef")]
    pub(crate) fn clock(mut self, clock: Option<&PageClock>) -> Self {
        self.clock = clock.cloned();
        self
    }

    /// Rounds the page's corners.
    pub fn radius(mut self, radius: Radius) -> Self {
        self.radius = radius;
        self
    }
}

#[derive(Default)]
pub struct ShaderState {
    bounds: Size<u32>,
    /// Current keyboard modifier state (shift, ctrl, alt).
    modifiers: keyboard::Modifiers,
    /// Mouse button held inside the webview — continue forwarding events
    /// even when the cursor leaves the widget bounds (scrollbar drag, text
    /// selection, etc.).
    dragging: bool,
}

pub struct WebViewPrimitive {
    pub(crate) pixels: Arc<Vec<u8>>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixel_format: PixelFormat,
    /// Shared atomic for auto-detecting display scale factor from the GPU viewport.
    ///
    /// Each view on screen has its own, so it also names the view: what the
    /// pipeline holds for the view is kept under it, and freed with it.
    pub(crate) detected_scale: Arc<AtomicU32>,
    /// How round the page's corners are, in logical pixels.
    pub(crate) radius: Radius,
    /// Hears when the window draws the page.
    #[cfg(feature = "cef")]
    pub(crate) clock: Option<PageClock>,
    /// Set when the frame is already a GPU texture, in which case `pixels` is
    /// empty and there is nothing to upload.
    #[cfg(feature = "cef")]
    pub(crate) accelerated: Option<Arc<crate::engines::accelerated::AcceleratedSurface>>,
}

impl std::fmt::Debug for WebViewPrimitive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebViewPrimitive")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

/// iced keeps one of these for every webview its renderers draw, so all that
/// belongs to one page is in that view's [`ViewResources`].
pub struct WebViewPipeline {
    sampler: wgpu::Sampler,
    bind_group_layout: wgpu::BindGroupLayout,
    render_pipeline: wgpu::RenderPipeline,
    /// Whether the render target is an sRGB format. CEF delivers sRGB display
    /// bytes; the uploaded texture's sRGB-ness MUST match the target's so the
    /// bytes reach the screen unchanged (see `to_wgpu_format`).
    target_is_srgb: bool,
    /// The views drawn so far, by the address of their `detected_scale`.
    views: HashMap<usize, ViewResources>,
}

/// What one view is drawn from.
struct ViewResources {
    /// Dead once the view and its last drawn frame are gone. Holding it also
    /// keeps its address, the view's key, from being given to another view.
    view: Weak<AtomicU32>,
    /// The texture CPU frames are uploaded into; none until one comes.
    texture: Option<wgpu::Texture>,
    /// The shader's `Layout`: the widget's size and corners.
    layout_buffer: wgpu::Buffer,
    /// What `layout_buffer` holds, so a settled view stops touching the queue.
    last_layout: [f32; 8],
    /// Points at `texture`, or at the browser surface's own; none until the
    /// view has a frame to show.
    bind_group: Option<wgpu::BindGroup>,
    texture_size: (u32, u32),
    /// Current texture pixel format so we can recreate with the right format.
    texture_format: wgpu::TextureFormat,
    /// Tracks the data pointer of the last uploaded pixel buffer.
    /// When the Arc points to the same allocation, the frame is unchanged
    /// and `write_texture()` can be skipped entirely.
    last_pixels_ptr: usize,
    /// Generation of the GPU surface the bind group currently points at.
    /// Frames arriving into the same texture do not change it — only a resize
    /// does, which is exactly when the bind group has to be rebuilt.
    #[cfg(feature = "cef")]
    accel_generation: Option<u64>,
}

impl ViewResources {
    fn new(device: &wgpu::Device, view: &Arc<AtomicU32>) -> Self {
        Self {
            view: Arc::downgrade(view),
            texture: None,
            layout_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("webview_layout"),
                size: 32,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            last_layout: [0.0; 8],
            bind_group: None,
            texture_size: (0, 0),
            texture_format: wgpu::TextureFormat::Rgba8Unorm,
            last_pixels_ptr: 0,
            #[cfg(feature = "cef")]
            accel_generation: None,
        }
    }

    fn recreate_texture(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        (width, height): (u32, u32),
        format: wgpu::TextureFormat,
    ) {
        let (texture, view) = create_texture(device, width, height, format);
        self.bind_group = Some(make_bind_group(
            device,
            layout,
            &view,
            sampler,
            &self.layout_buffer,
        ));
        self.texture = Some(texture);
        self.texture_size = (width, height);
        self.texture_format = format;
        // Nothing has been uploaded into it yet.
        self.last_pixels_ptr = 0;
    }

    /// Tell the shader how large the widget is, and how round its corners.
    ///
    /// Returns whether the texture covers the widget, i.e. the page is being
    /// shown at the size it was rendered for.
    fn set_layout(
        &mut self,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        radius: Radius,
        scale: f32,
    ) -> bool {
        let (tex_w, tex_h) = self.texture_size;
        if tex_w == 0 || tex_h == 0 {
            return false;
        }
        let [width, height] = [bounds.width, bounds.height].map(|side| (side * scale).max(1.0));

        // Rounding between logical and physical pixels can leave the two a
        // pixel apart on a fractional scale, which is not a mismatch worth
        // reacting to.
        let fits = [width / tex_w as f32, height / tex_h as f32]
            .iter()
            .all(|ratio| (ratio - 1.0).abs() < 0.01);

        // Writing every frame would queue a buffer copy per frame for a value
        // that almost never changes.
        let [top_left, top_right, bottom_right, bottom_left] = <[f32; 4]>::from(radius * scale);
        let layout = [
            width,
            height,
            0.0,
            0.0,
            top_left,
            top_right,
            bottom_right,
            bottom_left,
        ];
        if layout != self.last_layout {
            self.last_layout = layout;
            let data: Vec<u8> = layout.iter().flat_map(|v| v.to_ne_bytes()).collect();
            queue.write_buffer(&self.layout_buffer, 0, &data);
        }

        fits
    }

    /// Point the bind group at a texture we did not allocate.
    ///
    /// Used for GPU-delivered frames, where the texture belongs to the
    /// browser surface rather than to this view.
    #[cfg(feature = "cef")]
    fn bind_external(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        texture: &wgpu::Texture,
    ) {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.bind_group = Some(make_bind_group(
            device,
            layout,
            &view,
            sampler,
            &self.layout_buffer,
        ));
        self.texture = None;
        self.texture_size = (texture.width(), texture.height());
        self.texture_format = texture.format();
    }
}

/// Maps our `PixelFormat` to the matching wgpu texture format.
///
/// The texture's sRGB-ness MUST match the render target's. CEF delivers sRGB
/// display bytes (what a screenshot contains). When the iced surface is an _Srgb
/// format the sampler decodes sRGB→linear and the target re-encodes linear→sRGB,
/// so the bytes round-trip. But iced's `web-colors` mode (which this app enables
/// via icetron) sets `GAMMA_CORRECTION=false`, making iced pick a LINEAR (_Unorm)
/// surface and upload its OWN image atlas as `Rgba8Unorm` — i.e. it passes sRGB
/// bytes straight through with no decode. If we used an _Srgb texture against
/// that linear target, the sampler's sRGB→linear decode is never re-encoded, so
/// midtones crush toward black (a `#212429` page renders ~`#040506` — the "way
/// too dark" webview bug). So we mirror the target: _Srgb texture for an _Srgb
/// surface, plain _Unorm texture for a linear surface — exactly like the atlas.
fn to_wgpu_format(pf: &PixelFormat, target_is_srgb: bool) -> wgpu::TextureFormat {
    match (pf, target_is_srgb) {
        (PixelFormat::Bgra, true) => wgpu::TextureFormat::Bgra8UnormSrgb,
        (PixelFormat::Bgra, false) => wgpu::TextureFormat::Bgra8Unorm,
        (PixelFormat::Rgba, true) => wgpu::TextureFormat::Rgba8UnormSrgb,
        (PixelFormat::Rgba, false) => wgpu::TextureFormat::Rgba8Unorm,
    }
}

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    layout_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("webview_bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: layout_buffer.as_entire_binding(),
            },
        ],
    })
}

fn create_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("webview_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

// -- Primitive ----------------------------------------------------------------

impl WebViewPrimitive {
    /// What the pipeline keeps this view's resources under.
    fn view_key(&self) -> usize {
        Arc::as_ptr(&self.detected_scale) as usize
    }
}

impl shader::Primitive for WebViewPrimitive {
    type Pipeline = WebViewPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &shader::Viewport,
    ) {
        // Store the display scale factor so the WebView can pick it up
        // and inform the engine (e.g. CEF's device_scale_factor).
        let scale = viewport.scale_factor().to_bits();
        let new_scale = self.detected_scale.swap(scale, Ordering::Relaxed) != scale;
        #[cfg(feature = "cef")]
        if let Some(clock) = &self.clock {
            clock.drawn();
            // The page is painted again for either, and the engine only learns of them here.
            let new_gpu = (self.accelerated.as_ref()).is_some_and(|surface| !surface.has_gpu());
            if new_scale || new_gpu {
                clock.tell();
            }
        }
        #[cfg(not(feature = "cef"))]
        let _ = new_scale;

        let WebViewPipeline {
            sampler,
            bind_group_layout,
            target_is_srgb,
            views,
            ..
        } = pipeline;
        let view = views
            .entry(self.view_key())
            .or_insert_with(|| ViewResources::new(device, &self.detected_scale));
        let format = to_wgpu_format(&self.pixel_format, *target_is_srgb);

        // A GPU-delivered frame is already in a texture: there is nothing to
        // upload, only a bind group to keep pointed at the right one. This is
        // also where the surface first learns which device to import into —
        // it has no other way to find out, and it drops frames until it does.
        #[cfg(feature = "cef")]
        if let Some(surface) = &self.accelerated {
            surface.attach_gpu(device, queue, format);

            if let Some((texture, generation)) = surface.current() {
                if view.accel_generation != Some(generation) {
                    view.bind_external(device, bind_group_layout, sampler, &texture);
                    view.accel_generation = Some(generation);
                }
                let fits = view.set_layout(queue, bounds, self.radius, viewport.scale_factor());
                if fits || surface.settle_deadline_passed() {
                    surface.mark_settled();
                }
            }
            return;
        }

        let expected_len = 4 * self.width as usize * self.height as usize;
        if expected_len == 0 || self.pixels.len() != expected_len {
            return;
        }

        #[cfg(feature = "cef")]
        {
            view.accel_generation = None;
        }

        // Coming back from a GPU-delivered frame there is no texture here: the
        // bind group still points at the surface's.
        if view.texture.is_none()
            || (self.width, self.height) != view.texture_size
            || format != view.texture_format
        {
            view.recreate_texture(
                device,
                bind_group_layout,
                sampler,
                (self.width, self.height),
                format,
            );
        }

        // Before the early-out below: the uniform starts zeroed, and a zero
        // ratio collapses every sample onto the top-left texel, so this has to
        // run on the CPU path too — not only when a frame is uploaded.
        view.set_layout(queue, bounds, self.radius, viewport.scale_factor());

        // Skip upload when the pixel buffer hasn't changed (same Arc allocation).
        let current_ptr = Arc::as_ptr(&self.pixels) as usize;
        if current_ptr == view.last_pixels_ptr {
            return;
        }

        if let Some(texture) = &view.texture {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * self.width),
                    rows_per_image: Some(self.height),
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
            view.last_pixels_ptr = current_ptr;
        }
    }

    fn draw(&self, pipeline: &Self::Pipeline, render_pass: &mut wgpu::RenderPass<'_>) -> bool {
        if self.width == 0 || self.height == 0 {
            return true;
        }

        // Nothing to show until the page has been rendered at the size it is
        // being displayed at — otherwise the opening frames appear small in the
        // corner and then jump to fill. `true` means "handled"; drawing nothing
        // leaves whatever is behind the widget.
        #[cfg(feature = "cef")]
        if self
            .accelerated
            .as_ref()
            .is_some_and(|surface| !surface.is_settled())
        {
            return true;
        }
        let Some(bind_group) = pipeline
            .views
            .get(&self.view_key())
            .and_then(|view| view.bind_group.as_ref())
        else {
            return true;
        };
        render_pass.set_pipeline(&pipeline.render_pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.draw(0..3, 0..1);
        true
    }
}

// -- Pipeline -----------------------------------------------------------------

impl shader::Pipeline for WebViewPipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        // Match the texture's sRGB-ness to the iced render target so CEF's sRGB
        // bytes reach the screen unchanged (see `to_wgpu_format`).
        let target_is_srgb = format.has_srgb_suffix();

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("webview_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("webview_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("webview_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("webview_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("webview_render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            sampler,
            bind_group_layout,
            render_pipeline,
            target_is_srgb,
            views: HashMap::new(),
        }
    }

    /// Frees what closed views were drawn from.
    ///
    /// By the view's own life and not by what the last frame drew: this runs
    /// after each window's frame, and a view may be in another window.
    fn trim(&mut self) {
        self.views.retain(|_, view| view.view.strong_count() > 0);
    }
}

// -- Program ------------------------------------------------------------------

impl<'a> shader::Program<Action> for WebViewShaderProgram<'a> {
    type State = ShaderState;
    type Primitive = WebViewPrimitive;

    fn update(
        &self,
        state: &mut Self::State,
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<shader::Action<Action>> {
        let size = Size::new(bounds.width as u32, bounds.height as u32);
        if state.bounds != size {
            state.bounds = size;
            return Some(shader::Action::publish(Action::Resize(size)));
        }

        match event {
            Event::Keyboard(event) => {
                // Track modifier state from all keyboard events.
                match event {
                    keyboard::Event::KeyPressed { modifiers, .. }
                    | keyboard::Event::KeyReleased { modifiers, .. } => {
                        state.modifiers = *modifiers;
                    }
                    keyboard::Event::ModifiersChanged(modifiers) => {
                        state.modifiers = *modifiers;
                    }
                }
                // Keys reach the engine through the frame around this widget,
                // which knows whether the view has the keyboard — see
                // `webview::focus`. Here they only keep the modifiers a mouse
                // or touch event carries up to date.
                None
            }
            Event::Mouse(event) => {
                // A press on the page starts a drag the view follows off its edge.
                if matches!(event, mouse::Event::ButtonPressed(_))
                    && cursor.position_in(bounds).is_some()
                {
                    state.dragging = true;
                }
                let was_dragging = state.dragging;
                if matches!(event, mouse::Event::ButtonReleased(_)) {
                    state.dragging = false;
                }

                if let Some(point) = cursor.position_in(bounds) {
                    Some(shader::Action::publish(Action::SendMouseEvent(
                        *event,
                        point,
                        state.modifiers,
                    )))
                } else if was_dragging {
                    // Mouse captured: button was pressed inside and is still
                    // held (or just released). Forward events to CEF with
                    // clamped coordinates so drag operations complete properly.
                    if matches!(event, mouse::Event::CursorLeft) {
                        // Cursor left the window while dragging. Send a
                        // synthetic release so CEF cleans up its drag state.
                        state.dragging = false;
                        Some(shader::Action::publish(Action::SendMouseEvent(
                            mouse::Event::ButtonReleased(mouse::Button::Left),
                            Point::ORIGIN,
                            state.modifiers,
                        )))
                    } else if let Some(pos) = cursor.position() {
                        let clamped = Point::new(
                            (pos.x - bounds.x).clamp(0.0, bounds.width),
                            (pos.y - bounds.y).clamp(0.0, bounds.height),
                        );
                        Some(shader::Action::publish(Action::SendMouseEvent(
                            *event,
                            clamped,
                            state.modifiers,
                        )))
                    } else {
                        // No cursor position available (e.g. pointer left the
                        // window entirely on Wayland). Forward button releases
                        // so CEF ends its drag state; swallow move events since
                        // sending them at ORIGIN would jump the scroll position.
                        if matches!(event, mouse::Event::ButtonReleased(_)) {
                            Some(shader::Action::publish(Action::SendMouseEvent(
                                *event,
                                Point::ORIGIN,
                                state.modifiers,
                            )))
                        } else {
                            None
                        }
                    }
                } else if matches!(event, mouse::Event::CursorLeft) {
                    Some(shader::Action::publish(Action::SendMouseEvent(
                        *event,
                        Point::ORIGIN,
                        state.modifiers,
                    )))
                } else {
                    None
                }
            }
            Event::Touch(touch_event) => {
                // Handed to the engine as a touch, not dressed up as the mouse —
                // see `Engine::handle_touch_event`.
                let (touch::Event::FingerPressed { position, .. }
                | touch::Event::FingerMoved { position, .. }
                | touch::Event::FingerLifted { position, .. }
                | touch::Event::FingerLost { position, .. }) = touch_event;
                let inside = bounds.contains(*position);
                let released = is_touch_release(touch_event);

                if matches!(touch_event, touch::Event::FingerPressed { .. }) && inside {
                    state.dragging = true;
                }
                let was_dragging = state.dragging;
                if released {
                    state.dragging = false;
                }

                // A gesture that began on the page follows the finger off it,
                // so the engine sees it end rather than stall mid-scroll.
                (inside || was_dragging).then(|| {
                    shader::Action::publish(Action::SendTouchEvent(
                        *touch_event,
                        Point::new(position.x - bounds.x, position.y - bounds.y),
                        state.modifiers,
                    ))
                })
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        _state: &Self::State,
        _cursor: mouse::Cursor,
        _bounds: Rectangle,
    ) -> Self::Primitive {
        WebViewPrimitive {
            pixels: self.image_info.pixels(),
            width: self.image_info.image_width(),
            height: self.image_info.image_height(),
            pixel_format: self.image_info.pixel_format().clone(),
            detected_scale: self.detected_scale.clone(),
            radius: self.radius,
            #[cfg(feature = "cef")]
            clock: self.clock.clone(),
            #[cfg(feature = "cef")]
            accelerated: self.image_info.accelerated().cloned(),
        }
    }

    fn mouse_interaction(
        &self,
        _state: &Self::State,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Interaction {
        if cursor.position_in(bounds).is_some() {
            self.cursor
        } else {
            Interaction::None
        }
    }
}

// -- WGSL Shader --------------------------------------------------------------

const SHADER_SOURCE: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    // Fullscreen triangle: 3 vertices covering [-1,3] in clip space
    var out: VertexOutput;
    let x = f32(i32(vi & 1u)) * 4.0 - 1.0;
    let y = f32(i32(vi >> 1u)) * 4.0 - 1.0;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

@group(0) @binding(0) var t_texture: texture_2d<f32>;
@group(0) @binding(1) var t_sampler: sampler;

struct Layout {
    // The widget's size, in physical pixels.
    size: vec2<f32>,
    // Its corners, in physical pixels: top left, top right, bottom right, bottom left.
    radii: vec4<f32>,
};
@group(0) @binding(2) var<uniform> page: Layout;

// How much of the pixel at `at` lies inside the widget's rounded corners.
fn coverage(at: vec2<f32>) -> f32 {
    let half = page.size * 0.5;
    let from_center = at - half;
    let sides = select(page.radii.xw, page.radii.yz, from_center.x > 0.0);
    let radius = select(sides.x, sides.y, from_center.y > 0.0);
    if (radius <= 0.0) {
        return 1.0;
    }
    let corner = abs(from_center) - half + radius;
    // Only the corner's own square is cut; the straight edges stay whole.
    if (min(corner.x, corner.y) <= 0.0) {
        return 1.0;
    }
    return clamp(radius - length(corner) + 0.5, 0.0, 1.0);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Anchor the page at the top-left at 1:1 rather than stretching it over
    // the widget. While a resize settles the page is briefly a different size
    // than the widget, and scaling it to fit makes the whole view rubber-band
    // on every drag; anchoring keeps the content still.
    // A widget that starts half a pixel in puts every sample on the line between
    // two texels, where rounding doubles some columns and drops others. The
    // bias settles it on the first, as the widget's bounds round up.
    let size = vec2<f32>(textureDimensions(t_texture));
    let at = in.uv * page.size;
    let uv = (floor(at - 0.01) + 0.5) / size;
    // Sampled before the discard below, which would otherwise put the sample
    // in non-uniform control flow.
    let color = textureSample(t_texture, t_sampler, uv);
    // Past the edge of a frame rendered for a smaller view there is nothing
    // of the page to show yet, so show nothing and let whatever is behind the
    // widget through. Clamp-to-edge sampling used to fill that strip with the
    // frame's last row and column, smeared across it as streaks for as long
    // as the browser took to paint the new size — which on a static page, in
    // a window the compositor has throttled, is up to a second. A texel of
    // slack keeps the pixel of rounding between logical and physical sizes
    // from carving a line off the edge of a view that does fit.
    let limit = vec2<f32>(1.0, 1.0) + 1.0 / size;
    if (uv.x > limit.x || uv.y > limit.y) {
        discard;
    }
    return vec4<f32>(color.rgb, 1.0) * coverage(at);
}
"#;

#[cfg(test)]
#[path = "shader_widget_tests.rs"]
mod tests;
