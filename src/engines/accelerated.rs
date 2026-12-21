//! Zero-copy frame delivery for off-screen rendering.
//!
//! The CPU path has Chromium rasterize on the GPU, read the result back into
//! system memory, hand us a BGRA buffer, and then upload that buffer to the
//! GPU again — the whole page crosses the bus twice per frame, 33 MB each way
//! at 4K. This path skips both crossings: the frame arrives as a dmabuf that
//! is already GPU memory, and we blit it into a texture we own without it ever
//! leaving the device.
//!
//! The blit is not avoidable. CEF pools these buffers and reclaims them the
//! moment the paint callback returns (`cef_render_handler.h`: "the handle's
//! resource cannot be cached and cannot be accessed outside of this
//! callback"), so keeping the imported texture around and sampling it later
//! would race Chromium drawing the *next* frame into the same memory. We copy
//! into our own texture and block until the copy has actually run, which is
//! what makes CEF's reuse of the buffer safe.
//!
//! This module deliberately knows nothing about CEF: the engine translates a
//! paint callback into a [`DmabufFrame`], and everything here is plain wgpu.

use std::os::fd::{BorrowedFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use iced::wgpu;

use super::display_gpu::DisplayDriver;

/// "The layout of this buffer is not described by a modifier."
///
/// Importing one requires letting the driver infer the layout, which the
/// explicit-modifier path cannot do — see the check in [`AcceleratedSurface::accept_frame`].
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// How long to wait for one frame copy before giving up on it.
///
/// The copy itself is measured in fractions of a millisecond, so this is pure
/// headroom. It exists because the wait runs on the same thread that services
/// Wayland: with no bound, a wedged GPU freezes the event loop until the
/// compositor gives up on the client and the process dies with it.
const FRAME_COPY_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);

/// Consecutive copy timeouts after which the GPU path is abandoned.
///
/// A GPU that stops retiring work never reports itself lost, so repeated
/// timeouts are the only evidence that it is never coming back.
const MAX_CONSECUTIVE_TIMEOUTS: u64 = 30;

/// What waiting for one frame copy established about the device.
enum CopyWait {
    /// The copy completed; the browser's buffer is safe to hand back.
    Done,
    /// This frame was lost, but the device is still usable.
    ///
    /// The copy may still be in flight when the browser reclaims the buffer it
    /// reads from, so the next frame can tear. That is the deliberate trade:
    /// a torn frame beats blocking the Wayland thread until the client is
    /// dropped.
    Retry,
    /// The device cannot be used again.
    Dead,
}

/// Hands out texture generations that are unique across every surface in the
/// process. See [`AcceleratedSurface::generation`].
fn next_generation() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// PCI vendor id of NVIDIA's GPUs.
const NVIDIA_VENDOR_ID: u32 = 0x10de;

/// The name NVIDIA's own Vulkan driver reports, as opposed to Mesa's for the
/// same hardware.
const NVIDIA_DRIVER_NAME: &str = "NVIDIA";

/// What the GPUs on this machine mean for how the browser draws and hands over
/// its frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuSurvey {
    /// A GPU here can take browser frames as dmabufs.
    pub shares_frames: bool,
    /// A GPU here runs NVIDIA's own driver.
    pub nvidia_driver: bool,
    /// NVIDIA's driver draws the screens, or some of them.
    pub nvidia_display: bool,
}

/// One GPU, as far as [`GpuSurvey`] cares.
#[derive(Clone, Copy, Debug)]
struct SurveyedGpu {
    /// A renderer that runs on the CPU, such as Mesa's llvmpipe.
    software: bool,
    imports_dmabuf: bool,
    nvidia_driver: bool,
}

impl GpuSurvey {
    fn of(gpus: &[SurveyedGpu]) -> Self {
        // A software renderer is on every machine with Mesa and says it
        // imports dmabufs; it is not what the browser or the compositor draw
        // with, so it says nothing about either.
        let gpus = gpus.iter().filter(|gpu| !gpu.software);
        Self {
            // NVIDIA's driver imports a dmabuf but will not let Chromium draw
            // into one: every frame fails with "Unable to initialize
            // SkSurface" and the view stays empty, whichever backend ANGLE
            // uses. Its frames have to come the CPU way.
            shares_frames: gpus
                .clone()
                .any(|gpu| gpu.imports_dmabuf && !gpu.nvidia_driver),
            nvidia_driver: gpus.clone().any(|gpu| gpu.nvidia_driver),
            nvidia_display: false,
        }
    }

    /// This survey once it is known which driver draws the screens.
    ///
    /// Chromium allocates its frames on the GPU the compositor draws with, so
    /// a GPU that shares frames is no help when NVIDIA's driver draws the
    /// screens: a desktop with its monitors on the NVIDIA card has the CPU's
    /// GPU switched on too. A laptop whose panel is on the CPU's GPU, with
    /// NVIDIA's for offload, keeps sharing frames.
    fn shown_on(mut self, display: DisplayDriver) -> Self {
        if display == DisplayDriver::Nvidia {
            self.shares_frames = false;
            self.nvidia_display = true;
        }
        self
    }
}

/// Look at the GPUs on this machine and at which of them draws the screens.
///
/// Asked before the first browser is created, because that is when the choice
/// gets baked in — see `accelerated_paint_enabled` in the CEF engine. Costs one
/// adapter enumeration, one round trip to the compositor and a look at sysfs,
/// run once on its own thread in the host process; helper processes are handed
/// the answer.
///
/// Note `shares_frames` is necessary rather than sufficient: it establishes
/// that the driver has the extensions a dmabuf import needs, not that every
/// buffer the browser produces will import.
pub fn survey_gpus() -> GpuSurvey {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let gpus: Vec<SurveyedGpu> = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
        .iter()
        .map(|adapter| {
            let info = adapter.get_info();
            let gpu = SurveyedGpu {
                software: info.device_type == wgpu::DeviceType::Cpu,
                imports_dmabuf: imports_dmabuf(adapter),
                nvidia_driver: info.vendor == NVIDIA_VENDOR_ID && info.driver == NVIDIA_DRIVER_NAME,
            };
            log::debug!(
                "iced_webview: GPU {} (driver {} {}): {gpu:?}",
                info.name,
                info.driver,
                info.driver_info
            );
            gpu
        })
        .collect();
    GpuSurvey::of(&gpus).shown_on(super::display_gpu::display_driver())
}

/// Whether `adapter` has the Vulkan extensions wgpu's dmabuf import needs. wgpu
/// enables each of them on the device wherever the driver has it.
fn imports_dmabuf(adapter: &wgpu::Adapter) -> bool {
    const NEEDED: [&std::ffi::CStr; 3] = [
        c"VK_KHR_external_memory_fd",
        c"VK_EXT_external_memory_dma_buf",
        c"VK_EXT_image_drm_format_modifier",
    ];
    // SAFETY: the HAL adapter is only read, and only while the guard lives.
    unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }.is_some_and(|hal| {
        let capabilities = hal.physical_device_capabilities();
        NEEDED
            .iter()
            .all(|extension| capabilities.supports_extension(extension))
    })
}

/// Drives one of wgpu's native futures to completion.
///
/// They are already complete when returned on native targets, so pulling in an
/// async runtime for a single startup query would not earn its keep.
fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(value) => return value,
            std::task::Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// One frame's worth of dmabuf, as handed over by the browser engine.
///
/// Only single-plane RGB formats are described here. That is all an OSR page
/// produces — the multi-planar cases in the underlying API are for video.
pub struct DmabufFrame {
    /// Borrowed for the duration of the call only; this type never owns it.
    pub fd: RawFd,
    pub stride: u32,
    pub offset: u32,
    /// Where the page content starts inside the buffer.
    ///
    /// Non-zero while the browser's capture resolution is catching up with a
    /// resize: it letterboxes the content inside the frame, and copying from
    /// the buffer's origin would take the bars instead of the page.
    pub src_x: u32,
    pub src_y: u32,
    pub modifier: u64,
    /// Dimensions of the whole buffer, which is what gets imported. Larger
    /// than the content while a resize is settling.
    pub buffer_width: u32,
    pub buffer_height: u32,
    /// Dimensions of the page content within it — what we actually keep.
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

/// The GPU to import into, learned from the renderer rather than created here.
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Format for the texture we own. Chosen by the renderer, because only it
    /// knows whether the surface it draws into is sRGB — see `to_wgpu_format`
    /// in the shader widget. The imported frame keeps the browser's own
    /// format; copying between the two is legal because they differ only in
    /// sRGB-ness, and reinterpreting the bytes is exactly what we want.
    target_format: wgpu::TextureFormat,
}

/// The texture we own and copy frames into.
struct Target {
    texture: Arc<wgpu::Texture>,
    size: (u32, u32),
    format: wgpu::TextureFormat,
}

/// A page's rendered frames, delivered as GPU textures.
///
/// Shared between the browser's paint callback (which fills it) and the
/// renderer (which samples it), so every method takes `&self`.
#[derive(Default)]
pub struct AcceleratedSurface {
    gpu: Mutex<Option<Gpu>>,
    target: Mutex<Option<Target>>,
    /// The frame `target` held before the view last changed size — the page as
    /// it was at that size, kept so a view resized straight back to it can
    /// show it at once. See [`Self::recall`].
    previous: Mutex<Option<Target>>,
    /// Changes whenever the texture *identity* does, so a caller caching a bind
    /// group knows when to rebuild it. Frame contents changing does not change
    /// it — we copy into the same texture.
    ///
    /// Drawn from a process-wide counter rather than counting up per surface.
    /// The renderer keys its cached bind group on this value, and its pipeline
    /// storage is shared by every webview in the process, so two surfaces that
    /// both numbered their first texture "1" would look identical to it — the
    /// second would skip rebinding and draw the first one's page.
    generation: AtomicU64,
    /// Frames accepted so far. The host uses this to tell whether a redraw is
    /// worth scheduling.
    frames: AtomicU64,
    /// Time spent importing and copying, summed between reports.
    import_nanos: AtomicU64,
    /// Last frame size reported, packed as `(w << 32) | h`, so a size change
    /// can be logged — that is the signal that says whether the view settled
    /// at the size it was asked for.
    last_reported: AtomicU64,
    /// Whether a frame has ever arrived at the size the widget actually is.
    ///
    /// A browser view is created before anything knows how big it will be, and
    /// learns its scale only from the first rendered frame, so the first frames
    /// are the wrong size. Drawing them shows the page small in a corner and
    /// then jumping to fill — better to show nothing until it fits. Latched, so
    /// this only suppresses the opening frames: once a view has been the right
    /// size, later mismatches are resizes, where holding the last good frame
    /// beats blanking.
    settled: std::sync::atomic::AtomicBool,
    /// When the first frame arrived, so waiting for a correctly-sized one can
    /// be given up on. See [`Self::settle_deadline_passed`].
    first_frame_at: Mutex<Option<std::time::Instant>>,
    /// Latched once this surface's GPU can no longer be used.
    ///
    /// Shared with the device-lost callback registered in [`Self::attach_gpu`],
    /// which is why it is an `Arc` and not a plain flag.
    dead: Arc<std::sync::atomic::AtomicBool>,
    /// Consecutive frame-copy timeouts, reset by any copy that completes.
    timeouts: AtomicU64,
}

impl std::fmt::Debug for AcceleratedSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcceleratedSurface")
            .field("attached", &self.has_gpu())
            .field("frames", &self.frame_count())
            .finish()
    }
}

impl AcceleratedSurface {
    pub fn new() -> Self {
        Self::default()
    }

    /// Give the surface the GPU it should import into, and the format the
    /// renderer wants to sample.
    ///
    /// Called from the renderer, which is the only place a device exists. The
    /// first device wins — re-importing onto a different one mid-flight would
    /// invalidate every texture already handed out — but a later change of
    /// format is honoured, since that only means dropping our own texture and
    /// making the next frame rebuild it.
    pub fn attach_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) {
        let mut gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        match gpu.as_mut() {
            None => {
                // Once a device is lost every later call on it is fatal —
                // `poll` panics rather than returning an error — so learn
                // about it when it happens and stop touching it.
                let dead = Arc::clone(&self.dead);
                device.set_device_lost_callback(move |reason, message| {
                    log::error!("iced_webview: GPU device lost ({reason:?}): {message}");
                    dead.store(true, Ordering::Relaxed);
                });
                *gpu = Some(Gpu {
                    device: device.clone(),
                    queue: queue.clone(),
                    target_format,
                });
            }
            Some(existing) if existing.target_format != target_format => {
                existing.target_format = target_format;
                *self.target.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *self.previous.lock().unwrap_or_else(|e| e.into_inner()) = None;
                self.generation.store(next_generation(), Ordering::Relaxed);
            }
            Some(_) => {}
        }
    }

    /// Whether a device has been attached yet.
    ///
    /// Frames that arrive before the first render are dropped, so the engine
    /// uses this to know it must ask for a repaint once the GPU shows up.
    pub fn has_gpu(&self) -> bool {
        self.gpu.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Number of frames accepted so far.
    pub fn frame_count(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    /// Whether the page has ever been rendered at the size it is displayed at.
    ///
    /// False only for the first frames of a view's life; see [`Self::settled`].
    pub fn is_settled(&self) -> bool {
        self.settled.load(Ordering::Relaxed)
    }

    /// Whether to give up waiting for a correctly-sized frame and show what we
    /// have anyway.
    ///
    /// Suppressing the opening frames is only worth it because they are
    /// replaced within a few milliseconds. If a view somehow never reaches the
    /// size it is displayed at, a page drawn slightly wrong beats a permanently
    /// blank one.
    pub fn settle_deadline_passed(&self) -> bool {
        const GRACE: std::time::Duration = std::time::Duration::from_millis(750);
        let first = self
            .first_frame_at
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        first.is_some_and(|t| t.elapsed() > GRACE)
    }

    /// Record that the current frame matches the widget it is drawn into.
    pub fn mark_settled(&self) {
        if !self.settled.swap(true, Ordering::Relaxed) {
            // Worth one line: until this happens the view deliberately draws
            // nothing, so its absence is the explanation for a blank webview.
            log::debug!(
                "iced_webview: view settled at its display size after {} frame(s)",
                self.frame_count()
            );
        }
    }

    /// The texture to sample, with the generation it belongs to.
    pub fn current(&self) -> Option<(Arc<wgpu::Texture>, u64)> {
        let target = self.target.lock().unwrap_or_else(|e| e.into_inner());
        let target = target.as_ref()?;
        Some((
            Arc::clone(&target.texture),
            self.generation.load(Ordering::Relaxed),
        ))
    }

    /// Show the frame the view last had at `size` again, until the browser
    /// paints a fresh one. Answers whether there was one.
    ///
    /// A panel opening and closing under a view resizes it away and straight
    /// back, and until the browser repaints at the restored size all there is
    /// to show is the frame from the size in between. Anchored in a view too
    /// big for it, that is the top of the page over an empty strip — for a
    /// frame or two in the foreground, and for up to a second when the window
    /// is not being drawn often. The frame it had at this size is the page as
    /// it stood before the panel came, which is almost always the page as it
    /// stands now.
    ///
    /// "Almost": a page that has since changed shows its old self until the
    /// fresh frame lands, so a navigation must [`Self::forget_previous`].
    pub fn recall(&self, size: (u32, u32)) -> bool {
        let mut target = self.target.lock().unwrap_or_else(|e| e.into_inner());
        let mut previous = self.previous.lock().unwrap_or_else(|e| e.into_inner());
        if previous.as_ref().is_none_or(|p| p.size != size) {
            return false;
        }
        std::mem::swap(&mut *target, &mut *previous);
        self.generation.store(next_generation(), Ordering::Relaxed);
        true
    }

    /// Drop the frame kept for [`Self::recall`] — the page it shows is gone.
    pub fn forget_previous(&self) {
        *self.previous.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Whether the GPU path has been abandoned, because the device was lost
    /// or stopped retiring work. Frames are dropped from then on; the view
    /// keeps whatever it last drew.
    pub fn is_dead(&self) -> bool {
        self.dead.load(Ordering::Relaxed)
    }

    /// Wait for one frame copy to finish, bounded and without trusting the
    /// device to stay alive.
    ///
    /// This runs on the thread that also services Wayland, so neither failure
    /// mode may be left to `wgpu`'s defaults: an unbounded wait turns a wedged
    /// GPU into a frozen event loop, and `Device::poll` *panics* once the
    /// device is lost (anything that is not a timeout or a bad submission
    /// index reaches `handle_error_fatal`), which would abort the process from
    /// inside a paint callback.
    fn await_copy(&self, device: &wgpu::Device, submission: wgpu::SubmissionIndex) -> CopyWait {
        let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(FRAME_COPY_TIMEOUT),
            })
        }));

        match polled {
            Ok(Ok(_)) => {
                self.timeouts.store(0, Ordering::Relaxed);
                CopyWait::Done
            }
            Ok(Err(wgpu::PollError::Timeout)) => {
                let n = self.timeouts.fetch_add(1, Ordering::Relaxed) + 1;
                if n >= MAX_CONSECUTIVE_TIMEOUTS {
                    log::error!(
                        "iced_webview: the GPU stopped retiring browser frames \
                         ({n} consecutive timeouts); abandoning the GPU path"
                    );
                    CopyWait::Dead
                } else {
                    CopyWait::Retry
                }
            }
            Ok(Err(e)) => {
                log::warn!("iced_webview: waiting for the frame copy failed: {e:?}");
                CopyWait::Retry
            }
            Err(_) => {
                log::error!(
                    "iced_webview: the GPU device was lost while copying a browser \
                     frame; the view stops updating rather than taking the process down"
                );
                CopyWait::Dead
            }
        }
    }

    /// Import one frame and copy it into our own texture.
    ///
    /// Returns `false` if the frame could not be taken — no device yet, or the
    /// import failed — and the caller should fall back to the CPU path rather
    /// than show nothing.
    ///
    /// Blocks until the copy has executed. See the module docs: the caller's
    /// buffer goes back to the browser's pool as soon as this returns.
    pub fn accept_frame(&self, frame: &DmabufFrame) -> bool {
        if self.is_dead() {
            return false;
        }
        let gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(gpu) = gpu.as_ref() else {
            return false;
        };

        if frame.width == 0 || frame.height == 0 {
            return false;
        }

        // A buffer whose layout the compositor would not name cannot be
        // imported through the explicit-modifier path, which is the only one
        // wgpu offers — it would describe the memory wrongly rather than fail,
        // and the GPU faults on the first read. Observed for real under
        // `--ozone-platform=x11`, which hands over DRM_FORMAT_MOD_INVALID and
        // took out the whole device: amdgpu GPUVM page fault, coredump, gfx
        // ring reset, wgpu queue dead for the rest of the process.
        if frame.modifier == DRM_FORMAT_MOD_INVALID {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                log::warn!(
                    "iced_webview: browser frames arrived with an unspecified layout \
                     (DRM_FORMAT_MOD_INVALID) and cannot be imported; the view will \
                     stay blank"
                );
            }
            return false;
        }

        let started = std::time::Instant::now();

        // Vulkan takes ownership of the fd it imports, but this one belongs to
        // the browser's buffer pool. Hand the import a duplicate so closing it
        // does not close the pool's.
        let dup = match unsafe { BorrowedFd::borrow_raw(frame.fd) }.try_clone_to_owned() {
            Ok(fd) => fd,
            Err(e) => {
                log::warn!("iced_webview: could not dup dmabuf fd: {e}");
                return false;
            }
        };

        let Some(imported) = (unsafe { import_dmabuf(&gpu.device, dup, frame) }) else {
            return false;
        };

        let mut target = self.target.lock().unwrap_or_else(|e| e.into_inner());
        let needs_new = match target.as_ref() {
            Some(t) => t.size != (frame.width, frame.height) || t.format != gpu.target_format,
            None => true,
        };
        if needs_new {
            let replaced = target.replace(Target {
                texture: Arc::new(create_target(
                    &gpu.device,
                    frame.width,
                    frame.height,
                    gpu.target_format,
                )),
                size: (frame.width, frame.height),
                format: gpu.target_format,
            });
            // Kept rather than dropped, for `recall`. Not across a format
            // change, which leaves nothing that could be sampled as it was.
            if replaced
                .as_ref()
                .is_some_and(|r| r.format == gpu.target_format)
            {
                *self.previous.lock().unwrap_or_else(|e| e.into_inner()) = replaced;
            }
            // Identity changed — anything caching a view of it must rebuild.
            self.generation.store(next_generation(), Ordering::Relaxed);
        }
        let Some(dst) = target.as_ref() else {
            return false;
        };

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("accelerated_paint_copy"),
            });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &imported,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: frame.src_x,
                    y: frame.src_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &dst.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
        );
        let Some(submission) = gpu.queue.submit([encoder.finish()]) else {
            // wgpu has reported why it did not start; this frame takes the CPU path.
            return false;
        };

        // The imported texture aliases memory the browser is about to reuse,
        // so the copy has to be finished, not merely queued, before we return.
        match self.await_copy(&gpu.device, submission) {
            CopyWait::Done => {}
            CopyWait::Retry => return false,
            CopyWait::Dead => {
                self.dead.store(true, Ordering::Relaxed);
                return false;
            }
        }

        let n = self.frames.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            *self
                .first_frame_at
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
        }
        self.import_nanos
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);

        // Periodic rather than per-frame: the point is the steady-state cost,
        // and logging every frame would itself show up in it. The early
        // reports exist because a static page paints only a handful of times,
        // so a purely periodic one would never appear.
        let packed = ((frame.width as u64) << 32) | frame.height as u64;
        let resized = self.last_reported.swap(packed, Ordering::Relaxed) != packed;

        const REPORT_AT: [u64; 4] = [1, 10, 60, 120];
        if resized || REPORT_AT.contains(&n) || n.is_multiple_of(120) {
            let total = self.import_nanos.swap(0, Ordering::Relaxed);
            let window = if n <= 1 { 1 } else { n.min(120) };
            log::debug!(
                "iced_webview: gpu frame {n} {}x{} avg import+copy {:.2}ms \
                 (modifier {:#x}, stride {})",
                frame.width,
                frame.height,
                total as f64 / window as f64 / 1_000_000.0,
                frame.modifier,
                frame.stride,
            );
        }
        true
    }

    /// Take RGBA `pixels` as [`Self::accept_frame`] takes the browser's buffer, into a texture of
    /// their own.
    #[cfg(test)]
    pub fn accept_pixels(&self, pixels: &[u8], size: (u32, u32)) {
        let gpu = self.gpu.lock().unwrap();
        let gpu = gpu.as_ref().expect("drawn once, which attaches the GPU");
        let texture = create_target(&gpu.device, size.0, size.1, gpu.target_format);
        let mut pixels = pixels.to_vec();
        if gpu.target_format.remove_srgb_suffix() == wgpu::TextureFormat::Bgra8Unorm {
            pixels.chunks_mut(4).for_each(|pixel| pixel.swap(0, 2));
        }
        gpu.queue.write_texture(
            texture.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * size.0),
                rows_per_image: Some(size.1),
            },
            texture.size(),
        );
        *self.target.lock().unwrap() = Some(Target {
            texture: Arc::new(texture),
            size,
            format: gpu.target_format,
        });
        self.generation.store(next_generation(), Ordering::Relaxed);
        self.frames.fetch_add(1, Ordering::Relaxed);
    }
}

/// Our own copy of a frame, which outlives the browser's buffer.
fn create_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("accelerated_paint_target"),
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
    })
}

/// Wrap a dmabuf as a texture on `device`.
///
/// # Safety
///
/// `fd` must be a dmabuf matching `frame`'s dimensions, format and modifier.
/// Ownership of `fd` transfers to Vulkan, which closes it — including on the
/// failure paths below.
unsafe fn import_dmabuf(
    device: &wgpu::Device,
    fd: OwnedFd,
    frame: &DmabufFrame,
) -> Option<wgpu::Texture> {
    use wgpu::hal::api::Vulkan;

    // The import must describe the whole buffer, not just the part we keep —
    // the plane's stride belongs to the full width, and a sub-region copy
    // still reads through the full-size image.
    let size = wgpu::Extent3d {
        width: frame.buffer_width,
        height: frame.buffer_height,
        depth_or_array_layers: 1,
    };

    // The imported image is only ever a copy source; asking for more would
    // constrain which modifiers the driver accepts for no benefit.
    let hal_desc = wgpu::hal::TextureDescriptor {
        label: Some("accelerated_paint_import"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: frame.format,
        usage: wgpu::wgt::TextureUses::COPY_SRC,
        memory_flags: wgpu::hal::MemoryFlags::empty(),
        view_formats: Vec::new(),
        texture_binding_view_dimension: None,
    };

    let hal_texture = unsafe {
        let vk_device = device.as_hal::<Vulkan>()?;
        match vk_device.texture_from_dmabuf_fd(
            fd,
            &hal_desc,
            frame.modifier,
            frame.stride.into(),
            frame.offset.into(),
        ) {
            Ok(texture) => texture,
            Err(e) => {
                log::warn!(
                    "iced_webview: dmabuf import failed ({e:?}); \
                     {}x{} stride={} modifier={:#x}",
                    frame.width,
                    frame.height,
                    frame.stride,
                    frame.modifier
                );
                return None;
            }
        }
    };

    Some(unsafe {
        device.create_texture_from_hal::<Vulkan>(
            hal_texture,
            &wgpu::TextureDescriptor {
                label: Some("accelerated_paint_import"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: frame.format,
                usage: wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::TextureUses::UNINITIALIZED,
            true,
        )
    })
}

#[cfg(test)]
mod gpu_survey_tests {
    use super::super::display_gpu::fake_sysfs::{card_device, FakeSysfs};
    use super::super::display_gpu::{display_driver_in, DisplayDriver};
    use super::{GpuSurvey, SurveyedGpu};

    const MESA: SurveyedGpu = SurveyedGpu {
        software: false,
        imports_dmabuf: true,
        nvidia_driver: false,
    };
    const LLVMPIPE: SurveyedGpu = SurveyedGpu {
        software: true,
        imports_dmabuf: true,
        nvidia_driver: false,
    };
    const NVIDIA: SurveyedGpu = SurveyedGpu {
        software: false,
        imports_dmabuf: true,
        nvidia_driver: true,
    };

    #[test]
    fn a_gpu_that_imports_dmabufs_shares_frames() {
        let survey = GpuSurvey::of(&[MESA]);
        assert!(survey.shares_frames);
        assert!(!survey.nvidia_driver);
    }

    #[test]
    fn nvidias_driver_does_not_share_frames_though_it_imports_them() {
        let survey = GpuSurvey::of(&[NVIDIA]);
        assert!(!survey.shares_frames);
        assert!(survey.nvidia_driver);
    }

    #[test]
    fn another_gpu_beside_nvidias_still_shares_frames() {
        let survey = GpuSurvey::of(&[NVIDIA, MESA]);
        assert!(survey.shares_frames);
        assert!(survey.nvidia_driver);
    }

    #[test]
    fn a_software_renderer_beside_nvidias_driver_shares_nothing() {
        let survey = GpuSurvey::of(&[LLVMPIPE, NVIDIA]);
        assert!(!survey.shares_frames);
        assert!(survey.nvidia_driver);
    }

    #[test]
    fn a_software_renderer_alone_shares_nothing() {
        assert_eq!(GpuSurvey::of(&[LLVMPIPE]), GpuSurvey::default());
    }

    #[test]
    fn no_gpu_shares_nothing() {
        assert_eq!(GpuSurvey::of(&[]), GpuSurvey::default());
    }

    /// The survey of `gpus` on the machine `sysfs`, whose compositor reports
    /// `main_device`.
    fn survey(gpus: &[SurveyedGpu], sysfs: &FakeSysfs, main_device: Option<u64>) -> GpuSurvey {
        GpuSurvey::of(gpus).shown_on(display_driver_in(sysfs.path(), main_device))
    }

    #[test]
    fn a_laptop_with_its_panel_on_the_igpu_shares_frames() {
        let sysfs = FakeSysfs::new()
            .card(0, "i915")
            .card(1, "nvidia")
            .connector(0, "eDP-1", true, true)
            .connector(1, "HDMI-A-1", false, false);
        let survey = survey(&[NVIDIA, MESA], &sysfs, Some(card_device(0)));
        assert!(survey.shares_frames);
        assert!(survey.nvidia_driver);
        assert!(!survey.nvidia_display);
    }

    #[test]
    fn a_desktop_with_its_monitors_on_nvidia_shares_nothing() {
        let sysfs = FakeSysfs::new()
            .card(0, "amdgpu")
            .card(1, "nvidia")
            .connector(0, "HDMI-A-1", false, true)
            .connector(1, "DP-1", true, true)
            .connector(1, "DP-2", true, true);
        for main_device in [Some(card_device(1)), Some(card_device(0)), None] {
            let survey = survey(&[MESA, NVIDIA], &sysfs, main_device);
            assert!(!survey.shares_frames, "main device {main_device:?}");
            assert!(survey.nvidia_display);
        }
    }

    #[test]
    fn monitors_on_both_gpus_take_the_nvidia_safe_path() {
        let sysfs = FakeSysfs::new()
            .card(0, "xe")
            .card(1, "nvidia")
            .connector(0, "eDP-1", true, true)
            .connector(1, "DP-1", true, true);
        let survey = survey(&[MESA, NVIDIA], &sysfs, Some(card_device(0)));
        assert!(!survey.shares_frames);
        assert!(survey.nvidia_display);
    }

    #[test]
    fn an_igpu_alone_shares_frames() {
        let sysfs = FakeSysfs::new()
            .card(1, "amdgpu")
            .connector(1, "DP-1", true, true);
        let survey = survey(&[MESA, LLVMPIPE], &sysfs, Some(card_device(1)));
        assert_eq!(
            survey,
            GpuSurvey {
                shares_frames: true,
                nvidia_driver: false,
                nvidia_display: false,
            }
        );
    }

    #[test]
    fn a_vm_with_only_lavapipe_shares_nothing() {
        let sysfs = FakeSysfs::new()
            .card(0, "virtio_gpu")
            .connector(0, "Virtual-1", true, true);
        assert_eq!(
            display_driver_in(sysfs.path(), Some(card_device(0))),
            DisplayDriver::Other
        );
        assert_eq!(
            survey(&[LLVMPIPE], &sysfs, Some(card_device(0))),
            GpuSurvey::default()
        );
    }

    #[test]
    fn without_word_of_the_screens_the_gpus_decide() {
        let sysfs = FakeSysfs::new().card(0, "i915").card(1, "nvidia");
        assert_eq!(
            survey(&[NVIDIA, MESA], &sysfs, None),
            GpuSurvey::of(&[NVIDIA, MESA])
        );
    }
}
