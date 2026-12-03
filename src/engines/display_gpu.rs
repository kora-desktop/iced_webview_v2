//! Which GPU shows the screens a web view can appear on.
//!
//! Having NVIDIA's driver somewhere on the machine is not what decides how
//! browser frames reach the host: a laptop draws its panel on the CPU's own GPU
//! and keeps NVIDIA's for offload, while a desktop with its monitors on the
//! NVIDIA card also has the CPU's GPU switched on. What decides it is the GPU
//! the compositor draws with and the GPUs the screens hang off.
//!
//! The compositor says which GPU it draws with in the `linux-dmabuf` (version
//! 4) default feedback's main device. Which screens are lit comes from sysfs:
//! every `cardN-<connector>` that is connected and enabled, mapped to its
//! card's kernel driver.

use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};

use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::wl_registry;
use wayland_client::{Connection, Dispatch, QueueHandle};
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_dmabuf_feedback_v1::{self, ZwpLinuxDmabufFeedbackV1},
    zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
};

/// Which kind of driver draws what the user sees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisplayDriver {
    /// Neither the compositor nor sysfs said.
    #[default]
    Unknown,
    /// NVIDIA's own kernel driver draws the screens, or some of them.
    Nvidia,
    /// Another driver (Mesa's `amdgpu`, `i915`, `xe`, `nouveau`, a VM's)
    /// draws them all.
    Other,
}

/// Ask the compositor and sysfs which driver draws the screens.
pub fn display_driver() -> DisplayDriver {
    display_driver_in(Path::new("/sys"), compositor_main_device())
}

/// [`display_driver`] against the sysfs tree at `sysfs`, given the main device
/// the compositor reported.
pub(crate) fn display_driver_in(sysfs: &Path, main_device: Option<u64>) -> DisplayDriver {
    let main_driver = main_device.and_then(|dev| driver_of_device(sysfs, dev));
    let lit = lit_screen_drivers(sysfs);
    log::debug!(
        "iced_webview: compositor draws on {}, lit screens on {lit:?}",
        main_driver.as_deref().unwrap_or("an unknown driver")
    );
    decide(main_driver.as_deref(), &lit)
}

/// The decision, from the compositor's driver and the drivers of lit screens.
fn decide(main_driver: Option<&str>, lit: &[String]) -> DisplayDriver {
    // The compositor allocates and composites on its main device, and so does
    // Chromium's Wayland platform.
    if main_driver.is_some_and(is_nvidia) {
        return DisplayDriver::Nvidia;
    }
    // A screen on NVIDIA's card is drawn by NVIDIA's driver even when the
    // compositor composites on another GPU. With screens on both, the window
    // may land on either, and which one is not known when the path is chosen:
    // the choice is made once, before the first browser exists.
    if lit.iter().any(|driver| is_nvidia(driver)) {
        return DisplayDriver::Nvidia;
    }
    if !lit.is_empty() || main_driver.is_some() {
        return DisplayDriver::Other;
    }
    DisplayDriver::Unknown
}

/// NVIDIA's own kernel driver, as opposed to `nouveau` or `nova`, which work
/// with Mesa.
fn is_nvidia(driver: &str) -> bool {
    matches!(driver, "nvidia" | "nvidia-drm")
}

/// The kernel driver of the DRM node whose device number is `dev`.
fn driver_of_device(sysfs: &Path, dev: u64) -> Option<String> {
    let wanted = format!("{}:{}", libc::major(dev), libc::minor(dev));
    std::fs::read_dir(sysfs.join("class/drm"))
        .ok()?
        .flatten()
        .find(|node| {
            std::fs::read_to_string(node.path().join("dev"))
                .is_ok_and(|number| number.trim() == wanted)
        })
        .and_then(|node| driver_of(&node.path()))
}

/// The drivers of the cards behind every connected, enabled connector.
fn lit_screen_drivers(sysfs: &Path) -> Vec<String> {
    let drm = sysfs.join("class/drm");
    let Ok(nodes) = std::fs::read_dir(&drm) else {
        return Vec::new();
    };
    let mut drivers: Vec<String> = nodes
        .flatten()
        .filter_map(|node| {
            let name = node.file_name().into_string().ok()?;
            let (card, _connector) = name.split_once('-')?;
            let read = |file: &str| std::fs::read_to_string(node.path().join(file));
            let lit = read("status").is_ok_and(|s| s.trim() == "connected")
                && read("enabled").is_ok_and(|s| s.trim() == "enabled");
            lit.then(|| driver_of(&drm.join(card))).flatten()
        })
        .collect();
    drivers.sort();
    drivers.dedup();
    drivers
}

/// The kernel driver bound to the device behind a `/sys/class/drm` node.
fn driver_of(node: &Path) -> Option<String> {
    let driver = std::fs::read_link(node.join("device/driver")).ok()?;
    Some(driver.file_name()?.to_string_lossy().into_owned())
}

/// The device the compositor composites on, from its `linux-dmabuf` default
/// feedback, or `None` if it does not say.
fn compositor_main_device() -> Option<u64> {
    // Not `Connection::connect_to_env`: it would take `WAYLAND_SOCKET`, the
    // host's own connection, when one was handed down.
    let socket = UnixStream::connect(wayland_socket_path()?).ok()?;
    let conn = Connection::from_socket(socket).ok()?;
    let (globals, mut queue) = registry_queue_init::<Feedback>(&conn).ok()?;
    let qh = queue.handle();
    // Feedback arrived with version 4.
    let dmabuf: ZwpLinuxDmabufV1 = globals.bind(&qh, 4..=4, ()).ok()?;
    let feedback = dmabuf.get_default_feedback(&qh, ());
    let mut state = Feedback::default();
    while !state.done {
        queue.blocking_dispatch(&mut state).ok()?;
    }
    feedback.destroy();
    dmabuf.destroy();
    let _ = conn.flush();
    state.main_device
}

/// Where `WAYLAND_DISPLAY` points.
fn wayland_socket_path() -> Option<PathBuf> {
    let display = PathBuf::from(std::env::var_os("WAYLAND_DISPLAY")?);
    if display.is_absolute() {
        return Some(display);
    }
    Some(PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR")?).join(display))
}

/// A `dev_t` as the feedback's `main_device` carries it: in the compositor's
/// byte order, which is ours.
fn device_number(bytes: &[u8]) -> Option<u64> {
    match bytes.len() {
        8 => Some(u64::from_ne_bytes(bytes.try_into().ok()?)),
        4 => Some(u32::from_ne_bytes(bytes.try_into().ok()?).into()),
        _ => None,
    }
}

/// What the default feedback has said so far.
#[derive(Default)]
struct Feedback {
    main_device: Option<u64>,
    done: bool,
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for Feedback {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpLinuxDmabufV1, ()> for Feedback {
    fn event(
        _: &mut Self,
        _: &ZwpLinuxDmabufV1,
        _: <ZwpLinuxDmabufV1 as wayland_client::Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpLinuxDmabufFeedbackV1, ()> for Feedback {
    fn event(
        state: &mut Self,
        _: &ZwpLinuxDmabufFeedbackV1,
        event: zwp_linux_dmabuf_feedback_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwp_linux_dmabuf_feedback_v1::Event::MainDevice { device } => {
                state.main_device = device_number(&device);
            }
            zwp_linux_dmabuf_feedback_v1::Event::Done => state.done = true,
            _ => {}
        }
    }
}

/// A sysfs tree to point the survey at in tests.
#[cfg(test)]
pub(crate) mod fake_sysfs {
    use std::path::{Path, PathBuf};

    /// A sysfs root under the temporary directory, removed on drop.
    pub(crate) struct FakeSysfs(PathBuf);

    impl FakeSysfs {
        pub(crate) fn new() -> Self {
            use std::sync::atomic::{AtomicU32, Ordering};
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let root = std::env::temp_dir().join(format!(
                "iced-webview-sysfs-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(root.join("class/drm")).unwrap();
            Self(root)
        }

        pub(crate) fn path(&self) -> &Path {
            &self.0
        }

        /// Card `n`, with primary node `226:n`, bound to `driver`.
        pub(crate) fn card(self, n: u32, driver: &str) -> Self {
            let card = self.0.join(format!("class/drm/card{n}"));
            std::fs::create_dir_all(card.join("device")).unwrap();
            std::fs::write(card.join("dev"), format!("226:{n}\n")).unwrap();
            std::os::unix::fs::symlink(
                format!("../../../bus/pci/drivers/{driver}"),
                card.join("device/driver"),
            )
            .unwrap();
            self
        }

        /// A connector of card `n`, plugged in or not, enabled or not.
        pub(crate) fn connector(self, n: u32, name: &str, connected: bool, enabled: bool) -> Self {
            let connector = self.0.join(format!("class/drm/card{n}-{name}"));
            std::fs::create_dir_all(&connector).unwrap();
            let status = if connected {
                "connected"
            } else {
                "disconnected"
            };
            std::fs::write(connector.join("status"), format!("{status}\n")).unwrap();
            let enabled = if enabled { "enabled" } else { "disabled" };
            std::fs::write(connector.join("enabled"), format!("{enabled}\n")).unwrap();
            self
        }
    }

    impl Drop for FakeSysfs {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The `dev_t` of card `n`'s primary node, as the compositor sends it.
    pub(crate) fn card_device(n: u32) -> u64 {
        libc::makedev(226, n)
    }
}

#[cfg(test)]
mod tests {
    use super::fake_sysfs::{card_device, FakeSysfs};
    use super::*;

    #[test]
    fn the_main_device_is_read_in_the_compositors_byte_order() {
        let dev = card_device(1);
        assert_eq!(device_number(&dev.to_ne_bytes()), Some(dev));
        assert_eq!(device_number(&(dev as u32).to_ne_bytes()), Some(dev));
        assert_eq!(device_number(&[1, 2, 3]), None);
    }

    #[test]
    fn the_main_device_maps_to_its_cards_driver() {
        let sysfs = FakeSysfs::new().card(0, "amdgpu").card(1, "nvidia");
        assert_eq!(
            driver_of_device(sysfs.path(), card_device(1)).as_deref(),
            Some("nvidia")
        );
        assert_eq!(
            driver_of_device(sysfs.path(), card_device(0)).as_deref(),
            Some("amdgpu")
        );
        assert_eq!(driver_of_device(sysfs.path(), card_device(7)), None);
    }

    #[test]
    fn only_connected_enabled_connectors_count() {
        let sysfs = FakeSysfs::new()
            .card(0, "i915")
            .card(1, "nvidia")
            .connector(0, "eDP-1", true, true)
            .connector(1, "HDMI-A-1", false, false)
            .connector(1, "DP-1", true, false);
        assert_eq!(lit_screen_drivers(sysfs.path()), ["i915"]);
    }

    #[test]
    fn a_compositor_on_nvidia_is_nvidia_whatever_the_screens() {
        let sysfs = FakeSysfs::new()
            .card(0, "amdgpu")
            .card(1, "nvidia")
            .connector(0, "DP-1", true, true);
        assert_eq!(
            display_driver_in(sysfs.path(), Some(card_device(1))),
            DisplayDriver::Nvidia
        );
    }

    #[test]
    fn nouveau_is_not_nvidias_driver() {
        let sysfs = FakeSysfs::new()
            .card(0, "nouveau")
            .connector(0, "DP-1", true, true);
        assert_eq!(
            display_driver_in(sysfs.path(), Some(card_device(0))),
            DisplayDriver::Other
        );
    }

    #[test]
    fn no_connectors_and_no_compositor_say_nothing() {
        let sysfs = FakeSysfs::new().card(0, "amdgpu").card(1, "nvidia");
        assert_eq!(
            display_driver_in(sysfs.path(), None),
            DisplayDriver::Unknown
        );
        assert_eq!(
            display_driver_in(Path::new("/nonexistent"), None),
            DisplayDriver::Unknown
        );
    }

    #[test]
    fn the_compositor_alone_is_enough() {
        let sysfs = FakeSysfs::new().card(0, "xe");
        assert_eq!(
            display_driver_in(sysfs.path(), Some(card_device(0))),
            DisplayDriver::Other
        );
    }
}
