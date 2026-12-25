//! The browser's files, read before it starts.
//!
//! The first view starts the browser on the host's own thread, which waits there for each part of
//! a file that is not in memory yet: four seconds from a cold drive, and half a minute from a busy
//! one, in which the host's window stands still.

use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::OnceLock;

use iced::futures::channel::oneshot;
use iced::Task;

/// What Chromium opens as it starts, in its own folder. One that is not there is not needed.
const FILES: [&str; 10] = [
    "libcef.so",
    "icudtl.dat",
    "v8_context_snapshot.bin",
    "resources.pak",
    "chrome_100_percent.pak",
    "chrome_200_percent.pak",
    "locales/en-US.pak",
    "libEGL.so",
    "libGLESv2.so",
    "libvulkan.so.1",
];

static READ: OnceLock<()> = OnceLock::new();

/// Reads the browser's files on a thread of its own.
///
/// The task is done once they are in memory, which is at once from the second time on. Create the
/// first view only then, and show something else until it is there.
pub fn read_browser_files() -> Task<()> {
    if READ.get().is_some() {
        return Task::done(());
    }
    on_a_thread(|| {
        // A second caller waits here for the first one's reading.
        READ.get_or_init(|| {
            if let Some(dir) = cef::sys::get_cef_dir() {
                let bytes = read_files(&dir);
                log::debug!("iced_webview: read {bytes} bytes of the browser's files");
            }
        });
    })
}

/// Runs `read` on a thread of its own; the task is done with it.
fn on_a_thread(read: impl FnOnce() + Send + 'static) -> Task<()> {
    let (done, is_read) = oneshot::channel();
    let thread = std::thread::Builder::new().name("webview-files".into());
    let started = thread.spawn(move || {
        read();
        let _ = done.send(());
    });
    if let Err(e) = started {
        log::warn!("iced_webview: the browser's files are not read ahead: {e}");
    }
    // Also done when there was no thread: its sender is gone.
    Task::future(async move { _ = is_read.await })
}

/// Reads what is there of [`FILES`], and answers how much that was.
fn read_files(dir: &Path) -> u64 {
    FILES
        .iter()
        .filter_map(|name| {
            let mut file = File::open(dir.join(name)).ok()?;
            io::copy(&mut file, &mut io::sink()).ok()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::futures::{FutureExt, StreamExt};
    use iced_test::runtime::task;

    #[test]
    fn only_the_browsers_own_files_are_read() {
        let dir = std::env::temp_dir().join(format!("webview-files-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("locales")).unwrap();
        for (name, length) in [
            ("libcef.so", 300_000),
            ("locales/en-US.pak", 5_000),
            ("somebody-elses.so", 70_000),
        ] {
            std::fs::write(dir.join(name), vec![1; length]).unwrap();
        }
        let read = read_files(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(read, 305_000);
        assert_eq!(read_files(&dir), 0, "a folder that is not there");
    }

    #[test]
    fn the_host_goes_on_while_a_drive_is_slow() {
        let (drive, slow) = std::sync::mpsc::channel();
        let read = on_a_thread(move || slow.recv().expect("the drive's answer"));
        let mut read = task::into_stream(read).expect("a task");
        assert!(read.next().now_or_never().is_none(), "still reading");
        drive.send(()).unwrap();
        assert!(iced::futures::executor::block_on(read.next()).is_some());
    }

    #[test]
    fn a_second_call_has_nothing_to_wait_for() {
        let mut first = task::into_stream(read_browser_files()).expect("a task");
        assert!(iced::futures::executor::block_on(first.next()).is_some());
        let mut second = task::into_stream(read_browser_files()).expect("a task");
        assert!(second.next().now_or_never().flatten().is_some());
    }
}
