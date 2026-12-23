//! When a page needs its host.
//!
//! A host that pumps the browser on every frame of its window also draws that window on every
//! frame, for a page that never moves. The browser says when it has work, and its paint handler
//! says when the page changed, so nothing has to be asked on a guess:
//!
//! - The browser names the time of its next work. It is given a turn then, on the thread it was
//!   started on, and the window is not drawn for that alone.
//! - A turn ends after 10 ms, and the browser does not say when it left work behind. So each turn
//!   is followed by another before long, until the browser has been quiet for a while.
//! - A turn that changed what the host shows, or ends a wait the view set itself (a frame owed
//!   after a resize), asks the host for one update.
//! - A painted frame waits until the window has drawn the one before it, so a page never runs
//!   ahead of a window the compositor holds back.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use iced::futures::channel::mpsc;
use iced::{window, Task};

/// How long a frame may wait to be drawn before its view counts as out of sight.
const OUT_OF_SIGHT: Duration = Duration::from_secs(1);
/// The longest between two turns of a busy browser: CEF's own external pump waits no longer.
const NEXT_TURN: Duration = Duration::from_millis(33);
/// How long the browser is busy for after it last asked for a turn or changed a page.
const BUSY: Duration = Duration::from_secs(1);
/// The longest between two turns of a quiet browser. One with nothing to do takes under 1 ms.
const NEXT_QUIET_TURN: Duration = Duration::from_secs(1);

/// One webview's place on the board. Clones are the same place.
#[derive(Clone, Debug)]
pub struct PageClock(Arc<Place>);

#[derive(Debug)]
struct Place(u64);

impl Drop for Place {
    fn drop(&mut self) {
        // Its sender goes with it, which ends the task that follows the page.
        board().views.remove(&self.0);
    }
}

#[derive(Default)]
struct Board {
    /// When the browser asked for a turn. It is one browser for all views.
    work: BTreeSet<Instant>,
    /// When it gets a turn though it did not ask, for the work the last one may have left.
    follow_up: Option<Instant>,
    /// When it last asked for a turn or changed a page.
    busy: Option<Instant>,
    views: HashMap<u64, View>,
    running: bool,
}

impl Board {
    /// When the browser next gets a turn.
    fn work_at(&self) -> Option<Instant> {
        self.work
            .first()
            .copied()
            .into_iter()
            .chain(self.follow_up)
            .min()
    }

    /// A turn begins at `now`: what the browser asked for by then is about to be done.
    fn turn_begins(&mut self, now: Instant) {
        self.follow_up = None;
        while self.work.first().is_some_and(|at| *at <= now) {
            self.work.pop_first();
            self.busy = Some(now);
        }
    }

    /// A turn ended at `now`, perhaps with work left.
    fn turn_ended(&mut self, now: Instant) {
        let quiet = self
            .busy
            .map_or(BUSY, |busy| now.saturating_duration_since(busy));
        // The longer it has been quiet, the longer the wait: 33 ms, then up to a second.
        let over = quiet.saturating_sub(BUSY);
        self.follow_up = Some(now + (NEXT_TURN + over).min(NEXT_QUIET_TURN));
    }
}

/// What one webview waits for.
#[derive(Default)]
struct View {
    turns: Option<mpsc::UnboundedSender<()>>,
    /// A turn is on its way, or the update it asked for: another would say nothing new.
    sent: bool,
    /// Something other than a frame is there for the host: a title, an answer, the GPU.
    news: Option<Instant>,
    painted: Option<Instant>,
    /// When the view wants an update whatever the page does.
    look_at: Option<Instant>,
    /// When the frame the window has yet to draw was handed over.
    undrawn: Option<Instant>,
    out_of_sight: bool,
}

impl View {
    /// When the page's last frame may be handed over, if one waits.
    fn frame_at(&self) -> Option<Instant> {
        let painted = self.painted?;
        match self.undrawn {
            _ if self.out_of_sight => None,
            Some(handed) => Some(painted.max(handed + OUT_OF_SIGHT)),
            None => Some(painted),
        }
    }

    /// When the host next has something to take over.
    fn update_at(&self) -> Option<Instant> {
        [self.news, self.look_at, self.frame_at()]
            .into_iter()
            .flatten()
            .min()
    }

    /// When this view next needs a turn, with the browser's own work due at `work`.
    fn turn_at(&self, work: Option<Instant>) -> Option<Instant> {
        if self.sent || self.turns.is_none() {
            return None;
        }
        self.update_at().into_iter().chain(work).min()
    }

    /// Whether the host has something to take over at `now`.
    fn has_update(&self, now: Instant) -> bool {
        self.update_at().is_some_and(|at| at <= now)
    }
}

static BOARD: LazyLock<Mutex<Board>> = LazyLock::new(Mutex::default);
static CHANGED: Condvar = Condvar::new();

fn board() -> MutexGuard<'static, Board> {
    BOARD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The browser asks for a turn in `delay`. It may ask from any thread.
pub(crate) fn work_in(delay: Duration) {
    let now = Instant::now();
    let mut board = board();
    // Its loop asks for one turn per task: the first stands for all that are due.
    if delay.is_zero() && board.work.first().is_some_and(|at| *at <= now) {
        return;
    }
    board.work.insert(now + delay);
    CHANGED.notify_all();
}

/// Runs one of the browser's turns. What it asked for is taken off the board before the turn, since
/// it asks for the next one from inside it.
pub(crate) fn turn(browser: impl FnOnce()) {
    board().turn_begins(Instant::now());
    browser();
    board().turn_ended(Instant::now());
    CHANGED.notify_all();
}

fn change_view(id: u64, change: impl FnOnce(&mut View)) {
    if let Some(view) = board().views.get_mut(&id) {
        change(view);
    }
    CHANGED.notify_all();
}

/// Lets the browser work, and answers whether the host of view `id` has something to take over.
fn take_turn(id: u64, browser: fn()) -> bool {
    browser();
    let mut has_update = false;
    change_view(id, |view| {
        has_update = view.has_update(Instant::now());
        view.sent = has_update;
    });
    has_update
}

/// Sends each view its turn when it is due.
fn run() {
    let mut board = board();
    loop {
        let now = Instant::now();
        let work = board.work_at();
        let mut next: Option<Instant> = None;
        for view in board.views.values_mut() {
            let Some(at) = view.turn_at(work) else {
                continue;
            };
            if at > now {
                next = Some(next.map_or(at, |next| next.min(at)));
            } else if let Some(turns) = &view.turns {
                view.sent = turns.unbounded_send(()).is_ok();
                if !view.sent {
                    view.turns = None;
                }
            }
        }
        board = match next {
            Some(at) => {
                CHANGED
                    .wait_timeout(board, at.saturating_duration_since(now))
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            }
            None => CHANGED.wait(board).unwrap_or_else(PoisonError::into_inner),
        };
    }
}

impl Default for PageClock {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        board().views.insert(id, View::default());
        Self(Arc::new(Place(id)))
    }
}

impl PageClock {
    /// Follows the page for as long as the view is there: `window` lends the browser its thread
    /// at each turn, and `update` is the message for a turn that has something for the host.
    pub(crate) fn follow<Message: Send + 'static>(
        &self,
        window: window::Id,
        browser: fn(),
        update: impl Fn() -> Message + Clone + Send + 'static,
    ) -> Task<Message> {
        // The number only: a task that held the clock would keep the view's place for ever.
        let id = self.0 .0;
        Task::run(self.turns(), |()| ()).then(move |()| {
            let update = update.clone();
            window::run(window, move |_| take_turn(id, browser)).then(move |has_update| {
                if has_update {
                    Task::done(update())
                } else {
                    Task::none()
                }
            })
        })
    }

    /// The turns this view is due, until the view is gone. Each is owed a [`take_turn`].
    fn turns(&self) -> mpsc::UnboundedReceiver<()> {
        let (send, turns) = mpsc::unbounded();
        self.change(|view| {
            view.turns = Some(send);
            view.sent = false;
        });
        let mut board = board();
        if !std::mem::replace(&mut board.running, true) {
            let thread = std::thread::Builder::new().name("page-clock".into());
            if let Err(e) = thread.spawn(run) {
                log::error!("iced_webview: pages will not move by themselves: {e}");
                board.running = false;
            }
        }
        turns
    }

    /// There is something other than a frame for the host.
    pub(crate) fn tell(&self) {
        board().busy = Some(Instant::now());
        self.change(|view| _ = view.news.get_or_insert_with(Instant::now));
    }

    /// The page painted.
    pub(crate) fn painted(&self) {
        board().busy = Some(Instant::now());
        self.change(|view| _ = view.painted.get_or_insert_with(Instant::now));
    }

    /// The host's update begins. What the page says from here on is for the next one.
    pub(crate) fn update_begins(&self) {
        self.change(|view| {
            view.news = None;
            view.look_at = None;
            view.sent = false;
        });
    }

    /// The host has taken over whatever was painted.
    pub(crate) fn frames_taken(&self) {
        self.change(|view| {
            // Late already: whatever is painted from here on waits for the window.
            view.out_of_sight |= view.turns.is_some()
                && view.painted.is_some()
                && (view.undrawn).is_some_and(|handed| Instant::now() >= handed + OUT_OF_SIGHT);
            view.painted = None;
        });
    }

    /// The host was given a new frame to draw.
    pub(crate) fn handed(&self) {
        self.change(|view| _ = view.undrawn.get_or_insert_with(Instant::now));
    }

    /// Update the host at `at`, whatever the page does until then.
    pub(crate) fn look_at(&self, at: Instant) {
        self.change(|view| view.look_at = Some(view.look_at.map_or(at, |set| set.min(at))));
    }

    /// The window drew the view.
    pub(crate) fn drawn(&self) {
        if !self.read(|view| view.undrawn.is_some()) {
            return;
        }
        self.change(|view| {
            view.undrawn = None;
            if std::mem::take(&mut view.out_of_sight) {
                view.news.get_or_insert_with(Instant::now);
            }
        });
    }

    /// Whether the window has stopped drawing this view while its page goes on painting.
    pub(crate) fn is_out_of_sight(&self) -> bool {
        self.read(|view| view.out_of_sight)
    }

    fn change(&self, change: impl FnOnce(&mut View)) {
        change_view(self.0 .0, change);
    }

    fn read(&self, read: impl FnOnce(&View) -> bool) -> bool {
        board().views.get(&self.0 .0).is_some_and(read)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::futures::{FutureExt, StreamExt};

    fn followed() -> (View, mpsc::UnboundedReceiver<()>) {
        let (send, turns) = mpsc::unbounded();
        let view = View {
            turns: Some(send),
            ..View::default()
        };
        (view, turns)
    }

    const SOON: Duration = Duration::from_millis(5);

    #[test]
    fn a_page_with_nothing_to_do_asks_for_no_turn() {
        let (view, _turns) = followed();
        assert_eq!(view.turn_at(None), None);
    }

    #[test]
    fn the_browsers_work_is_a_turn_but_no_update() {
        let (view, _turns) = followed();
        let now = Instant::now();
        assert_eq!(view.turn_at(Some(now)), Some(now));
        assert!(!view.has_update(now));
    }

    #[test]
    fn a_turn_the_browser_did_not_ask_for_follows_each_one() {
        let start = Instant::now();
        let mut board = Board::default();
        board.work.insert(start);
        board.turn_begins(start);
        assert_eq!(board.work_at(), None);
        board.turn_ended(start + SOON);
        assert_eq!(board.work_at(), Some(start + SOON + NEXT_TURN));

        // The browser may still ask for one sooner.
        board.work.insert(start + 2 * SOON);
        assert_eq!(board.work_at(), Some(start + 2 * SOON));
    }

    #[test]
    fn a_quiet_browser_gets_a_turn_a_second_and_a_busy_one_thirty() {
        let start = Instant::now();
        let mut board = Board::default();
        board.work.insert(start);
        let mut now = start;
        let mut turns = Vec::new();
        while now < start + 20 * BUSY {
            board.turn_begins(now);
            board.turn_ended(now);
            now = board.work_at().expect("another turn");
            turns.push(now);
        }
        let between = |from: u32, to: u32| {
            let of = start + from * BUSY..start + to * BUSY;
            turns.iter().filter(|at| of.contains(at)).count()
        };
        assert!((29..=31).contains(&between(0, 1)), "{}", between(0, 1));
        assert!((9..=11).contains(&between(10, 20)), "{}", between(10, 20));
    }

    #[test]
    fn a_frame_waits_for_the_one_before_it_to_be_drawn() {
        let (mut view, _turns) = followed();
        let now = Instant::now();
        view.painted = Some(now);
        assert!(view.has_update(now));

        view.undrawn = Some(now);
        assert!(!view.has_update(now + SOON));
        assert!(view.has_update(now + OUT_OF_SIGHT));

        view.undrawn = None;
        assert!(view.has_update(now + SOON));
    }

    #[test]
    fn a_view_out_of_sight_is_handed_no_frames_but_hears_the_rest() {
        let (mut view, _turns) = followed();
        let now = Instant::now();
        view.painted = Some(now);
        view.undrawn = Some(now);
        view.out_of_sight = true;
        assert!(!view.has_update(now + 2 * OUT_OF_SIGHT));

        view.news = Some(now);
        assert!(view.has_update(now));
    }

    #[test]
    fn a_wait_the_view_set_itself_ends_even_in_a_window_held_back() {
        let (mut view, _turns) = followed();
        let now = Instant::now();
        view.undrawn = Some(now);
        view.look_at = Some(now + SOON);
        assert_eq!(view.turn_at(None), Some(now + SOON));
    }

    #[test]
    fn what_a_page_says_during_an_update_is_for_the_next_one() {
        let clock = PageClock::default();
        clock.tell();
        clock.update_begins();
        clock.tell();
        clock.painted();
        clock.frames_taken();
        assert!(clock.read(|view| view.news.is_some() && view.painted.is_none()));
    }

    #[test]
    fn the_turns_end_with_the_view() {
        let clock = PageClock::default();
        let mut turns = clock.turns();
        drop(clock);
        assert_eq!(turns.next().now_or_never(), Some(None));
    }
}
