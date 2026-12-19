use crate::{IoResult, Result};
#[cfg(not(tola_file))]
use std::collections::BTreeMap;
use std::sync::{Mutex, mpsc};
use std::thread;

pub(super) fn width(requested: usize, count: usize) -> usize {
    requested
        .min(count)
        .min(thread::available_parallelism().map_or(1, |n| n.get()))
}

// Hand out another block as soon as there is room in the bounded reorder window.
// Each worker keeps its own file handles and scratch space.
#[cfg(tola_file)]
pub(super) fn ordered<S: Default + Send, B: Send>(
    count: usize,
    workers: usize,
    process: impl Fn(&mut S, usize, Vec<u8>) -> Result<B> + Sync,
    write: impl FnMut(B) -> IoResult<Vec<u8>>,
) -> IoResult<()> {
    with_backlog(count, workers, Backlog::General, S::default, process, write)
}

#[cfg(tola_file)]
pub(crate) enum Backlog {
    General,
    Encode,
    DenseDecode,
}

#[cfg(tola_file)]
pub(super) fn with_backlog<S: Send, B: Send>(
    count: usize,
    workers: usize,
    backlog: Backlog,
    mut init: impl FnMut() -> S,
    process: impl Fn(&mut S, usize, Vec<u8>) -> Result<B> + Sync,
    mut write: impl FnMut(B) -> IoResult<Vec<u8>>,
) -> IoResult<()> {
    if count == 0 {
        return Ok(());
    }
    let workers = width(workers, count).max(1);
    #[cfg(all(windows, target_arch = "x86_64"))]
    let placement = crate::FileCores::new(workers);
    #[cfg(all(windows, target_arch = "x86_64"))]
    let _cores = placement.map(|p| p.enter());
    // The dense decoder normally keeps one spare block per three
    // workers. With separate cores, use the same bound as the encoder.
    let divisor = match backlog {
        Backlog::General => 2,
        Backlog::Encode => 4,
        #[cfg(all(windows, target_arch = "x86_64"))]
        Backlog::DenseDecode if placement.is_some() => 4,
        Backlog::DenseDecode => 3,
    };
    let window = workers.saturating_add(workers.div_ceil(divisor)).min(count);
    // Reuse at most one conversion window across repeated SDK calls.
    // Concurrent transfers take disjoint buffers. No lock spans file I/O,
    // prediction, a callback, or a thread join.
    // Keep at most ten stereo PCM buffers (7.5 MiB in total) for the
    // Windows SDK. An encode releases the cache instead of growing it.
    const REUSE: bool = cfg!(all(feature = "file-workspace", windows, target_arch = "x86_64"));
    let retain = REUSE && matches!(backlog, Backlog::DenseDecode);
    const SLOTS: usize = 10;
    static BUFFERS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
    let mut recycled = if REUSE {
        std::mem::take(&mut *BUFFERS.lock().unwrap())
    } else {
        Vec::new()
    };
    recycled.truncate(if retain { window } else { 0 });
    // Each free allocation is permission to begin one more packet.
    // Workers wait without holding a receiver lock, so multiple releases
    // can wake multiple workers without an extra serialized handoff.
    struct Work {
        next: usize,
        free: Vec<Vec<u8>>,
    }
    let queue = Mutex::new(Work {
        next: workers,
        free: (workers..window).map(|_| recycled.pop().unwrap_or_default()).collect(),
    });
    let ready = std::sync::Condvar::new();
    let (queue, ready) = (&queue, &ready);

    // Exhausting the queue also cancels sleepers after a failed spawn,
    // a read or write error, or a worker panic. No callback holds the lock.
    #[derive(Clone)]
    struct Stop<'a> {
        queue: &'a Mutex<Work>,
        ready: &'a std::sync::Condvar,
        count: usize,
    }
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.queue.lock().unwrap_or_else(|e| e.into_inner()).next = self.count;
            self.ready.notify_all();
        }
    }
    let process = &process;
    thread::scope(move |scope| -> IoResult<()> {
        let stop = Stop {
            queue,
            ready,
            count,
        };
        let (finished, results) = mpsc::channel();
        let mut handles = Vec::with_capacity(workers);
        for first in 0..workers {
            let finished = finished.clone();
            let worker_stop = stop.clone();
            let mut state = init();
            let first_buffer = recycled.pop().unwrap_or_default();
            handles.push(thread::Builder::new().spawn_scoped(scope, move || {
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _cores = placement.map(|p| p.enter());
                let _stop = worker_stop;
                if finished
                    .send((first, process(&mut state, first, first_buffer)))
                    .is_err()
                {
                    return;
                }
                loop {
                    let (job, buffer) = {
                        let mut guard = queue.lock().unwrap();
                        loop {
                            if guard.next == count {
                                return;
                            }
                            if let Some(buffer) = guard.free.pop() {
                                let job = guard.next;
                                guard.next += 1;
                                break (job, buffer);
                            }
                            guard = ready.wait(guard).unwrap();
                        }
                    };
                    if finished
                        .send((job, process(&mut state, job, buffer)))
                        .is_err()
                    {
                        break;
                    }
                }
            })?);
        }
        drop(finished);
        let result = (|| -> IoResult<()> {
            let mut spare = if retain {
                Vec::with_capacity(window.min(SLOTS))
            } else {
                Vec::new()
            };
            let mut next = 0;
            // Only window consecutive sequence numbers can be in flight.
            // The writer frees a slot before its successor is submitted.
            let mut pending: Vec<Option<B>> = (0..window).map(|_| None).collect();
            while next < count {
                let (index, value) = results.recv()?;
                pending[index % window] = Some(value?);
                while let Some(value) = pending[next % window].take() {
                    let buffer = write(value)?;
                    if next < count - window {
                        queue.lock().unwrap().free.push(buffer);
                        ready.notify_one();
                    } else if retain && spare.len() < SLOTS
                        && buffer.capacity() <= 6 * crate::Frame::BLOCK_FRAMES
                    {
                        let mut buffer = buffer;
                        buffer.clear();
                        spare.push(buffer);
                    }
                    next += 1;
                }
            }
            if retain {
                std::mem::swap(&mut *BUFFERS.lock().unwrap(), &mut spare);
            }
            Ok(())
        })();
        drop(stop);
        drop(results);
        for handle in handles {
            handle.join().map_err(|_| "block worker panicked")?;
        }
        result
    })
}

// Hand out another block as soon as there is room in the bounded reorder window.
// Each worker keeps its own file handles and scratch space.
#[cfg(not(tola_file))]
pub(super) fn ordered<S: Default + Send, B: Send>(
    count: usize,
    workers: usize,
    process: impl Fn(&mut S, usize) -> Result<B> + Sync,
    mut write: impl FnMut(B) -> IoResult<()>,
) -> IoResult<()> {
    if count == 0 {
        return Ok(());
    }
    let workers = width(workers, count).max(1);
    let window = workers.saturating_add(workers.div_ceil(2)).min(count);
    let (submit, inbox) = mpsc::channel();
    // Let the first worker start its block while the remaining threads launch.
    for i in 0..window {
        submit.send(i)?;
    }
    // Disconnect as soon as all work has been handed out. Workers
    // drain queued jobs, then release their scratch while the writer
    // is still emitting the last ordered results.
    let mut submit = (window < count).then_some(submit);
    let inbox = Mutex::new(inbox);
    let inbox = &inbox;
    let process = &process;
    thread::scope(move |scope| -> IoResult<()> {
        let (finished, results) = mpsc::channel();
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let (inbox, process, finished) = (inbox, process, finished.clone());
            handles.push(thread::Builder::new().spawn_scoped(scope, move || {
                let mut state = S::default();
                loop {
                    let Ok(job) = inbox.lock().unwrap().recv() else {
                        break;
                    };
                    if finished.send((job, process(&mut state, job))).is_err() {
                        break;
                    }
                }
            })?);
        }
        drop(finished);
        let result = (|| -> IoResult<()> {
            let mut next = 0;
            let mut pending = BTreeMap::new();
            while next < count {
                let (index, value) = results.recv()?;
                pending.insert(index, value?);
                while let Some(value) = pending.remove(&next) {
                    write(value)?;
                    if let Some(sender) = &submit {
                        sender.send(next + window)?;
                        if next + window == count - 1 {
                            submit = None;
                        }
                    }
                    next += 1;
                }
            }
            Ok(())
        })();
        drop(submit);
        drop(results);
        for handle in handles {
            handle.join().map_err(|_| "block worker panicked")?;
        }
        result
    })
}
