use crate::{IoResult, Result};
use std::sync::mpsc;
use std::thread;

/// Keep one block per worker in flight, and return each buffer to the reader
/// only after its result has been written in stream order.
pub fn blocks<B: Default + Send>(
    frames: usize,
    block_size: usize,
    workers: usize,
    mut read: impl FnMut(&mut B, usize) -> IoResult<()>,
    process: impl Fn(&mut B) -> Result<()> + Sync,
    mut write: impl FnMut(&B) -> IoResult<()>,
) -> IoResult<()> {
    let count = frames.div_ceil(block_size);
    let mut workers = workers.min(count);
    if workers > 1 {
        workers = workers.min(thread::available_parallelism().map_or(1, |n| n.get()));
    }
    let samples = |index: usize| (frames - index * block_size).min(block_size);
    if workers <= 1 {
        let mut buffer = B::default();
        for index in 0..count {
            read(&mut buffer, samples(index))?;
            process(&mut buffer)?;
            write(&buffer)?;
        }
        return Ok(());
    }
    thread::scope(|scope| {
        let mut slots = Vec::with_capacity(workers);
        for _ in 0..workers {
            let (send, jobs) = mpsc::sync_channel::<B>(1);
            let (done, receive) = mpsc::sync_channel::<Result<B>>(1);
            let process = &process;
            thread::Builder::new().spawn_scoped(scope, move || {
                for mut buffer in jobs {
                    let result = process(&mut buffer).map(|()| buffer);
                    if done.send(result).is_err() {
                        break;
                    }
                }
            })?;
            slots.push((send, receive));
        }
        for index in 0..count + workers {
            let (send, receive) = &slots[index % workers];
            let mut buffer = if index >= workers {
                let buffer = receive.recv()??;
                write(&buffer)?;
                buffer
            } else {
                B::default()
            };
            if index < count {
                read(&mut buffer, samples(index))?;
                send.send(buffer).map_err(|_| "block worker closed")?;
            }
        }
        Ok(())
    })
}
