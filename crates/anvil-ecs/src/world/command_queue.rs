use crate::{
    system::{Command, SystemBuffer, SystemMeta},
    world::{DeferredWorld, World},
};

use alloc::vec::Vec;
use anvil_ptr::{OwningPtr, Unaligned};
use core::{
    fmt::Debug,
    mem::{MaybeUninit, size_of},
    ptr::NonNull,
};
use log::warn;

struct CommandMeta {
    /// SAFETY: The `value` must point to a value of type `T: Command`,
    /// where `T` is some specific type that was used to produce this metadata.
    ///
    /// `world` is optional to allow this one function pointer to perform double-duty as a drop.
    ///
    /// Advances `cursor` by the size of `T` in bytes.
    consume_command_and_get_size:
        unsafe fn(value: OwningPtr<Unaligned>, world: Option<&mut World>, cursor: &mut usize),
}

/// Densely and efficiently stores a queue of heterogenous types implementing [`Command`].
pub struct CommandQueue {
    pub(crate) bytes: Vec<MaybeUninit<u8>>,
    warn_on_unapplied: bool,
}

impl Default for CommandQueue {
    fn default() -> Self {
        Self {
            bytes: Default::default(),
            warn_on_unapplied: true,
        }
    }
}

impl Debug for CommandQueue {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CommandQueue")
            .field("len_bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

// SAFETY: All commands [`Command`] implement [`Send`]
unsafe impl Send for CommandQueue {}

// SAFETY: `&CommandQueue` never gives access to the inner commands.
unsafe impl Sync for CommandQueue {}

impl CommandQueue {
    pub fn silent() -> Self {
        CommandQueue {
            bytes: Default::default(),
            warn_on_unapplied: false,
        }
    }

    #[inline]
    pub fn push<C: Command>(&mut self, command: C) {
        #[repr(C, packed)]
        struct Packed<C: Command> {
            meta: CommandMeta,
            command: C,
        }

        let meta = CommandMeta {
            consume_command_and_get_size: |command, mut world, cursor| {
                *cursor += size_of::<C>();

                // Putting the command onto the stack is necessary not just for alignment and to be able to consume it,
                // but also because applying the command may cause the command queue to reallocate.
                // SAFETY: According to the invariants of `CommandMeta.consume_command_and_get_size`,
                // `command` must point to a value of type `C`.
                let command: C = unsafe { command.read_unaligned() };

                match world.as_deref_mut() {
                    Some(world) => {
                        command.apply(world);
                        flush_after_command(world);
                    }
                    None => drop(command),
                }
            },
        };

        let old_len = self.bytes.len();

        self.bytes.reserve(size_of::<Packed<C>>());

        // Pointer to the bytes at the end of the buffer.
        // SAFETY: We know it is within bounds of the allocation, due to the call to `.reserve()`.
        let ptr = unsafe { self.bytes.as_mut_ptr().add(old_len) };

        // Write the metadata into the buffer, followed by the command.
        // We are using a packed struct to write them both as one operation.
        // SAFETY: `ptr` must be non-null, since it is within a non-null buffer.
        unsafe {
            ptr.cast::<Packed<C>>()
                .write_unaligned(Packed { meta, command });
        }

        // Extend the length of the buffer to include the data we just wrote.
        // SAFETY: The new length is guaranteed to fit in the vector's capacity,
        // due to the call to `.reserve()` above.
        unsafe {
            self.bytes.set_len(old_len + size_of::<Packed<C>>());
        }
    }

    #[inline]
    pub fn apply(&mut self, world: &mut World) {
        world.flush_commands();
        // SAFETY: `self` is always returned; The first command always start at 0; `&mut self` prevents all other access to this queue.
        let mut runner = unsafe { CommandQueueRunner::new((self, world), |(queue, _)| queue, 0) };
        runner.run(|(_, world)| Some(world));
    }

    pub fn append(&mut self, other: &mut CommandQueue) {
        self.bytes.append(&mut other.bytes);
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }
}

impl Drop for CommandQueue {
    fn drop(&mut self) {
        if !self.bytes.is_empty() && self.warn_on_unapplied {
            warn!(
                "CommandQueue has un-applied commands being dropped. Did you forget to call SystemState::apply?"
            );
        }
        // Dropping a `CommandQueueRunner` will drop all unapplied commands.
        // SAFETY: `self` is always returned; The first command always start at 0; `&mut self` prevents all other access to this queue.
        unsafe { drop(CommandQueueRunner::new(self, |queue| queue, 0)) };
    }
}

impl SystemBuffer for CommandQueue {
    #[inline]
    fn apply(&mut self, _system_meta: &SystemMeta, world: &mut World) {
        self.apply(world);
    }

    #[inline]
    fn queue(&mut self, _system_meta: &SystemMeta, mut world: DeferredWorld) {
        world.commands().append(self);
    }
}

pub(crate) struct CommandQueueRunner<D, F>
where
    F: Fn(&mut D) -> &mut CommandQueue,
{
    data: D,
    command_queue: F,
    local_cursor: usize,
    start: usize,
    stop: usize,
}

impl<D, F> CommandQueueRunner<D, F>
where
    F: Fn(&mut D) -> &mut CommandQueue,
{
    /// Constructs a new [`CommandQueueRunner`] for the given queue.
    /// # Safety
    ///
    /// * `command_queue(&mut data)` must always return the same queue.
    /// * `start` is the index of the first byte of a command in the queue,
    ///   or the length of the queue
    /// * Until the `CommandQueueRunner` is dropped, nothing else may
    ///   access commands between `start` and `command_queue.len()`
    pub unsafe fn new(mut data: D, command_queue: F, start: usize) -> Self {
        let stop = command_queue(&mut data).len();
        Self {
            data,
            command_queue,
            local_cursor: start,
            start,
            stop,
        }
    }

    pub fn run(&mut self, world: impl Fn(&mut D) -> Option<&mut World>) {
        while self.local_cursor < self.stop {
            let command_queue = (self.command_queue)(&mut self.data);

            // We must re-read the pointer to the allocation before each command
            // as the previous might have cause a reallocation.
            // SAFETY: The cursor is either at the start of the buffer, or just after the previous command.
            // Since we know that the cursor is in bounds, it must point to the start of a new command.
            let meta = unsafe {
                command_queue
                    .bytes
                    .as_mut_ptr()
                    .add(self.local_cursor)
                    .cast::<CommandMeta>()
                    .read_unaligned()
            };

            self.local_cursor += size_of::<CommandMeta>();
            // Construct an owned pointer to the command.
            // SAFETY: It is safe to transfer ownership out of `self.bytes`, since the increment of `cursor` above.
            let cmd = unsafe {
                OwningPtr::<Unaligned>::new(NonNull::new_unchecked(
                    command_queue
                        .bytes
                        .as_mut_ptr()
                        .add(self.local_cursor)
                        .cast(),
                ))
            };
            // SAFETY: The data underneath the cursor must correspond to the type erased in metadata.
            unsafe {
                (meta.consume_command_and_get_size)(
                    cmd,
                    world(&mut self.data),
                    &mut self.local_cursor,
                );
            }
        }
    }
}

impl<D, F> Drop for CommandQueueRunner<D, F>
where
    F: Fn(&mut D) -> &mut CommandQueue,
{
    fn drop(&mut self) {
        self.run(|_| None);

        let command_queue = (self.command_queue)(&mut self.data);

        // Reset the buffer: all commands past the original `start` cursor have been applied.
        // SAFETY: we are setting the length of bytes to the original length, minus the length of the original
        // list of commands being considered. All bytes remaining in the Vec are still valid, unapplied commands.
        unsafe { command_queue.bytes.set_len(self.start) };
    }
}

// ANVIL-PATCH: the flush after each command, shared instead of inlined into every command type's apply closure.
#[inline(never)]
fn flush_after_command(world: &mut World) {
    world.flush();
}
