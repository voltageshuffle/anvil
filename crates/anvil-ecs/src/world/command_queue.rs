use crate::{
    change_detection::MaybeLocation,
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
// NOTE: [`CommandQueue`] is implemented via a `Vec<MaybeUninit<u8>>` instead of a `Vec<Box<dyn Command>>`
// as an optimization. Since commands are used frequently in systems as a way to spawn
// entities/components/resources, and it's not currently possible to parallelize these
// due to mutable [`World`] access, maximizing performance for [`CommandQueue`] is
// preferred to simplicity of implementation.
pub struct CommandQueue {
    /// This buffer densely stores all queued commands.
    ///
    /// For each command, one `CommandMeta` is stored, followed by zero or more bytes
    /// to store the command itself. To interpret these bytes, a pointer must
    /// be passed to the corresponding `CommandMeta.apply_command_and_get_size` fn pointer.
    pub(crate) bytes: Vec<MaybeUninit<u8>>,
    pub(crate) caller: MaybeLocation,
    /// Always emit a warning if a command is dropped before it is applied.
    /// Defaults to `true`.
    ///
    /// This setting can be turned off for commands that might be dropped (due to application exit) before those
    /// commands are applied in ordinary situations, for example delayed commands.
    warn_on_unapplied: bool,
}

impl Default for CommandQueue {
    #[track_caller]
    fn default() -> Self {
        Self {
            bytes: Default::default(),
            caller: MaybeLocation::caller(),
            warn_on_unapplied: true,
        }
    }
}

// CommandQueue needs to implement Debug manually, rather than deriving it, because the derived impl just prints
// [core::mem::maybe_uninit::MaybeUninit<u8>, core::mem::maybe_uninit::MaybeUninit<u8>, ..] for every byte in the vec,
// which gets extremely verbose very quickly, while also providing no useful information.
// It is not possible to soundly print the values of the contained bytes, as some of them may be padding or uninitialized (#4863)
// So instead, the manual impl just prints the length of vec.
impl Debug for CommandQueue {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CommandQueue")
            .field("len_bytes", &self.bytes.len())
            .field("caller", &self.caller)
            .finish_non_exhaustive()
    }
}

// SAFETY: All commands [`Command`] implement [`Send`]
unsafe impl Send for CommandQueue {}

// SAFETY: `&CommandQueue` never gives access to the inner commands.
unsafe impl Sync for CommandQueue {}

impl CommandQueue {
    /// Create a queue that does not warn when dropped.
    #[track_caller]
    pub fn silent() -> Self {
        CommandQueue {
            bytes: Default::default(),
            caller: MaybeLocation::caller(),
            warn_on_unapplied: false,
        }
    }

    /// Push a [`Command`] onto the queue.
    #[inline]
    pub fn push<C: Command<Out = ()>>(&mut self, command: C) {
        // Stores a command alongside its metadata.
        // `repr(C)` prevents the compiler from reordering the fields,
        // while `repr(packed)` prevents the compiler from inserting padding bytes.
        #[repr(C, packed)]
        struct Packed<C: Command<Out = ()>> {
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

                let f = || {
                    match world.as_deref_mut() {
                        // Apply command to the provided world...
                        Some(world) => {
                            command.apply(world);
                            // The command may have queued up world commands, which we flush here to ensure they are also picked up.
                            // If the current command queue already the World Command queue, this will still behave appropriately because the global cursor
                            // is still at the current `stop`, ensuring only the newly queued Commands will be applied.
                            flush_after_command(world);
                        }
                        // ...or discard it.
                        None => drop(command),
                    }
                };

                (f)();
            },
        };

        let old_len = self.bytes.len();

        // Reserve enough bytes for both the metadata and the command itself.
        self.bytes.reserve(size_of::<Packed<C>>());

        // Pointer to the bytes at the end of the buffer.
        // SAFETY: We know it is within bounds of the allocation, due to the call to `.reserve()`.
        let ptr = unsafe { self.bytes.as_mut_ptr().add(old_len) };

        // Write the metadata into the buffer, followed by the command.
        // We are using a packed struct to write them both as one operation.
        // SAFETY: `ptr` must be non-null, since it is within a non-null buffer.
        // The call to `reserve()` ensures that the buffer has enough space to fit a value of type `C`,
        // and it is valid to write any bit pattern since the underlying buffer is of type `MaybeUninit<u8>`.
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

    /// Execute the queued [`Command`]s in the world after applying any commands in the world's internal queue.
    /// This clears the queue.
    #[inline]
    pub fn apply(&mut self, world: &mut World) {
        // flush the world's internal queue
        world.flush_commands();
        // SAFETY:
        // * `self` is always returned
        // * The first command always start at 0
        // * `&mut self` prevents all other access to this queue
        let mut runner = unsafe { CommandQueueRunner::new((self, world), |(queue, _)| queue, 0) };
        runner.run(|(_, world)| Some(world));
    }

    /// Take all commands from `other` and append them to `self`, leaving `other` empty
    pub fn append(&mut self, other: &mut CommandQueue) {
        self.bytes.append(&mut other.bytes);
    }

    /// Returns false if there are any commands in the queue
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The number of bytes of commands in the queue.
    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }
}

impl Drop for CommandQueue {
    fn drop(&mut self) {
        if !self.bytes.is_empty() && self.warn_on_unapplied {
            if let Some(caller) = self.caller.into_option() {
                warn!(
                    "CommandQueue has un-applied commands being dropped. Did you forget to call SystemState::apply? caller:{caller:?}"
                );
            } else {
                warn!(
                    "CommandQueue has un-applied commands being dropped. Did you forget to call SystemState::apply?"
                );
            }
        }
        // Dropping a `CommandQueueRunner` will drop all unapplied commands.
        // SAFETY:
        // * `self` is always returned
        // * The first command always start at 0
        // * `&mut self` prevents all other access to this queue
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

/// A RAII guard used while running commands to ensure
/// that unapplied commands are dropped during unwind.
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
    ///
    /// This applies or drops commands from `start` to the current end of the queue,
    /// and will truncate the queue to `start` when dropped.
    ///
    /// Stores references to just the [`World`] (when running the world command queue), to just a [`CommandQueue`] (when dropping), or both (when running any other queues).
    /// In the case of the world's command queue, this allows us to fetch a new reference to the queue after every command, as the command can invalidate it due to receiving the `&mut World`.
    /// References to other command queues can be stored directly.
    ///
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

    /// Applies or drops the commands in the queue.
    ///
    /// If `world` returns [`Some`], this will apply the queued [commands](`Command`) to that `World`.
    /// If `world` returns [`None`], this will drop the queued [commands](`Command`) (without applying them).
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

            // Advance to the bytes just after `meta`, which represent a type-erased command.
            self.local_cursor += size_of::<CommandMeta>();
            // Construct an owned pointer to the command.
            // SAFETY: It is safe to transfer ownership out of `self.bytes`, since the increment of `cursor` above
            // guarantees that nothing stored in the buffer will get observed after this function ends.
            // `cmd` points to a valid address of a stored command, so it must be non-null.
            let cmd = unsafe {
                OwningPtr::<Unaligned>::new(NonNull::new_unchecked(
                    command_queue
                        .bytes
                        .as_mut_ptr()
                        .add(self.local_cursor)
                        .cast(),
                ))
            };
            // SAFETY: The data underneath the cursor must correspond to the type erased in metadata,
            // since they were stored next to each other by `.push()`.
            // For ZSTs, the type doesn't matter as long as the pointer is non-null.
            // This also advances the cursor past the command. For ZSTs, the cursor will not move.
            // At this point, it will either point to the next `CommandMeta`,
            // or the cursor will be out of bounds and the loop will end.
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
        // Drop any unapplied commands before resetting the length.
        // If `run` completed successfully then this will do nothing.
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
