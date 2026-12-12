//! [`Message`] functionality.

mod iterators;
mod message_cursor;
mod message_reader;
mod message_registry;
mod message_writer;
mod messages;
mod update;

pub use iterators::*;
pub use message_cursor::*;
pub use message_reader::*;
pub use message_registry::*;
pub use message_writer::*;
pub use messages::*;
pub use update::*;

pub use anvil_ecs_macros::Message;

#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an `Message`",
    label = "invalid `Message`",
    note = "consider annotating `{Self}` with `#[derive(Message)]`"
)]
pub trait Message: Send + Sync + 'static {}
