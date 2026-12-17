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

#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an `Message`",
    label = "invalid `Message`",
    note = "declare `{Self}` with `messages!({Self})`"
)]
pub trait Message: Send + Sync + 'static {}
