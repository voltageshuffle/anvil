use crate::{
    message::{Message, Messages},
    system::{ResMut, SystemParam},
};

/// Writes [`Message`]s of type `T`.
///
/// This system parameter takes exclusive access to the [`Messages<T>`] resource,
/// so a system cannot also have a [`MessageReader`](super::MessageReader) parameter of the same type.
/// If you need to both read and write messages of the same type,
/// use `MessageMutator`.
#[derive(SystemParam)]
pub struct MessageWriter<'w, M: Message> {
    #[system_param(validation_message = "Message not initialized")]
    messages: ResMut<'w, Messages<M>>,
}

impl<'w, M: Message> MessageWriter<'w, M> {
    /// Writes an `message`, which can later be read by [`MessageReader`](super::MessageReader)s.
    ///
    /// See [`Messages`] for details.
    #[inline]
    pub fn write(&mut self, message: M) {
        self.messages.write(message)
    }

    /// Writes every message of `messages`.
    #[inline]
    pub fn write_batch(&mut self, messages: impl IntoIterator<Item = M>) {
        self.messages.write_batch(messages);
    }
}
