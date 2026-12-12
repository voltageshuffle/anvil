use crate::{
    message::{Message, Messages},
    system::{ResMut, SystemParam},
};

/// Writes [`Message`]s of type `T`.
#[derive(SystemParam)]
pub struct MessageWriter<'w, M: Message> {
    messages: ResMut<'w, Messages<M>>,
}

impl<'w, M: Message> MessageWriter<'w, M> {
    #[inline]
    pub fn write(&mut self, message: M) {
        self.messages.write(message)
    }

    #[inline]
    pub fn write_batch(&mut self, messages: impl IntoIterator<Item = M>) {
        self.messages.write_batch(messages);
    }
}
