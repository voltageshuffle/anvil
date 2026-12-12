use crate::{
    message::{Message, MessageCursor, MessageIterator, Messages},
    system::{Local, Res, SystemParam},
};

/// Reads [`Message`]s of type `T` in order and tracks which messages have already been read.
#[derive(SystemParam, Debug)]
pub struct MessageReader<'w, 's, M: Message> {
    pub(super) reader: Local<'s, MessageCursor<M>>,
    messages: Res<'w, Messages<M>>,
}

impl<'w, 's, M: Message> MessageReader<'w, 's, M> {
    pub fn read(&mut self) -> MessageIterator<'_, M> {
        self.reader.read(&self.messages)
    }

    pub fn is_empty(&self) -> bool {
        self.reader.is_empty(&self.messages)
    }

    pub fn clear(&mut self) {
        self.reader.clear(&self.messages);
    }
}
