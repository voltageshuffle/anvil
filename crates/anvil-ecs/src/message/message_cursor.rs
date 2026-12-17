use crate::message::{Message, MessageIterator, Messages};
use core::marker::PhantomData;

/// Stores the state for a [`MessageReader`](crate::message::MessageReader).
pub struct MessageCursor<M: Message> {
    pub(super) last_message_count: usize,
    pub(super) _marker: PhantomData<M>,
}

impl<M: Message> Default for MessageCursor<M> {
    fn default() -> Self {
        MessageCursor {
            last_message_count: 0,
            _marker: Default::default(),
        }
    }
}

impl<M: Message> Clone for MessageCursor<M> {
    fn clone(&self) -> Self {
        MessageCursor {
            last_message_count: self.last_message_count,
            _marker: PhantomData,
        }
    }
}

impl<M: Message> MessageCursor<M> {
    pub fn read<'a>(&'a mut self, messages: &'a Messages<M>) -> MessageIterator<'a, M> {
        MessageIterator::new(self, messages)
    }

    pub fn len(&self, messages: &Messages<M>) -> usize {
        messages
            .message_count
            .saturating_sub(self.last_message_count)
            .min(messages.len())
    }

    pub fn is_empty(&self, messages: &Messages<M>) -> bool {
        self.len(messages) == 0
    }

    pub fn clear(&mut self, messages: &Messages<M>) {
        self.last_message_count = messages.message_count;
    }
}
