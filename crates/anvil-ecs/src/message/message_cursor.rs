use crate::message::{Message, MessageIterator, MessageIteratorWithId, Messages};
use core::marker::PhantomData;

/// Stores the state for a [`MessageReader`].
///
/// Access to the [`Messages<M>`] resource is required to read any incoming messages.
///
/// In almost all cases, you should just use a [`MessageReader`] to read messages,
/// or a `MessageMutator` to modify messages or to read and write messages in the same system,
/// which will automatically manage the state for you.
///
/// However, this type can be useful if you need to manually track messages.
///
/// [`MessageReader`]: super::MessageReader
#[derive(Debug)]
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
    /// See [`MessageReader::read`](super::MessageReader::read)
    pub fn read<'a>(&'a mut self, messages: &'a Messages<M>) -> MessageIterator<'a, M> {
        self.read_with_id(messages).without_id()
    }

    /// See [`MessageReader::read_with_id`](super::MessageReader::read_with_id)
    pub fn read_with_id<'a>(
        &'a mut self,
        messages: &'a Messages<M>,
    ) -> MessageIteratorWithId<'a, M> {
        MessageIteratorWithId::new(self, messages)
    }

    /// See [`MessageReader::len`](super::MessageReader::len)
    pub fn len(&self, messages: &Messages<M>) -> usize {
        // The number of messages in this reader is the difference between the most recent message
        // and the last message seen by it. This will be at most the number of messages contained
        // with the messages (any others have already been dropped)
        messages
            .message_count
            .saturating_sub(self.last_message_count)
            .min(messages.len())
    }

    /// See [`MessageReader::is_empty()`](super::MessageReader::is_empty)
    pub fn is_empty(&self, messages: &Messages<M>) -> bool {
        self.len(messages) == 0
    }

    /// See [`MessageReader::clear()`](super::MessageReader::clear)
    pub fn clear(&mut self, messages: &Messages<M>) {
        self.last_message_count = messages.message_count;
    }
}
