use crate::message::{Message, MessageCursor, Messages};
use core::{iter::Chain, slice::Iter};

/// Yields the unread messages of a [`MessageReader`](super::MessageReader) or [`MessageCursor`].
#[derive(Debug)]
pub struct MessageIterator<'a, M: Message> {
    reader: &'a mut MessageCursor<M>,
    chain: Chain<Iter<'a, M>, Iter<'a, M>>,
    unread: usize,
}

impl<'a, M: Message> MessageIterator<'a, M> {
    /// Creates an iterator over the `messages` that `reader` has not seen yet.
    pub fn new(reader: &'a mut MessageCursor<M>, messages: &'a Messages<M>) -> Self {
        let a_index = reader
            .last_message_count
            .saturating_sub(messages.messages_a.start_message_count);
        let b_index = reader
            .last_message_count
            .saturating_sub(messages.messages_b.start_message_count);
        let a = messages.messages_a.get(a_index..).unwrap_or_default();
        let b = messages.messages_b.get(b_index..).unwrap_or_default();

        let unread = a.len() + b.len();
        debug_assert_eq!(unread, reader.len(messages));
        reader.last_message_count = messages.message_count - unread;
        // Oldest messages first.
        let chain = a.iter().chain(b.iter());

        Self {
            reader,
            chain,
            unread,
        }
    }
}

impl<'a, M: Message> Iterator for MessageIterator<'a, M> {
    type Item = &'a M;

    fn next(&mut self) -> Option<Self::Item> {
        let message = self.chain.next()?;
        self.reader.last_message_count += 1;
        self.unread -= 1;
        Some(message)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.chain.size_hint()
    }

    fn count(self) -> usize {
        self.reader.last_message_count += self.unread;
        self.unread
    }

    fn last(self) -> Option<Self::Item> {
        let message = self.chain.last()?;
        self.reader.last_message_count += self.unread;
        Some(message)
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        if let Some(message) = self.chain.nth(n) {
            self.reader.last_message_count += n + 1;
            self.unread -= n + 1;
            Some(message)
        } else {
            self.reader.last_message_count += self.unread;
            self.unread = 0;
            None
        }
    }
}

impl<'a, M: Message> ExactSizeIterator for MessageIterator<'a, M> {
    fn len(&self) -> usize {
        self.unread
    }
}
