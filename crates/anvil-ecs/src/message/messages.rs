use crate::message::{Message, MessageCursor};
use anvil_platform::vec::Vec;
use core::ops::{Deref, DerefMut};

pub struct Messages<M: Message> {
    pub(crate) messages_a: MessageSequence<M>,
    pub(crate) messages_b: MessageSequence<M>,
    pub(crate) message_count: usize,
}
impl<M: Message> crate::component::Component for Messages<M> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}
impl<M: Message> crate::resource::Resource for Messages<M> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}

impl<M: Message> Default for Messages<M> {
    fn default() -> Self {
        Self {
            messages_a: Default::default(),
            messages_b: Default::default(),
            message_count: Default::default(),
        }
    }
}

impl<M: Message> Messages<M> {
    #[inline]
    pub fn write(&mut self, message: M) {
        self.messages_b.push(message);
        self.message_count += 1;
    }

    #[inline]
    pub fn write_batch(&mut self, messages: impl IntoIterator<Item = M>) {
        self.extend(messages);
    }

    #[inline]
    pub fn get_cursor(&self) -> MessageCursor<M> {
        MessageCursor::default()
    }

    pub fn drain(&mut self) -> impl Iterator<Item = M> + '_ {
        self.reset_start_message_count();
        self.messages_a.drain(..).chain(self.messages_b.drain(..))
    }

    pub fn update(&mut self) {
        core::mem::swap(&mut self.messages_a, &mut self.messages_b);
        self.messages_b.clear();
        self.messages_b.start_message_count = self.message_count;
        debug_assert!(
            self.messages_a.start_message_count + self.messages_a.len()
                == self.messages_b.start_message_count
        );
    }

    #[inline]
    fn reset_start_message_count(&mut self) {
        self.messages_a.start_message_count = self.message_count;
        self.messages_b.start_message_count = self.message_count;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.reset_start_message_count();
        self.messages_a.clear();
        self.messages_b.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.messages_a.len() + self.messages_b.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter_current_update_messages(&self) -> impl ExactSizeIterator<Item = &M> {
        self.messages_b.iter()
    }
}

impl<M: Message> Extend<M> for Messages<M> {
    fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = M>,
    {
        let before = self.messages_b.len();
        self.messages_b.extend(iter);
        self.message_count += self.messages_b.len() - before;
    }
}

pub(crate) struct MessageSequence<M: Message> {
    pub(crate) messages: Vec<M>,
    pub(crate) start_message_count: usize,
}

impl<M: Message> Default for MessageSequence<M> {
    fn default() -> Self {
        Self {
            messages: Default::default(),
            start_message_count: Default::default(),
        }
    }
}

impl<M: Message> Deref for MessageSequence<M> {
    type Target = Vec<M>;

    fn deref(&self) -> &Self::Target {
        &self.messages
    }
}

impl<M: Message> DerefMut for MessageSequence<M> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.messages
    }
}
