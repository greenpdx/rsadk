//! Event streaming utilities.

use super::Event;
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::sync::mpsc;

/// A stream of events from agent execution.
pub struct EventStream {
    receiver: mpsc::Receiver<Event>,
}

impl EventStream {
    /// Create a new event stream from an mpsc receiver
    pub fn new(receiver: mpsc::Receiver<Event>) -> Self {
        Self { receiver }
    }
}

impl futures::Stream for EventStream {
    type Item = Event;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_recv(cx)
    }
}

/// Sender for emitting events.
#[derive(Clone)]
pub struct EventSender {
    sender: mpsc::Sender<Event>,
}

impl EventSender {
    /// Create a new event sender/receiver pair
    pub fn new(capacity: usize) -> (Self, EventStream) {
        let (sender, receiver) = mpsc::channel(capacity);
        (Self { sender }, EventStream::new(receiver))
    }

    /// Emit an event
    pub fn emit(&self, event: Event) -> Result<(), Event> {
        self.sender.try_send(event.clone()).map_err(|_| event)
    }

    /// Subscribe to events - creates a new channel pair
    /// Note: This creates a new independent stream, not a shared broadcast
    pub fn subscribe(&self) -> (Self, EventStream) {
        Self::new(100)
    }
}
