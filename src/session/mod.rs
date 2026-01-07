//! Session and state management.
//!
//! Sessions represent ongoing interactions between users and agents,
//! maintaining conversation history and state.

mod service;

pub use service::{InMemorySessionService, SessionError, SessionService};

use crate::event::Event;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

/// Session state as a key-value store.
pub type State = HashMap<String, serde_json::Value>;

/// A session representing an ongoing interaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    /// Unique session identifier
    pub id: Uuid,
    /// Context ID for grouping related sessions
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_id: Option<Uuid>,
    /// Session state data
    #[serde(default)]
    pub state: State,
    /// Event history
    #[serde(default)]
    pub history: Vec<Event>,
    /// When the session was created
    pub created_at: DateTime<Utc>,
    /// When the session was last updated
    pub updated_at: DateTime<Utc>,
    /// Additional metadata
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub metadata: HashMap<String, serde_json::Value>,
}

impl Session {
    /// Create a new session
    pub fn new() -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            context_id: None,
            state: HashMap::new(),
            history: Vec::new(),
            created_at: now,
            updated_at: now,
            metadata: HashMap::new(),
        }
    }

    /// Create a session with a specific ID
    pub fn with_id(id: Uuid) -> Self {
        let mut session = Self::new();
        session.id = id;
        session
    }

    /// Set the context ID
    pub fn with_context(mut self, context_id: Uuid) -> Self {
        self.context_id = Some(context_id);
        self
    }

    /// Add an event to the history
    pub fn add_event(&mut self, event: Event) {
        // Apply state deltas from the event
        for (key, value) in &event.actions.state_delta {
            self.state.insert(key.clone(), value.clone());
        }
        self.history.push(event);
        self.updated_at = Utc::now();
    }

    /// Get a state value
    pub fn get_state<T: for<'de> Deserialize<'de>>(&self, key: &str) -> Option<T> {
        self.state.get(key).and_then(|v| serde_json::from_value(v.clone()).ok())
    }

    /// Set a state value
    pub fn set_state<T: Serialize>(&mut self, key: impl Into<String>, value: &T) {
        if let Ok(v) = serde_json::to_value(value) {
            self.state.insert(key.into(), v);
            self.updated_at = Utc::now();
        }
    }

    /// Get the last N events from history
    pub fn recent_history(&self, n: usize) -> &[Event] {
        let start = self.history.len().saturating_sub(n);
        &self.history[start..]
    }

    /// Get all user and agent messages (excluding tool calls/results)
    pub fn messages(&self) -> impl Iterator<Item = &Event> {
        self.history.iter().filter(|e| {
            matches!(
                e.content,
                crate::event::EventContent::Message { .. }
            )
        })
    }
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}
