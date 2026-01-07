//! Event system for agent information flow.
//!
//! Events are immutable records representing significant occurrences
//! during an agent's execution lifecycle.

mod stream;

pub use stream::{EventSender, EventStream};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

/// A content part that can be text, file, or structured data.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Part {
    /// Plain text content
    Text { text: String },
    /// File content (by URI or inline bytes)
    File {
        #[serde(skip_serializing_if = "Option::is_none")]
        uri: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<Vec<u8>>,
        media_type: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// Structured JSON data
    Data { data: serde_json::Value },
}

impl Part {
    /// Create a text part
    pub fn text(s: impl Into<String>) -> Self {
        Part::Text { text: s.into() }
    }

    /// Create a data part from a serializable value
    pub fn data<T: Serialize>(value: &T) -> Result<Self, serde_json::Error> {
        Ok(Part::Data {
            data: serde_json::to_value(value)?,
        })
    }

    /// Get text content if this is a text part
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Part::Text { text } => Some(text),
            _ => None,
        }
    }
}

/// The role/author of a message or event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Message from the user
    User,
    /// Message from an agent
    Agent,
    /// System message
    System,
    /// Tool result
    Tool,
}

/// A tool call request from the LLM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Unique identifier for this tool call
    pub id: String,
    /// Name of the tool to call
    pub name: String,
    /// Arguments as JSON
    pub arguments: serde_json::Value,
}

/// Result of a tool execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    /// ID of the tool call this is responding to
    pub tool_call_id: String,
    /// Whether the tool execution succeeded
    pub success: bool,
    /// Result content
    pub content: Vec<Part>,
    /// Error message if failed
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Actions that can be signaled via an event.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EventAction {
    /// State changes to apply
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub state_delta: HashMap<String, serde_json::Value>,

    /// Transfer control to another agent
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transfer_to_agent: Option<String>,

    /// Escalate/terminate the current loop
    #[serde(default)]
    pub escalate: bool,

    /// Skip LLM summarization of tool results
    #[serde(default)]
    pub skip_summarization: bool,
}

impl EventAction {
    /// Create an empty action
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a state delta
    pub fn with_state(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.state_delta.insert(key.into(), value);
        self
    }

    /// Set transfer to another agent
    pub fn with_transfer(mut self, agent_name: impl Into<String>) -> Self {
        self.transfer_to_agent = Some(agent_name.into());
        self
    }

    /// Set escalation flag
    pub fn with_escalate(mut self) -> Self {
        self.escalate = true;
        self
    }
}

/// Content of an event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventContent {
    /// A message with parts
    Message { parts: Vec<Part> },
    /// Tool calls requested by the LLM
    ToolCalls { calls: Vec<ToolCall> },
    /// Results from tool executions
    ToolResults { results: Vec<ToolResult> },
    /// Status update
    Status { message: String },
}

impl EventContent {
    /// Create a simple text message
    pub fn text(s: impl Into<String>) -> Self {
        EventContent::Message {
            parts: vec![Part::text(s)],
        }
    }

    /// Create tool calls content
    pub fn tool_calls(calls: Vec<ToolCall>) -> Self {
        EventContent::ToolCalls { calls }
    }

    /// Create tool results content
    pub fn tool_results(results: Vec<ToolResult>) -> Self {
        EventContent::ToolResults { results }
    }

    /// Get text content if this is a simple text message
    pub fn as_text(&self) -> Option<&str> {
        match self {
            EventContent::Message { parts } if parts.len() == 1 => parts[0].as_text(),
            _ => None,
        }
    }
}

/// An event in the agent execution flow.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    /// Unique identifier for this event
    pub id: Uuid,
    /// ID tracking the entire interaction cycle
    pub invocation_id: Uuid,
    /// Who created this event
    pub author: String,
    /// Role of the author
    pub role: Role,
    /// When this event was created
    pub timestamp: DateTime<Utc>,
    /// The event content
    pub content: EventContent,
    /// Actions to perform
    #[serde(default)]
    pub actions: EventAction,
    /// Additional metadata
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub metadata: HashMap<String, serde_json::Value>,
}

impl Event {
    /// Create a new event
    pub fn new(
        invocation_id: Uuid,
        author: impl Into<String>,
        role: Role,
        content: EventContent,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            invocation_id,
            author: author.into(),
            role,
            timestamp: Utc::now(),
            content,
            actions: EventAction::default(),
            metadata: HashMap::new(),
        }
    }

    /// Create a user message event
    pub fn user_message(invocation_id: Uuid, text: impl Into<String>) -> Self {
        Self::new(invocation_id, "user", Role::User, EventContent::text(text))
    }

    /// Create an agent message event
    pub fn agent_message(
        invocation_id: Uuid,
        agent_name: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self::new(
            invocation_id,
            agent_name,
            Role::Agent,
            EventContent::text(text),
        )
    }

    /// Add an action to this event
    pub fn with_action(mut self, action: EventAction) -> Self {
        self.actions = action;
        self
    }

    /// Add metadata
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Check if this is a final response suitable for display
    pub fn is_final_response(&self) -> bool {
        matches!(self.content, EventContent::Message { .. })
            && self.role == Role::Agent
            && !self.actions.escalate
            && self.actions.transfer_to_agent.is_none()
    }
}
