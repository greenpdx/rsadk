//! Agent execution context.

use crate::event::{Event, EventSender};
use crate::llm::{LlmClient, LlmConfig};
use crate::session::{Session, SessionService};
use crate::tool::ToolRegistry;
use std::sync::Arc;
use uuid::Uuid;

/// Context for agent execution.
pub struct AgentContext {
    /// Current session
    pub session: Session,
    /// Session service for persistence
    pub session_service: Arc<dyn SessionService>,
    /// Available tools
    pub tools: Arc<ToolRegistry>,
    /// LLM client
    pub llm_client: Arc<dyn LlmClient>,
    /// LLM configuration
    pub llm_config: LlmConfig,
    /// Current invocation ID
    pub invocation_id: Uuid,
    /// Event sender for emitting events
    event_sender: Option<EventSender>,
}

impl AgentContext {
    /// Create a new agent context
    pub fn new(
        session: Session,
        session_service: Arc<dyn SessionService>,
        tools: Arc<ToolRegistry>,
        llm_client: Arc<dyn LlmClient>,
        llm_config: LlmConfig,
    ) -> Self {
        Self {
            session,
            session_service,
            tools,
            llm_client,
            llm_config,
            invocation_id: Uuid::new_v4(),
            event_sender: None,
        }
    }

    /// Set the event sender
    pub fn with_event_sender(mut self, sender: EventSender) -> Self {
        self.event_sender = Some(sender);
        self
    }

    /// Start a new invocation
    pub fn new_invocation(&mut self) {
        self.invocation_id = Uuid::new_v4();
    }

    /// Emit an event
    pub fn emit(&mut self, event: Event) {
        // Add event to session history
        self.session.add_event(event.clone());

        // Send to event stream if available
        if let Some(ref sender) = self.event_sender {
            let _ = sender.emit(event);
        }
    }

    /// Save the session
    pub async fn save_session(&self) -> Result<(), crate::session::SessionError> {
        self.session_service.update(&self.session).await
    }

    /// Get a state value
    pub fn get_state<T: for<'de> serde::Deserialize<'de>>(&self, key: &str) -> Option<T> {
        self.session.get_state(key)
    }

    /// Set a state value
    pub fn set_state<T: serde::Serialize>(&mut self, key: impl Into<String>, value: &T) {
        self.session.set_state(key, value);
    }
}

/// Builder for creating agent contexts.
pub struct AgentContextBuilder {
    session: Option<Session>,
    session_service: Option<Arc<dyn SessionService>>,
    tools: Option<Arc<ToolRegistry>>,
    llm_client: Option<Arc<dyn LlmClient>>,
    llm_config: LlmConfig,
}

impl AgentContextBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            session: None,
            session_service: None,
            tools: None,
            llm_client: None,
            llm_config: LlmConfig::default(),
        }
    }

    /// Set the session
    pub fn session(mut self, session: Session) -> Self {
        self.session = Some(session);
        self
    }

    /// Set the session service
    pub fn session_service(mut self, service: Arc<dyn SessionService>) -> Self {
        self.session_service = Some(service);
        self
    }

    /// Set the tools
    pub fn tools(mut self, tools: Arc<ToolRegistry>) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Set the LLM client
    pub fn llm_client(mut self, client: Arc<dyn LlmClient>) -> Self {
        self.llm_client = Some(client);
        self
    }

    /// Set the LLM config
    pub fn llm_config(mut self, config: LlmConfig) -> Self {
        self.llm_config = config;
        self
    }

    /// Build the context
    pub fn build(self) -> Result<AgentContext, &'static str> {
        let session = self.session.unwrap_or_default();
        let session_service = self
            .session_service
            .ok_or("Session service is required")?;
        let tools = self
            .tools
            .unwrap_or_else(|| Arc::new(ToolRegistry::new()));
        let llm_client = self.llm_client.ok_or("LLM client is required")?;

        Ok(AgentContext::new(
            session,
            session_service,
            tools,
            llm_client,
            self.llm_config,
        ))
    }
}

impl Default for AgentContextBuilder {
    fn default() -> Self {
        Self::new()
    }
}
