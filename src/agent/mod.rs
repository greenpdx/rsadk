//! Agent trait and implementations.
//!
//! Agents are autonomous execution units that process user requests,
//! optionally using tools and LLMs to generate responses.

mod context;
mod llm_agent;

pub use context::{AgentContext, AgentContextBuilder};
pub use llm_agent::{LlmAgent, LlmAgentBuilder};

use crate::event::EventStream;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use thiserror::Error;

/// Errors that can occur during agent execution.
#[derive(Debug, Error)]
pub enum AgentError {
    #[error("Execution failed: {0}")]
    ExecutionFailed(String),
    #[error("LLM error: {0}")]
    LlmError(#[from] crate::llm::LlmError),
    #[error("Tool error: {0}")]
    ToolError(#[from] crate::tool::ToolError),
    #[error("Session error: {0}")]
    SessionError(#[from] crate::session::SessionError),
    #[error("Max iterations exceeded")]
    MaxIterationsExceeded,
    #[error("Agent not found: {0}")]
    NotFound(String),
}

/// Configuration for an agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    /// Agent name
    pub name: String,
    /// Agent description
    pub description: String,
    /// System prompt for the agent
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Maximum iterations for the agentic loop
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    /// Model configuration
    #[serde(default)]
    pub model: Option<String>,
}

fn default_max_iterations() -> usize {
    10
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            name: "agent".to_string(),
            description: "A helpful AI agent".to_string(),
            system_prompt: None,
            max_iterations: 10,
            model: None,
        }
    }
}

impl AgentConfig {
    /// Create a new agent config with a name
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }

    /// Set the description
    pub fn with_description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    /// Set the system prompt
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Set max iterations
    pub fn with_max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = max;
        self
    }

    /// Set the model
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

/// Trait for agents.
#[async_trait]
pub trait Agent: Send + Sync {
    /// Get the agent's name
    fn name(&self) -> &str;

    /// Get the agent's description
    fn description(&self) -> &str;

    /// Run the agent with a user message
    async fn run(
        &self,
        message: &str,
        context: &mut AgentContext,
    ) -> Result<EventStream, AgentError>;
}

/// A registry for managing multiple agents.
pub struct AgentRegistry {
    agents: std::collections::HashMap<String, Arc<dyn Agent>>,
}

impl AgentRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self {
            agents: std::collections::HashMap::new(),
        }
    }

    /// Register an agent
    pub fn register(&mut self, agent: Arc<dyn Agent>) {
        self.agents.insert(agent.name().to_string(), agent);
    }

    /// Get an agent by name
    pub fn get(&self, name: &str) -> Option<Arc<dyn Agent>> {
        self.agents.get(name).cloned()
    }

    /// List all agent names
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.agents.keys().map(|s| s.as_str())
    }
}

impl Default for AgentRegistry {
    fn default() -> Self {
        Self::new()
    }
}
