//! Agent runner for orchestrating execution.

mod cli;

pub use cli::CliRunner;

use crate::agent::{Agent, AgentContext, AgentError};
use crate::event::Event;
use crate::llm::{create_client, LlmClient, LlmConfig, LlmProvider};
use crate::session::{InMemorySessionService, Session, SessionService};
use crate::tool::ToolRegistry;
use futures::StreamExt;
use std::sync::Arc;
use thiserror::Error;

/// Errors that can occur during runner operations.
#[derive(Debug, Error)]
pub enum RunnerError {
    #[error("Agent error: {0}")]
    Agent(#[from] AgentError),
    #[error("LLM error: {0}")]
    Llm(#[from] crate::llm::LlmError),
    #[error("Configuration error: {0}")]
    Config(String),
}

/// Configuration for the runner.
#[derive(Debug, Clone)]
pub struct RunnerConfig {
    /// LLM provider to use
    pub provider: LlmProvider,
    /// LLM configuration
    pub llm_config: LlmConfig,
    /// Whether to use built-in tools
    pub use_builtin_tools: bool,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            provider: LlmProvider::OpenAi,
            llm_config: LlmConfig::gpt4o(),
            use_builtin_tools: true,
        }
    }
}

impl RunnerConfig {
    /// Create config for OpenAI
    pub fn openai() -> Self {
        Self {
            provider: LlmProvider::OpenAi,
            llm_config: LlmConfig::gpt4o(),
            use_builtin_tools: true,
        }
    }

    /// Create config for Anthropic
    pub fn anthropic() -> Self {
        Self {
            provider: LlmProvider::Anthropic,
            llm_config: LlmConfig::claude_sonnet(),
            use_builtin_tools: true,
        }
    }

    /// Create config for Gemini
    pub fn gemini() -> Self {
        Self {
            provider: LlmProvider::Gemini,
            llm_config: LlmConfig::gemini_flash(),
            use_builtin_tools: true,
        }
    }

    /// Set a custom system prompt
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.llm_config = self.llm_config.with_system_prompt(prompt);
        self
    }
}

/// Runner for executing agents.
pub struct Runner {
    agent: Arc<dyn Agent>,
    llm_client: Arc<dyn LlmClient>,
    llm_config: LlmConfig,
    session_service: Arc<dyn SessionService>,
    tools: Arc<ToolRegistry>,
}

impl Runner {
    /// Create a new runner
    pub fn new(
        agent: Arc<dyn Agent>,
        config: RunnerConfig,
    ) -> Result<Self, RunnerError> {
        let llm_client = create_client(config.provider)?;

        let tools = if config.use_builtin_tools {
            Arc::new(ToolRegistry::with_builtins())
        } else {
            Arc::new(ToolRegistry::new())
        };

        Ok(Self {
            agent,
            llm_client: Arc::from(llm_client),
            llm_config: config.llm_config,
            session_service: Arc::new(InMemorySessionService::new()),
            tools,
        })
    }

    /// Create a runner with custom components
    pub fn with_components(
        agent: Arc<dyn Agent>,
        llm_client: Arc<dyn LlmClient>,
        llm_config: LlmConfig,
        session_service: Arc<dyn SessionService>,
        tools: Arc<ToolRegistry>,
    ) -> Self {
        Self {
            agent,
            llm_client,
            llm_config,
            session_service,
            tools,
        }
    }

    /// Run the agent with a message in a new session
    pub async fn run(&self, message: &str) -> Result<Vec<Event>, RunnerError> {
        let session = self.session_service.create().await.map_err(AgentError::from)?;
        self.run_with_session(message, session).await
    }

    /// Run the agent with a message in an existing session
    pub async fn run_with_session(
        &self,
        message: &str,
        session: Session,
    ) -> Result<Vec<Event>, RunnerError> {
        let mut context = AgentContext::new(
            session,
            self.session_service.clone(),
            self.tools.clone(),
            self.llm_client.clone(),
            self.llm_config.clone(),
        );

        let mut stream = self.agent.run(message, &mut context).await?;

        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            events.push(event);
        }

        Ok(events)
    }

    /// Get the session service
    pub fn session_service(&self) -> &Arc<dyn SessionService> {
        &self.session_service
    }

    /// Get the tool registry
    pub fn tools(&self) -> &Arc<ToolRegistry> {
        &self.tools
    }
}
