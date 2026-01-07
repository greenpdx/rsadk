//! RSADK - Rust Agent Development Kit
//!
//! A feature-complete Rust-based AI agent framework inspired by Google's ADK,
//! implementing the A2A (Agent-to-Agent) protocol for interoperability.
//!
//! # Features
//!
//! - **Multiple LLM Providers**: Support for OpenAI, Anthropic, and Google Gemini
//! - **Tool System**: Extensible tool framework with built-in tools
//! - **Session Management**: Persistent conversation state and memory
//! - **Event-Driven Architecture**: Real-time event streaming
//! - **A2A Protocol**: Full A2A JSON-RPC server for agent interoperability
//!
//! # Quick Start
//!
//! ```rust,no_run
//! use rsadk::prelude::*;
//!
//! #[tokio::main]
//! async fn main() -> anyhow::Result<()> {
//!     // Create an agent
//!     let agent = LlmAgentBuilder::new("assistant")
//!         .description("A helpful AI assistant")
//!         .system_prompt("You are a helpful assistant.")
//!         .with_builtin_tools()
//!         .build();
//!
//!     // Create a runner
//!     let config = RunnerConfig::openai();
//!     let runner = Runner::new(std::sync::Arc::new(agent), config)?;
//!
//!     // Run the agent
//!     let events = runner.run("What is 2 + 2?").await?;
//!     for event in events {
//!         if event.is_final_response() {
//!             println!("{}", event.content.as_text().unwrap_or_default());
//!         }
//!     }
//!
//!     Ok(())
//! }
//! ```

pub mod a2a;
pub mod agent;
pub mod event;
pub mod llm;
pub mod runner;
pub mod session;
pub mod tool;

/// Prelude for convenient imports
pub mod prelude {
    pub use crate::agent::{Agent, AgentConfig, AgentContext, LlmAgent, LlmAgentBuilder};
    pub use crate::event::{Event, EventAction, EventContent, Part, Role};
    pub use crate::llm::{create_client, LlmClient, LlmConfig, LlmMessage, LlmProvider};
    pub use crate::runner::{CliRunner, Runner, RunnerConfig};
    pub use crate::session::{InMemorySessionService, Session, SessionService, State};
    pub use crate::tool::{
        FunctionTool, FunctionToolBuilder, ParameterSchema, Tool, ToolRegistry, ToolResult,
    };

    // A2A types
    pub use crate::a2a::{
        A2aHandlers, A2aMessage, A2aPart, A2aServer, A2aServerConfig, AgentCard, Task, TaskState,
    };
}

// Re-export commonly used types at crate root
pub use agent::{Agent, AgentConfig, AgentContext, LlmAgent};
pub use event::{Event, EventAction, EventContent, Part, Role};
pub use llm::{LlmClient, LlmConfig, LlmMessage, LlmProvider};
pub use runner::{CliRunner, Runner, RunnerConfig};
pub use session::{Session, SessionService, State};
pub use tool::{Tool, ToolRegistry, ToolResult};

/// Re-export anyhow for error handling
pub use anyhow::{Error, Result};
