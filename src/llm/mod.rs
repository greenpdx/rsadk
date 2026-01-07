//! LLM provider abstraction.
//!
//! Provides a unified interface for interacting with various LLM providers
//! including OpenAI, Anthropic, and Google Gemini.

mod anthropic;
mod gemini;
mod openai;

pub use anthropic::AnthropicClient;
pub use gemini::GeminiClient;
pub use openai::OpenAiClient;

use crate::tool::ToolDefinition;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors that can occur during LLM operations.
#[derive(Debug, Error)]
pub enum LlmError {
    #[error("API error: {0}")]
    ApiError(String),
    #[error("Rate limited")]
    RateLimited,
    #[error("Invalid response: {0}")]
    InvalidResponse(String),
    #[error("Network error: {0}")]
    NetworkError(String),
    #[error("Configuration error: {0}")]
    ConfigError(String),
}

/// Role in a conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// A tool call from the LLM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// A message in the conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: MessageRole,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<LlmToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl LlmMessage {
    /// Create a system message
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::System,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Create a user message
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::User,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Create an assistant message
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Create an assistant message with tool calls
    pub fn assistant_tool_calls(tool_calls: Vec<LlmToolCall>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: None,
            tool_calls: Some(tool_calls),
            tool_call_id: None,
        }
    }

    /// Create a tool result message
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Tool,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// Response from the LLM.
#[derive(Debug, Clone)]
pub struct LlmResponse {
    /// The generated content
    pub content: Option<String>,
    /// Tool calls requested by the model
    pub tool_calls: Vec<LlmToolCall>,
    /// Usage statistics
    pub usage: Option<TokenUsage>,
    /// Stop reason
    pub stop_reason: Option<String>,
}

impl LlmResponse {
    /// Check if this response has tool calls
    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
    }

    /// Get text content or empty string
    pub fn text(&self) -> &str {
        self.content.as_deref().unwrap_or("")
    }
}

/// Token usage statistics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// Configuration for LLM requests.
#[derive(Debug, Clone)]
pub struct LlmConfig {
    /// Model identifier
    pub model: String,
    /// Maximum tokens to generate
    pub max_tokens: Option<u32>,
    /// Temperature for sampling
    pub temperature: Option<f32>,
    /// Top-p sampling
    pub top_p: Option<f32>,
    /// System prompt
    pub system_prompt: Option<String>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            model: "gpt-4".to_string(),
            max_tokens: Some(4096),
            temperature: Some(0.7),
            top_p: None,
            system_prompt: None,
        }
    }
}

impl LlmConfig {
    /// Create config for OpenAI GPT-4
    pub fn gpt4() -> Self {
        Self {
            model: "gpt-4-turbo-preview".to_string(),
            ..Default::default()
        }
    }

    /// Create config for OpenAI GPT-4o
    pub fn gpt4o() -> Self {
        Self {
            model: "gpt-4o".to_string(),
            ..Default::default()
        }
    }

    /// Create config for Claude 3.5 Sonnet
    pub fn claude_sonnet() -> Self {
        Self {
            model: "claude-3-5-sonnet-20241022".to_string(),
            max_tokens: Some(8192),
            ..Default::default()
        }
    }

    /// Create config for Claude 3 Opus
    pub fn claude_opus() -> Self {
        Self {
            model: "claude-3-opus-20240229".to_string(),
            max_tokens: Some(4096),
            ..Default::default()
        }
    }

    /// Create config for Gemini Pro
    pub fn gemini_pro() -> Self {
        Self {
            model: "gemini-1.5-pro".to_string(),
            ..Default::default()
        }
    }

    /// Create config for Gemini Flash
    pub fn gemini_flash() -> Self {
        Self {
            model: "gemini-1.5-flash".to_string(),
            ..Default::default()
        }
    }

    /// Set the system prompt
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    /// Set temperature
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }

    /// Set max tokens
    pub fn with_max_tokens(mut self, max: u32) -> Self {
        self.max_tokens = Some(max);
        self
    }
}

/// Trait for LLM clients.
#[async_trait]
pub trait LlmClient: Send + Sync {
    /// Get the provider name
    fn provider(&self) -> &str;

    /// Complete a conversation
    async fn complete(
        &self,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
        config: &LlmConfig,
    ) -> Result<LlmResponse, LlmError>;
}

/// Available LLM providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmProvider {
    OpenAi,
    Anthropic,
    Gemini,
}

impl LlmProvider {
    /// Get environment variable name for API key
    pub fn api_key_env(&self) -> &'static str {
        match self {
            LlmProvider::OpenAi => "OPENAI_API_KEY",
            LlmProvider::Anthropic => "ANTHROPIC_API_KEY",
            LlmProvider::Gemini => "GOOGLE_API_KEY",
        }
    }
}

/// Create an LLM client for the specified provider.
pub fn create_client(provider: LlmProvider) -> Result<Box<dyn LlmClient>, LlmError> {
    let api_key = std::env::var(provider.api_key_env())
        .map_err(|_| LlmError::ConfigError(format!("Missing {} environment variable", provider.api_key_env())))?;

    match provider {
        LlmProvider::OpenAi => Ok(Box::new(OpenAiClient::new(api_key))),
        LlmProvider::Anthropic => Ok(Box::new(AnthropicClient::new(api_key))),
        LlmProvider::Gemini => Ok(Box::new(GeminiClient::new(api_key))),
    }
}
