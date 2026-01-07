//! Anthropic API client implementation.

use super::{LlmClient, LlmConfig, LlmError, LlmMessage, LlmResponse, LlmToolCall, MessageRole, TokenUsage};
use crate::tool::ToolDefinition;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

/// Anthropic API client.
pub struct AnthropicClient {
    api_key: String,
    client: reqwest::Client,
    base_url: String,
}

impl AnthropicClient {
    /// Create a new Anthropic client
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            client: reqwest::Client::new(),
            base_url: "https://api.anthropic.com/v1".to_string(),
        }
    }

    /// Set a custom base URL
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    fn convert_messages(&self, messages: &[LlmMessage]) -> (Option<String>, Vec<serde_json::Value>) {
        let mut system_prompt = None;
        let mut converted = Vec::new();

        for msg in messages {
            match msg.role {
                MessageRole::System => {
                    if let Some(ref content) = msg.content {
                        system_prompt = Some(content.clone());
                    }
                }
                MessageRole::User => {
                    if let Some(ref content) = msg.content {
                        converted.push(json!({
                            "role": "user",
                            "content": content
                        }));
                    }
                }
                MessageRole::Assistant => {
                    if let Some(ref tool_calls) = msg.tool_calls {
                        let content: Vec<serde_json::Value> = tool_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "type": "tool_use",
                                    "id": tc.id,
                                    "name": tc.name,
                                    "input": tc.arguments
                                })
                            })
                            .collect();
                        converted.push(json!({
                            "role": "assistant",
                            "content": content
                        }));
                    } else if let Some(ref content) = msg.content {
                        converted.push(json!({
                            "role": "assistant",
                            "content": content
                        }));
                    }
                }
                MessageRole::Tool => {
                    if let (Some(tool_call_id), Some(content)) = (&msg.tool_call_id, &msg.content) {
                        converted.push(json!({
                            "role": "user",
                            "content": [{
                                "type": "tool_result",
                                "tool_use_id": tool_call_id,
                                "content": content
                            }]
                        }));
                    }
                }
            }
        }

        (system_prompt, converted)
    }

    fn convert_tools(&self, tools: &[ToolDefinition]) -> Vec<serde_json::Value> {
        tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters
                })
            })
            .collect()
    }
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    content: Vec<ContentBlock>,
    stop_reason: Option<String>,
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum ContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct AnthropicError {
    error: AnthropicErrorDetail,
}

#[derive(Debug, Deserialize)]
struct AnthropicErrorDetail {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
}

#[async_trait]
impl LlmClient for AnthropicClient {
    fn provider(&self) -> &str {
        "anthropic"
    }

    async fn complete(
        &self,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
        config: &LlmConfig,
    ) -> Result<LlmResponse, LlmError> {
        let (system_prompt, converted_messages) = self.convert_messages(messages);

        let mut body = json!({
            "model": config.model,
            "messages": converted_messages,
            "max_tokens": config.max_tokens.unwrap_or(4096),
        });

        if let Some(ref system) = system_prompt.or(config.system_prompt.clone()) {
            body["system"] = json!(system);
        }

        if let Some(temp) = config.temperature {
            body["temperature"] = json!(temp);
        }

        if let Some(top_p) = config.top_p {
            body["top_p"] = json!(top_p);
        }

        if !tools.is_empty() {
            body["tools"] = json!(self.convert_tools(tools));
        }

        let response = self
            .client
            .post(format!("{}/messages", self.base_url))
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| LlmError::NetworkError(e.to_string()))?;

        let status = response.status();
        let text = response
            .text()
            .await
            .map_err(|e| LlmError::NetworkError(e.to_string()))?;

        if !status.is_success() {
            if status.as_u16() == 429 {
                return Err(LlmError::RateLimited);
            }
            if let Ok(error) = serde_json::from_str::<AnthropicError>(&text) {
                return Err(LlmError::ApiError(error.error.message));
            }
            return Err(LlmError::ApiError(format!("HTTP {}: {}", status, text)));
        }

        let response: AnthropicResponse = serde_json::from_str(&text)
            .map_err(|e| LlmError::InvalidResponse(format!("Failed to parse response: {}", e)))?;

        let mut content_text = String::new();
        let mut tool_calls = Vec::new();

        for block in response.content {
            match block {
                ContentBlock::Text { text } => {
                    if !content_text.is_empty() {
                        content_text.push('\n');
                    }
                    content_text.push_str(&text);
                }
                ContentBlock::ToolUse { id, name, input } => {
                    tool_calls.push(LlmToolCall {
                        id,
                        name,
                        arguments: input,
                    });
                }
            }
        }

        let usage = response.usage.map(|u| TokenUsage {
            prompt_tokens: u.input_tokens,
            completion_tokens: u.output_tokens,
            total_tokens: u.input_tokens + u.output_tokens,
        });

        Ok(LlmResponse {
            content: if content_text.is_empty() {
                None
            } else {
                Some(content_text)
            },
            tool_calls,
            usage,
            stop_reason: response.stop_reason,
        })
    }
}
