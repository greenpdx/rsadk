//! Google Gemini API client implementation.

use super::{LlmClient, LlmConfig, LlmError, LlmMessage, LlmResponse, LlmToolCall, MessageRole, TokenUsage};
use crate::tool::ToolDefinition;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

/// Gemini API client.
pub struct GeminiClient {
    api_key: String,
    client: reqwest::Client,
    base_url: String,
}

impl GeminiClient {
    /// Create a new Gemini client
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            client: reqwest::Client::new(),
            base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
        }
    }

    /// Set a custom base URL (for Vertex AI)
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    fn convert_messages(&self, messages: &[LlmMessage]) -> (Option<String>, Vec<serde_json::Value>) {
        let mut system_instruction = None;
        let mut contents = Vec::new();

        for msg in messages {
            match msg.role {
                MessageRole::System => {
                    if let Some(ref content) = msg.content {
                        system_instruction = Some(content.clone());
                    }
                }
                MessageRole::User => {
                    if let Some(ref content) = msg.content {
                        contents.push(json!({
                            "role": "user",
                            "parts": [{ "text": content }]
                        }));
                    }
                }
                MessageRole::Assistant => {
                    if let Some(ref tool_calls) = msg.tool_calls {
                        let parts: Vec<serde_json::Value> = tool_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "functionCall": {
                                        "name": tc.name,
                                        "args": tc.arguments
                                    }
                                })
                            })
                            .collect();
                        contents.push(json!({
                            "role": "model",
                            "parts": parts
                        }));
                    } else if let Some(ref content) = msg.content {
                        contents.push(json!({
                            "role": "model",
                            "parts": [{ "text": content }]
                        }));
                    }
                }
                MessageRole::Tool => {
                    if let Some(ref content) = msg.content {
                        // In Gemini, tool results are sent as function responses
                        contents.push(json!({
                            "role": "user",
                            "parts": [{
                                "functionResponse": {
                                    "name": msg.tool_call_id.as_deref().unwrap_or("unknown"),
                                    "response": {
                                        "result": content
                                    }
                                }
                            }]
                        }));
                    }
                }
            }
        }

        (system_instruction, contents)
    }

    fn convert_tools(&self, tools: &[ToolDefinition]) -> serde_json::Value {
        let function_declarations: Vec<serde_json::Value> = tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters
                })
            })
            .collect();

        json!([{
            "functionDeclarations": function_declarations
        }])
    }
}

#[derive(Debug, Deserialize)]
struct GeminiResponse {
    candidates: Option<Vec<GeminiCandidate>>,
    #[serde(rename = "usageMetadata")]
    usage_metadata: Option<GeminiUsage>,
}

#[derive(Debug, Deserialize)]
struct GeminiCandidate {
    content: GeminiContent,
    #[serde(rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiContent {
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Deserialize)]
struct GeminiPart {
    text: Option<String>,
    #[serde(rename = "functionCall")]
    function_call: Option<GeminiFunctionCall>,
}

#[derive(Debug, Deserialize)]
struct GeminiFunctionCall {
    name: String,
    args: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct GeminiUsage {
    #[serde(rename = "promptTokenCount")]
    prompt_token_count: Option<u32>,
    #[serde(rename = "candidatesTokenCount")]
    candidates_token_count: Option<u32>,
    #[serde(rename = "totalTokenCount")]
    total_token_count: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct GeminiError {
    error: GeminiErrorDetail,
}

#[derive(Debug, Deserialize)]
struct GeminiErrorDetail {
    message: String,
    status: Option<String>,
}

#[async_trait]
impl LlmClient for GeminiClient {
    fn provider(&self) -> &str {
        "gemini"
    }

    async fn complete(
        &self,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
        config: &LlmConfig,
    ) -> Result<LlmResponse, LlmError> {
        let (system_instruction, contents) = self.convert_messages(messages);

        let mut body = json!({
            "contents": contents,
        });

        // Add system instruction
        if let Some(ref system) = system_instruction.or(config.system_prompt.clone()) {
            body["systemInstruction"] = json!({
                "parts": [{ "text": system }]
            });
        }

        // Add generation config
        let mut generation_config = json!({});
        if let Some(max_tokens) = config.max_tokens {
            generation_config["maxOutputTokens"] = json!(max_tokens);
        }
        if let Some(temp) = config.temperature {
            generation_config["temperature"] = json!(temp);
        }
        if let Some(top_p) = config.top_p {
            generation_config["topP"] = json!(top_p);
        }
        if generation_config != json!({}) {
            body["generationConfig"] = generation_config;
        }

        // Add tools
        if !tools.is_empty() {
            body["tools"] = self.convert_tools(tools);
        }

        let url = format!(
            "{}/models/{}:generateContent?key={}",
            self.base_url, config.model, self.api_key
        );

        let response = self
            .client
            .post(&url)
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
            if let Ok(error) = serde_json::from_str::<GeminiError>(&text) {
                return Err(LlmError::ApiError(error.error.message));
            }
            return Err(LlmError::ApiError(format!("HTTP {}: {}", status, text)));
        }

        let response: GeminiResponse = serde_json::from_str(&text)
            .map_err(|e| LlmError::InvalidResponse(format!("Failed to parse response: {}", e)))?;

        let candidate = response
            .candidates
            .and_then(|mut c| c.pop())
            .ok_or_else(|| LlmError::InvalidResponse("No candidates in response".into()))?;

        let mut content_text = String::new();
        let mut tool_calls = Vec::new();

        for part in candidate.content.parts {
            if let Some(text) = part.text {
                if !content_text.is_empty() {
                    content_text.push('\n');
                }
                content_text.push_str(&text);
            }
            if let Some(fc) = part.function_call {
                tool_calls.push(LlmToolCall {
                    id: format!("call_{}", uuid::Uuid::new_v4()),
                    name: fc.name,
                    arguments: fc.args,
                });
            }
        }

        let usage = response.usage_metadata.map(|u| TokenUsage {
            prompt_tokens: u.prompt_token_count.unwrap_or(0),
            completion_tokens: u.candidates_token_count.unwrap_or(0),
            total_tokens: u.total_token_count.unwrap_or(0),
        });

        Ok(LlmResponse {
            content: if content_text.is_empty() {
                None
            } else {
                Some(content_text)
            },
            tool_calls,
            usage,
            stop_reason: candidate.finish_reason,
        })
    }
}
