//! LLM-powered agent implementation.

use super::{Agent, AgentConfig, AgentContext, AgentError};
use crate::event::{Event, EventContent, EventSender, EventStream, Part, Role, ToolCall, ToolResult as EventToolResult};
use crate::llm::LlmMessage;
use crate::tool::{Tool, ToolRegistry};
use async_trait::async_trait;
use std::sync::Arc;
use tracing::{debug, info};

/// An agent powered by a large language model.
pub struct LlmAgent {
    config: AgentConfig,
    tools: Arc<ToolRegistry>,
}

impl LlmAgent {
    /// Create a new LLM agent
    pub fn new(config: AgentConfig) -> Self {
        Self {
            config,
            tools: Arc::new(ToolRegistry::new()),
        }
    }

    /// Create an LLM agent with tools
    pub fn with_tools(config: AgentConfig, tools: Arc<ToolRegistry>) -> Self {
        Self { config, tools }
    }

    /// Build messages for the LLM from session history
    fn build_messages(&self, context: &AgentContext, user_message: &str) -> Vec<LlmMessage> {
        let mut messages = Vec::new();

        // Add system prompt
        if let Some(ref system_prompt) = self.config.system_prompt {
            messages.push(LlmMessage::system(system_prompt));
        }

        // Add history from session
        for event in context.session.messages() {
            match (&event.role, &event.content) {
                (Role::User, EventContent::Message { parts }) => {
                    if let Some(text) = parts.iter().find_map(|p| p.as_text()) {
                        messages.push(LlmMessage::user(text));
                    }
                }
                (Role::Agent, EventContent::Message { parts }) => {
                    if let Some(text) = parts.iter().find_map(|p| p.as_text()) {
                        messages.push(LlmMessage::assistant(text));
                    }
                }
                (Role::Agent, EventContent::ToolCalls { calls }) => {
                    let llm_calls = calls
                        .iter()
                        .map(|c| crate::llm::LlmToolCall {
                            id: c.id.clone(),
                            name: c.name.clone(),
                            arguments: c.arguments.clone(),
                        })
                        .collect();
                    messages.push(LlmMessage::assistant_tool_calls(llm_calls));
                }
                (Role::Tool, EventContent::ToolResults { results }) => {
                    for result in results {
                        let content = if result.success {
                            result
                                .content
                                .iter()
                                .find_map(|p| p.as_text())
                                .unwrap_or("Success")
                                .to_string()
                        } else {
                            result.error.clone().unwrap_or_else(|| "Error".to_string())
                        };
                        messages.push(LlmMessage::tool_result(&result.tool_call_id, content));
                    }
                }
                _ => {}
            }
        }

        // Add current user message
        messages.push(LlmMessage::user(user_message));

        messages
    }

    /// Execute tool calls and return results
    async fn execute_tools(
        &self,
        context: &mut AgentContext,
        tool_calls: &[crate::llm::LlmToolCall],
    ) -> Vec<EventToolResult> {
        let mut results = Vec::new();

        for call in tool_calls {
            debug!(tool = %call.name, "Executing tool");

            let result = match context.tools.execute(&call.name, call.arguments.clone()).await {
                Ok(tool_result) => {
                    if tool_result.success {
                        EventToolResult {
                            tool_call_id: call.id.clone(),
                            success: true,
                            content: vec![Part::text(
                                serde_json::to_string(&tool_result.data).unwrap_or_default(),
                            )],
                            error: None,
                        }
                    } else {
                        EventToolResult {
                            tool_call_id: call.id.clone(),
                            success: false,
                            content: vec![],
                            error: tool_result.error,
                        }
                    }
                }
                Err(e) => EventToolResult {
                    tool_call_id: call.id.clone(),
                    success: false,
                    content: vec![],
                    error: Some(e.to_string()),
                },
            };

            results.push(result);
        }

        results
    }

    /// Run the agentic loop
    async fn run_loop(
        &self,
        user_message: &str,
        context: &mut AgentContext,
        _event_sender: &EventSender,
    ) -> Result<(), AgentError> {
        // Emit user message event
        let user_event = Event::user_message(context.invocation_id, user_message);
        context.emit(user_event.clone());

        // Build initial messages
        let mut messages = self.build_messages(context, user_message);

        // Get tool definitions
        let tool_defs = context.tools.definitions();

        // Agentic loop
        for iteration in 0..self.config.max_iterations {
            debug!(iteration, "Agent loop iteration");

            // Call LLM
            let response = context
                .llm_client
                .complete(&messages, &tool_defs, &context.llm_config)
                .await?;

            // Check for tool calls
            if response.has_tool_calls() {
                info!(count = response.tool_calls.len(), "Processing tool calls");

                // Emit tool calls event
                let tool_calls: Vec<ToolCall> = response
                    .tool_calls
                    .iter()
                    .map(|c| ToolCall {
                        id: c.id.clone(),
                        name: c.name.clone(),
                        arguments: c.arguments.clone(),
                    })
                    .collect();

                let tool_calls_event = Event::new(
                    context.invocation_id,
                    &self.config.name,
                    Role::Agent,
                    EventContent::tool_calls(tool_calls),
                );
                context.emit(tool_calls_event);

                // Add assistant message with tool calls to messages
                messages.push(LlmMessage::assistant_tool_calls(response.tool_calls.clone()));

                // Execute tools
                let results = self.execute_tools(context, &response.tool_calls).await;

                // Emit tool results event
                let tool_results_event = Event::new(
                    context.invocation_id,
                    "tools",
                    Role::Tool,
                    EventContent::tool_results(results.clone()),
                );
                context.emit(tool_results_event);

                // Add tool results to messages
                for result in &results {
                    let content = if result.success {
                        result
                            .content
                            .iter()
                            .find_map(|p| p.as_text())
                            .unwrap_or("Success")
                            .to_string()
                    } else {
                        result.error.clone().unwrap_or_else(|| "Error".to_string())
                    };
                    messages.push(LlmMessage::tool_result(&result.tool_call_id, content));
                }
            } else {
                // No tool calls, emit final response
                let content = response.content.unwrap_or_default();
                let final_event = Event::agent_message(
                    context.invocation_id,
                    &self.config.name,
                    &content,
                );
                context.emit(final_event);

                // Save session
                context.save_session().await?;

                return Ok(());
            }
        }

        Err(AgentError::MaxIterationsExceeded)
    }
}

#[async_trait]
impl Agent for LlmAgent {
    fn name(&self) -> &str {
        &self.config.name
    }

    fn description(&self) -> &str {
        &self.config.description
    }

    async fn run(
        &self,
        message: &str,
        context: &mut AgentContext,
    ) -> Result<EventStream, AgentError> {
        // Create event channel
        let (sender, stream) = EventSender::new(100);

        // Clone what we need for the async task
        let message = message.to_string();
        let _config = self.config.clone();
        let _tools = self.tools.clone();

        // Update context with tools if agent has its own
        if !self.tools.definitions().is_empty() {
            // Merge agent tools with context tools
            // For now, just use agent's tools
        }

        // Run the loop
        self.run_loop(&message, context, &sender).await?;

        Ok(stream)
    }
}

/// Builder for creating LLM agents.
pub struct LlmAgentBuilder {
    config: AgentConfig,
    tools: ToolRegistry,
}

impl LlmAgentBuilder {
    /// Create a new builder
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            config: AgentConfig::new(name),
            tools: ToolRegistry::new(),
        }
    }

    /// Set the description
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.config.description = desc.into();
        self
    }

    /// Set the system prompt
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.config.system_prompt = Some(prompt.into());
        self
    }

    /// Set max iterations
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.config.max_iterations = max;
        self
    }

    /// Set the model
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.config.model = Some(model.into());
        self
    }

    /// Add a tool
    pub fn tool(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.register(tool);
        self
    }

    /// Add built-in tools
    pub fn with_builtin_tools(mut self) -> Self {
        self.tools = ToolRegistry::with_builtins();
        self
    }

    /// Build the agent
    pub fn build(self) -> LlmAgent {
        LlmAgent {
            config: self.config,
            tools: Arc::new(self.tools),
        }
    }
}
