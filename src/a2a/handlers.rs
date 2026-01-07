//! A2A request handlers.

use super::types::*;
use crate::agent::{Agent, AgentContext};
use crate::llm::{LlmClient, LlmConfig};
use crate::session::SessionService;
use crate::tool::ToolRegistry;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, error};
use uuid::Uuid;

/// A2A protocol handlers.
pub struct A2aHandlers {
    agent: Arc<dyn Agent>,
    agent_card: AgentCard,
    tasks: Arc<RwLock<HashMap<String, Task>>>,
    session_service: Arc<dyn SessionService>,
    tools: Arc<ToolRegistry>,
    llm_client: Arc<dyn LlmClient>,
    llm_config: LlmConfig,
}

impl A2aHandlers {
    /// Create new handlers
    pub fn new(
        agent: Arc<dyn Agent>,
        agent_card: AgentCard,
        session_service: Arc<dyn SessionService>,
        tools: Arc<ToolRegistry>,
        llm_client: Arc<dyn LlmClient>,
        llm_config: LlmConfig,
    ) -> Self {
        Self {
            agent,
            agent_card,
            tasks: Arc::new(RwLock::new(HashMap::new())),
            session_service,
            tools,
            llm_client,
            llm_config,
        }
    }

    /// Handle JSON-RPC request
    pub async fn handle_request(&self, request: JsonRpcRequest) -> JsonRpcResponse {
        debug!(method = %request.method, "Handling A2A request");

        let result = match request.method.as_str() {
            "a2a.getAgentCard" => self.get_agent_card().await,
            "a2a.sendMessage" => self.send_message(request.params).await,
            "a2a.getTask" => self.get_task(request.params).await,
            "a2a.listTasks" => self.list_tasks(request.params).await,
            "a2a.cancelTask" => self.cancel_task(request.params).await,
            _ => Err(JsonRpcError::method_not_found(&request.method)),
        };

        match result {
            Ok(value) => JsonRpcResponse::success(request.id, value),
            Err(error) => JsonRpcResponse::error(request.id, error),
        }
    }

    /// Get agent card
    async fn get_agent_card(&self) -> Result<serde_json::Value, JsonRpcError> {
        serde_json::to_value(&self.agent_card)
            .map_err(|e| JsonRpcError::internal_error(e.to_string()))
    }

    /// Send a message to the agent
    async fn send_message(
        &self,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, JsonRpcError> {
        let params = params.ok_or_else(|| JsonRpcError::invalid_params("Missing params"))?;
        let request: SendMessageRequest = serde_json::from_value(params)
            .map_err(|e| JsonRpcError::invalid_params(e.to_string()))?;

        // Extract text from message parts
        let text = request
            .message
            .parts
            .iter()
            .filter_map(|p| match p {
                A2aPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");

        if text.is_empty() {
            return Err(JsonRpcError::invalid_params("No text content in message"));
        }

        // Create or get session
        let session = if let Some(ref context_id) = request.message.context_id {
            let id = Uuid::parse_str(context_id)
                .map_err(|_| JsonRpcError::invalid_params("Invalid context_id"))?;
            self.session_service
                .get_or_create(id)
                .await
                .map_err(|e| JsonRpcError::internal_error(e.to_string()))?
        } else {
            self.session_service
                .create()
                .await
                .map_err(|e| JsonRpcError::internal_error(e.to_string()))?
        };

        // Create task
        let mut task = Task::new();
        if let Some(ref context_id) = request.message.context_id {
            task.context_id = Some(context_id.clone());
        }
        task.history.push(request.message.clone());
        task.status = TaskStatus::new(TaskState::Working);

        // Store task
        {
            let mut tasks = self.tasks.write().await;
            tasks.insert(task.id.clone(), task.clone());
        }

        // Create agent context
        let mut context = AgentContext::new(
            session,
            self.session_service.clone(),
            self.tools.clone(),
            self.llm_client.clone(),
            self.llm_config.clone(),
        );

        // Run agent
        let task_id = task.id.clone();
        match self.agent.run(&text, &mut context).await {
            Ok(mut stream) => {
                use futures::StreamExt;

                let mut response_text = String::new();
                while let Some(event) = stream.next().await {
                    if event.is_final_response() {
                        if let Some(text) = event.content.as_text() {
                            response_text = text.to_string();
                        }
                    }
                }

                // Update task with result
                let mut tasks = self.tasks.write().await;
                if let Some(task) = tasks.get_mut(&task_id) {
                    task.status = TaskStatus::new(TaskState::Completed);
                    task.history.push(A2aMessage::agent_text(&response_text));
                }

                // Return response
                let response = SendMessageResponse::Message(A2aMessage::agent_text(response_text));
                serde_json::to_value(response)
                    .map_err(|e| JsonRpcError::internal_error(e.to_string()))
            }
            Err(e) => {
                error!(error = %e, "Agent execution failed");

                // Update task with failure
                let mut tasks = self.tasks.write().await;
                if let Some(task) = tasks.get_mut(&task_id) {
                    task.status = TaskStatus::with_message(TaskState::Failed, e.to_string());
                }

                Err(JsonRpcError::internal_error(e.to_string()))
            }
        }
    }

    /// Get a task by ID
    async fn get_task(
        &self,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, JsonRpcError> {
        let params = params.ok_or_else(|| JsonRpcError::invalid_params("Missing params"))?;
        let request: GetTaskRequest = serde_json::from_value(params)
            .map_err(|e| JsonRpcError::invalid_params(e.to_string()))?;

        let tasks = self.tasks.read().await;
        let task = tasks
            .get(&request.task_id)
            .ok_or_else(|| JsonRpcError::task_not_found(&request.task_id))?;

        // Optionally limit history
        let mut task = task.clone();
        if let Some(limit) = request.history_length {
            let limit = limit as usize;
            if task.history.len() > limit {
                task.history = task.history.into_iter().rev().take(limit).rev().collect();
            }
        }

        serde_json::to_value(task).map_err(|e| JsonRpcError::internal_error(e.to_string()))
    }

    /// List tasks
    async fn list_tasks(
        &self,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, JsonRpcError> {
        let request: ListTasksRequest = params
            .map(|p| serde_json::from_value(p))
            .transpose()
            .map_err(|e| JsonRpcError::invalid_params(e.to_string()))?
            .unwrap_or(ListTasksRequest {
                context_id: None,
                status: None,
                page_size: None,
                page_token: None,
            });

        let tasks = self.tasks.read().await;
        let mut filtered: Vec<Task> = tasks
            .values()
            .filter(|t| {
                if let Some(ref context_id) = request.context_id {
                    if t.context_id.as_ref() != Some(context_id) {
                        return false;
                    }
                }
                if let Some(status) = request.status {
                    if t.status.state != status {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();

        // Simple pagination
        let page_size = request.page_size.unwrap_or(10) as usize;
        filtered.truncate(page_size);

        let response = ListTasksResponse {
            tasks: filtered,
            next_page_token: None,
        };

        serde_json::to_value(response).map_err(|e| JsonRpcError::internal_error(e.to_string()))
    }

    /// Cancel a task
    async fn cancel_task(
        &self,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, JsonRpcError> {
        let params = params.ok_or_else(|| JsonRpcError::invalid_params("Missing params"))?;
        let request: CancelTaskRequest = serde_json::from_value(params)
            .map_err(|e| JsonRpcError::invalid_params(e.to_string()))?;

        let mut tasks = self.tasks.write().await;
        let task = tasks
            .get_mut(&request.task_id)
            .ok_or_else(|| JsonRpcError::task_not_found(&request.task_id))?;

        if !task.status.state.is_terminal() {
            task.status = TaskStatus::new(TaskState::Cancelled);
        }

        serde_json::to_value(task.clone()).map_err(|e| JsonRpcError::internal_error(e.to_string()))
    }
}
