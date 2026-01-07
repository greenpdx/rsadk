//! Function tool wrapper for custom async functions.

use super::{ParameterSchema, Tool, ToolError, ToolResult};
use async_trait::async_trait;
use serde_json::Value;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// Type alias for tool execution functions.
pub type ToolFn = Arc<
    dyn Fn(Value) -> Pin<Box<dyn Future<Output = Result<ToolResult, ToolError>> + Send>>
        + Send
        + Sync,
>;

/// A tool created from an async function.
pub struct FunctionTool {
    name: String,
    description: String,
    parameters: ParameterSchema,
    func: ToolFn,
}

impl FunctionTool {
    /// Create a new function tool
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: ParameterSchema,
        func: ToolFn,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
            func,
        }
    }

    /// Create a function tool with a simple sync function
    pub fn from_sync<F>(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: ParameterSchema,
        func: F,
    ) -> Self
    where
        F: Fn(Value) -> Result<Value, String> + Send + Sync + 'static,
    {
        let func = Arc::new(func);
        Self::new(
            name,
            description,
            parameters,
            Arc::new(move |args| {
                let func = func.clone();
                Box::pin(async move {
                    match func(args) {
                        Ok(data) => Ok(ToolResult::success(data)),
                        Err(e) => Ok(ToolResult::failure(e)),
                    }
                })
            }),
        )
    }
}

#[async_trait]
impl Tool for FunctionTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> ParameterSchema {
        self.parameters.clone()
    }

    async fn execute(&self, args: Value) -> Result<ToolResult, ToolError> {
        (self.func)(args).await
    }
}

/// Builder for creating function tools with a fluent API.
pub struct FunctionToolBuilder {
    name: String,
    description: String,
    parameters: ParameterSchema,
}

impl FunctionToolBuilder {
    /// Start building a function tool
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: String::new(),
            parameters: ParameterSchema::object(),
        }
    }

    /// Set the description
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    /// Add a string parameter
    pub fn string_param(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        required: bool,
    ) -> Self {
        self.parameters = self
            .parameters
            .with_property(name, ParameterSchema::string(description), required);
        self
    }

    /// Add a number parameter
    pub fn number_param(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        required: bool,
    ) -> Self {
        self.parameters = self
            .parameters
            .with_property(name, ParameterSchema::number(description), required);
        self
    }

    /// Add a boolean parameter
    pub fn bool_param(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        required: bool,
    ) -> Self {
        self.parameters = self
            .parameters
            .with_property(name, ParameterSchema::boolean(description), required);
        self
    }

    /// Build with a sync function
    pub fn build_sync<F>(self, func: F) -> FunctionTool
    where
        F: Fn(Value) -> Result<Value, String> + Send + Sync + 'static,
    {
        FunctionTool::from_sync(self.name, self.description, self.parameters, func)
    }

    /// Build with an async function
    pub fn build_async(self, func: ToolFn) -> FunctionTool {
        FunctionTool::new(self.name, self.description, self.parameters, func)
    }
}
