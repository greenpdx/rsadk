//! A2A HTTP server.

use super::handlers::A2aHandlers;
use super::types::{JsonRpcRequest, JsonRpcResponse, JsonRpcError};
use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;
use tracing::info;

/// A2A protocol server.
pub struct A2aServer {
    handlers: Arc<A2aHandlers>,
    addr: SocketAddr,
}

impl A2aServer {
    /// Create a new server
    pub fn new(handlers: A2aHandlers, addr: SocketAddr) -> Self {
        Self {
            handlers: Arc::new(handlers),
            addr,
        }
    }

    /// Build the router
    fn router(&self) -> Router {
        let cors = CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(Any)
            .allow_headers(Any);

        Router::new()
            .route("/", post(handle_jsonrpc))
            .route("/a2a", post(handle_jsonrpc))
            .route("/.well-known/agent.json", get(handle_agent_card))
            .route("/health", get(health_check))
            .layer(cors)
            .layer(TraceLayer::new_for_http())
            .with_state(self.handlers.clone())
    }

    /// Start the server
    pub async fn serve(self) -> std::io::Result<()> {
        let router = self.router();

        info!(addr = %self.addr, "Starting A2A server");

        let listener = TcpListener::bind(self.addr).await?;
        axum::serve(listener, router).await
    }

    /// Get the server address
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
}

/// Handle JSON-RPC requests
async fn handle_jsonrpc(
    State(handlers): State<Arc<A2aHandlers>>,
    Json(request): Json<serde_json::Value>,
) -> impl IntoResponse {
    // Try to parse as a single request or batch
    if let Ok(req) = serde_json::from_value::<JsonRpcRequest>(request.clone()) {
        let response = handlers.handle_request(req).await;
        return Json(response);
    }

    // Handle parse error
    let response = JsonRpcResponse::error(
        serde_json::Value::Null,
        JsonRpcError::parse_error(),
    );
    Json(response)
}

/// Handle agent card requests
async fn handle_agent_card(State(handlers): State<Arc<A2aHandlers>>) -> impl IntoResponse {
    let request = JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        method: "a2a.getAgentCard".to_string(),
        params: None,
        id: serde_json::Value::String("agent-card".to_string()),
    };

    let response = handlers.handle_request(request).await;

    if let Some(result) = response.result {
        Json(result)
    } else {
        Json(serde_json::json!({"error": "Failed to get agent card"}))
    }
}

/// Health check endpoint
async fn health_check() -> impl IntoResponse {
    (StatusCode::OK, "OK")
}

/// Configuration for the A2A server.
#[derive(Debug, Clone)]
pub struct A2aServerConfig {
    /// Host to bind to
    pub host: String,
    /// Port to bind to
    pub port: u16,
}

impl Default for A2aServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
        }
    }
}

impl A2aServerConfig {
    /// Create a new config
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            port,
        }
    }

    /// Get the socket address
    pub fn addr(&self) -> SocketAddr {
        format!("{}:{}", self.host, self.port)
            .parse()
            .expect("Invalid address")
    }
}
