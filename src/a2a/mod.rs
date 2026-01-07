//! A2A (Agent-to-Agent) protocol implementation.
//!
//! Implements the A2A protocol for agent interoperability,
//! supporting JSON-RPC 2.0 over HTTP.

mod handlers;
mod server;
mod types;

pub use handlers::A2aHandlers;
pub use server::{A2aServer, A2aServerConfig};
pub use types::*;
