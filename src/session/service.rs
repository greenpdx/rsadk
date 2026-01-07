//! Session service implementations.

use super::{Session, State};
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;
use tokio::sync::RwLock;
use uuid::Uuid;

/// Errors that can occur in session operations.
#[derive(Debug, Error)]
pub enum SessionError {
    #[error("Session not found: {0}")]
    NotFound(Uuid),
    #[error("Storage error: {0}")]
    Storage(String),
}

/// Service for managing sessions.
#[async_trait]
pub trait SessionService: Send + Sync {
    /// Create a new session
    async fn create(&self) -> Result<Session, SessionError>;

    /// Get a session by ID
    async fn get(&self, id: Uuid) -> Result<Session, SessionError>;

    /// Update a session
    async fn update(&self, session: &Session) -> Result<(), SessionError>;

    /// Delete a session
    async fn delete(&self, id: Uuid) -> Result<(), SessionError>;

    /// List sessions by context ID
    async fn list_by_context(&self, context_id: Uuid) -> Result<Vec<Session>, SessionError>;

    /// Get or create a session
    async fn get_or_create(&self, id: Uuid) -> Result<Session, SessionError> {
        match self.get(id).await {
            Ok(session) => Ok(session),
            Err(SessionError::NotFound(_)) => {
                let mut session = Session::with_id(id);
                session.id = id;
                self.update(&session).await?;
                Ok(session)
            }
            Err(e) => Err(e),
        }
    }

    /// Update session state
    async fn update_state(&self, id: Uuid, state: State) -> Result<(), SessionError> {
        let mut session = self.get(id).await?;
        session.state.extend(state);
        self.update(&session).await
    }
}

/// In-memory session service for development and testing.
pub struct InMemorySessionService {
    sessions: Arc<RwLock<HashMap<Uuid, Session>>>,
}

impl InMemorySessionService {
    /// Create a new in-memory session service
    pub fn new() -> Self {
        Self {
            sessions: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

impl Default for InMemorySessionService {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl SessionService for InMemorySessionService {
    async fn create(&self) -> Result<Session, SessionError> {
        let session = Session::new();
        let mut sessions = self.sessions.write().await;
        sessions.insert(session.id, session.clone());
        Ok(session)
    }

    async fn get(&self, id: Uuid) -> Result<Session, SessionError> {
        let sessions = self.sessions.read().await;
        sessions.get(&id).cloned().ok_or(SessionError::NotFound(id))
    }

    async fn update(&self, session: &Session) -> Result<(), SessionError> {
        let mut sessions = self.sessions.write().await;
        sessions.insert(session.id, session.clone());
        Ok(())
    }

    async fn delete(&self, id: Uuid) -> Result<(), SessionError> {
        let mut sessions = self.sessions.write().await;
        sessions.remove(&id).ok_or(SessionError::NotFound(id))?;
        Ok(())
    }

    async fn list_by_context(&self, context_id: Uuid) -> Result<Vec<Session>, SessionError> {
        let sessions = self.sessions.read().await;
        Ok(sessions
            .values()
            .filter(|s| s.context_id == Some(context_id))
            .cloned()
            .collect())
    }
}
