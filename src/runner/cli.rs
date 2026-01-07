//! CLI runner for interactive agent sessions.

use super::{Runner, RunnerConfig, RunnerError};
use crate::agent::{Agent, LlmAgentBuilder};
use crate::event::{Event, EventContent, Role};
use crate::session::Session;
use std::io::{self, BufRead, Write};
use std::sync::Arc;

/// CLI runner for interactive agent sessions.
pub struct CliRunner {
    runner: Runner,
    session: Session,
}

impl CliRunner {
    /// Create a new CLI runner with default agent
    pub fn new(config: RunnerConfig) -> Result<Self, RunnerError> {
        let agent = LlmAgentBuilder::new("assistant")
            .description("A helpful AI assistant")
            .system_prompt(
                "You are a helpful AI assistant. You can use tools to help answer questions. \
                 Be concise and helpful in your responses.",
            )
            .with_builtin_tools()
            .build();

        let runner = Runner::new(Arc::new(agent), config)?;
        let session = Session::new();

        Ok(Self { runner, session })
    }

    /// Create a CLI runner with a custom agent
    pub fn with_agent(agent: Arc<dyn Agent>, config: RunnerConfig) -> Result<Self, RunnerError> {
        let runner = Runner::new(agent, config)?;
        let session = Session::new();

        Ok(Self { runner, session })
    }

    /// Run the interactive REPL
    pub async fn run_repl(&mut self) -> Result<(), RunnerError> {
        println!("RSADK Interactive Agent");
        println!("Type 'quit' or 'exit' to exit, 'clear' to start a new session");
        println!("----------------------------------------");

        let stdin = io::stdin();
        let mut stdout = io::stdout();

        loop {
            print!("\nYou: ");
            stdout.flush().unwrap();

            let mut input = String::new();
            if stdin.lock().read_line(&mut input).is_err() {
                break;
            }

            let input = input.trim();

            if input.is_empty() {
                continue;
            }

            match input.to_lowercase().as_str() {
                "quit" | "exit" => {
                    println!("Goodbye!");
                    break;
                }
                "clear" => {
                    self.session = Session::new();
                    println!("Session cleared.");
                    continue;
                }
                "help" => {
                    println!("Commands:");
                    println!("  quit/exit - Exit the program");
                    println!("  clear     - Start a new session");
                    println!("  help      - Show this help message");
                    continue;
                }
                _ => {}
            }

            // Run the agent
            match self.runner.run_with_session(input, self.session.clone()).await {
                Ok(events) => {
                    // Update session from events
                    for event in &events {
                        self.session.add_event(event.clone());
                    }

                    // Display results
                    for event in events {
                        self.display_event(&event);
                    }
                }
                Err(e) => {
                    eprintln!("Error: {}", e);
                }
            }
        }

        Ok(())
    }

    /// Run a single message (non-interactive)
    pub async fn run_once(&mut self, message: &str) -> Result<String, RunnerError> {
        let events = self.runner.run_with_session(message, self.session.clone()).await?;

        // Find the final response
        let response = events
            .iter()
            .rev()
            .find(|e| e.is_final_response())
            .and_then(|e| e.content.as_text())
            .unwrap_or("No response generated")
            .to_string();

        // Update session
        for event in events {
            self.session.add_event(event);
        }

        Ok(response)
    }

    /// Display an event to the console
    fn display_event(&self, event: &Event) {
        match (&event.role, &event.content) {
            (Role::Agent, EventContent::Message { parts }) => {
                print!("\nAssistant: ");
                for part in parts {
                    if let Some(text) = part.as_text() {
                        println!("{}", text);
                    }
                }
            }
            (Role::Agent, EventContent::ToolCalls { calls }) => {
                for call in calls {
                    println!(
                        "\n[Using tool: {} with args: {}]",
                        call.name,
                        serde_json::to_string(&call.arguments).unwrap_or_default()
                    );
                }
            }
            (Role::Tool, EventContent::ToolResults { results }) => {
                for result in results {
                    if result.success {
                        let content = result
                            .content
                            .iter()
                            .find_map(|p| p.as_text())
                            .unwrap_or("Success");
                        println!("[Tool result: {}]", truncate(content, 200));
                    } else {
                        println!(
                            "[Tool error: {}]",
                            result.error.as_deref().unwrap_or("Unknown error")
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

fn truncate(s: &str, max_len: usize) -> &str {
    if s.len() <= max_len {
        s
    } else {
        &s[..max_len]
    }
}
