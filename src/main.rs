//! RSADK CLI - Rust Agent Development Kit
//!
//! Command-line interface for running AI agents.

use clap::{Parser, Subcommand};
use rsadk::prelude::*;
use std::net::SocketAddr;
use std::sync::Arc;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[derive(Parser)]
#[command(name = "rsadk")]
#[command(about = "Rust Agent Development Kit - AI Agent Framework", long_about = None)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// LLM provider to use
    #[arg(short, long, default_value = "openai")]
    provider: String,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the agent in interactive REPL mode
    Run {
        /// System prompt for the agent
        #[arg(short, long)]
        system_prompt: Option<String>,

        /// Model to use
        #[arg(short, long)]
        model: Option<String>,
    },

    /// Run a single message and exit
    Ask {
        /// The message to send
        message: String,

        /// System prompt for the agent
        #[arg(short, long)]
        system_prompt: Option<String>,
    },

    /// Start the A2A protocol server
    Serve {
        /// Host to bind to
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Port to bind to
        #[arg(long, default_value = "8080")]
        port: u16,

        /// Agent name
        #[arg(long, default_value = "rsadk-agent")]
        name: String,

        /// System prompt for the agent
        #[arg(short, long)]
        system_prompt: Option<String>,
    },

    /// Show information about available providers and models
    Info,
}

fn get_provider(name: &str) -> anyhow::Result<LlmProvider> {
    match name.to_lowercase().as_str() {
        "openai" | "gpt" => Ok(LlmProvider::OpenAi),
        "anthropic" | "claude" => Ok(LlmProvider::Anthropic),
        "gemini" | "google" => Ok(LlmProvider::Gemini),
        _ => anyhow::bail!("Unknown provider: {}", name),
    }
}

fn get_runner_config(provider: &str, system_prompt: Option<String>) -> anyhow::Result<RunnerConfig> {
    let llm_provider = get_provider(provider)?;
    let mut config = match llm_provider {
        LlmProvider::OpenAi => RunnerConfig::openai(),
        LlmProvider::Anthropic => RunnerConfig::anthropic(),
        LlmProvider::Gemini => RunnerConfig::gemini(),
    };

    if let Some(prompt) = system_prompt {
        config = config.with_system_prompt(prompt);
    }

    Ok(config)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Load .env file if present
    let _ = dotenvy::dotenv();

    let cli = Cli::parse();

    // Setup logging
    let filter = if cli.verbose { "debug" } else { "info" };
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer())
        .with(tracing_subscriber::EnvFilter::new(filter))
        .init();

    match cli.command {
        Commands::Run { system_prompt, model: _ } => {
            let config = get_runner_config(&cli.provider, system_prompt)?;
            let mut runner = CliRunner::new(config)?;
            runner.run_repl().await?;
        }

        Commands::Ask { message, system_prompt } => {
            let config = get_runner_config(&cli.provider, system_prompt)?;
            let mut runner = CliRunner::new(config)?;
            let response = runner.run_once(&message).await?;
            println!("{}", response);
        }

        Commands::Serve { host, port, name, system_prompt } => {
            let llm_provider = get_provider(&cli.provider)?;
            let llm_client = rsadk::llm::create_client(llm_provider)?;

            let llm_config = match llm_provider {
                LlmProvider::OpenAi => LlmConfig::gpt4o(),
                LlmProvider::Anthropic => LlmConfig::claude_sonnet(),
                LlmProvider::Gemini => LlmConfig::gemini_flash(),
            };

            let llm_config = if let Some(prompt) = system_prompt {
                llm_config.with_system_prompt(prompt)
            } else {
                llm_config.with_system_prompt(
                    "You are a helpful AI assistant available via the A2A protocol.",
                )
            };

            let agent = LlmAgentBuilder::new(&name)
                .description("An AI assistant powered by RSADK")
                .with_builtin_tools()
                .build();

            let addr: SocketAddr = format!("{}:{}", host, port).parse()?;
            let url = format!("http://{}", addr);

            let agent_card = AgentCard::new(&name, &url)
                .with_description("An AI assistant powered by RSADK, supporting the A2A protocol");

            let session_service = Arc::new(rsadk::session::InMemorySessionService::new());
            let tools = Arc::new(ToolRegistry::with_builtins());

            let handlers = A2aHandlers::new(
                Arc::new(agent),
                agent_card,
                session_service,
                tools,
                Arc::from(llm_client),
                llm_config,
            );

            let server = A2aServer::new(handlers, addr);

            println!("Starting A2A server at http://{}", addr);
            println!("Agent card available at http://{}/.well-known/agent.json", addr);
            println!("JSON-RPC endpoint at http://{}/a2a", addr);
            println!("\nPress Ctrl+C to stop");

            server.serve().await?;
        }

        Commands::Info => {
            println!("RSADK - Rust Agent Development Kit\n");
            println!("Available LLM Providers:");
            println!("  openai    - OpenAI GPT models (requires OPENAI_API_KEY)");
            println!("  anthropic - Anthropic Claude models (requires ANTHROPIC_API_KEY)");
            println!("  gemini    - Google Gemini models (requires GOOGLE_API_KEY)");
            println!("\nBuilt-in Tools:");
            println!("  calculator - Mathematical expression evaluation");
            println!("  datetime   - Current date/time with timezone support");
            println!("  http_fetch - Fetch content from URLs");
            println!("\nUsage Examples:");
            println!("  rsadk run                    # Interactive REPL with OpenAI");
            println!("  rsadk -p anthropic run       # Interactive REPL with Claude");
            println!("  rsadk ask \"What is 2+2?\"     # Single question");
            println!("  rsadk serve --port 8080      # Start A2A server");
        }
    }

    Ok(())
}
