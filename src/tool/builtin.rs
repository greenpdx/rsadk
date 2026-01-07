//! Built-in tools.

use super::{ParameterSchema, Tool, ToolError, ToolResult};
use async_trait::async_trait;
use chrono::{DateTime, FixedOffset, Utc};
use serde_json::{json, Value};

/// Calculator tool for mathematical operations.
pub struct CalculatorTool;

#[async_trait]
impl Tool for CalculatorTool {
    fn name(&self) -> &str {
        "calculator"
    }

    fn description(&self) -> &str {
        "Perform mathematical calculations. Supports basic arithmetic operations."
    }

    fn parameters(&self) -> ParameterSchema {
        ParameterSchema::object()
            .with_property(
                "expression",
                ParameterSchema::string("Mathematical expression to evaluate (e.g., '2 + 3 * 4')"),
                true,
            )
    }

    async fn execute(&self, args: Value) -> Result<ToolResult, ToolError> {
        let expr = args
            .get("expression")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArguments("Missing 'expression' argument".into()))?;

        // Simple expression evaluator (basic operations only)
        match evaluate_expression(expr) {
            Ok(result) => Ok(ToolResult::success(json!({ "result": result }))),
            Err(e) => Ok(ToolResult::failure(e)),
        }
    }
}

fn evaluate_expression(expr: &str) -> Result<f64, String> {
    // Simple recursive descent parser for basic math
    let expr = expr.replace(" ", "");
    let chars: Vec<char> = expr.chars().collect();
    let mut pos = 0;
    parse_expression(&chars, &mut pos)
}

fn parse_expression(chars: &[char], pos: &mut usize) -> Result<f64, String> {
    let mut result = parse_term(chars, pos)?;

    while *pos < chars.len() {
        match chars[*pos] {
            '+' => {
                *pos += 1;
                result += parse_term(chars, pos)?;
            }
            '-' => {
                *pos += 1;
                result -= parse_term(chars, pos)?;
            }
            _ => break,
        }
    }

    Ok(result)
}

fn parse_term(chars: &[char], pos: &mut usize) -> Result<f64, String> {
    let mut result = parse_factor(chars, pos)?;

    while *pos < chars.len() {
        match chars[*pos] {
            '*' => {
                *pos += 1;
                result *= parse_factor(chars, pos)?;
            }
            '/' => {
                *pos += 1;
                let divisor = parse_factor(chars, pos)?;
                if divisor == 0.0 {
                    return Err("Division by zero".to_string());
                }
                result /= divisor;
            }
            _ => break,
        }
    }

    Ok(result)
}

fn parse_factor(chars: &[char], pos: &mut usize) -> Result<f64, String> {
    if *pos >= chars.len() {
        return Err("Unexpected end of expression".to_string());
    }

    // Handle parentheses
    if chars[*pos] == '(' {
        *pos += 1;
        let result = parse_expression(chars, pos)?;
        if *pos >= chars.len() || chars[*pos] != ')' {
            return Err("Missing closing parenthesis".to_string());
        }
        *pos += 1;
        return Ok(result);
    }

    // Handle negative numbers
    let negative = if chars[*pos] == '-' {
        *pos += 1;
        true
    } else {
        false
    };

    // Parse number
    let start = *pos;
    while *pos < chars.len() && (chars[*pos].is_ascii_digit() || chars[*pos] == '.') {
        *pos += 1;
    }

    if start == *pos {
        return Err(format!("Expected number at position {}", start));
    }

    let num_str: String = chars[start..*pos].iter().collect();
    let num: f64 = num_str
        .parse()
        .map_err(|_| format!("Invalid number: {}", num_str))?;

    Ok(if negative { -num } else { num })
}

/// DateTime tool for getting current time in various timezones.
pub struct DateTimeTool;

#[async_trait]
impl Tool for DateTimeTool {
    fn name(&self) -> &str {
        "datetime"
    }

    fn description(&self) -> &str {
        "Get the current date and time, optionally in a specific timezone."
    }

    fn parameters(&self) -> ParameterSchema {
        ParameterSchema::object()
            .with_property(
                "timezone",
                ParameterSchema::string(
                    "Timezone offset in hours (e.g., '-5' for EST, '+9' for JST). Defaults to UTC.",
                ),
                false,
            )
            .with_property(
                "format",
                ParameterSchema::string(
                    "Output format: 'iso' (default), 'date', 'time', or 'unix'",
                ),
                false,
            )
    }

    async fn execute(&self, args: Value) -> Result<ToolResult, ToolError> {
        let now = Utc::now();

        let offset_hours: i32 = args
            .get("timezone")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let offset = FixedOffset::east_opt(offset_hours * 3600)
            .ok_or_else(|| ToolError::InvalidArguments("Invalid timezone offset".into()))?;

        let local_time: DateTime<FixedOffset> = now.with_timezone(&offset);

        let format = args
            .get("format")
            .and_then(|v| v.as_str())
            .unwrap_or("iso");

        let result = match format {
            "iso" => json!({
                "datetime": local_time.to_rfc3339(),
                "timezone_offset": offset_hours
            }),
            "date" => json!({
                "date": local_time.format("%Y-%m-%d").to_string(),
                "timezone_offset": offset_hours
            }),
            "time" => json!({
                "time": local_time.format("%H:%M:%S").to_string(),
                "timezone_offset": offset_hours
            }),
            "unix" => json!({
                "timestamp": now.timestamp(),
                "timestamp_millis": now.timestamp_millis()
            }),
            _ => {
                return Ok(ToolResult::failure(format!(
                    "Unknown format '{}'. Use 'iso', 'date', 'time', or 'unix'",
                    format
                )));
            }
        };

        Ok(ToolResult::success(result))
    }
}

/// HTTP fetch tool for making web requests.
pub struct HttpFetchTool {
    client: reqwest::Client,
}

impl HttpFetchTool {
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }
}

impl Default for HttpFetchTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for HttpFetchTool {
    fn name(&self) -> &str {
        "http_fetch"
    }

    fn description(&self) -> &str {
        "Fetch content from a URL. Returns the response body as text."
    }

    fn parameters(&self) -> ParameterSchema {
        ParameterSchema::object()
            .with_property(
                "url",
                ParameterSchema::string("The URL to fetch"),
                true,
            )
            .with_property(
                "method",
                ParameterSchema::string("HTTP method: GET (default), POST, PUT, DELETE"),
                false,
            )
    }

    async fn execute(&self, args: Value) -> Result<ToolResult, ToolError> {
        let url = args
            .get("url")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArguments("Missing 'url' argument".into()))?;

        let method = args
            .get("method")
            .and_then(|v| v.as_str())
            .unwrap_or("GET")
            .to_uppercase();

        let request = match method.as_str() {
            "GET" => self.client.get(url),
            "POST" => self.client.post(url),
            "PUT" => self.client.put(url),
            "DELETE" => self.client.delete(url),
            _ => return Ok(ToolResult::failure(format!("Unsupported method: {}", method))),
        };

        match request.send().await {
            Ok(response) => {
                let status = response.status().as_u16();
                match response.text().await {
                    Ok(body) => {
                        // Truncate large responses
                        let body = if body.len() > 10000 {
                            format!("{}... [truncated]", &body[..10000])
                        } else {
                            body
                        };
                        Ok(ToolResult::success(json!({
                            "status": status,
                            "body": body
                        })))
                    }
                    Err(e) => Ok(ToolResult::failure(format!("Failed to read response: {}", e))),
                }
            }
            Err(e) => Ok(ToolResult::failure(format!("Request failed: {}", e))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculator() {
        assert_eq!(evaluate_expression("2 + 3").unwrap(), 5.0);
        assert_eq!(evaluate_expression("2 + 3 * 4").unwrap(), 14.0);
        assert_eq!(evaluate_expression("(2 + 3) * 4").unwrap(), 20.0);
        assert_eq!(evaluate_expression("10 / 2 - 1").unwrap(), 4.0);
        assert_eq!(evaluate_expression("-5 + 3").unwrap(), -2.0);
    }
}
