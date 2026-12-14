use crate::model::search::{ContentBlock, SearchRequest};
use serde_json::{json, Value};

/// Quality-first profile selected by the coding and academic experiments:
/// `max_tokens: 16384`, thinking enabled, temperature 0.5, non-streaming.
/// Fixed for this provider profile rather than exposed as tool arguments.
const MAX_TOKENS: u64 = 16384;
const TEMPERATURE: f32 = 0.5;
/// Default `output_config.effort` for the DeepSeek profile; an explicit
/// reasoning-effort setting (the shared low|medium|high|xhigh vocabulary)
/// overrides it. Thinking remains enabled regardless of effort.
const DEFAULT_EFFORT: &str = "high";

/// Build a TokenHub Anthropic-compatible Messages payload from a generic
/// [`SearchRequest`]. TokenHub's documented web-search tool
/// (`web_search_20250305` / `web_search`) is offered on every request —
/// Grok-specific tool switches cannot remove or alter it.
pub fn to_deepseek_messages_payload(req: &SearchRequest, model: &str) -> Value {
    let mut messages = Vec::new();
    for message in &req.messages {
        let content = message
            .content
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text } => text.as_str(),
            })
            .collect::<Vec<_>>()
            .join("\n");
        messages.push(json!({ "role": message.role, "content": content }));
    }

    let effort = req
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(DEFAULT_EFFORT);

    let mut payload = json!({
        "model": model,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "messages": messages,
        "tools": [{ "type": "web_search_20250305", "name": "web_search" }],
        "thinking": { "type": "enabled" },
        "output_config": { "effort": effort },
        "stream": false,
    });
    // `system` is a top-level Messages field (unlike OpenAI Chat, where it is
    // a message entry).
    if let Some(system) = req
        .system
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        payload["system"] = json!(system);
    }
    payload
}
