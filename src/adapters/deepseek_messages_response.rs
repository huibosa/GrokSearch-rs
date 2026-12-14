use crate::adapters::sources::dedupe_sources;
use crate::error::{GrokSearchError, Result};
use crate::model::search::SearchResponse;
use crate::model::source::{is_junk_title, Source};
use serde_json::Value;

/// Successful-result and native-source identity for DeepSeek OEM via
/// TokenHub Messages (spec: truthful provenance).
const PROVIDER_LABEL: &str = "deepseek_oem";

/// Parse a non-streaming TokenHub Messages response.
///
/// The Verifiable Answer gate (spec): a response counts only when it carries
/// an actual `server_tool_use` action named `web_search` with a nonempty
/// `input.query`, ends with `stop_reason: "end_turn"`, has substantive
/// nonempty answer text, and at least one valid native source. Anything else
/// is an error, never a verified answer: model-triggered retrieval cannot be
/// forced, so an HTTP-200 response may just as well be model knowledge or
/// planning narration.
pub fn parse_deepseek_messages(raw: &Value) -> Result<SearchResponse> {
    let mut text_parts: Vec<String> = Vec::new();
    let mut sources: Vec<Source> = Vec::new();
    let mut searched = false;

    if let Some(blocks) = raw.get("content").and_then(Value::as_array) {
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                // Final answer text. Adjacent blocks are joined with a newline
                // so progress/final-text fragments cannot fuse into malformed
                // prose or Markdown.
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() {
                            text_parts.push(trimmed.to_string());
                        }
                    }
                }
                // Thinking chains are internal provider state: never surfaced.
                Some("thinking") => {}
                // Actual search evidence: a `web_search` action carrying a
                // nonempty query. A bare `web_search_tool_result` (or planning
                // narration) is not proof of a search.
                Some("server_tool_use") => {
                    if block.get("name").and_then(Value::as_str) == Some("web_search")
                        && block
                            .pointer("/input/query")
                            .and_then(Value::as_str)
                            .map(|query| !query.trim().is_empty())
                            .unwrap_or(false)
                    {
                        searched = true;
                    }
                }
                Some("web_search_tool_result") => {
                    collect_search_results(block.get("content"), &mut sources);
                }
                _ => {}
            }
        }
    }

    let content = text_parts.join("\n").trim().to_string();
    dedupe_sources(&mut sources);

    if !searched {
        return Err(GrokSearchError::Parse(
            "DeepSeek Messages response contained no web_search action".to_string(),
        ));
    }
    if raw.get("stop_reason").and_then(Value::as_str) != Some("end_turn") {
        let stop = raw
            .get("stop_reason")
            .and_then(Value::as_str)
            .unwrap_or("missing");
        return Err(GrokSearchError::Parse(format!(
            "DeepSeek Messages response ended with stop_reason \"{stop}\", not \"end_turn\""
        )));
    }
    if content.is_empty() {
        return Err(GrokSearchError::Parse(
            "DeepSeek Messages response contained no answer text".to_string(),
        ));
    }
    if sources.is_empty() {
        return Err(GrokSearchError::Parse(
            "DeepSeek Messages response contained no valid web search sources".to_string(),
        ));
    }

    Ok(SearchResponse { content, sources })
}

/// Collect sources from a `web_search_tool_result` payload: an array of
/// results (or a lone object, mirroring the other adapters' tolerance).
/// Failed operations (`web_search_tool_result_error`) contribute nothing.
/// `encrypted_content` and signatures are opaque provider internals and are
/// never copied into any Source field.
fn collect_search_results(value: Option<&Value>, sources: &mut Vec<Source>) {
    let Some(value) = value else { return };
    let items = match value {
        Value::Array(items) => items.as_slice(),
        Value::Object(_) => std::slice::from_ref(value),
        _ => return,
    };
    for item in items {
        if item.get("type").and_then(Value::as_str) != Some("web_search_result") {
            continue;
        }
        let Some(url) = item.get("url").and_then(Value::as_str) else {
            continue;
        };
        if !is_valid_web_url(url) {
            continue;
        }
        let mut source = Source::new(url.trim(), PROVIDER_LABEL);
        if let Some(title) = item
            .get("title")
            .and_then(Value::as_str)
            .filter(|title| !is_junk_title(title))
        {
            source = source.with_title(title);
        }
        if let Some(snippet) = item.get("snippet").and_then(Value::as_str) {
            source = source.with_description(snippet);
        }
        if let Some(page_age) = item.get("page_age").and_then(Value::as_str) {
            source = source.with_published_date(page_age);
        }
        sources.push(source);
    }
}

/// DeepSeek citations must be usable HTTP(S) URLs with a real host; malformed
/// or other-scheme URLs are rejected rather than consuming source budgets.
fn is_valid_web_url(url: &str) -> bool {
    match url::Url::parse(url.trim()) {
        Ok(parsed) => {
            matches!(parsed.scheme(), "http" | "https")
                && parsed.host_str().is_some_and(|h| !h.is_empty())
        }
        Err(_) => false,
    }
}
