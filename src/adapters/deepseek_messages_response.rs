use crate::adapters::sources::{dedupe_sources, rank_used_first};
use crate::error::{GrokSearchError, Result};
use crate::model::search::{SearchEvidence, SearchResponse};
use crate::model::source::{is_junk_title, Source};
use serde_json::Value;

/// Successful-result and native-source identity for DeepSeek OEM via
/// TokenHub Messages (spec: truthful provenance).
const PROVIDER_LABEL: &str = "deepseek_oem";

/// Parse a non-streaming TokenHub Messages response into a normalized
/// [`SearchResponse`] carrying structural search evidence and completion
/// status.
///
/// This adapter normalizes; it does not judge. Model-triggered retrieval
/// cannot be forced, so an HTTP-200 Messages response may be a knowledge-only
/// answer, planning narration, or an incomplete response ending at another
/// tool call — every such shape is returned as data with truthful evidence,
/// and the Verifiable Answer gate in the service decides whether it counts.
/// Two shapes are errors rather than data: an HTTP-200 body carrying a
/// top-level provider error (a failed call, whatever the transport status
/// said) and a body that is not a Messages payload at all.
pub fn parse_deepseek_messages(raw: &Value) -> Result<SearchResponse> {
    if let Some(error) = embedded_top_level_error(raw) {
        return Err(error);
    }
    if !is_message_payload(raw) {
        return Err(GrokSearchError::Parse(
            "DeepSeek Messages response was not a message payload".to_string(),
        ));
    }
    let mut text_parts: Vec<String> = Vec::new();
    let mut sources: Vec<Source> = Vec::new();
    let mut opened: Vec<Source> = Vec::new();
    let mut searched = false;
    let mut saw_error_result = false;
    let mut saw_successful_result = false;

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
                    collect_search_results(
                        block.get("content"),
                        &mut sources,
                        &mut saw_error_result,
                        &mut saw_successful_result,
                    );
                }
                // A page read the model performed. Successful reads are
                // evidence; failed ones (`web_fetch_tool_result_error`) are
                // not — they contribute no source and no label.
                Some("web_fetch_tool_result") => {
                    collect_opened_pages(block.get("content"), &mut opened);
                }
                _ => {}
            }
        }
    }

    let content = text_parts.join("\n").trim().to_string();
    sources.extend(opened.iter().cloned());
    dedupe_sources(&mut sources);
    // Provenance is derived, never invented: a retrieved result is `cited`
    // only when an answer URL matches it deterministically — the same
    // canonical form on both sides. Other hits stay raw. What the answer
    // rests on leads, then the opened pages, so the response budget's
    // head-preservation keeps working.
    let cited = extract_answer_urls(&content)
        .into_iter()
        .filter(|url| sources.iter().any(|source| source.url == *url))
        .map(|url| Source::new(url, PROVIDER_LABEL))
        .collect::<Vec<_>>();
    rank_used_first(&mut sources, &cited, &opened);

    Ok(SearchResponse {
        content,
        sources,
        evidence: SearchEvidence {
            searched,
            // Every observed search operation failed: at least one error and
            // no successful result payload (partial failures do not count —
            // any successful result keeps this false).
            search_failed: saw_error_result && !saw_successful_result,
            end_turn: raw.get("stop_reason").and_then(Value::as_str) == Some("end_turn"),
        },
    })
}

/// Collect sources from a `web_search_tool_result` payload: an array of
/// results (or a lone object, mirroring the other adapters' tolerance).
/// Failed operations (`web_search_tool_result_error`) contribute nothing.
/// `encrypted_content` and signatures are opaque provider internals and are
/// never copied into any Source field.
fn collect_search_results(
    value: Option<&Value>,
    sources: &mut Vec<Source>,
    saw_error_result: &mut bool,
    saw_successful_result: &mut bool,
) {
    let Some(value) = value else { return };
    let items = match value {
        Value::Array(items) => items.as_slice(),
        Value::Object(_) => std::slice::from_ref(value),
        _ => return,
    };
    for item in items {
        match item.get("type").and_then(Value::as_str) {
            Some("web_search_result") => {
                *saw_successful_result = true;
                collect_search_result(item, sources);
            }
            Some("web_search_tool_result_error") => *saw_error_result = true,
            _ => {}
        }
    }
}

fn collect_search_result(item: &Value, sources: &mut Vec<Source>) {
    let Some(url) = item.get("url").and_then(Value::as_str) else {
        return;
    };
    if !is_valid_web_url(url) {
        return;
    }
    let mut source = Source::new(canonicalize_citation_url(url.trim()), PROVIDER_LABEL);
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

/// Strip DeepSeek's trailing numeric citation fragments (`#1`, `#2`, repeated
/// as `#1#2`) so the same page cited under different numbers is one source.
/// Only the trailing numeric fragments go — query strings and nonnumeric
/// fragments are the URL's real identity, and a nonnumeric fragment stops the
/// strip. Runs before deduplication; DeepSeek-specific (spec #2) — Grok and
/// OpenAI-compatible adapters do not canonicalize.
fn canonicalize_citation_url(url: &str) -> String {
    let mut url = url.to_string();
    while let Some(index) = url.rfind('#') {
        let fragment = &url[index + 1..];
        if !fragment.is_empty() && fragment.chars().all(|c| c.is_ascii_digit()) {
            url.truncate(index);
        } else {
            break;
        }
    }
    url
}

/// Collect successfully opened pages from a `web_fetch_tool_result` payload
/// (array or lone object). Failed page opens (`web_fetch_tool_result_error`)
/// read nothing, so they contribute no evidence.
fn collect_opened_pages(value: Option<&Value>, opened: &mut Vec<Source>) {
    let Some(value) = value else { return };
    let items = match value {
        Value::Array(items) => items.as_slice(),
        Value::Object(_) => std::slice::from_ref(value),
        _ => return,
    };
    for item in items {
        if item.get("type").and_then(Value::as_str) != Some("web_fetch_result") {
            continue;
        }
        let Some(url) = item.get("url").and_then(Value::as_str) else {
            continue;
        };
        if !is_valid_web_url(url) {
            continue;
        }
        opened.push(Source::new(
            canonicalize_citation_url(url.trim()),
            PROVIDER_LABEL,
        ));
    }
}

/// Extract the bare HTTP(S) URLs the answer text carries, canonicalized and
/// in order of first appearance. DeepSeek's documented contract has no
/// structured text citations, so these are what `cited` matching is derived
/// from — deterministically, never by inventing claim-level citations.
fn extract_answer_urls(content: &str) -> Vec<String> {
    let mut urls: Vec<String> = Vec::new();
    let mut offset = 0;
    while offset < content.len() {
        let rest = &content[offset..];
        let http = rest.find("http://").map(|index| offset + index);
        let https = rest.find("https://").map(|index| offset + index);
        let start = match (http, https) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => break,
        };
        let mut end = start;
        for (index, ch) in content[start..].char_indices() {
            if ch.is_whitespace() || "|<>[](){}\"'".contains(ch) {
                end = start + index;
                break;
            }
            end = start + index + ch.len_utf8();
        }
        let mut url = &content[start..end];
        while let Some(last) = url.chars().next_back() {
            if ".,;:!?，。；".contains(last) {
                url = &url[..url.len() - last.len_utf8()];
            } else {
                break;
            }
        }
        if is_valid_web_url(url) {
            let canonical = canonicalize_citation_url(url.trim());
            if !urls.contains(&canonical) {
                urls.push(canonical);
            }
        }
        offset = end.max(start + "https://".len());
    }
    urls
}

/// Recognize a top-level provider error embedded in an HTTP-200 Messages
/// body: either the Anthropic error envelope (`type: "error"` plus an
/// `error` object) or TokenHub's business-error body (a lone `error` object
/// carrying a 6-digit code). Transport success alone must not hide these —
/// the call failed. An authentication error names itself so the service can
/// report `deepseek_auth_error` instead of a generic provider failure.
fn embedded_top_level_error(raw: &Value) -> Option<GrokSearchError> {
    if !raw.is_object() {
        return None;
    }
    let error = raw.get("error")?;
    let code = error.get("code").and_then(business_code_text);
    let kind = error
        .get("type")
        .and_then(Value::as_str)
        .or(code.as_deref())
        .unwrap_or("error");
    let detail = error
        .get("message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| error.to_string());
    let text = format!("DeepSeek Messages response carried a top-level error ({kind}): {detail}");
    let authentication =
        kind.contains("auth") || code.as_deref().is_some_and(is_business_auth_code);
    Some(if authentication {
        GrokSearchError::Auth(text)
    } else {
        GrokSearchError::Provider(text)
    })
}

/// A TokenHub business code's text. The 6-digit code arrives as a JSON number
/// or a numeric string; both spellings describe the same failure, so both are
/// surfaced (and both are checked for authentication below).
fn business_code_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

/// TokenHub business codes are 6-digit numbers whose first three digits mirror
/// the HTTP status. The documented authentication family is `401xxx` (e.g.
/// `401002` = invalid API key); `400xxx` parameter errors, `402xxx`
/// service-not-enabled, and `429xxx` rate limits stay provider failures.
fn is_business_auth_code(code: &str) -> bool {
    matches!(code.parse::<u64>(), Ok(401_000..=401_999))
}

/// A Messages search response is a JSON object of `type: "message"` (the type
/// field is tolerated as absent for lenient gateways, but no other shape is a
/// search response — e.g. a streaming `message_delta` frame is not).
fn is_message_payload(raw: &Value) -> bool {
    raw.is_object()
        && matches!(
            raw.get("type").and_then(Value::as_str),
            None | Some("message")
        )
}
