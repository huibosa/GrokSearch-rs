use grok_search_rs::adapters::deepseek_messages_request::to_deepseek_messages_payload;
use grok_search_rs::model::search::{ContentBlock, SearchMessage, SearchRequest, SearchTool};
use serde_json::json;

fn sample_request() -> SearchRequest {
    SearchRequest {
        model: "deepseek/deepseek-flash".into(),
        system: Some(
            "Answer concisely with factual claims grounded in web search sources. Prefer primary sources. If sources are weak or unavailable, say so."
                .into(),
        ),
        messages: vec![SearchMessage {
            role: "user".into(),
            content: vec![ContentBlock::text("hello world")],
        }],
        tools: vec![SearchTool::web_search()],
        reasoning_effort: None,
    }
}

// The quality-first profile selected by the coding and academic experiments:
// deepseek/deepseek-flash, max_tokens 16384, temperature 0.5, thinking enabled,
// non-streaming Messages, and TokenHub's documented web-search tool.
#[test]
fn payload_carries_the_quality_first_profile_by_default() {
    let payload = to_deepseek_messages_payload(&sample_request(), "deepseek/deepseek-flash");
    assert_eq!(payload["model"], "deepseek/deepseek-flash");
    assert_eq!(payload["max_tokens"], 16384);
    assert_eq!(payload["temperature"], 0.5);
    assert_eq!(payload["thinking"], json!({ "type": "enabled" }));
    assert_eq!(payload["stream"], false);
    assert_eq!(
        payload["tools"],
        json!([{ "type": "web_search_20250305", "name": "web_search" }])
    );
    // High reasoning effort is part of the quality-first default.
    assert_eq!(payload["output_config"], json!({ "effort": "high" }));
    // `system` is a top-level Messages field, not a message entry.
    assert_eq!(
        payload["system"],
        "Answer concisely with factual claims grounded in web search sources. Prefer primary sources. If sources are weak or unavailable, say so."
    );
    assert_eq!(
        payload["messages"],
        json!([{ "role": "user", "content": "hello world" }])
    );
}

// Explicit reasoning effort (the shared low|medium|high|xhigh vocabulary) maps
// to Messages `output_config.effort`; thinking stays enabled regardless.
#[test]
fn payload_maps_each_explicit_reasoning_effort_override() {
    for effort in ["low", "medium", "high", "xhigh"] {
        let mut req = sample_request();
        req.reasoning_effort = Some(effort.into());
        let payload = to_deepseek_messages_payload(&req, "deepseek/deepseek-flash");
        assert_eq!(
            payload["output_config"],
            json!({ "effort": effort }),
            "{effort}"
        );
        assert_eq!(
            payload["thinking"],
            json!({ "type": "enabled" }),
            "{effort}"
        );
    }
}

// TokenHub's documented tool is offered on every DeepSeek request: Grok-specific
// tool switches must not be able to remove or alter it.
#[test]
fn payload_always_offers_the_documented_web_search_tool() {
    let mut req = sample_request();
    req.tools = Vec::new();
    let payload = to_deepseek_messages_payload(&req, "deepseek/deepseek-flash");
    assert_eq!(
        payload["tools"],
        json!([{ "type": "web_search_20250305", "name": "web_search" }])
    );
}

// The adapter always serializes the model argument it is handed. The provider
// passes its operator-configured tokenhub_model and never the request's model
// (WebSearchInput.model) — per-request model selection is outlawed for
// DeepSeek by spec #2 (see tests/deepseek_provider.rs for the wire proof).
#[test]
fn payload_uses_the_provider_model_argument() {
    let payload = to_deepseek_messages_payload(&sample_request(), "deepseek/deepseek-chat");
    assert_eq!(payload["model"], "deepseek/deepseek-chat");
}

#[test]
fn payload_joins_multiple_text_blocks_with_newlines() {
    let mut req = sample_request();
    req.messages = vec![SearchMessage {
        role: "user".into(),
        content: vec![
            ContentBlock::text("first part"),
            ContentBlock::text("second part"),
        ],
    }];
    let payload = to_deepseek_messages_payload(&req, "deepseek/deepseek-flash");
    assert_eq!(payload["messages"][0]["content"], "first part\nsecond part");
}

#[test]
fn payload_omits_system_when_absent() {
    let mut req = sample_request();
    req.system = None;
    let payload = to_deepseek_messages_payload(&req, "deepseek/deepseek-flash");
    assert!(
        payload.get("system").is_none(),
        "system must be omitted when unset"
    );
}

#[test]
fn payload_omits_system_when_blank() {
    let mut req = sample_request();
    req.system = Some("   ".into());
    let payload = to_deepseek_messages_payload(&req, "deepseek/deepseek-flash");
    assert!(
        payload.get("system").is_none(),
        "blank system must be omitted"
    );
}

// ── Response normalization ────────────────────────────────────────────────
use grok_search_rs::adapters::deepseek_messages_response::parse_deepseek_messages;

// Sanitized happy-path Messages response: an actual web_search action with a
// nonempty query, web_search_tool_result sources, two adjacent text blocks
// (progress narration + final answer, which must be newline-joined, not
// fused), stop_reason end_turn.
fn happy_response() -> serde_json::Value {
    json!({
        "id": "msg_sanitized",
        "type": "message",
        "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "thinking", "thinking": "internal reasoning", "signature": "sig-opaque" },
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "rust tokio deadline patterns" } },
            { "type": "web_search_tool_result", "content": [
                { "type": "web_search_result", "url": "https://docs.example/tokio/time",
                  "title": "Tokio timeouts", "page_age": "2026/11/16 16:49:10",
                  "encrypted_content": "enc-opaque", "snippet": "Deadline patterns in Tokio." },
                { "type": "web_search_result", "url": "https://blog.example/tokio-deadline",
                  "title": "Blog: deadlines", "page_age": null,
                  "encrypted_content": "", "snippet": "Another take on deadlines." }
            ]},
            { "type": "text", "text": "I'll look this up." },
            { "type": "text", "text": "Tokio offers `timeout_at` for deadline-bounded calls." }
        ],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 6256, "output_tokens": 246,
                   "server_tool_use": { "web_search_requests": 1 } }
    })
}

#[test]
fn happy_path_normalizes_into_verifiable_answer() {
    let resp = parse_deepseek_messages(&happy_response()).expect("verifiable answer");
    assert_eq!(
        resp.content,
        "I'll look this up.\nTokio offers `timeout_at` for deadline-bounded calls."
    );
    assert_eq!(resp.sources.len(), 2);
    assert_eq!(resp.sources[0].url, "https://docs.example/tokio/time");
    assert_eq!(resp.sources[0].provider, "deepseek_oem");
    assert_eq!(resp.sources[0].title.as_deref(), Some("Tokio timeouts"));
    assert_eq!(
        resp.sources[0].description.as_deref(),
        Some("Deadline patterns in Tokio.")
    );
    assert_eq!(
        resp.sources[0].published_date.as_deref(),
        Some("2026/11/16 16:49:10")
    );
    // Thinking chains are internal and must never surface as content or sources.
    assert!(!resp.content.contains("internal reasoning"));
    // Encrypted citation fields are opaque provider internals, never evidence.
    for source in &resp.sources {
        assert!(source.description.as_deref() != Some("enc-opaque"));
        assert!(source.title.as_deref() != Some("enc-opaque"));
    }
}

#[test]
fn duplicate_urls_dedupe_to_first_occurrence() {
    let mut raw = happy_response();
    raw["content"].as_array_mut().unwrap().push(json!({
        "type": "web_search_tool_result",
        "content": [
            { "type": "web_search_result", "url": "https://docs.example/tokio/time",
              "title": "Tokio timeouts", "snippet": "duplicate" }
        ]
    }));
    let resp = parse_deepseek_messages(&raw).expect("verifiable answer");
    let urls: Vec<_> = resp.sources.iter().map(|s| s.url.as_str()).collect();
    assert_eq!(
        urls,
        vec![
            "https://docs.example/tokio/time",
            "https://blog.example/tokio-deadline"
        ]
    );
}

#[test]
fn junk_titles_are_dropped_not_kept() {
    let mut raw = happy_response();
    raw["content"][2]["content"][0]["title"] = json!("1");
    let resp = parse_deepseek_messages(&raw).expect("verifiable answer");
    assert_eq!(resp.sources[0].title, None);
}

#[test]
fn invalid_citation_urls_are_rejected_but_valid_ones_kept() {
    let mut raw = happy_response();
    raw["content"].as_array_mut().unwrap().push(json!({
        "type": "web_search_tool_result",
        "content": [
            { "type": "web_search_result", "url": "ftp://files.example/doc", "title": "ftp" },
            { "type": "web_search_result", "url": "not a url", "title": "junk" },
            { "type": "web_search_result", "url": "https://valid.example/kept", "title": "kept" }
        ]
    }));
    let resp = parse_deepseek_messages(&raw).expect("verifiable answer");
    let urls: Vec<_> = resp.sources.iter().map(|s| s.url.as_str()).collect();
    assert!(urls.contains(&"https://valid.example/kept"));
    assert!(!urls.contains(&"ftp://files.example/doc"));
    assert!(!urls.contains(&"not a url"));
}

// ── Verifiable Answer gate: only complete, actually-searched answers ─────

// A knowledge-only HTTP-200 answer (no search action) must not be presented
// as a verified web-search answer, even with text and sources.
#[test]
fn knowledge_only_answer_without_search_action_is_rejected() {
    let mut raw = happy_response();
    raw["content"]
        .as_array_mut()
        .unwrap()
        .retain(|block| block["type"] != "server_tool_use");
    let err = parse_deepseek_messages(&raw).expect_err("no search action must not verify");
    assert!(err.to_string().contains("web_search"), "{err}");
}

// Planning-only narration ("I'll search") ending at a tool call is incomplete.
#[test]
fn stop_reason_tool_use_is_rejected_even_with_sources() {
    let mut raw = happy_response();
    raw["stop_reason"] = json!("tool_use");
    let err = parse_deepseek_messages(&raw).expect_err("tool_use must not verify");
    assert!(err.to_string().contains("tool_use"), "{err}");
}

#[test]
fn empty_answer_text_is_rejected() {
    let mut raw = happy_response();
    for block in raw["content"].as_array_mut().unwrap() {
        if block["type"] == "text" {
            block["text"] = json!("   ");
        }
    }
    let err = parse_deepseek_messages(&raw).expect_err("empty text must not verify");
    assert!(err.to_string().contains("text"), "{err}");
}

#[test]
fn answers_without_valid_sources_are_rejected() {
    let mut raw = happy_response();
    raw["content"][2]["content"] = json!([
        { "type": "web_search_result", "url": "not a url", "title": "junk" }
    ]);
    let err = parse_deepseek_messages(&raw).expect_err("no valid sources must not verify");
    assert!(err.to_string().contains("source"), "{err}");
}

// A search action without a query is not evidence of an actual search.
#[test]
fn server_tool_use_with_empty_query_is_rejected() {
    let mut raw = happy_response();
    raw["content"][1]["input"]["query"] = json!("   ");
    let err = parse_deepseek_messages(&raw).expect_err("empty query must not verify");
    assert!(err.to_string().contains("web_search"), "{err}");
}

// Failed search operations contribute no sources; with none left, the gate
// rejects (partial-failure tolerance is #4's refinement of this baseline).
#[test]
fn failed_search_results_contribute_no_sources() {
    let mut raw = happy_response();
    raw["content"][2]["content"] = json!([
        { "type": "web_search_tool_result_error", "error_code": "max_uses_exceeded" }
    ]);
    assert!(parse_deepseek_messages(&raw).is_err());
}
