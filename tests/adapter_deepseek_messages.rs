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
        assert_eq!(payload["output_config"], json!({ "effort": effort }), "{effort}");
        assert_eq!(payload["thinking"], json!({ "type": "enabled" }), "{effort}");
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

// The provider's configured model wins when the request carries none; the
// per-request model (WebSearchInput.model) wins when it does.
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
        content: vec![ContentBlock::text("first part"), ContentBlock::text("second part")],
    }];
    let payload = to_deepseek_messages_payload(&req, "deepseek/deepseek-flash");
    assert_eq!(payload["messages"][0]["content"], "first part\nsecond part");
}

#[test]
fn payload_omits_system_when_absent() {
    let mut req = sample_request();
    req.system = None;
    let payload = to_deepseek_messages_payload(&req, "deepseek/deepseek-flash");
    assert!(payload.get("system").is_none(), "system must be omitted when unset");
}

#[test]
fn payload_omits_system_when_blank() {
    let mut req = sample_request();
    req.system = Some("   ".into());
    let payload = to_deepseek_messages_payload(&req, "deepseek/deepseek-flash");
    assert!(payload.get("system").is_none(), "blank system must be omitted");
}
