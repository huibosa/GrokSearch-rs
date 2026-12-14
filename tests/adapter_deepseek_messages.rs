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

// ── Structural evidence: normalization feeds the service-side gate ────────
//
// The adapter normalizes every well-shaped Messages payload into a
// SearchResponse and records what the response structurally proves; the
// Verifiable Answer gate itself lives in the service (ticket #4), so each
// unverifiable shape arrives there as data with a truthful reason.

use grok_search_rs::model::search::SearchEvidence;

#[test]
fn happy_path_reports_searched_end_turn_evidence() {
    let resp = parse_deepseek_messages(&happy_response()).expect("normalized answer");
    assert_eq!(
        resp.evidence,
        SearchEvidence {
            searched: true,
            search_failed: false,
            end_turn: true
        }
    );
}

// A knowledge-only HTTP-200 answer (no search action) must not be presented
// as a verified web-search answer: it normalizes as *unsearched* evidence so
// the service routes it to the Source Provider fallback (deepseek_no_search).
#[test]
fn knowledge_only_answer_normalizes_as_unsearched() {
    let mut raw = happy_response();
    raw["content"]
        .as_array_mut()
        .unwrap()
        .retain(|block| block["type"] != "server_tool_use");
    let resp = parse_deepseek_messages(&raw).expect("normalized, not rejected");
    assert!(!resp.evidence.searched);
    assert!(resp.evidence.end_turn);
    assert!(!resp.content.is_empty());
}

// Planning-only narration ("I'll search for that") with no search action.
#[test]
fn planning_only_narration_normalizes_as_unsearched() {
    let raw = json!({
        "id": "msg_plan", "type": "message", "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "thinking", "thinking": "I should search.", "signature": "sig" },
            { "type": "text", "text": "I'll look that up on the web." }
        ],
        "stop_reason": "end_turn"
    });
    let resp = parse_deepseek_messages(&raw).expect("normalized, not rejected");
    assert_eq!(
        resp.evidence,
        SearchEvidence {
            searched: false,
            search_failed: false,
            end_turn: true
        }
    );
    assert_eq!(resp.content, "I'll look that up on the web.");
    assert!(resp.sources.is_empty());
}

// An incomplete response that ends at another tool call is not a Verifiable
// Answer even when a search action and sources exist (spec #2); the evidence
// records the missing end_turn so the service can reject it as incomplete.
#[test]
fn stop_reason_tool_use_reports_not_end_turn() {
    let mut raw = happy_response();
    raw["stop_reason"] = json!("tool_use");
    let resp = parse_deepseek_messages(&raw).expect("normalized, not rejected");
    assert!(resp.evidence.searched);
    assert!(!resp.evidence.end_turn);
    assert!(!resp.sources.is_empty(), "sources still normalize as data");
}

#[test]
fn empty_answer_text_normalizes_with_search_evidence() {
    let mut raw = happy_response();
    for block in raw["content"].as_array_mut().unwrap() {
        if block["type"] == "text" {
            block["text"] = json!("   ");
        }
    }
    let resp = parse_deepseek_messages(&raw).expect("normalized, not rejected");
    assert!(resp.evidence.searched);
    assert!(resp.evidence.end_turn);
    assert!(resp.content.is_empty());
    assert!(!resp.sources.is_empty());
}

// A search action without a query is not evidence of an actual search.
#[test]
fn server_tool_use_with_empty_query_is_not_search_evidence() {
    let mut raw = happy_response();
    raw["content"][1]["input"]["query"] = json!("   ");
    let resp = parse_deepseek_messages(&raw).expect("normalized, not rejected");
    assert!(!resp.evidence.searched);
}

// Malformed result URLs are rejected (never consume source budgets); the
// search still happened, so evidence stays searched with the surviving source.
#[test]
fn answers_without_valid_sources_report_searched_evidence() {
    let mut raw = happy_response();
    raw["content"][2]["content"] = json!([
        { "type": "web_search_result", "url": "not a url", "title": "junk" }
    ]);
    let resp = parse_deepseek_messages(&raw).expect("normalized, not rejected");
    assert!(resp.evidence.searched);
    assert!(resp.evidence.end_turn);
    assert!(resp.sources.is_empty());
}

// Failed search operations contribute no sources; every operation failing is
// recorded as search_failed so the service can name it distinctly.
#[test]
fn failed_search_results_contribute_no_sources_and_flag_search_failed() {
    let mut raw = happy_response();
    raw["content"][2]["content"] = json!([
        { "type": "web_search_tool_result_error", "error_code": "max_uses_exceeded" }
    ]);
    let resp = parse_deepseek_messages(&raw).expect("normalized, not rejected");
    assert!(resp.evidence.searched);
    assert!(resp.evidence.search_failed);
    assert!(resp.sources.is_empty());
}

// ── HTTP-200 top-level errors: transport success is not generation success ─

// An HTTP-200 Messages body can still carry a top-level provider error; that
// is a provider failure, never a verifiable answer (spec #2).
#[test]
fn embedded_top_level_error_is_a_provider_failure() {
    let raw = json!({
        "type": "error",
        "error": {
            "type": "api_error",
            "message": "The web search backend is temporarily unavailable"
        }
    });
    let err = parse_deepseek_messages(&raw).expect_err("embedded errors are failures");
    assert!(
        matches!(err, grok_search_rs::error::GrokSearchError::Provider(_)),
        "expected a provider failure, got: {err}"
    );
    assert!(err.to_string().contains("temporarily unavailable"), "{err}");
}

// TokenHub business-error bodies carry the 6-digit code instead of an
// Anthropic error type; still an embedded top-level provider error.
#[test]
fn embedded_business_error_body_is_a_provider_failure() {
    let raw = json!({
        "error": { "code": "429100", "message": "rate limited, retry later" }
    });
    let err = parse_deepseek_messages(&raw).expect_err("embedded errors are failures");
    assert!(
        matches!(err, grok_search_rs::error::GrokSearchError::Provider(_)),
        "expected a provider failure, got: {err}"
    );
    assert!(err.to_string().contains("429100"), "{err}");
}

// An embedded authentication error names itself so the service can report
// deepseek_auth_error instead of a generic provider failure.
#[test]
fn embedded_authentication_error_is_an_auth_failure() {
    let raw = json!({
        "type": "error",
        "error": {
            "type": "authentication_error",
            "message": "invalid x-api-key"
        }
    });
    let err = parse_deepseek_messages(&raw).expect_err("embedded errors are failures");
    assert!(
        matches!(err, grok_search_rs::error::GrokSearchError::Auth(_)),
        "expected an auth failure, got: {err}"
    );
}

// TokenHub's business-error bodies carry the authentication family as a
// numeric 6-digit code — `401xxx` mirrors HTTP 401 (e.g. `401002` = invalid
// API key), as a JSON number or a numeric string. Both are authentication
// failures so the service reports deepseek_auth_error.
#[test]
fn embedded_numeric_business_auth_code_is_an_auth_failure() {
    for code in [json!(401001), json!("401001"), json!(401002)] {
        let raw = json!({ "error": { "code": code, "message": "API Key invalid" } });
        let err = parse_deepseek_messages(&raw).expect_err("embedded errors are failures");
        assert!(
            matches!(err, grok_search_rs::error::GrokSearchError::Auth(_)),
            "code {code} must be an authentication failure, got: {err}"
        );
        // The surfaced error names the business code either way it arrived.
        assert!(err.to_string().contains("401"), "{err}");
    }
}

// Every other documented business family stays a provider failure: `400xxx`
// parameter errors, `402xxx` service-not-enabled/quota, `429xxx` rate limits.
#[test]
fn embedded_numeric_business_codes_outside_the_auth_family_stay_provider_failures() {
    for code in [json!(400001), json!(402001), json!(429100)] {
        let raw = json!({ "error": { "code": code, "message": "failed" } });
        let err = parse_deepseek_messages(&raw).expect_err("embedded errors are failures");
        assert!(
            matches!(err, grok_search_rs::error::GrokSearchError::Provider(_)),
            "code {code} must stay a provider failure, got: {err}"
        );
    }
}

// A body that is not a Messages payload at all is a parse failure.
#[test]
fn non_message_body_is_a_parse_failure() {
    for raw in [
        json!(["unexpected", "array"]),
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn" }
        }),
    ] {
        let err =
            parse_deepseek_messages(&raw).expect_err("a non-message body is not a search response");
        assert!(
            matches!(err, grok_search_rs::error::GrokSearchError::Parse(_)),
            "expected a parse failure, got: {err}"
        );
    }
}

// ── URL canonicalization: trailing numeric citation fragments ────────────
//
// DeepSeek result URLs arrive carrying citation-fragment suffixes (#1, #2,
// even #6); the same page cited twice (#1 then #2) is one source. Only
// trailing numeric fragments are removed — query strings and nonnumeric
// fragments are the URL's real identity.

fn searched_response_with_results(urls: &[&str]) -> serde_json::Value {
    json!({
        "id": "msg_urls", "type": "message", "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "tokio deadline patterns" } },
            { "type": "web_search_tool_result", "content": urls
                .iter()
                .map(|url| json!({ "type": "web_search_result", "url": url, "title": "Page" }))
                .collect::<Vec<_>>() },
            { "type": "text", "text": "Answer with https://example.com/base in it." }
        ],
        "stop_reason": "end_turn"
    })
}

#[test]
fn trailing_numeric_citation_fragments_are_removed() {
    let raw = searched_response_with_results(&[
        "https://example.com/base#1",
        "https://example.com/other#2",
    ]);
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    let urls: Vec<_> = resp.sources.iter().map(|s| s.url.as_str()).collect();
    assert_eq!(
        urls,
        vec!["https://example.com/base", "https://example.com/other"]
    );
}

#[test]
fn repeated_numeric_fragments_are_all_removed() {
    let raw = searched_response_with_results(&[
        "https://example.com/base#1#2",
        "https://example.com/other#2#2",
    ]);
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    let urls: Vec<_> = resp.sources.iter().map(|s| s.url.as_str()).collect();
    assert_eq!(
        urls,
        vec!["https://example.com/base", "https://example.com/other"]
    );
}

#[test]
fn same_page_cited_as_different_numbers_dedupes_to_one_source() {
    let raw = searched_response_with_results(&[
        "https://example.com/base#1",
        "https://example.com/base#2",
    ]);
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    assert_eq!(resp.sources.len(), 1);
    assert_eq!(resp.sources[0].url, "https://example.com/base");
}

#[test]
fn query_strings_are_preserved_by_fragment_removal() {
    let raw = searched_response_with_results(&[
        "https://example.com/base?from_column=20421#1",
        "https://example.com/other?policyId=1003#3",
    ]);
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    let urls: Vec<_> = resp.sources.iter().map(|s| s.url.as_str()).collect();
    assert_eq!(
        urls,
        vec![
            "https://example.com/base?from_column=20421",
            "https://example.com/other?policyId=1003"
        ]
    );
}

#[test]
fn nonnumeric_fragments_are_preserved() {
    let raw = searched_response_with_results(&[
        "https://example.com/manual#section-14",
        "https://example.com/spec#results",
        "https://example.com/empty-fragment#",
    ]);
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    let urls: Vec<_> = resp.sources.iter().map(|s| s.url.as_str()).collect();
    assert_eq!(
        urls,
        vec![
            "https://example.com/manual#section-14",
            "https://example.com/spec#results",
            "https://example.com/empty-fragment#"
        ]
    );
}

// A nonnumeric trailing fragment also stops removal of numeric fragments
// before it — only the trailing numeric ones are citation artifacts.
#[test]
fn numeric_fragment_before_a_nonnumeric_one_is_kept() {
    let raw = searched_response_with_results(&["https://example.com/base#1#section"]);
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    assert_eq!(resp.sources[0].url, "https://example.com/base#1#section");
}

// ── Evidence labels: cited / opened / raw ─────────────────────────────────
//
// Provenance is derived, never invented: a retrieved result is `cited` only
// when an answer URL matches it deterministically (exact match after
// canonicalization), a successful page read is `opened`, and every other
// search hit stays raw. What the answer rests on leads the list, exactly as
// the Grok and OpenAI-compatible adapters rank it.

#[test]
fn answer_urls_label_matching_results_cited_and_rank_them_first() {
    let raw = json!({
        "id": "msg_cited", "type": "message", "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "tokio deadline patterns" } },
            { "type": "web_search_tool_result", "content": [
                { "type": "web_search_result", "url": "https://example.com/base#1",
                  "title": "Base", "snippet": "Base page." },
                { "type": "web_search_result", "url": "https://example.com/other#2",
                  "title": "Other", "snippet": "Other page." },
                { "type": "web_search_result", "url": "https://example.com/third",
                  "title": "Third", "snippet": "Third page." }
            ]},
            { "type": "text", "text": "See https://example.com/other#2 for details, \
                and the base is https://example.com/base." }
        ],
        "stop_reason": "end_turn"
    });
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    // Cited (in answer order) lead; the un-cited hit stays raw and unlabelled.
    let evidence: Vec<_> = resp.sources.iter().map(|s| s.evidence.as_deref()).collect();
    assert_eq!(evidence, vec![Some("cited"), Some("cited"), None]);
    // Answer-text order decides cited ranking: other#2 appears first.
    assert_eq!(resp.sources[0].url, "https://example.com/other");
    assert_eq!(resp.sources[1].url, "https://example.com/base");
    assert_eq!(resp.sources[2].url, "https://example.com/third");
}

// An answer URL that matches no retrieved result invents nothing: it is not
// added as a source and labels nothing.
#[test]
fn answer_urls_that_match_no_result_are_ignored() {
    let raw = json!({
        "id": "msg_unmatched", "type": "message", "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "tokio deadline patterns" } },
            { "type": "web_search_tool_result", "content": [
                { "type": "web_search_result", "url": "https://example.com/base#1",
                  "title": "Base", "snippet": "Base page." }
            ]},
            { "type": "text",
              "text": "Unrelated link: https://unrelated.example/post — base docs elsewhere." }
        ],
        "stop_reason": "end_turn"
    });
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    assert_eq!(resp.sources.len(), 1);
    assert_eq!(resp.sources[0].url, "https://example.com/base");
    assert_eq!(resp.sources[0].evidence, None);
}

// A successful page read is labelled `opened` and ranked after the cited
// results; a failed page open contributes nothing.
#[test]
fn successful_page_reads_are_labelled_opened_and_failed_opens_contribute_nothing() {
    let raw = json!({
        "id": "msg_opened", "type": "message", "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "tokio deadline patterns" } },
            { "type": "server_tool_use", "id": "srvtoolu_2", "name": "open_page",
              "input": { "url": "https://example.com/base" } },
            { "type": "web_search_tool_result", "content": [
                { "type": "web_search_result", "url": "https://example.com/base#1",
                  "title": "Base", "snippet": "Base page." },
                { "type": "web_search_result", "url": "https://example.com/other#2",
                  "title": "Other", "snippet": "Other page." }
            ]},
            { "type": "web_fetch_tool_result", "content": [
                { "type": "web_fetch_result", "url": "https://example.com/base",
                  "content": { "type": "document",
                    "source": { "type": "text", "media_type": "text/plain", "data": "" },
                    "title": "Base" },
                  "published_at": null }
            ]},
            { "type": "web_fetch_tool_result", "content": [
                { "type": "web_fetch_tool_result_error", "error_code": "unavailable" }
            ]},
            { "type": "text", "text": "The docs at https://example.com/base cover it." }
        ],
        "stop_reason": "end_turn"
    });
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    // The answer cites the base page; the same page was also opened
    // successfully — `cited` (what the answer rests on) outranks `opened`,
    // and the failed open contributes no source or label.
    let evidence: Vec<_> = resp
        .sources
        .iter()
        .map(|s| (s.url.as_str(), s.evidence.as_deref()))
        .collect();
    assert_eq!(
        evidence,
        vec![
            ("https://example.com/base", Some("cited")),
            ("https://example.com/other", None),
        ]
    );
}

// A page the model opened but no search hit listed still counts as evidence
// under its `opened` label, after any cited results.
#[test]
fn opened_page_missing_from_search_hits_is_added_as_opened_evidence() {
    let raw = json!({
        "id": "msg_open_added", "type": "message", "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "tokio deadline patterns" } },
            { "type": "web_search_tool_result", "content": [
                { "type": "web_search_result", "url": "https://example.com/base#1",
                  "title": "Base", "snippet": "Base page." }
            ]},
            { "type": "web_fetch_tool_result", "content": [
                { "type": "web_fetch_result", "url": "https://example.com/opened-only#3",
                  "content": { "type": "document",
                    "source": { "type": "text", "media_type": "text/plain", "data": "" },
                    "title": "Opened only" },
                  "published_at": null }
            ]},
            { "type": "text", "text": "The docs at https://example.com/base cover it." }
        ],
        "stop_reason": "end_turn"
    });
    let resp = parse_deepseek_messages(&raw).expect("normalized answer");
    let evidence: Vec<_> = resp
        .sources
        .iter()
        .map(|s| (s.url.as_str(), s.evidence.as_deref()))
        .collect();
    assert_eq!(
        evidence,
        vec![
            ("https://example.com/base", Some("cited")),
            ("https://example.com/opened-only", Some("opened")),
        ]
    );
}
