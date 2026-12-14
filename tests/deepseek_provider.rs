//! DeepSeek OEM via TokenHub Messages: provider wire behavior against a mock
//! gateway. Mirrors `tests/gateway_session.rs` / `tests/ai_retry.rs`: a script
//! `TcpListener` gateway records request headers and bodies.
use grok_search_rs::adapters::deepseek_messages_request::to_deepseek_messages_payload;
use grok_search_rs::model::search::{ContentBlock, SearchMessage, SearchRequest, SearchTool};
use grok_search_rs::providers::deepseek::DeepSeekProvider;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::time::Duration;

struct Captured {
    headers: HashMap<String, String>,
    body: Value,
    path: String,
}

fn gateway(responses: Vec<(u16, Value)>) -> (String, std::thread::JoinHandle<Vec<Captured>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let mut requests = Vec::new();
        for (status, response) in responses {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split(' ').nth(1).unwrap().to_string();
            let mut headers = HashMap::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                let (key, value) = line.split_once(':').unwrap();
                headers.insert(key.to_ascii_lowercase(), value.trim().to_owned());
            }
            let len = headers.get("content-length").unwrap().parse().unwrap();
            let mut body_bytes = vec![0; len];
            reader.read_exact(&mut body_bytes).unwrap();
            let body: Value = serde_json::from_slice(&body_bytes).unwrap();
            let body_text = response.to_string();
            write!(stream, "HTTP/1.1 {status} Status\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_text}", body_text.len()).unwrap();
            requests.push(Captured {
                headers,
                body,
                path,
            });
        }
        requests
    });
    (url, server)
}

fn sample_request() -> SearchRequest {
    SearchRequest {
        model: String::new(),
        system: Some("Answer concisely with factual claims grounded in web search sources.".into()),
        messages: vec![SearchMessage {
            role: "user".into(),
            content: vec![ContentBlock::text("tokio deadline patterns")],
        }],
        tools: vec![SearchTool::web_search()],
        reasoning_effort: None,
    }
}

fn happy_response() -> Value {
    json!({
        "id": "msg_sanitized",
        "type": "message",
        "role": "assistant",
        "model": "deepseek/deepseek-flash",
        "content": [
            { "type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
              "input": { "query": "tokio deadline patterns" } },
            { "type": "web_search_tool_result", "content": [
                { "type": "web_search_result", "url": "https://docs.example/tokio/time",
                  "title": "Tokio timeouts", "snippet": "Deadline patterns in Tokio." }
            ]},
            { "type": "text", "text": "Tokio offers `timeout_at` for deadline-bounded calls." }
        ],
        "stop_reason": "end_turn"
    })
}

#[test]
fn endpoint_appends_v1_messages_and_normalizes_base() {
    for (base, expected) in [
        (
            "https://tokenhub.tencentmaas.com",
            "https://tokenhub.tencentmaas.com/v1/messages",
        ),
        (
            "https://tokenhub.tencentmaas.com/",
            "https://tokenhub.tencentmaas.com/v1/messages",
        ),
        (
            "https://tokenhub.tencentmaas.com/v1",
            "https://tokenhub.tencentmaas.com/v1/messages",
        ),
        (
            "https://tokenhub.tencentmaas.com/v1/messages",
            "https://tokenhub.tencentmaas.com/v1/messages",
        ),
        (
            "https://tokenhub-intl.tencentmaas.com",
            "https://tokenhub-intl.tencentmaas.com/v1/messages",
        ),
    ] {
        let provider = DeepSeekProvider::new(
            base,
            "th-key",
            "deepseek/deepseek-flash",
            Duration::from_secs(5),
        );
        assert_eq!(provider.endpoint(), expected, "base: {base}");
    }
}

#[tokio::test]
async fn wire_uses_tokenhub_headers_and_quality_first_body() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let provider = DeepSeekProvider::new(
        url,
        "th-secret-key",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );

    let response = provider.search(&sample_request()).await.expect("search");
    assert_eq!(
        response.content,
        "Tokio offers `timeout_at` for deadline-bounded calls."
    );
    assert_eq!(response.sources.len(), 1);
    assert_eq!(response.sources[0].provider, "deepseek_oem");

    let captured = server.join().unwrap().pop().expect("one request");
    assert_eq!(captured.path, "/v1/messages");
    // TokenHub's Anthropic-compatible Messages path authenticates with
    // x-api-key plus the fixed protocol version header — never a bearer token.
    assert_eq!(
        captured.headers.get("x-api-key").map(String::as_str),
        Some("th-secret-key")
    );
    assert_eq!(
        captured
            .headers
            .get("anthropic-version")
            .map(String::as_str),
        Some("2023-06-01")
    );
    assert!(
        !captured.headers.contains_key("authorization"),
        "bearer auth must not be sent to TokenHub: {:?}",
        captured.headers
    );
    assert!(
        !captured.headers.contains_key("x-opencode-session"),
        "Grok session header must not leak to TokenHub: {:?}",
        captured.headers
    );
    // The body matches the request adapter exactly, with the provider's
    // configured model stamped in.
    assert_eq!(
        captured.body,
        to_deepseek_messages_payload(&sample_request(), "deepseek/deepseek-flash")
    );
}

// The operator-controlled TokenHub model is authoritative: a per-request
// model (WebSearchInput.model via SearchRequest.model) must never override it.
// MCP-tool model selection is Grok / OpenAI-compatible behavior, outlawed for
// DeepSeek by spec #2.
#[tokio::test]
async fn wire_ignores_per_request_model_overrides() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let provider = DeepSeekProvider::new(
        url,
        "th-key",
        "deepseek/deepseek-pro",
        Duration::from_secs(5),
    );
    let mut request = sample_request();
    request.model = "grok-4-1-fast-reasoning".into();
    provider.search(&request).await.expect("search");
    let captured = server.join().unwrap().pop().expect("one request");
    assert_eq!(
        captured.body["model"], "deepseek/deepseek-pro",
        "caller-supplied model must not reach the TokenHub payload"
    );
}

// Same rule proven end to end: an MCP web_search call carrying a model
// argument still sends the operator's tokenhub_model to TokenHub.
#[tokio::test]
async fn web_search_model_tool_argument_cannot_override_tokenhub_model() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let config = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
        ("TOKENHUB_API_KEY", "th-key"),
        ("TOKENHUB_API_URL", url.as_str()),
        ("TOKENHUB_MODEL", "deepseek/deepseek-pro"),
        ("TAVILY_ENABLED", "false"),
        ("FIRECRAWL_ENABLED", "false"),
        ("TINYFISH_ENABLED", "false"),
        ("EXA_ENABLED", "false"),
    ]);
    let service = grok_search_rs::service::SearchService::new(config).expect("service builds");

    let output = service
        .web_search(grok_search_rs::model::tool::WebSearchInput {
            query: "tokio deadline patterns".to_string(),
            model: Some("caller-picked-model".to_string()),
            ..Default::default()
        })
        .await
        .expect("search output");
    assert_eq!(output.search_provider, "deepseek_oem");
    assert!(!output.fallback_used);

    let captured = server.join().unwrap().pop().expect("one request");
    assert_eq!(
        captured.body["model"], "deepseek/deepseek-pro",
        "operator tokenhub_model must win over the MCP model argument"
    );
}

// A knowledge-only Messages payload (no search action) is transport data,
// not a verified answer: the provider normalizes it and the structural
// evidence records that no search happened, so the service-side Verifiable
// Answer gate can route it to the Source Provider fallback with a truthful
// reason (ticket #4).
#[tokio::test]
async fn wire_normalizes_knowledge_only_responses_as_unsearched() {
    let mut body = happy_response();
    body["content"]
        .as_array_mut()
        .unwrap()
        .retain(|block| block["type"] != "server_tool_use");
    let (url, server) = gateway(vec![(200, body)]);
    let provider = DeepSeekProvider::new(
        url,
        "th-secret-key",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );
    let response = provider
        .search(&sample_request())
        .await
        .expect("normalized");
    assert!(!response.evidence.searched, "{response:?}");
    assert!(response.evidence.end_turn);
    assert!(!response.content.is_empty());
    server.join().unwrap();
}

// An HTTP-200 body carrying a top-level provider error is a failed call, not
// a verifiable answer — and redaction keeps the key out of the surfaced
// error text even when the upstream message echoes it back.
#[tokio::test]
async fn wire_fails_embedded_http_200_errors_without_leaking_the_key() {
    let body = json!({
        "type": "error",
        "error": {
            "type": "api_error",
            "message": "rejected request from th-secret-key: search backend down"
        }
    });
    let (url, server) = gateway(vec![(200, body)]);
    let provider = DeepSeekProvider::new(
        url,
        "th-secret-key",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );
    let error = provider
        .search(&sample_request())
        .await
        .expect_err("embedded HTTP-200 errors are provider failures");
    assert!(error.to_string().contains("search backend down"), "{error}");
    assert!(!error.to_string().contains("th-secret-key"), "{error}");
    server.join().unwrap();
}

// The adapter-error redaction path must redact every configured TokenHub key,
// not only keyring entry zero: an upstream error can echo whichever key it saw
// (or any other entry), so a multi-key ring cannot leak through this path.
#[tokio::test]
async fn wire_fails_embedded_errors_without_leaking_non_current_keyring_entries() {
    let body = json!({
        "type": "error",
        "error": {
            "type": "api_error",
            "message": "rejected th-first-secret and th-second-secret: backend down"
        }
    });
    let (url, server) = gateway(vec![(200, body)]);
    let provider = DeepSeekProvider::new(
        url,
        // A multi-entry TokenHub keyring: whichever key signed the request,
        // the error text names both.
        "th-first-secret,th-second-secret",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );
    let error = provider
        .search(&sample_request())
        .await
        .expect_err("embedded HTTP-200 errors are provider failures");
    assert!(error.to_string().contains("backend down"), "{error}");
    assert!(error.to_string().contains("<REDACTED>"), "{error}");
    assert!(
        !error.to_string().contains("th-first-secret")
            && !error.to_string().contains("th-second-secret"),
        "a configured keyring entry leaked through the adapter-error path: {error}"
    );
    server.join().unwrap();
}

// TokenHub reports an invalid or unauthorized key with a plain HTTP 401/403.
// On the selected provider's path those are authentication/authorization
// failures, not generic provider failures — the existing service mapping then
// reports deepseek_auth_error.
#[tokio::test]
async fn wire_classifies_http_401_403_as_authentication_failures() {
    for status in [401, 403] {
        let (url, server) = gateway(vec![(status, json!({"error": "invalid api key"}))]);
        let provider = DeepSeekProvider::new(
            url,
            "th-key",
            "deepseek/deepseek-flash",
            Duration::from_secs(5),
        );
        let error = provider
            .search(&sample_request())
            .await
            .expect_err("HTTP 401/403 must fail the call");
        assert!(
            matches!(error, grok_search_rs::error::GrokSearchError::Auth(_)),
            "HTTP {status} must be an authentication failure, got: {error}"
        );
        assert!(
            error.to_string().contains(&format!("HTTP {status}")),
            "{error}"
        );
        server.join().unwrap();
    }
}

// Non-auth provider failures keep their classification: a 429 rate limit and a
// 500 server error stay provider failures (the service's transient retry
// ladder depends on the status, not the variant, and must be untouched).
#[tokio::test]
async fn wire_keeps_non_auth_statuses_as_provider_failures() {
    for status in [429, 500] {
        let (url, server) = gateway(vec![(status, json!({"error": "try later"}))]);
        let provider = DeepSeekProvider::new(
            url,
            "th-key",
            "deepseek/deepseek-flash",
            Duration::from_secs(5),
        );
        let error = provider
            .search(&sample_request())
            .await
            .expect_err("non-auth statuses must still fail the call");
        assert!(
            matches!(error, grok_search_rs::error::GrokSearchError::Provider(_)),
            "HTTP {status} must stay a provider failure, got: {error}"
        );
        server.join().unwrap();
    }
}

// Rotation semantics survive the classification: a 401 on the first key still
// rotates to the next configured key, and a working second key makes the call
// succeed.
#[tokio::test]
async fn wire_still_rotates_keys_on_http_401() {
    let (url, server) = gateway(vec![
        (401, json!({"error": "bad key"})),
        (200, happy_response()),
    ]);
    let provider = DeepSeekProvider::new(
        url,
        "th-first,th-second",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );
    let response = provider
        .search(&sample_request())
        .await
        .expect("rotation to the second key must succeed");
    assert!(!response.content.is_empty());
    let captured = server.join().unwrap();
    assert_eq!(captured.len(), 2, "both configured keys must be tried");
}

// A deadline that is already spent before the call fails the request before
// the wire: no upstream body — embedded error or otherwise — is ever read, so
// nothing but the bounded timeout error can surface.
#[tokio::test]
async fn wire_with_a_spent_deadline_never_surfaces_upstream_detail() {
    let body = json!({
        "type": "error",
        "error": {
            "type": "authentication_error",
            "message": "invalid x-api-key: th-secret-key rejected"
        }
    });
    let (url, server) = gateway(vec![(200, body)]);
    let provider = DeepSeekProvider::new(
        url,
        "th-secret-key",
        "deepseek/deepseek-flash",
        Duration::from_secs(5),
    );
    let error = provider
        .search_with_deadline(
            &sample_request(),
            tokio::time::Instant::now() - Duration::from_millis(1),
        )
        .await
        .expect_err("a spent deadline must fail the call");
    assert!(
        matches!(error, grok_search_rs::error::GrokSearchError::Timeout(_)),
        "a spent deadline must be a timeout failure, got: {error}"
    );
    assert!(
        !error.to_string().contains("th-secret-key")
            && !error.to_string().contains("invalid x-api-key"),
        "unredacted upstream detail surfaced: {error}"
    );
    // The gateway is never contacted: the scripted response is never served, so
    // the listener thread is still parked on accept() — nothing to join.
    drop(server);
}

// Grok-specific settings (model, endpoint, session, web-search and X-search
// toggles, OAuth mode) have no effect under DeepSeek selection: the request
// goes to the TokenHub endpoint with the TokenHub model and the documented
// tool, and nothing ever contacts the configured Grok gateway.
#[tokio::test]
async fn grok_settings_are_inert_under_deepseek_selection() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let config = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
        ("TOKENHUB_API_KEY", "th-key"),
        ("TOKENHUB_API_URL", url.as_str()),
        ("TOKENHUB_MODEL", "deepseek/deepseek-pro"),
        // Every Grok knob is set — including an OAuth mode and a gateway no
        // listener serves — so any leak into the DeepSeek path shows up.
        ("GROK_SEARCH_AUTH_MODE", "oauth"),
        ("GROK_SEARCH_API_KEY", "xai-unused"),
        ("GROK_SEARCH_URL", "http://127.0.0.1:1"),
        ("GROK_SEARCH_MODEL", "grok-4-1-fast-reasoning"),
        ("GROK_SEARCH_SESSION_ID", "grok-conversation"),
        ("GROK_SEARCH_WEB_SEARCH", "false"),
        ("GROK_SEARCH_X_SEARCH", "true"),
        ("TAVILY_ENABLED", "false"),
        ("FIRECRAWL_ENABLED", "false"),
        ("TINYFISH_ENABLED", "false"),
        ("EXA_ENABLED", "false"),
    ]);
    assert_eq!(
        config.ai_provider,
        grok_search_rs::config::AiProviderKind::Deepseek
    );

    let service = grok_search_rs::service::SearchService::new(config).expect("service builds");
    let report = service.doctor().await;
    assert_eq!(report["provider"], "deepseek_oem");
    assert_eq!(report["ai"]["model"], "deepseek/deepseek-pro");
    assert_eq!(report["ai"]["api_url"], url.as_str());
    assert_eq!(report["ai"]["reachable"], true, "{report}");

    let captured = server.join().unwrap().pop().expect("one request");
    assert_eq!(captured.path, "/v1/messages");
    assert_eq!(
        captured.headers.get("x-api-key").map(String::as_str),
        Some("th-key")
    );
    assert!(
        !captured.headers.contains_key("x-opencode-session"),
        "Grok session header must not reach TokenHub: {:?}",
        captured.headers
    );
    // web_search_enabled=false must not remove TokenHub's documented tool, and
    // the Grok model never replaces the TokenHub one.
    assert_eq!(
        captured.body["tools"],
        json!([{ "type": "web_search_20250305", "name": "web_search" }])
    );
    assert_eq!(captured.body["model"], "deepseek/deepseek-pro");
}

// Ticket #7: doctor describes ONLY the selected AI Search Provider. The AI
// diagnostics node is provider-neutral (`ai`), carries only knobs that mean
// something under the selection, and the probe detail names the provider that
// actually answered — a DeepSeek deployment never reads as a Grok one.
#[tokio::test]
async fn doctor_probes_and_describes_only_the_selected_deepseek_provider() {
    let (url, server) = gateway(vec![(200, happy_response())]);
    let config = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
        ("TOKENHUB_API_KEY", "th-key"),
        ("TOKENHUB_API_URL", url.as_str()),
        ("TOKENHUB_MODEL", "deepseek/deepseek-flash"),
        // Every Grok knob is set — none of them may be described as if it
        // applied to the DeepSeek selection.
        ("GROK_SEARCH_AUTH_MODE", "oauth"),
        ("GROK_SEARCH_API_KEY", "xai-unused"),
        ("GROK_SEARCH_URL", "http://127.0.0.1:1"),
        ("GROK_SEARCH_MODEL", "grok-4-1-fast-reasoning"),
        ("GROK_SEARCH_SESSION_ID", "grok-conversation"),
        ("GROK_SEARCH_WEB_SEARCH", "false"),
        ("GROK_SEARCH_X_SEARCH", "true"),
        ("TAVILY_ENABLED", "false"),
        ("FIRECRAWL_ENABLED", "false"),
        ("TINYFISH_ENABLED", "false"),
        ("EXA_ENABLED", "false"),
    ]);

    let service = grok_search_rs::service::SearchService::new(config).expect("service builds");
    let report = service.doctor().await;

    assert_eq!(report["provider"], "deepseek_oem");
    assert_eq!(report["transport"], "deepseek_oem");
    // No Grok-identity node: the legacy key described DeepSeek deployments
    // under a Grok name.
    assert!(report.get("grok").is_none(), "{report}");

    let ai = &report["ai"];
    assert_eq!(ai["api_url"], url.as_str());
    assert_eq!(ai["model"], "deepseek/deepseek-flash");
    assert_eq!(ai["reachable"], true, "{report}");
    // The detail names the provider that answered — never "grok responded".
    let detail = ai["detail"].as_str().expect("probe detail");
    assert!(detail.contains("deepseek_oem"), "{report}");
    assert!(!detail.contains("grok"), "{report}");
    // Grok-only knobs are not described under a DeepSeek selection.
    for grok_only in [
        "auth_mode",
        "auth_file",
        "web_search_enabled",
        "x_search_enabled",
        "session_id_configured",
    ] {
        assert!(
            ai.get(grok_only).is_none(),
            "`{grok_only}` is a Grok-only knob; it must not be described under deepseek: {report}"
        );
    }

    // The probe went through the selected provider to TokenHub's Messages
    // endpoint — never to the (dead) Grok gateway.
    let captured = server.join().unwrap().pop().expect("one probe request");
    assert_eq!(captured.path, "/v1/messages");
    assert_eq!(
        captured.headers.get("x-api-key").map(String::as_str),
        Some("th-key")
    );
}

// An embedded authentication error is classified as an Auth failure, and
// redaction must reach that variant too: an upstream that echoes the TokenHub
// key back in its error message cannot leak it into doctor.detail. Before the
// fix only Provider/Timeout/Parse were redacted, so this exact path leaked.
#[tokio::test]
async fn doctor_redacts_embedded_authentication_errors_that_echo_the_key() {
    let body = json!({
        "type": "error",
        "error": {
            "type": "authentication_error",
            "message": "invalid x-api-key: th-doctor-secret is not a valid key"
        }
    });
    let (url, server) = gateway(vec![(200, body)]);
    let config = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
        ("TOKENHUB_API_KEY", "th-doctor-secret"),
        ("TOKENHUB_API_URL", url.as_str()),
        ("TAVILY_ENABLED", "false"),
        ("FIRECRAWL_ENABLED", "false"),
        ("TINYFISH_ENABLED", "false"),
        ("EXA_ENABLED", "false"),
    ]);

    let service = grok_search_rs::service::SearchService::new(config).expect("service builds");
    let report = service.doctor().await;

    assert_eq!(report["ai"]["reachable"], false, "{report}");
    let detail = report["ai"]["detail"].as_str().expect("probe detail");
    assert!(detail.contains("<REDACTED>"), "{report}");
    assert!(
        !report.to_string().contains("th-doctor-secret"),
        "doctor leaked the configured key: {report}"
    );
    server.join().unwrap();
}

// ── End-to-end pipeline over sanitized fixtures ───────────────────────────
//
// Fixtures are sanitized excerpts of the tool-contract experiment shapes:
// the wire response is served by the mock gateway, normalized by the real
// adapter, judged by the real service gate, and degraded through the real
// Source Provider chain.

use grok_search_rs::model::search::SearchFilters;
use grok_search_rs::model::source::FetchedPage;
use grok_search_rs::model::tool::WebSearchInput;
use grok_search_rs::service::{SearchService, SourceProvider};
use std::sync::Arc;

// Deterministic source provider for the degraded-path checks.
struct FixedSourceProvider;

#[async_trait::async_trait]
impl SourceProvider for FixedSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        max_results: usize,
        _filters: &SearchFilters,
    ) -> grok_search_rs::error::Result<Vec<grok_search_rs::model::source::Source>> {
        Ok((0..max_results)
            .map(|idx| {
                grok_search_rs::model::source::Source::new(
                    format!("https://source.example/fallback-{idx}"),
                    "tavily",
                )
            })
            .collect())
    }

    async fn fetch(&self, _url: &str) -> grok_search_rs::error::Result<FetchedPage> {
        Ok(FetchedPage::text("fetched"))
    }

    async fn map(
        &self,
        _url: &str,
        _max_results: usize,
    ) -> grok_search_rs::error::Result<Vec<grok_search_rs::model::source::Source>> {
        Ok(Vec::new())
    }
}

fn deepseek_service_over_gateway(url: &str, extra_env: &[(&str, &str)]) -> SearchService {
    SearchService::fake_custom(
        Some(Arc::new(DeepSeekProvider::new(
            url.to_string(),
            "th-key",
            "deepseek/deepseek-flash",
            Duration::from_secs(10),
        ))),
        Arc::new(FixedSourceProvider),
        None,
        {
            let mut vars: Vec<(String, String)> = vec![
                (
                    "GROK_SEARCH_AI_PROVIDER".to_string(),
                    "deepseek".to_string(),
                ),
                ("TOKENHUB_API_KEY".to_string(), "fake-tokenhub".to_string()),
            ];
            vars.extend(
                extra_env
                    .iter()
                    .map(|(key, value)| (key.to_string(), value.to_string())),
            );
            vars
        },
    )
}

// The observed partial-failure shape: five-plus successful searches, then a
// max_uses_exceeded error, then an end-turn answer citing results. The
// Verifiable Answer gate still passes — the failed operation contributes no
// source, no label, and no fallback.
#[tokio::test]
async fn web_search_accepts_partial_search_failure_with_cited_evidence() {
    let body: Value = serde_json::from_str(include_str!(
        "fixtures/deepseek/verifiable_partial_failure.json"
    ))
    .expect("fixture parses");
    let (url, server) = gateway(vec![(200, body)]);
    let service = deepseek_service_over_gateway(&url, &[("GROK_SEARCH_EXTRA_SOURCES", "0")]);

    let output = service
        .web_search(WebSearchInput {
            query: "tokenhub deepseek web search documentation".to_string(),
            ..Default::default()
        })
        .await
        .expect("verifiable answer");

    assert!(!output.fallback_used, "{}", output.content);
    assert_eq!(output.search_provider, "deepseek_oem");
    assert_eq!(output.fallback_reason, None);
    // Adjacent text blocks are newline-joined, never fused.
    assert!(
        output
            .content
            .contains("I'll look this up.\n## Official documentation"),
        "{}",
        output.content
    );
    // Four unique canonical results (the #1/#2/#3 citation fragments are
    // stripped and deduplicated); the max_uses_exceeded search contributed
    // nothing.
    assert_eq!(output.sources_count, 4, "{:?}", output.sources);
    // The answer's bare URLs label their results cited and rank them first;
    // the un-cited hit stays raw and trails them. One cited URL carries a
    // #2 fragment in the answer text and still matches its canonicalized
    // result.
    let evidence: Vec<_> = output
        .sources
        .iter()
        .map(|source| (source.url.as_str(), source.evidence.as_deref()))
        .collect();
    assert_eq!(
        evidence,
        vec![
            (
                "https://cloud.tencent.com/document/product/1823/132358",
                Some("cited")
            ),
            (
                "https://cloud.tencent.com/document/product/1823/132248",
                Some("cited")
            ),
            (
                "https://cloud.tencent.com/document/product/1823/135874",
                Some("cited")
            ),
            (
                "https://www.tencentcloud.com/document/product/1300/80633",
                None
            ),
        ]
    );
    assert!(output
        .sources
        .iter()
        .all(|source| source.provider == "deepseek_oem"));
    // Opaque encrypted citation content never becomes source content.
    assert!(output
        .sources
        .iter()
        .all(|source| source.content.as_deref() != Some("<redacted-opaque>")));
    server.join().unwrap();
}

// A knowledge-only HTTP-200 answer (no search action at all) is not a
// Verifiable Answer: the unchanged Source Provider chain serves the degraded
// path with the truthful deepseek_no_search reason.
#[tokio::test]
async fn web_search_routes_knowledge_only_answers_to_source_fallback() {
    let body: Value = serde_json::from_str(include_str!(
        "fixtures/deepseek/no_search_knowledge_only.json"
    ))
    .expect("fixture parses");
    let (url, server) = gateway(vec![(200, body)]);
    let service = deepseek_service_over_gateway(&url, &[("GROK_SEARCH_FALLBACK_SOURCES", "3")]);

    let output = service
        .web_search(WebSearchInput {
            query: "tokio timeout_at deadline".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert!(output.fallback_used);
    assert_eq!(output.search_provider, "source_fallback");
    assert_eq!(
        output.fallback_reason.as_deref(),
        Some("deepseek_no_search"),
        "{}",
        output.content
    );
    assert!(output.content.contains("DeepSeek"), "{}", output.content);
    assert!(!output.content.contains("Grok"), "{}", output.content);
    assert!(output
        .sources
        .iter()
        .all(|source| source.provider == "tavily_fallback"));
    assert_eq!(output.sources_count, 3);
    server.join().unwrap();
}

// Through the existing service mapping: a TokenHub HTTP 401 fails the selected
// provider and the degraded result names deepseek_auth_error, not the generic
// deepseek_provider_error.
#[tokio::test]
async fn web_search_maps_http_401_to_deepseek_auth_error() {
    let (url, server) = gateway(vec![(401, json!({"error": "invalid api key"}))]);
    let service = deepseek_service_over_gateway(&url, &[("GROK_SEARCH_FALLBACK_SOURCES", "3")]);

    let output = service
        .web_search(WebSearchInput {
            query: "tokio deadline patterns".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert!(output.fallback_used, "{}", output.content);
    assert_eq!(
        output.fallback_reason.as_deref(),
        Some("deepseek_auth_error"),
        "{}",
        output.content
    );
    assert_eq!(output.search_provider, "source_fallback");
    server.join().unwrap();
}

// TokenHub's numeric business authentication code (401xxx, mirroring HTTP 401)
// embedded in an HTTP-200 body is an authentication failure end to end: the
// service names deepseek_auth_error, and the echoed key is redacted.
#[tokio::test]
async fn web_search_maps_numeric_business_auth_code_to_deepseek_auth_error() {
    let body = json!({
        "error": { "code": 401001, "message": "invalid api key: th-key rejected" }
    });
    let (url, server) = gateway(vec![(200, body)]);
    let service = deepseek_service_over_gateway(&url, &[("GROK_SEARCH_FALLBACK_SOURCES", "3")]);

    let output = service
        .web_search(WebSearchInput {
            query: "tokio deadline patterns".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert!(output.fallback_used, "{}", output.content);
    assert_eq!(
        output.fallback_reason.as_deref(),
        Some("deepseek_auth_error"),
        "{}",
        output.content
    );
    server.join().unwrap();
}

// Cited and opened evidence survives used_sources_only and leads the list —
// the response budget's head-preservation contract holds for DeepSeek
// evidence exactly as for the other providers.
#[tokio::test]
async fn web_search_keeps_cited_and_opened_evidence_under_used_sources_only() {
    let body: Value = serde_json::from_str(include_str!(
        "fixtures/deepseek/verifiable_cited_opened.json"
    ))
    .expect("fixture parses");
    let (url, server) = gateway(vec![(200, body)]);
    let service = deepseek_service_over_gateway(
        &url,
        &[
            ("GROK_SEARCH_USED_SOURCES_ONLY", "true"),
            ("GROK_SEARCH_EXTRA_SOURCES", "0"),
        ],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "rust url parse canonicalization".to_string(),
            ..Default::default()
        })
        .await
        .expect("verifiable answer");

    assert!(!output.fallback_used);
    let evidence: Vec<_> = output
        .sources
        .iter()
        .map(|source| (source.url.as_str(), source.evidence.as_deref()))
        .collect();
    // Both answer-cited results (one bare, one via its #2 fragment) lead
    // with `cited`; the opened page is the same URL as the first cited
    // result (cited outranks opened); the raw hit is dropped from the
    // used-only view but stays in the cache for get_sources.
    assert_eq!(
        evidence,
        vec![
            ("https://docs.rs/url/latest/url/", Some("cited")),
            (
                "https://servo.github.io/rust-url/url/index.html",
                Some("cited")
            ),
        ]
    );
    // The failed page open contributed no source.
    assert!(output
        .sources
        .iter()
        .all(|source| source.url != "https://broken.example/missing"));
    // get_sources still serves the full cached set, raw hit included.
    let cached = service
        .get_sources(&output.session_id, 0, None)
        .await
        .expect("cached sources");
    assert_eq!(cached.sources_count, 3, "{:?}", cached.sources);
    server.join().unwrap();
}
