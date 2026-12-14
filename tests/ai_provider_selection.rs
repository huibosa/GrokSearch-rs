//! Wire-level AI Search Provider selection tests: an explicit
//! `openai_compatible` selection routes `web_search` through the existing
//! chat-completions transport — endpoint, auth, model, and payload — while
//! Grok-specific settings and credentials sit configured but inert.
//! Deterministic: a scripted mock gateway, no live services.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use grok_search_rs::model::tool::WebSearchInput;
use grok_search_rs::service::SearchService;

#[derive(Debug)]
struct RecordedRequest {
    line: String,
    authorization: String,
    body: String,
}

/// Minimal scripted HTTP/1.1 server: serves one canned JSON response and
/// records the single request's request line, Authorization header, and
/// body. Closes the connection so reqwest never tries to reuse it.
fn spawn_mock_gateway(response_body: &'static str) -> (String, Arc<Mutex<Vec<RecordedRequest>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock gateway");
    let base = format!("http://{}", listener.local_addr().expect("local addr"));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);

    std::thread::spawn(move || {
        let (mut stream, _) = match listener.accept() {
            Ok(pair) => pair,
            Err(_) => return,
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");

        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let header_end = loop {
            let n = match stream.read(&mut buf) {
                Ok(n) => n,
                Err(_) => return,
            };
            if n == 0 {
                return;
            }
            raw.extend_from_slice(&buf[..n]);
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let head = String::from_utf8_lossy(&raw[..header_end]).to_string();
        let content_length = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())?
            })
            .unwrap_or(0);
        while raw.len() < header_end + content_length {
            let n = match stream.read(&mut buf) {
                Ok(n) => n,
                Err(_) => return,
            };
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
        }
        let request_body = String::from_utf8_lossy(&raw[header_end..]).to_string();

        let line = head.lines().next().unwrap_or_default().to_string();
        let authorization = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("authorization")
                    .then(|| value.trim().to_string())
            })
            .unwrap_or_default();
        log.lock().expect("request log lock").push(RecordedRequest {
            line,
            authorization,
            body: request_body,
        });

        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            response_body.len(),
            response_body
        );
        stream.write_all(response.as_bytes()).ok();
    });

    (base, seen)
}

// Content + top-level citations: the shape the existing chat-completions
// adapter turns into a verified answer with native sources.
const CHAT_OK: &str = r#"{"choices":[{"message":{"content":"wire answer about the topic"}}],"citations":["https://example.com/wire-evidence"]}"#;

#[tokio::test]
async fn openai_compatible_selection_uses_the_chat_completions_transport() {
    let (base, log) = spawn_mock_gateway(CHAT_OK);

    // Grok- and DeepSeek-specific settings and credentials are present but
    // must not alter the selected transport: selection is explicit and
    // credential-independent.
    let config = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "openai_compatible"),
        ("OPENAI_COMPATIBLE_API_URL", base.as_str()),
        ("OPENAI_COMPATIBLE_API_KEY", "sk-wire"),
        ("OPENAI_COMPATIBLE_MODEL", "wire-model"),
        ("GROK_SEARCH_API_KEY", "xai-also-set"),
        ("GROK_SEARCH_MODEL", "grok-must-not-travel"),
        ("GROK_SEARCH_URL", "https://grok-gateway.example"),
        ("GROK_SEARCH_X_SEARCH", "true"),
        ("TOKENHUB_API_KEY", "th-also-set"),
        ("TOKENHUB_API_URL", "https://tokenhub.example/v1"),
        ("TOKENHUB_MODEL", "deepseek/must-not-travel"),
    ]);

    let service = SearchService::new(config).expect("service should build");
    let output = service
        .web_search(WebSearchInput {
            query: "what changed recently".to_string(),
            extra_sources: Some(0),
            ..Default::default()
        })
        .await
        .expect("web_search should succeed through the mock gateway");

    // The existing transport: POST {base}/v1/chat/completions with bearer auth.
    let requests = log.lock().expect("request log lock");
    assert_eq!(requests.len(), 1, "exactly one AI request: {requests:?}");
    assert!(
        requests[0].line.starts_with("POST /v1/chat/completions "),
        "unexpected request line: {}",
        requests[0].line
    );
    assert_eq!(requests[0].authorization, "Bearer sk-wire");

    // The payload carries the selected provider's model, never a Grok- or
    // DeepSeek-specific ID.
    assert!(
        requests[0].body.contains("\"model\":\"wire-model\""),
        "expected the compat model in the payload: {}",
        requests[0].body
    );
    assert!(
        !requests[0].body.contains("grok-must-not-travel"),
        "Grok model leaked into the compat payload: {}",
        requests[0].body
    );
    assert!(
        !requests[0].body.contains("deepseek/must-not-travel"),
        "TokenHub model leaked into the compat payload: {}",
        requests[0].body
    );

    // The response is parsed by the existing adapter and reported truthfully.
    assert!(!output.fallback_used);
    assert_eq!(output.fallback_reason, None);
    assert_eq!(output.search_provider, "openai_compatible");
    assert!(output
        .sources
        .iter()
        .any(|source| source.provider == "openai_compatible"
            && source.url == "https://example.com/wire-evidence"));
    assert!(output.content.contains("wire answer"));
}
