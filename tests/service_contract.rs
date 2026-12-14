use async_trait::async_trait;
use grok_search_rs::error::{GrokSearchError, Result};
use grok_search_rs::model::search::{SearchEvidence, SearchFilters, SearchRequest, SearchResponse};
use grok_search_rs::model::source::{FetchedPage, Source};
use grok_search_rs::model::tool::WebSearchInput;
use grok_search_rs::service::{AiProvider, SearchService, SourceProvider};
use grok_search_rs::sources::{SourceCaps, SourceExtractor, SourceRouter, SourceType};
use reqwest::Client;
use std::sync::{Arc, Mutex};
use url::Url;

// Missing credentials for the SELECTED provider fail directly (no
// substitution); unselected providers' credentials are unnecessary.
#[test]
fn service_requires_selected_provider_credentials() {
    // Default selection is DeepSeek: a missing TokenHub key names it — a
    // credential-free config fails closed on the TokenHub key, not on a Grok
    // key it never needed.
    let deepseek = grok_search_rs::config::Config::from_env_map([] as [(&str, &str); 0]);
    let error = SearchService::new(deepseek)
        .err()
        .expect("default deepseek without a TokenHub key must fail");
    assert!(error.to_string().contains("TOKENHUB_API_KEY"), "{error}");

    // Explicit Grok selection names the Grok key — TokenHub not needed.
    let grok = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "grok"),
        ("TOKENHUB_API_KEY", "th-unused"),
    ]);
    let error = SearchService::new(grok)
        .err()
        .expect("grok selection without a Grok key must fail");
    assert!(error.to_string().contains("GROK_SEARCH_API_KEY"), "{error}");

    // DeepSeek selection needs no Grok credentials at all.
    let deepseek_ok = grok_search_rs::config::Config::from_env_map([("TOKENHUB_API_KEY", "th-ok")]);
    assert!(SearchService::new(deepseek_ok).is_ok());
}

// Interactive stdio startup decides what to do BEFORE constructing a service.
// The selector is validated first: an invalid GROK_SEARCH_AI_PROVIDER must
// surface the configuration error even when the selected provider's key is
// also missing. Regression: the interactive path used to check the missing
// key first, print the onboarding guide, and exit successfully — hiding the
// typo entirely. `stdio_startup` is the seam the binary consults, so this
// locks the ordering without requiring a real TTY.
#[test]
fn stdio_startup_validates_the_selector_before_the_onboarding_path() {
    let cfg = grok_search_rs::config::Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "deepseekg"),
        // No TokenHub key either: both decisions are in play, and the
        // selector error must win.
    ]);
    let error = match grok_search_rs::service::stdio_startup(&cfg) {
        Ok(action) => {
            panic!("an invalid selector must fail startup before onboarding, got {action:?}")
        }
        Err(error) => error,
    };
    let message = error.to_string();
    assert!(message.contains("GROK_SEARCH_AI_PROVIDER"), "{message}");
    assert!(
        message.contains("\"deepseek\", \"grok\", or \"openai_compatible\""),
        "must name the valid values: {message}"
    );
    assert!(message.contains("deepseekg"), "{message}");
}

#[test]
fn stdio_startup_keeps_valid_missing_key_onboarding_and_complete_configs() {
    use grok_search_rs::config::Config;
    use grok_search_rs::service::{stdio_startup, StdioStartup};

    let expect = |config: Config, wanted: StdioStartup| match stdio_startup(&config) {
        Ok(action) if action == wanted => {}
        other => panic!("expected {wanted:?}, got {other:?}"),
    };

    // Valid selections with a missing key still request the onboarding guide.
    expect(
        Config::from_env_map([] as [(&str, &str); 0]),
        StdioStartup::MissingSelectedKey,
    );
    expect(
        Config::from_env_map([("GROK_SEARCH_AI_PROVIDER", "grok")]),
        StdioStartup::MissingSelectedKey,
    );
    expect(
        Config::from_env_map([
            ("GROK_SEARCH_AI_PROVIDER", "openai_compatible"),
            ("OPENAI_COMPATIBLE_API_URL", "https://example.com/v1"),
        ]),
        StdioStartup::MissingSelectedKey,
    );

    // Grok OAuth resolves its credential from the auth file instead, so it
    // never requests the API-key onboarding guide.
    expect(
        Config::from_env_map([
            ("GROK_SEARCH_AI_PROVIDER", "grok"),
            ("GROK_SEARCH_AUTH_MODE", "oauth"),
        ]),
        StdioStartup::Serve,
    );

    // A complete config serves.
    expect(
        Config::from_env_map([("TOKENHUB_API_KEY", "th-ok")]),
        StdioStartup::Serve,
    );
}

#[tokio::test]
async fn web_search_returns_content_and_caches_sources() {
    let service = SearchService::fake_with_sources();

    let output = service
        .web_search(WebSearchInput {
            query: "2026年5月14日 OpenAI 最新新闻 官方公告".to_string(),
            platform: None,
            model: None,
            extra_sources: Some(2),
            ..Default::default()
        })
        .await
        .expect("search output");

    assert!(!output.content.is_empty());
    assert!(output.sources_count > 0);
    assert_eq!(output.search_provider, "grok_responses");
    assert!(!output.fallback_used);
    assert_eq!(output.fallback_reason, None);
    assert_eq!(output.sources.len(), output.sources_count);
    assert!(output
        .sources
        .iter()
        .any(|source| source.provider == "grok_responses"));

    let sources = service
        .get_sources(&output.session_id, 0, None)
        .await
        .expect("sources");
    assert_eq!(sources.sources_count, output.sources_count);
}

#[derive(Default)]
struct CountingSourceProvider {
    search_calls: Arc<Mutex<usize>>,
}

#[async_trait]
impl SourceProvider for CountingSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        *self.search_calls.lock().expect("search call lock") += 1;
        Ok((0..max_results)
            .map(|idx| Source::new(format!("https://example.com/enrichment-{idx}"), "tavily"))
            .collect())
    }

    async fn fetch(&self, _url: &str) -> Result<FetchedPage> {
        Ok(FetchedPage::text("fetched"))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }
}

struct EmptySourcesAiProvider;

#[async_trait]
impl AiProvider for EmptySourcesAiProvider {
    async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse> {
        Ok(SearchResponse {
            content: "This answer has no verifiable sources.".to_string(),
            sources: Vec::new(),
            evidence: SearchEvidence::default(),
        })
    }
}

#[tokio::test]
async fn web_search_uses_env_default_extra_sources_after_grok_success() {
    let source_provider = CountingSourceProvider::default();
    let search_calls = source_provider.search_calls.clone();
    let service = SearchService::fake_custom(
        None,
        Arc::new(source_provider),
        None,
        [("GROK_SEARCH_EXTRA_SOURCES", "2")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "OpenAI official updates".to_string(),
            platform: None,
            model: None,
            extra_sources: None,
            ..Default::default()
        })
        .await
        .expect("search output");

    assert_eq!(output.search_provider, "grok_responses");
    assert!(!output.fallback_used);
    assert_eq!(*search_calls.lock().expect("search call lock"), 1);
    assert_eq!(output.sources_count, 3);

    let cached = service
        .get_sources(&output.session_id, 0, None)
        .await
        .expect("cached sources");

    assert!(cached
        .sources
        .iter()
        .any(|source| source.provider == "grok_responses"));
    assert!(cached
        .sources
        .iter()
        .any(|source| source.provider == "tavily_enrichment"));
}

struct TimeoutAiProvider;

#[async_trait]
impl AiProvider for TimeoutAiProvider {
    async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse> {
        Err(GrokSearchError::Timeout("upstream timed out".to_string()))
    }
}

struct ProviderErrAiProvider;

#[async_trait]
impl AiProvider for ProviderErrAiProvider {
    async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse> {
        Err(GrokSearchError::Provider("HTTP 500".to_string()))
    }
}

// A failing Grok call surfaces the specific error kind as fallback_reason
// (timeout vs the legacy generic provider error), so degraded responses are
// diagnosable rather than collapsed into one catch-all code.
#[tokio::test]
async fn web_search_fallback_reason_reflects_grok_error_kind() {
    let timeout_service = SearchService::fake_custom(
        Some(Arc::new(TimeoutAiProvider)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [] as [(&str, &str); 0],
    );
    let timeout_output = timeout_service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");
    assert!(timeout_output.fallback_used);
    assert_eq!(
        timeout_output.fallback_reason,
        Some("grok_timeout".to_string())
    );

    let provider_service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [] as [(&str, &str); 0],
    );
    let provider_output = provider_service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");
    assert!(provider_output.fallback_used);
    assert_eq!(
        provider_output.fallback_reason,
        Some("grok_provider_error".to_string())
    );
}

/// Stands in for the OpenAI-compatible provider: a verified answer whose
/// native sources carry the adapter's `openai_compatible` label.
struct CompatAnswerAiProvider;

#[async_trait]
impl AiProvider for CompatAnswerAiProvider {
    async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse> {
        Ok(SearchResponse {
            content: "Answer grounded in gateway citations.".to_string(),
            sources: vec![Source::new(
                "https://example.com/compat-native",
                "openai_compatible",
            )],
            evidence: SearchEvidence::default(),
        })
    }
}

// An explicit openai_compatible selection must identify itself truthfully on
// the success path: the result label names the selected integration, and the
// native sources keep the adapter's provider label.
#[tokio::test]
async fn openai_compatible_selection_reports_truthful_provenance() {
    let service = SearchService::fake_custom(
        Some(Arc::new(CompatAnswerAiProvider)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [("GROK_SEARCH_AI_PROVIDER", "openai_compatible")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "OpenAI official updates".to_string(),
            ..Default::default()
        })
        .await
        .expect("search output");

    assert!(!output.fallback_used);
    assert_eq!(output.fallback_reason, None);
    assert_eq!(output.search_provider, "openai_compatible");
    assert!(output
        .sources
        .iter()
        .any(|source| source.provider == "openai_compatible"));
    // Source Provider labels are untouched by provider selection.
    assert!(output
        .sources
        .iter()
        .any(|source| source.provider == "tavily_enrichment"));
}

// A failing selected AI provider must be named in the fallback reason and the
// degraded-path text; the fallback keeps `source_fallback` and the unchanged
// Source Provider labels.
#[tokio::test]
async fn openai_compatible_selection_fallback_names_the_selected_provider() {
    let service = SearchService::fake_custom(
        Some(Arc::new(TimeoutAiProvider)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [("GROK_SEARCH_AI_PROVIDER", "openai_compatible")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert!(output.fallback_used);
    assert_eq!(
        output.fallback_reason,
        Some("openai_compatible_timeout".to_string())
    );
    assert_eq!(output.search_provider, "source_fallback");
    assert!(
        output.content.contains("OpenAI-compatible"),
        "content must name the selected provider: {}",
        output.content
    );
    assert!(
        !output.content.contains("Grok Responses"),
        "content must not describe another provider: {}",
        output.content
    );
    assert!(output
        .sources
        .iter()
        .all(|source| source.provider == "tavily_fallback"));
}

// An unverifiable answer (content but no native sources) under an
// openai_compatible selection routes to the source fallback with the
// selection-prefixed reason.
#[tokio::test]
async fn openai_compatible_unverifiable_answer_uses_selection_prefixed_reason() {
    let service = SearchService::fake_custom(
        Some(Arc::new(EmptySourcesAiProvider)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [("GROK_SEARCH_AI_PROVIDER", "openai_compatible")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert!(output.fallback_used);
    assert_eq!(
        output.fallback_reason,
        Some("openai_compatible_sources_empty".to_string())
    );
    assert_eq!(output.search_provider, "source_fallback");
}

// A fake DeepSeek AI provider: records the request it served and returns a
// verifiable answer with native deepseek_oem sources.
struct FakeDeepSeekAiProvider {
    requests: Arc<Mutex<Vec<SearchRequest>>>,
}

#[async_trait]
impl AiProvider for FakeDeepSeekAiProvider {
    async fn search(&self, request: &SearchRequest) -> Result<SearchResponse> {
        self.requests
            .lock()
            .expect("recorder lock")
            .push(request.clone());
        Ok(SearchResponse {
            content: "DeepSeek answered with verified sources.".to_string(),
            sources: vec![Source::new("https://docs.example/deepseek", "deepseek_oem")
                .with_title("DeepSeek docs")],
            // A structurally complete, actually-searched response: the shape
            // the DeepSeek Verifiable Answer gate requires.
            evidence: SearchEvidence {
                searched: true,
                end_turn: true,
                ..Default::default()
            },
        })
    }
}

// DeepSeek selection: the output, the answer's native sources, and every label
// identify deepseek_oem truthfully, while supplemental enrichment keeps its
// Source Provider labels, budgets, caching, and drill-down behavior.
#[tokio::test]
async fn web_search_deepseek_success_labels_enrichment_and_cache() {
    let source_provider = CountingSourceProvider::default();
    let search_calls = source_provider.search_calls.clone();
    let recorder = Arc::new(Mutex::new(Vec::new()));
    let service = SearchService::fake_custom(
        Some(Arc::new(FakeDeepSeekAiProvider {
            requests: recorder.clone(),
        })),
        Arc::new(source_provider),
        None,
        [
            ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
            ("TOKENHUB_API_KEY", "fake-tokenhub"),
            ("GROK_SEARCH_EXTRA_SOURCES", "2"),
        ],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "tokio deadline patterns".to_string(),
            extra_sources: None,
            ..Default::default()
        })
        .await
        .expect("search output");

    assert_eq!(output.search_provider, "deepseek_oem");
    assert!(!output.fallback_used);
    assert_eq!(output.fallback_reason, None);
    assert_eq!(*search_calls.lock().expect("search call lock"), 1);
    // Native deepseek source keeps its label; enrichment keeps tavily's.
    assert!(output
        .sources
        .iter()
        .any(|source| source.provider == "deepseek_oem"));
    assert!(output
        .sources
        .iter()
        .any(|source| source.provider == "tavily_enrichment"));
    assert_eq!(output.sources_count, 3);

    // The service stamps the selected provider's default model (TokenHub, not
    // Grok) into the outgoing request.
    {
        let requests = recorder.lock().expect("recorder lock");
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model, "deepseek/deepseek-flash");
    }

    // get_sources continuation still serves the cached full set.
    let cached = service
        .get_sources(&output.session_id, 0, None)
        .await
        .expect("cached sources");
    assert_eq!(cached.sources_count, output.sources_count);
    assert!(cached
        .sources
        .iter()
        .any(|source| source.provider == "deepseek_oem"));
}

// A failing selected provider surfaces reasons prefixed with the selected
// integration — never "grok" when DeepSeek is the one that failed — and the
// degraded-path text names the selected provider.
#[tokio::test]
async fn web_search_deepseek_fallback_reason_names_the_selected_provider() {
    let service = SearchService::fake_custom(
        Some(Arc::new(TimeoutAiProvider)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [
            ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
            ("TOKENHUB_API_KEY", "fake-tokenhub"),
        ],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert!(output.fallback_used);
    assert_eq!(output.search_provider, "source_fallback");
    assert_eq!(output.fallback_reason, Some("deepseek_timeout".to_string()));
    // Degraded-path text names the selected provider, never Grok.
    assert!(output.content.contains("DeepSeek"), "{}", output.content);
    assert!(!output.content.contains("Grok"), "{}", output.content);
    // Source Provider fallback labels are unchanged.
    assert!(output
        .sources
        .iter()
        .all(|source| source.provider == "tavily_fallback"));
}

// A fake selected DeepSeek provider returning a fixed normalized response,
// recording how often the AI seam was invoked.
struct DeepSeekShapeAiProvider {
    response: SearchResponse,
    calls: Arc<Mutex<usize>>,
}

#[async_trait]
impl AiProvider for DeepSeekShapeAiProvider {
    async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse> {
        *self.calls.lock().expect("calls lock") += 1;
        Ok(self.response.clone())
    }
}

fn deepseek_shape_service(response: SearchResponse) -> (SearchService, Arc<Mutex<usize>>) {
    let calls = Arc::new(Mutex::new(0));
    let service = SearchService::fake_custom(
        Some(Arc::new(DeepSeekShapeAiProvider {
            response,
            calls: calls.clone(),
        })),
        Arc::new(CountingSourceProvider::default()),
        None,
        [
            ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
            ("TOKENHUB_API_KEY", "fake-tokenhub"),
            ("GROK_SEARCH_FALLBACK_SOURCES", "4"),
        ],
    );
    (service, calls)
}

// A native source shaped like the DeepSeek adapter's output.
fn deepseek_source(url: &str) -> Source {
    Source::new(url, "deepseek_oem").with_title("DeepSeek docs")
}

// The Verifiable Answer matrix (spec #2 / ticket #4): an HTTP-successful
// DeepSeek response is only a Verifiable Answer when it carries an actual
// search action, ends its turn, has substantive text, and keeps at least one
// valid native source. Every other shape routes through the unchanged Source
// Provider fallback with a truthful, selected-provider-prefixed reason.
#[tokio::test]
async fn deepseek_unverifiable_shapes_use_source_fallback_with_distinct_reasons() {
    let searched = SearchEvidence {
        searched: true,
        end_turn: true,
        ..Default::default()
    };
    let cases: Vec<(&str, SearchResponse, &str)> = vec![
        (
            "knowledge-only answer without a search action",
            SearchResponse {
                content: "Tokio offers timeout_at, from memory.".to_string(),
                sources: vec![deepseek_source("https://docs.example/tokio/time")],
                evidence: SearchEvidence {
                    end_turn: true,
                    ..Default::default()
                },
            },
            "deepseek_no_search",
        ),
        (
            "planning-only narration (\"I'll search\")",
            SearchResponse {
                content: "I'll look that up on the web.".to_string(),
                sources: Vec::new(),
                evidence: SearchEvidence {
                    end_turn: true,
                    ..Default::default()
                },
            },
            "deepseek_no_search",
        ),
        (
            "incomplete response ending at a tool call",
            SearchResponse {
                content: "Searching for that now.".to_string(),
                sources: vec![deepseek_source("https://docs.example/tokio/time")],
                evidence: SearchEvidence {
                    searched: true,
                    end_turn: false,
                    ..Default::default()
                },
            },
            "deepseek_incomplete_response",
        ),
        (
            "searched and complete but no substantive text",
            SearchResponse {
                content: String::new(),
                sources: vec![deepseek_source("https://docs.example/tokio/time")],
                evidence: searched,
            },
            "deepseek_content_empty",
        ),
        (
            "searched and complete, no valid native sources",
            SearchResponse {
                content: "Tokio offers `timeout_at`.".to_string(),
                sources: Vec::new(),
                evidence: searched,
            },
            "deepseek_sources_empty",
        ),
        (
            "every search operation failed",
            SearchResponse {
                content: "Tokio offers `timeout_at`, from memory.".to_string(),
                sources: Vec::new(),
                evidence: SearchEvidence {
                    searched: true,
                    search_failed: true,
                    end_turn: true,
                },
            },
            "deepseek_search_failed",
        ),
    ];

    for (label, response, expected_reason) in cases {
        let (service, calls) = deepseek_shape_service(response);
        let output = service
            .web_search(WebSearchInput {
                query: "tokio deadline patterns".to_string(),
                ..Default::default()
            })
            .await
            .unwrap_or_else(|err| panic!("{label}: {err}"));

        assert!(output.fallback_used, "{label}");
        assert_eq!(output.search_provider, "source_fallback", "{label}");
        assert_eq!(
            output.fallback_reason.as_deref(),
            Some(expected_reason),
            "{label}"
        );
        assert!(
            !output.content.contains("Grok"),
            "{label}: {}",
            output.content
        );
        assert!(
            output.content.contains("DeepSeek"),
            "{label}: {}",
            output.content
        );
        // Unchanged Source Provider fallback labels and budgets: the source
        // chain serves the degraded path (tavily_fallback), and any native
        // sources the response carried keep their deepseek_oem label exactly
        // as on the success path.
        assert!(!output.sources.is_empty(), "{label}: no fallback sources");
        assert!(
            output.sources.iter().all(|source| {
                source.provider == "tavily_fallback" || source.provider == "deepseek_oem"
            }),
            "{label}: {:?}",
            output.sources
        );
        assert!(
            output
                .sources
                .iter()
                .any(|source| source.provider == "tavily_fallback"),
            "{label}: the source chain must serve the degraded path: {:?}",
            output.sources
        );
        // No AI-to-AI fallback: the selected provider is consulted exactly
        // once; only the source chain serves the degraded path.
        assert_eq!(*calls.lock().expect("calls lock"), 1, "{label}");
    }
}

// The positive controls of the same gate: a structurally searched, complete,
// substantive answer with valid native sources is a Verifiable Answer and is
// returned as a deepseek_oem success, not routed to fallback.
#[tokio::test]
async fn deepseek_verifiable_shape_returns_success_without_fallback() {
    let (service, calls) = deepseek_shape_service(SearchResponse {
        content: "Tokio offers `timeout_at` for deadline-bounded calls.".to_string(),
        sources: vec![deepseek_source("https://docs.example/tokio/time")],
        evidence: SearchEvidence {
            searched: true,
            end_turn: true,
            ..Default::default()
        },
    });
    let output = service
        .web_search(WebSearchInput {
            query: "tokio deadline patterns".to_string(),
            ..Default::default()
        })
        .await
        .expect("verifiable answer");

    assert!(!output.fallback_used);
    assert_eq!(output.search_provider, "deepseek_oem");
    assert_eq!(output.fallback_reason, None);
    assert!(output
        .sources
        .iter()
        .any(|source| source.provider == "deepseek_oem"));
    assert_eq!(*calls.lock().expect("calls lock"), 1);
}

// HTTP-200 responses carrying top-level provider errors fail the selected
// AI call; the service names them with provider-prefixed reasons — an
// embedded authentication error is deepseek_auth_error, not a generic
// provider failure.
#[tokio::test]
async fn deepseek_error_kinds_map_to_provider_prefixed_reasons() {
    type ErrorCase = (fn() -> GrokSearchError, &'static str);
    let cases: Vec<ErrorCase> = vec![
        (
            || {
                GrokSearchError::Provider(
                    "DeepSeek Messages response carried a top-level error: api_error".to_string(),
                )
            },
            "deepseek_provider_error",
        ),
        (
            || GrokSearchError::Auth("invalid x-api-key".to_string()),
            "deepseek_auth_error",
        ),
        (
            || GrokSearchError::Parse("invalid DeepSeek Messages JSON".to_string()),
            "deepseek_parse_error",
        ),
    ];
    for (make_error, expected_reason) in cases {
        let service = SearchService::fake_custom(
            Some(Arc::new(FailingAiProvider(make_error))),
            Arc::new(CountingSourceProvider::default()),
            None,
            [
                ("GROK_SEARCH_AI_PROVIDER", "deepseek"),
                ("TOKENHUB_API_KEY", "fake-tokenhub"),
                ("GROK_SEARCH_FALLBACK_SOURCES", "4"),
            ],
        );
        let output = service
            .web_search(WebSearchInput {
                query: "tokio deadline patterns".to_string(),
                ..Default::default()
            })
            .await
            .expect("fallback output");
        assert_eq!(
            output.fallback_reason.as_deref(),
            Some(expected_reason),
            "{expected_reason}"
        );
        assert_eq!(
            output.search_provider, "source_fallback",
            "{expected_reason}"
        );
        assert!(
            output.content.contains("DeepSeek"),
            "{expected_reason}: {}",
            output.content
        );
        assert!(
            !output.content.contains("Grok"),
            "{expected_reason}: {}",
            output.content
        );
    }
}

// A fake AI provider failing with a freshly built error on every call.
struct FailingAiProvider(fn() -> GrokSearchError);

#[async_trait]
impl AiProvider for FailingAiProvider {
    async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse> {
        Err((self.0)())
    }
}

#[tokio::test]
async fn web_search_falls_back_to_tavily_when_grok_has_no_sources() {
    let source_provider = CountingSourceProvider::default();
    let search_calls = source_provider.search_calls.clone();
    let service = SearchService::fake_custom(
        Some(Arc::new(EmptySourcesAiProvider)),
        Arc::new(source_provider),
        None,
        [("GROK_SEARCH_FALLBACK_SOURCES", "4")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "OpenAI official updates".to_string(),
            platform: None,
            model: None,
            extra_sources: None,
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert_eq!(output.search_provider, "source_fallback");
    assert!(output.fallback_used);
    assert_eq!(
        output.fallback_reason,
        Some("grok_sources_empty".to_string())
    );
    assert_eq!(output.sources_count, 4);
    assert_eq!(*search_calls.lock().expect("search call lock"), 1);

    let cached = service
        .get_sources(&output.session_id, 0, None)
        .await
        .expect("cached fallback sources");
    assert_eq!(cached.sources_count, 4);
    assert!(cached
        .sources
        .iter()
        .all(|source| source.provider == "tavily_fallback"));

    assert_eq!(output.sources.len(), 4);
    assert!(output
        .sources
        .iter()
        .all(|item| item.provider == "tavily_fallback"));
}

// The `_fallback` suffix on `provider` is the per-source counterpart of
// `fallback_used=true`: Firecrawl-origin fallback sources must be labeled
// `firecrawl_fallback`, never the enrichment label.
#[tokio::test]
async fn web_search_falls_back_to_firecrawl_when_tavily_returns_nothing() {
    let service = SearchService::fake_custom(
        Some(Arc::new(EmptySourcesAiProvider)),
        Arc::new(FailingSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        [("GROK_SEARCH_FALLBACK_SOURCES", "3")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "OpenAI official updates".to_string(),
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert_eq!(output.search_provider, "source_fallback");
    assert!(output.fallback_used);
    assert_eq!(
        output.fallback_reason,
        Some("grok_sources_empty".to_string())
    );
    assert_eq!(output.sources_count, 3);
    assert!(output
        .sources
        .iter()
        .all(|source| source.provider == "firecrawl_fallback"));

    let cached = service
        .get_sources(&output.session_id, 0, None)
        .await
        .expect("cached fallback sources");
    assert_eq!(cached.sources_count, 3);
    assert!(cached
        .sources
        .iter()
        .all(|source| source.provider == "firecrawl_fallback"));
}

// A dead Grok upstream plus a source fallback that produces nothing leaves
// nothing to return at all — no answer, no evidence. Reporting that as a
// successful empty search is what drove client models into endless retry
// loops, so it must be a hard error naming the upstream reason and what each
// source provider did.
#[tokio::test]
async fn web_search_errors_when_grok_and_every_source_provider_fail() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(FailingSourceProvider),
        None,
        [] as [(&str, &str); 0],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect_err("a zero-source fallback must fail rather than report success");

    let message = err.to_string();
    assert!(message.contains("grok_provider_error"), "{message}");
    assert!(
        message.contains("tavily: provider error: source failed"),
        "{message}"
    );
    // An absent provider must name the header too: a self-hosted HTTP
    // deployment ignores the server-side env key outright.
    assert!(message.contains("firecrawl: no API key"), "{message}");
    assert!(message.contains("x-firecrawl-api-key"), "{message}");
    assert!(
        message.contains("credentials or upstream are fixed"),
        "{message}"
    );
    // Nothing answered normally here, so the do-not-just-retry signal — the
    // whole point of failing instead of returning an empty success — must be
    // present, without overclaiming that a repeat can never work.
    assert!(
        message.contains("Repeating this query unchanged will fail the same way"),
        "{message}"
    );
}

// Filter-constrained requests are Tavily-or-nothing by design (Firecrawl
// cannot honor domain/recency filters). When that gate is what leaves the
// response empty, the error has to say so — otherwise the operator sees a
// configured Firecrawl key that never fires and no reason why.
#[tokio::test]
async fn web_search_error_names_the_filter_gate_that_skipped_firecrawl() {
    let service = SearchService::fake_custom(
        Some(Arc::new(EmptySourcesAiProvider)),
        Arc::new(FailingSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        [] as [(&str, &str); 0],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            include_domains: vec!["example.com".to_string()],
            ..Default::default()
        })
        .await
        .expect_err("a filter-gated fallback with no tavily results must fail");

    let message = err.to_string();
    assert!(message.contains("grok_sources_empty"), "{message}");
    assert!(message.contains("firecrawl: skipped"), "{message}");
    assert!(message.contains("filters"), "{message}");
    // Firecrawl is configured here, so dropping the filters really would reach
    // it — the remedy is honest.
    assert!(
        message.contains("a different query or looser filters"),
        "{message}"
    );
}

// The filter gate only justifies "loosen the filters" when there is a Firecrawl
// on the other side of it. With none configured, dropping the filters reaches
// nothing, so the note must carry the configuration problem instead of reading
// as an honest empty result.
#[tokio::test]
async fn web_search_error_does_not_blame_filters_when_firecrawl_is_absent() {
    let service = SearchService::fake_custom(
        Some(Arc::new(EmptySourcesAiProvider)),
        Arc::new(FailingSourceProvider),
        None,
        [] as [(&str, &str); 0],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            include_domains: vec!["example.com".to_string()],
            ..Default::default()
        })
        .await
        .expect_err("filter-gated fallback with no firecrawl must fail");

    let message = err.to_string();
    // Both facts survive: the gate skipped it, and it was not there anyway.
    assert!(message.contains("firecrawl: no API key"), "{message}");
    assert!(message.contains("also skipped"), "{message}");
    assert!(
        !message.contains("a different query or looser filters"),
        "{message}"
    );
}

// The zero-source guard must stay off the degraded-but-useful path: a fallback
// that produced evidence still returns Ok.
#[tokio::test]
async fn web_search_still_succeeds_when_fallback_has_sources() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(FailingSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        [("GROK_SEARCH_FALLBACK_SOURCES", "2")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect("a fallback that found sources still succeeds");

    assert!(output.fallback_used);
    assert_eq!(output.sources_count, 2);
    // Guards D-03's eager enrichment on the degraded path: nothing in the
    // suite noticed when that block went missing, so pin it here.
    assert!(
        output.sources.iter().any(|source| source.content.is_some()),
        "fallback path must still enrich inline content: {:?}",
        output.sources
    );
}

struct MetadataOnlyAiProvider;

#[async_trait]
impl AiProvider for MetadataOnlyAiProvider {
    async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse> {
        Ok(SearchResponse {
            content: String::new(),
            sources: vec![Source::new(
                "https://grok.example/cited".to_string(),
                "grok_responses",
            )],
            evidence: SearchEvidence::default(),
        })
    }
}

struct EmptyResultSourceProvider;

#[async_trait]
impl SourceProvider for EmptyResultSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        _max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }

    async fn fetch(&self, _url: &str) -> Result<FetchedPage> {
        Ok(FetchedPage::text("fetched"))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }
}

struct HugeErrorSourceProvider;

#[async_trait]
impl SourceProvider for HugeErrorSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        _max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        // What an intermediary answering with a full HTML error page looks like
        // once the provider layer quotes the body verbatim.
        Err(GrokSearchError::Provider(format!(
            "Tavily returned HTTP 502: {}",
            "x".repeat(20_000)
        )))
    }

    async fn fetch(&self, _url: &str) -> Result<FetchedPage> {
        Ok(FetchedPage::text("fetched"))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }
}

// A metadata-only Grok response (citations, no prose) is a supported upstream
// shape that routes through the degraded path as `grok_content_empty`. Those
// citations are real evidence, so the zero-source guard must not fire on them
// — and they must survive into the response rather than being dropped.
#[tokio::test]
async fn web_search_keeps_grok_citations_when_the_response_has_no_prose() {
    let service = SearchService::fake_custom(
        Some(Arc::new(MetadataOnlyAiProvider)),
        Arc::new(FailingSourceProvider),
        None,
        [] as [(&str, &str); 0],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            include_content: Some(false),
            ..Default::default()
        })
        .await
        .expect("grok citations are evidence even with no prose");

    assert!(output.fallback_used);
    assert_eq!(
        output.fallback_reason,
        Some("grok_content_empty".to_string())
    );
    assert_eq!(output.sources_count, 1);
    assert_eq!(output.sources[0].url, "https://grok.example/cited");
    assert_eq!(output.sources[0].provider, "grok_responses");
}

// Providers that answered normally with nothing to show are not a broken
// upstream: the query is the thing to change, so the error must not tell the
// caller that retrying is futile until credentials are fixed.
#[tokio::test]
async fn web_search_error_tells_healthy_providers_to_change_the_query() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(EmptyResultSourceProvider),
        Some(Arc::new(EmptyResultSourceProvider)),
        [] as [(&str, &str); 0],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect_err("no sources anywhere is still a failure");

    let message = err.to_string();
    assert!(message.contains("tavily: no results"), "{message}");
    assert!(message.contains("firecrawl: no results"), "{message}");
    assert!(
        message.contains("a different query or looser filters"),
        "{message}"
    );
    assert!(!message.contains("credentials"), "{message}");
}

// Provider errors quote the upstream body verbatim, and these notes now travel
// inside a tool error that no response budget applies to.
#[tokio::test]
async fn web_search_error_bounds_a_huge_provider_diagnostic() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(HugeErrorSourceProvider),
        None,
        [] as [(&str, &str); 0],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect_err("zero sources still fails");

    let message = err.to_string();
    assert!(message.contains("Tavily returned HTTP 502"), "{message}");
    assert!(
        message.contains('…'),
        "truncation marker missing: {message}"
    );
    assert!(
        message.chars().count() < 1_000,
        "diagnostic not bounded, got {} chars",
        message.chars().count()
    );
}

// Both source budgets at 0 disables the fan-out entirely: no provider is ever
// consulted, so nothing is broken and no credential is missing. Raising the
// budget is the remedy, and the error has to say that rather than sending the
// operator off to check keys.
#[tokio::test]
async fn web_search_error_names_the_disabled_fan_out_rather_than_credentials() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [
            ("GROK_SEARCH_EXTRA_SOURCES", "0"),
            ("GROK_SEARCH_FALLBACK_SOURCES", "0"),
        ],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect_err("no sources anywhere is still a failure");

    let message = err.to_string();
    assert!(message.contains("source fan-out disabled"), "{message}");
    assert!(
        message.contains("GROK_SEARCH_FALLBACK_SOURCES"),
        "{message}"
    );
    assert!(!message.contains("credentials"), "{message}");
}

// A zero fallback budget truncates the fan-out to nothing regardless of what
// the providers returned, so no reformulated query can rescue this path. The
// error has to say that instead of sending the caller off to rewrite a query
// that provably cannot succeed.
#[tokio::test]
async fn web_search_error_names_a_zero_fallback_budget_even_when_providers_answered() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(EmptyResultSourceProvider),
        None,
        [
            ("GROK_SEARCH_EXTRA_SOURCES", "3"),
            ("GROK_SEARCH_FALLBACK_SOURCES", "0"),
        ],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect_err("a zero budget leaves nothing to return");

    let message = err.to_string();
    assert!(message.contains("fallback source budget is 0"), "{message}");
    assert!(message.contains("no change of query can help"), "{message}");
    // What the providers saw is still worth reporting.
    assert!(message.contains("tavily: no results"), "{message}");
    assert!(
        !message.contains("a different query or looser filters"),
        "{message}"
    );
}

struct BlankThenValidSourceProvider;

#[async_trait]
impl SourceProvider for BlankThenValidSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        _max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        Ok(vec![
            Source::new(String::new(), "tavily"),
            Source::new("https://example.com/valid".to_string(), "tavily"),
        ])
    }

    async fn fetch(&self, _url: &str) -> Result<FetchedPage> {
        Ok(FetchedPage::text("fetched"))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }
}

// A blank URL ahead of a real one must not consume the source budget: the
// budget is applied before `merge_sources` drops blanks, so keeping it would
// discard the only usable evidence and fail a request that had some.
#[tokio::test]
async fn web_search_fallback_keeps_valid_sources_behind_a_blank_url() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(BlankThenValidSourceProvider),
        None,
        [("GROK_SEARCH_FALLBACK_SOURCES", "1")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            include_content: Some(false),
            ..Default::default()
        })
        .await
        .expect("a usable source behind a blank one is still evidence");

    assert!(output.fallback_used);
    assert_eq!(output.sources_count, 1);
    assert_eq!(output.sources[0].url, "https://example.com/valid");
}

struct BlankUrlSourceProvider;

#[async_trait]
impl SourceProvider for BlankUrlSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        _max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        // Both normalizers accept an entry whose `url` is an empty string.
        Ok(vec![Source::new(String::new(), "tavily")])
    }

    async fn fetch(&self, _url: &str) -> Result<FetchedPage> {
        Ok(FetchedPage::text("fetched"))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }
}

// A provider whose results carry no usable URL has not really answered:
// `merge_sources` drops those entries downstream. Counting it as a success
// would discard the notes and leave the failure claiming nothing was ever
// consulted, which is the opposite of what happened.
#[tokio::test]
async fn web_search_error_names_a_provider_that_returned_unusable_urls() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(BlankUrlSourceProvider),
        None,
        [] as [(&str, &str); 0],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect_err("blank URLs leave nothing to return");

    let message = err.to_string();
    assert!(
        message.contains("tavily: results carried no usable URLs"),
        "{message}"
    );
    assert!(
        !message.contains("no source provider was consulted"),
        "{message}"
    );
}

// Mixed outcome: Tavily answered normally with no matches while Firecrawl has
// no key. A different query can still succeed through Tavily without anyone
// touching Firecrawl's credentials, so both remedies have to survive.
#[tokio::test]
async fn web_search_error_keeps_query_advice_when_only_one_provider_is_broken() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ProviderErrAiProvider)),
        Arc::new(EmptyResultSourceProvider),
        None,
        [] as [(&str, &str); 0],
    );

    let err = service
        .web_search(WebSearchInput {
            query: "anything".to_string(),
            ..Default::default()
        })
        .await
        .expect_err("no sources anywhere is still a failure");

    let message = err.to_string();
    assert!(message.contains("tavily: no results"), "{message}");
    assert!(message.contains("firecrawl: no API key"), "{message}");
    assert!(
        message.contains("a different query or looser filters"),
        "{message}"
    );
    assert!(
        message.contains("credentials or upstream are fixed"),
        "{message}"
    );
    // Tavily is alive, so a reformulated query is a legitimate next move and
    // must not be ruled out.
    assert!(
        !message.contains("Repeating this query unchanged"),
        "{message}"
    );
}

#[tokio::test]
async fn fallback_honors_include_content_false() {
    // include_content=false is an explicit opt-out and must suppress inline
    // enrichment even on the degraded source-fallback path (P2), so the extra
    // fetch budget is not spent for callers who disabled inline content.
    let service = SearchService::fake_custom(
        Some(Arc::new(EmptySourcesAiProvider)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [("GROK_SEARCH_FALLBACK_SOURCES", "3")],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "q".to_string(),
            include_content: Some(false),
            ..Default::default()
        })
        .await
        .expect("fallback output");

    assert_eq!(output.search_provider, "source_fallback");
    assert!(output.fallback_used);
    assert!(!output.sources.is_empty());
    for s in &output.sources {
        assert!(
            s.content.is_none(),
            "include_content=false must leave fallback content empty, got: {:?}",
            s.content
        );
    }
}

#[tokio::test]
async fn web_search_success_path_returns_inline_sources() {
    let service = SearchService::fake_with_sources();

    let output = service
        .web_search(WebSearchInput {
            query: "ping".to_string(),
            platform: None,
            model: None,
            extra_sources: Some(1),
            ..Default::default()
        })
        .await
        .expect("search output");

    assert!(!output.fallback_used);
    assert_eq!(output.sources.len(), output.sources_count);
    assert!(output.sources_count >= 1);
}

struct FailingSourceProvider;

#[async_trait]
impl SourceProvider for FailingSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        _max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        Err(grok_search_rs::error::GrokSearchError::Provider(
            "source failed".to_string(),
        ))
    }

    async fn fetch(&self, _url: &str) -> Result<FetchedPage> {
        Err(grok_search_rs::error::GrokSearchError::Provider(
            "fetch failed".to_string(),
        ))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Err(grok_search_rs::error::GrokSearchError::Provider(
            "map failed".to_string(),
        ))
    }
}

struct FirecrawlLikeSourceProvider;

#[async_trait]
impl SourceProvider for FirecrawlLikeSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        Ok((0..max_results)
            .map(|idx| Source::new(format!("https://firecrawl.example/{idx}"), "firecrawl"))
            .collect())
    }

    async fn fetch(&self, url: &str) -> Result<FetchedPage> {
        Ok(FetchedPage::text(format!(
            "firecrawl fallback content for {url}"
        )))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }
}

/// Models the primary (Tavily) leg yielding nothing usable — e.g. every hit
/// discarded by the relevance-score filter, or a genuinely empty result.
struct EmptySearchSourceProvider;

#[async_trait]
impl SourceProvider for EmptySearchSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        _max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }

    async fn fetch(&self, _url: &str) -> Result<FetchedPage> {
        Ok(FetchedPage::text("empty provider fetch"))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }
}

// A filter-constrained request must never receive supplemental sources from
// the filter-blind fallback provider: Firecrawl ignores SearchFilters, so
// falling through would silently drop the caller's include/exclude/recency
// constraints. Constrained requests are Tavily-or-nothing.
#[tokio::test]
async fn constrained_search_never_falls_through_to_filter_blind_fallback() {
    let service = SearchService::fake_custom(
        None,
        Arc::new(EmptySearchSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        [] as [(&str, &str); 0],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "rmcp Rust MCP SDK release".to_string(),
            include_domains: vec!["github.com".to_string()],
            include_content: Some(false),
            ..Default::default()
        })
        .await
        .expect("search output");

    assert!(!output.fallback_used);
    assert!(
        output
            .sources
            .iter()
            .all(|source| !source.url.contains("firecrawl.example")),
        "constrained request must not surface filter-blind fallback sources: {:?}",
        output.sources
    );
}

// Unconstrained requests keep the legacy resilience: an empty primary result
// still falls through to the fallback provider for enrichment.
#[tokio::test]
async fn unconstrained_search_still_falls_through_to_fallback_enrichment() {
    let service = SearchService::fake_custom(
        None,
        Arc::new(EmptySearchSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        [] as [(&str, &str); 0],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "rmcp Rust MCP SDK release".to_string(),
            include_content: Some(false),
            ..Default::default()
        })
        .await
        .expect("search output");

    assert!(!output.fallback_used);
    assert!(
        output
            .sources
            .iter()
            .any(|source| source.provider == "firecrawl_enrichment"
                && source.url.contains("firecrawl.example")),
        "unconstrained request must still enrich via the fallback provider: {:?}",
        output.sources
    );
}

struct AlwaysErrExtractor;

#[async_trait]
impl SourceExtractor for AlwaysErrExtractor {
    fn matches(&self, _url: &Url) -> bool {
        true
    }
    fn kind(&self) -> SourceType {
        SourceType::GithubIssue
    }
    async fn fetch_render(&self, _c: &Client, _u: &Url, _caps: &SourceCaps) -> Result<String> {
        Err(GrokSearchError::Provider("injected boom".to_string()))
    }
}

struct AlwaysEmptyExtractor;

#[async_trait]
impl SourceExtractor for AlwaysEmptyExtractor {
    fn matches(&self, _url: &Url) -> bool {
        true
    }
    fn kind(&self) -> SourceType {
        SourceType::GithubIssue
    }
    async fn fetch_render(&self, _c: &Client, _u: &Url, _caps: &SourceCaps) -> Result<String> {
        Ok(String::new())
    }
}

// Success criterion 2: always-Err specialist → graceful generic fallback.
#[tokio::test]
async fn web_fetch_specialist_err_falls_back_to_generic() {
    let service = SearchService::fake_with_router(
        Arc::new(FailingSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        SourceRouter::with_extractors(vec![Box::new(AlwaysErrExtractor)]),
    );

    let output = service
        .web_fetch("https://github.com/owner/repo/issues/1", None)
        .await
        .expect("fetch must succeed via generic fallback");

    assert!(output.content.contains("firecrawl fallback content"));
    assert_eq!(output.source_type, SourceType::Generic); // D-02
    assert!(output.fallback_reason.is_some()); // D-01: specialist matched then failed
}

// Success criterion 3: empty render → treated as failure → generic fallback.
#[tokio::test]
async fn web_fetch_specialist_empty_render_falls_back_to_generic() {
    let service = SearchService::fake_with_router(
        Arc::new(FailingSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        SourceRouter::with_extractors(vec![Box::new(AlwaysEmptyExtractor)]),
    );

    let output = service
        .web_fetch("https://github.com/owner/repo/issues/2", None)
        .await
        .expect("fetch must succeed via generic fallback");

    assert!(output.content.contains("firecrawl fallback content"));
    assert_eq!(output.source_type, SourceType::Generic);
    let reason = output
        .fallback_reason
        .expect("empty render must surface a reason");
    assert!(reason.contains("empty render"), "got: {reason}");
}

// D-01: a no-match URL goes generic silently — no fallback_reason.
#[tokio::test]
async fn web_fetch_no_specialist_match_has_no_fallback_reason() {
    let service = SearchService::fake_with_router(
        Arc::new(FailingSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        SourceRouter::default(), // empty router → never matches
    );

    let output = service
        .web_fetch("https://example.com/article", None)
        .await
        .expect("fetch output");

    assert_eq!(output.source_type, SourceType::Generic);
    assert!(output.fallback_reason.is_none());
}

// Success criterion 1: source_type is always present (generic in Phase 1).
#[tokio::test]
async fn web_fetch_source_type_present_on_normal_fetch() {
    let service = SearchService::fake_with_sources();

    let output = service
        .web_fetch("https://example.com/page", None)
        .await
        .expect("fetch output");

    assert_eq!(output.source_type, SourceType::Generic);
    assert!(output.fallback_reason.is_none());
}

#[tokio::test]
async fn web_fetch_uses_firecrawl_when_tavily_fetch_fails() {
    let service = SearchService::fake_custom(
        None,
        Arc::new(FailingSourceProvider),
        Some(Arc::new(FirecrawlLikeSourceProvider)),
        [] as [(&str, &str); 0],
    );

    let output = service
        .web_fetch("https://example.com/article", None)
        .await
        .expect("fetch output");

    assert!(output.content.contains("firecrawl fallback content"));
    assert!(!output.truncated);
    assert_eq!(output.original_length, output.content.chars().count());
}

#[tokio::test]
async fn web_fetch_truncates_to_max_chars_when_explicit() {
    let service = SearchService::fake_with_sources();

    let output = service
        .web_fetch("https://example.com/large", Some(10))
        .await
        .expect("fetch output");

    assert!(output.truncated);
    assert_eq!(output.content.chars().count(), 10);
    assert!(output.original_length > 10);
}

struct LongFetchSourceProvider;

#[async_trait]
impl SourceProvider for LongFetchSourceProvider {
    async fn search_sources(
        &self,
        _query: &str,
        _max_results: usize,
        _filters: &SearchFilters,
    ) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }

    async fn fetch(&self, _url: &str) -> Result<FetchedPage> {
        Ok(FetchedPage::text("abcdefghijklmnop"))
    }

    async fn map(&self, _url: &str, _max_results: usize) -> Result<Vec<Source>> {
        Ok(Vec::new())
    }
}

#[tokio::test]
async fn web_fetch_truncates_via_env_default() {
    let service = SearchService::fake_custom(
        None,
        Arc::new(LongFetchSourceProvider),
        None,
        [("GROK_SEARCH_FETCH_MAX_CHARS", "5")],
    );

    let output = service
        .web_fetch("https://example.com/page", None)
        .await
        .expect("fetch output");

    assert!(output.truncated);
    assert_eq!(output.content.chars().count(), 5);
    assert_eq!(output.original_length, 16);
}

#[tokio::test]
async fn get_sources_returns_same_payload_repeatedly() {
    let service = SearchService::fake_with_sources();

    let first = service
        .web_search(WebSearchInput {
            query: "ping".to_string(),
            extra_sources: Some(2),
            ..Default::default()
        })
        .await
        .expect("search output");

    let a = service
        .get_sources(&first.session_id, 0, None)
        .await
        .expect("a");
    let b = service
        .get_sources(&first.session_id, 0, None)
        .await
        .expect("b");
    assert_eq!(a.sources_count, b.sources_count);
    assert_eq!(a.sources, b.sources);
}

struct VerifiableAiProvider;

#[async_trait]
impl AiProvider for VerifiableAiProvider {
    async fn search(&self, _request: &SearchRequest) -> Result<SearchResponse> {
        Ok(SearchResponse {
            content: "verified answer".to_string(),
            sources: vec![Source::new("https://primary.example/a", "grok_responses")],
            evidence: SearchEvidence {
                searched: true,
                end_turn: true,
                ..Default::default()
            },
        })
    }
}

#[tokio::test]
async fn web_search_speculation_serves_enrichment_with_one_source_call() {
    let provider = CountingSourceProvider::default();
    let calls = provider.search_calls.clone();
    let service = SearchService::fake_custom(
        Some(Arc::new(VerifiableAiProvider)),
        Arc::new(provider),
        None,
        [
            ("GROK_SEARCH_EXTRA_SOURCES", "2"),
            ("GROK_SEARCH_FALLBACK_SOURCES", "5"),
        ],
    );

    let output = service
        .web_search(WebSearchInput {
            query: "speculation".to_string(),
            extra_sources: None,
            ..Default::default()
        })
        .await
        .expect("output");

    assert_eq!(output.search_provider, "grok_responses");
    assert!(!output.fallback_used);
    assert_eq!(*calls.lock().expect("lock"), 1);
    // speculative call returned 5; truncated to extra_sources=2; merged with 1 grok = 3
    assert_eq!(output.sources_count, 3);
    assert!(output
        .sources
        .iter()
        .any(|s| s.provider == "tavily_enrichment"));
}

struct HangingAi;
#[async_trait]
impl AiProvider for HangingAi {
    async fn search(&self, _: &SearchRequest) -> Result<SearchResponse> {
        tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        Err(GrokSearchError::Provider("too late".into()))
    }
}

#[tokio::test]
async fn ai_is_cut_at_global_deadline_and_ready_sources_survive() {
    let service = SearchService::fake_custom(
        Some(Arc::new(HangingAi)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [("GROK_SEARCH_TIMEOUT_SECONDS", "1")],
    );
    let output = tokio::time::timeout(
        std::time::Duration::from_millis(1300),
        service.web_search(WebSearchInput {
            query: "query".into(),
            include_content: Some(false),
            ..Default::default()
        }),
    )
    .await
    .expect("global deadline must end the AI call")
    .expect("ready sources survive");
    assert_eq!(output.fallback_reason.as_deref(), Some("grok_timeout"));
    assert!(!output.sources.is_empty());
}

struct ClientToolAi;
#[async_trait]
impl AiProvider for ClientToolAi {
    async fn search(&self, _: &SearchRequest) -> Result<SearchResponse> {
        grok_search_rs::adapters::chat_completions_response::parse_chat_completions(
            &serde_json::json!({
                "choices":[{"finish_reason":"tool_calls", "message":{"content":null,"tool_calls":[{
                    "type":"function", "function":{"name":"plugin_web_search","arguments":"{}"}
                }]}}]
            }),
        )
    }
}
#[tokio::test]
async fn search_tool_diagnostic_reaches_fallback_output() {
    let service = SearchService::fake_custom(
        Some(Arc::new(ClientToolAi)),
        Arc::new(CountingSourceProvider::default()),
        None,
        [] as [(&str, &str); 0],
    );
    let output = service
        .web_search(WebSearchInput {
            query: "query".into(),
            include_content: Some(false),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        output.fallback_reason.as_deref(),
        Some("grok_client_tool_call_required (plugin_web_search)")
    );
}
