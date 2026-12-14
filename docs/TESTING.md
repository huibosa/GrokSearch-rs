# Testing

## Local Verification

Run the full local verification suite:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --all-features
```

`cargo test --all-features` is required for complete verification: it compiles the `http` feature (remote Streamable HTTP transport) and its provider-selection / tenant-isolation tests, which the default stdio-only build does not link.

## Targeted Tests

| Area | Command |
|---|---|
| Config parsing (selector, TokenHub keys, precedence, redaction) | `cargo test --test config` |
| AI Search Provider selection (local stdio path) | `cargo test --test ai_provider_selection` |
| DeepSeek Messages request/response adapters | `cargo test --test adapter_deepseek_messages` |
| DeepSeek provider wire behavior + doctor diagnostics | `cargo test --test deepseek_provider` |
| Grok Responses payload and response adapters | `cargo test --test adapter_grok_responses` |
| OpenAI-compatible adapter | `cargo test --test openai_compatible_adapter` |
| Search orchestration | `cargo test --test service_contract` |
| Remote provider selection + tenant isolation (`http` feature) | `cargo test --all-features --test remote_provider_selection` |
| AI retry / gateway session wire behavior | `cargo test --test ai_retry --test gateway_session` |
| Tavily parsing | `cargo test --test tavily_parse` |
| Firecrawl v1/v2 parsing and gateway routes | `cargo test --test firecrawl_parse --test firecrawl_http` |
| Source merge behavior | `cargo test --test source_merge` |
| Logging | `cargo test --test logging` |

Provider behavior is verified against focused sanitized fixtures and scripted mock gateways (loopback `TcpListener`) — never live services. Fixtures live under `tests/fixtures/deepseek/` and are small excerpts of the observed response shapes, not the experiment artifacts.

## Live Smoke Testing

Live provider calls are **separately approved smoke activities** — never part of the default test suite. The `#[ignore]`d integration tests (`tests/integration_service.rs`, `tests/integration_compat.rs`) run only with `-- --ignored` and the matching `GROK_SEARCH_E2E_*` environment variables. Live logs require real API keys and should not be committed.

Recommended smoke matrix:

1. Default DeepSeek selection: `TOKENHUB_API_KEY` + `doctor`, verifying the reported endpoint, model, transport, and reachability.
2. Explicit `grok` selection: `GROK_SEARCH_URL=https://api.x.ai` or another compatible gateway root URL.
3. `GROK_SEARCH_X_SEARCH=false` for baseline Responses `web_search` only; `=true` only when the gateway is known to preserve `x_search`.
4. Tavily fallback by forcing an empty or source-less AI response.
5. `web_fetch` against a stable public URL, first with Tavily, then with Firecrawl fallback.
6. `web_map` with a small `max_results` value.

Store live logs under `logs/`; the directory is ignored by git.
