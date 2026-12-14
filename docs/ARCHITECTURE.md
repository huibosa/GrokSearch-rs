# Architecture

GrokSearch-rs is a Rust MCP server that keeps the original GrokSearch product boundary while making provider behavior explicit and testable.

```text
MCP client
  -> src/mcp.rs
      -> src/service.rs
      -> AI Search Provider (explicit selection; default: DeepSeek OEM via TokenHub Messages)
           -> DeepSeek provider: TokenHub Messages /v1/messages with the documented web_search tool
           -> Grok Responses provider (explicit): /v1/responses with web_search and optional x_search
           -> OpenAI-compatible provider (explicit): /v1/chat/completions with web_search
      -> source chain (ordered; default tavily -> exa -> tinyfish -> firecrawl)
           -> Tavily provider: search / extract / map
           -> Exa provider: semantic search / contents fetch
           -> TinyFish provider: search / JS-rendering fetch
           -> Firecrawl provider: search / scrape fallback
      -> source cache
```

## Product Boundary

- `web_search` is the AI search path. One explicitly selected AI Search Provider serves it; DeepSeek OEM via TokenHub Messages is the default.
- `get_sources` retrieves cached sources by `session_id`.
- `web_fetch` fetches page content through the source chain in order (Tavily Extract, Exa contents, TinyFish fetch, Firecrawl scrape — whichever are configured; first non-empty page wins).
- `web_map` discovers URLs through Tavily Map (the only provider with a real site-map endpoint). It is a dedicated capability rather than a chain position: a `GROK_SEARCH_SOURCE_PROVIDERS` list that leaves Tavily out of the supplemental chain still gets map from a configured `TAVILY_API_KEY`.
- Source providers are not the default answer generators inside `web_search`; they provide enrichment, fallback sources, fetch, and map capability. The chain order is canonical (`tavily, exa, tinyfish, firecrawl`) over configured providers, or exactly `GROK_SEARCH_SOURCE_PROVIDERS` when set.
- Agents should use `web_search` for concise sourced summaries, call `get_sources` before source-specific claims, citation lists, or follow-up fetches, and call `web_fetch` for exact page evidence, quotes, technical details, or when the summary is insufficient.

## AI Search Provider Selection

- The selector is `GROK_SEARCH_AI_PROVIDER` (env) / `ai_provider` (TOML) / `X-Grok-AI-Provider` (remote HTTP header). Accepted values are exactly `deepseek`, `grok`, and `openai_compatible`; the default is `deepseek`. Any other value fails construction with a configuration error — a typo never silently selects the default.
- Selection is never inferred from credentials: adding or removing any key never switches providers. Only the selected provider's credentials are required; if they are missing, the request fails directly with a clear error instead of substituting another provider.
- There is no AI-to-AI fallback: a selected provider's failure never invokes another AI Search Provider. Degradation always goes to the unchanged Source Provider chain.
- Grok-specific settings (model, URL, OAuth mode, session ID, web-search and X-search toggles) are inert under DeepSeek selection. Reasoning effort is shared across providers.
- The operator fixes the TokenHub endpoint and model; neither is overridable per request (no caller-supplied TokenHub URL or model header exists), and MCP-tool model arguments never select the DeepSeek model.
- The tenant cache namespace (`get_sources` continuation) is partitioned by the selected provider identity plus its effective credential and endpoint, so tenants on different providers, keys, or endpoints never read each other's cached sources. Unselected providers' credentials do not affect the partition.

## Provider Layer

The service builds one internal search request; the selected provider adapts it to its wire format:

| Provider | Endpoint | Tool shape |
|---|---|---|
| DeepSeek (TokenHub Messages) | `{TOKENHUB_API_URL normalized}/v1/messages` | `{"type":"web_search_20250305","name":"web_search"}` offered on every request |
| Grok Responses | `{GROK_SEARCH_URL normalized to /v1}/responses` | `{"type":"web_search"}` plus optional `{"type":"x_search"}` |
| OpenAI-compatible | `{OPENAI_COMPATIBLE_API_URL normalized to /v1}/chat/completions` | `{"type":"web_search"}` when `GROK_SEARCH_WEB_SEARCH` is enabled |

The provider returns normalized assistant content and normalized `Source` values. Empty content or missing native sources are treated as unverifiable for `web_search`; the DeepSeek-specific Verifiable Answer gate is stricter (below).

DeepSeek requests use a fixed quality-first profile (measured by the coding and academic experiments; it is not configurable): non-streaming Messages with `max_tokens: 16384`, temperature 0.5, thinking enabled, and `output_config.effort: "high"` by default — the shared `low`/`medium`/`high`/`xhigh` reasoning-effort vocabulary overrides the effort while thinking stays enabled. TokenHub's documented web-search tool is always offered; Grok tool switches cannot remove or alter it. TokenHub's Anthropic-compatible Messages endpoint authenticates with `x-api-key` plus `anthropic-version: 2023-06-01`.

Authentication is separated from the Grok Responses provider:

- `api_key` mode returns the configured `GROK_SEARCH_API_KEY` as a static Bearer token.
- `oauth` mode reads the local auth file, refreshes the access token when it is near expiry, and returns the fresh Bearer token for the same `/v1/responses` request body.

OAuth login is not a service boundary. `grok-search-rs login` temporarily listens on `127.0.0.1:56121` for the browser callback, stores the token file, then exits. Normal MCP operation remains stdio only.

## Verifiable Answer (DeepSeek gate)

Model-triggered retrieval cannot be forced, so an HTTP-successful Messages response can be a knowledge-only answer, an "I'll search" planning narration, or an incomplete response ending at another tool call. A DeepSeek answer counts only when all of the following hold:

- an actual search action: a `server_tool_use` block with `name = "web_search"` and nonempty `input.query`;
- a complete end turn: `stop_reason = "end_turn"` — a response ending at another tool call (`stop_reason = "tool_use"`) is incomplete even when sources exist;
- substantive nonempty answer text — adjacent text blocks are joined with a newline so progress and final-text fragments cannot fuse into malformed prose or Markdown;
- at least one valid native source: a citation URL that is HTTP(S) with a real host. Trailing numeric citation fragments (`#1`, `#2`, repeated) are stripped before deduplication; query strings and nonnumeric fragments are preserved.

Outcomes failing the gate route to the Source Provider fallback with provider-prefixed reasons: `deepseek_no_search`, `deepseek_incomplete_response`, `deepseek_content_empty`, `deepseek_search_failed` (every search operation errored), `deepseek_sources_empty`, and — for failed calls — `deepseek_timeout`, `deepseek_auth_error`, `deepseek_parse_error`, `deepseek_provider_error` (including top-level errors embedded in HTTP-200 bodies). Grok and OpenAI-compatible verification rules are unchanged: empty content or missing sources are the unverifiable outcomes, with `grok_*` / `openai_compatible_*` reason prefixes.

Partial search-tool failures (including `max_uses_exceeded`) are tolerated when the gate still passes; failed operations contribute no sources and no evidence labels, and failed page opens contribute nothing. `encrypted_content` and signatures are opaque provider internals and are never exposed as source text.

## Evidence Labels and Source Provenance

Sources retain their origin through the `provider` field:

- `deepseek_oem`: native DeepSeek result or search source. Listed by use: cited sources first (in citation order, `evidence: "cited"`), then pages the model opened (`evidence: "opened"`), then the remaining search hits (no label).
- `grok_responses`: native Responses citation or web search source. Listed by use: cited sources first (in citation order, `evidence: "cited"`), then pages Grok opened (`evidence: "opened"`), then the remaining search hits.
- `openai_compatible`: native chat-completions source, labelled from OpenAI `annotations`, Perplexity-style `citations`, top-level `search_sources`, and inline `[[n]](url)` markers.
- `{provider}_enrichment` (`tavily_enrichment`, `exa_enrichment`, `tinyfish_enrichment`, `firecrawl_enrichment`): supplemental source after the AI answer succeeds, named for the chain provider that served it. Listed after the sources the provider used and before the remaining search hits.
- `{provider}_fallback` (`tavily_fallback`, `exa_fallback`, `tinyfish_fallback`, `firecrawl_fallback`): source used because the selected AI Search Provider failed or was unverifiable, named for the chain provider that served it.
- `tavily` / `exa` / `tinyfish` / `firecrawl`: direct provider source before orchestration rewrites provenance.

DeepSeek `cited` labels are derived deterministically: a retrieved result is `cited` only when a URL in the answer text matches it after canonicalization. The documented contract has no structured claim-level citations, so provenance is never invented — an unmatched hit stays unlabelled.

## Fallback Rules

`web_search` falls back to source providers when the selected AI Search Provider:

- fails (transport failure, timeout, authentication, parse, or a top-level error embedded in an HTTP-200 response),
- returns empty content, or
- has no verifiable native sources — for DeepSeek, when the Verifiable Answer gate above does not pass.

A selected provider's failure never invokes another AI Search Provider. Fallback walks the source chain in order; the first provider with usable results serves the response. Providers that cannot honor domain/recency filters (Firecrawl) are skipped for filtered requests instead of silently violating the filter contract. The chain walk shares the request's global deadline (D-02), so a hanging provider stops the walk instead of granting every later position a fresh full timeout. Chain ordering, budgets, filtering, fan-out, enrichment, and caching are unchanged by provider selection. The output exposes `search_provider` (`source_fallback` on the degraded path), `fallback_used`, and `fallback_reason` (prefixed with the selected provider) so MCP clients can distinguish a native AI result from fallback-source handling.

## Diagnostics

The `doctor` tool probes and describes only the selected AI Search Provider: its `ai` node reports the endpoint actually called, the model actually sent, the transport identity (`deepseek_oem`, `grok_responses`, `openai_compatible`), reachability, and only the knobs that mean something under that selection. A DeepSeek deployment is never described under a Grok identity. The masked `redacted` config dump covers the full configuration surface without echoing secret values.

## MCP Transport

The binary is a stdio JSON-RPC server. It handles:

- `initialize`
- `tools/list`
- `tools/call`

Tool responses are serialized JSON inside MCP text content for broad client compatibility. With the `http` Cargo feature, the same tools are served over Streamable HTTP (multi-tenant, per-request headers) — see [docs/CONFIGURATION.md](CONFIGURATION.md#configuration-channels-stdio-env-vs-remote-headers).
