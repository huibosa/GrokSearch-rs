use crate::adapters::deepseek_messages_request::to_deepseek_messages_payload;
use crate::adapters::deepseek_messages_response::parse_deepseek_messages;
use crate::config::normalize_tokenhub_base;
use crate::credentials::{CredentialProvider, StaticApiKeyCredential};
use crate::error::Result;
use crate::model::search::{SearchRequest, SearchResponse};
use crate::providers::http::{build_client, post_ai_json, AiAuthScheme};
use reqwest::Client;
use std::sync::Arc;
use std::time::Duration;

/// Fixed Messages protocol version header TokenHub requires on the
/// Anthropic-compatible path.
const ANTHROPIC_VERSION: (&str, &str) = ("anthropic-version", "2023-06-01");

/// DeepSeek OEM via TokenHub's Anthropic-compatible Messages endpoint. The
/// operator-configured TokenHub base and model are fixed per provider
/// instance; requests always offer TokenHub's documented web-search tool and
/// use the quality-first profile (see the request adapter).
#[derive(Clone)]
pub struct DeepSeekProvider {
    client: Client,
    timeout: Duration,
    api_url: String,
    credential: Arc<dyn CredentialProvider>,
    model: String,
}

impl DeepSeekProvider {
    pub fn new(
        api_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        timeout: Duration,
    ) -> Self {
        let mut provider = Self::with_client(build_client(timeout), api_url, api_key, model);
        provider.timeout = timeout;
        provider
    }

    /// Construct with an externally provided `reqwest::Client`. Used by
    /// `SearchService` to share one tuned client across providers.
    pub fn with_client(
        client: Client,
        api_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            client,
            timeout: Duration::from_secs(45),
            api_url: normalize_tokenhub_base(&api_url.into()),
            credential: Arc::new(StaticApiKeyCredential::new(api_key.into())),
            model: model.into(),
        }
    }

    pub fn endpoint(&self) -> String {
        format!("{}/v1/messages", self.api_url)
    }

    pub async fn search(&self, request: &SearchRequest) -> Result<SearchResponse> {
        self.search_with_deadline(request, tokio::time::Instant::now() + self.timeout)
            .await
    }

    pub async fn search_with_deadline(
        &self,
        request: &SearchRequest,
        deadline: tokio::time::Instant,
    ) -> Result<SearchResponse> {
        // The operator-controlled TokenHub model is authoritative (spec #2):
        // MCP-tool model arguments never select the DeepSeek model — a caller
        // cannot redirect credentialed TokenHub requests to an arbitrary model.
        // Per-request model overrides remain Grok / OpenAI-compatible behavior.
        let payload = to_deepseek_messages_payload(request, self.model.as_str());
        let raw = post_ai_json(
            &self.client,
            &self.endpoint(),
            self.credential.as_ref(),
            &payload,
            "DeepSeek Messages",
            deadline,
            // Grok session settings are inert under DeepSeek: no conversation
            // header is forwarded to TokenHub.
            None,
            AiAuthScheme::XApiKey,
            &[ANTHROPIC_VERSION],
        )
        .await?;
        // Adapter-level errors (HTTP-200 embedded provider errors, non-message
        // bodies) surface upstream text after the wire call already succeeded,
        // so they go through the same secret redaction as wire failures.
        match parse_deepseek_messages(&raw) {
            Ok(response) => Ok(response),
            Err(err) => {
                let token = tokio::time::timeout_at(deadline, self.credential.bearer_token_at(0))
                    .await
                    .ok()
                    .and_then(|result| result.ok());
                Err(match token {
                    Some(token) => crate::providers::http::redact_ai_error(err, &[token], None),
                    None => err,
                })
            }
        }
    }
}
