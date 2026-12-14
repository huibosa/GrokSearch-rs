use crate::adapters::deepseek_messages_request::to_deepseek_messages_payload;
use crate::adapters::deepseek_messages_response::parse_deepseek_messages;
use crate::config::normalize_tokenhub_base;
use crate::credentials::{CredentialProvider, StaticApiKeyCredential};
use crate::error::{GrokSearchError, Result};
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
            Err(err) => Err(redact_adapter_error(
                err,
                &configured_tokens(self.credential.as_ref(), deadline).await,
            )),
        }
    }
}

/// Redact an adapter-level error against the resolved TokenHub keys, and fail
/// closed when none could be resolved: the error carries upstream text, and if
/// the configured credentials cannot be read back to redact it — for instance
/// because the caller's deadline is already spent by the time the embedded
/// error is parsed — that text cannot be proven secret-free, so the upstream
/// detail is withheld entirely. The error category is preserved either way, so
/// the service's fallback mapping (`deepseek_auth_error`,
/// `deepseek_provider_error`, `deepseek_parse_error`) is unchanged.
fn redact_adapter_error(err: GrokSearchError, tokens: &[String]) -> GrokSearchError {
    if tokens.is_empty() {
        const DETAIL_WITHHELD: &str = "DeepSeek Messages error detail withheld: no configured \
             TokenHub credential could be resolved for redaction";
        return match err {
            GrokSearchError::Provider(_) => GrokSearchError::Provider(DETAIL_WITHHELD.into()),
            GrokSearchError::Auth(_) => GrokSearchError::Auth(DETAIL_WITHHELD.into()),
            GrokSearchError::Parse(_) => GrokSearchError::Parse(DETAIL_WITHHELD.into()),
            other => other,
        };
    }
    crate::providers::http::redact_ai_error(err, tokens, None)
}

/// Best-effort resolution of every configured TokenHub credential within the
/// caller's deadline. An error surfaced after the wire call succeeded may echo
/// any configured keyring entry, not only the one that signed the request, so
/// redaction has to see them all — exactly like the wire path does. Entries
/// that fail to resolve are skipped; if none resolve at all, the caller fails
/// closed rather than returning upstream text it cannot prove secret-free.
async fn configured_tokens(
    credential: &dyn CredentialProvider,
    deadline: tokio::time::Instant,
) -> Vec<String> {
    let count = credential.credential_count().max(1);
    let mut tokens = Vec::with_capacity(count);
    for index in 0..count {
        if let Ok(Ok(token)) =
            tokio::time::timeout_at(deadline, credential.bearer_token_at(index)).await
        {
            tokens.push(token);
        }
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    // Fails closed: when no configured credential can be resolved to redact an
    // adapter-level error (e.g. the deadline is already spent by the time an
    // HTTP-200 embedded error is parsed), the upstream detail is withheld — it
    // cannot be proven secret-free — while the error category is preserved so
    // the service still maps it to deepseek_auth_error /
    // deepseek_provider_error / deepseek_parse_error.
    #[test]
    fn adapter_errors_fail_closed_when_no_credential_can_be_resolved() {
        let secret = "th-unresolvable-key";

        let auth = redact_adapter_error(
            GrokSearchError::Auth(format!("invalid x-api-key: {secret} rejected")),
            &[],
        );
        assert!(
            matches!(auth, GrokSearchError::Auth(_)),
            "the auth category must be preserved, got: {auth}"
        );
        assert!(
            !auth.to_string().contains(secret),
            "unredacted upstream detail surfaced: {auth}"
        );

        let provider = redact_adapter_error(
            GrokSearchError::Provider(format!("rejected {secret}: search backend down")),
            &[],
        );
        assert!(
            matches!(provider, GrokSearchError::Provider(_)),
            "the provider category must be preserved, got: {provider}"
        );
        assert!(
            !provider.to_string().contains(secret),
            "unredacted upstream detail surfaced: {provider}"
        );

        let parse = redact_adapter_error(
            GrokSearchError::Parse(format!("{secret}: not a message payload")),
            &[],
        );
        assert!(
            matches!(parse, GrokSearchError::Parse(_)),
            "the parse category must be preserved, got: {parse}"
        );
        assert!(
            !parse.to_string().contains(secret),
            "unredacted upstream detail surfaced: {parse}"
        );
    }
}
