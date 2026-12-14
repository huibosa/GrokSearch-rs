use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<SearchMessage>,
    pub tools: Vec<SearchTool>,
    /// Optional reasoning effort for the selected AI Search Provider's
    /// transport. Grok Responses: `reasoning.effort`. OpenAI-compatible Chat
    /// Completions: top-level `reasoning_effort`. DeepSeek Messages:
    /// `output_config.effort`.
    /// Values: `low` | `medium` | `high` | `xhigh`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchMessage {
    pub role: String,
    pub content: Vec<ContentBlock>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ContentBlock {
    #[serde(rename = "text")]
    Text { text: String },
}

impl ContentBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn as_text(&self) -> &str {
        match self {
            Self::Text { text } => text,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchTool {
    pub name: String,
    pub input_schema: Value,
}

impl SearchTool {
    pub fn web_search() -> Self {
        Self {
            name: "web_search".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {}
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchResponse {
    pub content: String,
    pub sources: Vec<crate::model::source::Source>,
    /// What the response structurally proves about retrieval and completion
    /// (spec #2): the normalized AI response contract carries this so the
    /// service can apply the Verifiable Answer gate without re-reading provider
    /// payloads. Populated truthfully by every provider adapter; the gate
    /// consults it only under DeepSeek selection — Grok and OpenAI-compatible
    /// verification rules are unchanged.
    pub evidence: SearchEvidence,
}

/// Structural search evidence and completion status extracted from a provider
/// response. Defaults to all-`false`: a response that proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SearchEvidence {
    /// The response structurally shows an actual search action (DeepSeek: a
    /// `server_tool_use` named `web_search` carrying a nonempty query). A
    /// bare tool result or planning narration is not proof of a search.
    pub searched: bool,
    /// Every observed search operation failed: at least one error result and
    /// no successful result payload.
    pub search_failed: bool,
    /// The response finished its turn (Messages `end_turn`, Responses
    /// `completed`). A response that ended at a tool call, hit a limit, was
    /// paused, or refused is not a complete answer.
    pub end_turn: bool,
}

/// Structured retrieval filters shared by source providers.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SearchFilters {
    pub recency_days: Option<u32>,
    pub include_domains: Vec<String>,
    pub exclude_domains: Vec<String>,
    /// Exa-only result category; see `ProviderSpec::supports_category`.
    pub category: Option<String>,
}

impl SearchFilters {
    pub fn is_empty(&self) -> bool {
        self.recency_days.is_none()
            && self.include_domains.is_empty()
            && self.exclude_domains.is_empty()
            && self.category.is_none()
    }
}
