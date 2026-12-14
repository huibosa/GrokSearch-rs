# GrokSearch-rs

GrokSearch-rs provides model-mediated web answers with independently retrieved source evidence. Its language distinguishes answer providers from the source chain so provider selection and fallback behavior stay explicit.

## Language

**AI Search Provider**:
A model-mediated service that produces a synthesized web answer and its native retrieval evidence. One provider is explicitly selected; missing credentials or runtime failures never silently select another AI Search Provider.
_Avoid_: Search provider, fallback AI, automatic provider selection

**DeepSeek OEM via TokenHub Messages**:
DeepSeek's model-mediated search accessed through TokenHub's Anthropic-compatible Messages API using TokenHub's documented `web_search_20250305` / `web_search` tool. This is distinct from TokenHub Chat search, the native DeepSeek web-search declaration, and a future direct DeepSeek API integration without TokenHub.
_Avoid_: DeepSeek search, TokenHub search, DeepSeek direct

**Source Provider**:
A retrieval or page-fetch service in the ordered source chain that supplies supplemental evidence or degraded-path sources rather than the default synthesized answer.
_Avoid_: AI Search Provider, answer generator

**Verifiable Answer**:
A complete end-turn synthesized answer with substantive text, valid native sources, and structural evidence that the selected AI Search Provider actually retrieved evidence. An HTTP-successful answer generated without retrieval, or an incomplete response ending at another tool call, is not a Verifiable Answer.
_Avoid_: Successful response, plausible answer, citation-only answer, planning-only response
