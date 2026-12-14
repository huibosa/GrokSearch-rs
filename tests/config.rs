use std::fs;

use grok_search_rs::config::{
    self, AiProviderKind, AuthMode, Config, ConfigFileState, InitOutcome,
};
use tempfile::tempdir;

#[test]
fn config_reads_grok_search_responses_defaults() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_API_KEY", "grok-test-key"),
        ("TAVILY_API_KEY", "tvly-test-key"),
    ]);

    assert_eq!(cfg.grok_api_url, "https://api.x.ai/v1");
    assert_eq!(cfg.grok_model, "grok-4.3");
    assert!(cfg.web_search_enabled);
    assert!(!cfg.x_search_enabled);
    assert_eq!(cfg.tavily_api_url, "https://api.tavily.com");
    assert!(cfg.tavily_enabled);
    assert_eq!(cfg.default_extra_sources, 3);
    assert_eq!(cfg.fallback_sources, 5);
    assert_eq!(cfg.timeout.as_secs(), 45);
    assert_eq!(cfg.grok_auth_mode, AuthMode::ApiKey);
    assert_eq!(cfg.reasoning_effort, None);
}

#[test]
fn config_reads_reasoning_effort() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_API_KEY", "grok-test-key"),
        ("GROK_SEARCH_REASONING_EFFORT", "XHigh"),
    ]);
    assert_eq!(cfg.reasoning_effort.as_deref(), Some("xhigh"));

    let bad = Config::from_env_map([("GROK_SEARCH_REASONING_EFFORT", "ultra")]);
    assert_eq!(bad.reasoning_effort, None);
}

#[test]
fn config_reads_oauth_auth_mode_from_env() {
    let cfg = Config::from_env_map([("GROK_SEARCH_AUTH_MODE", "oauth")]);

    assert_eq!(cfg.grok_auth_mode, AuthMode::OAuth);
    // Auth mode is a Grok credential concern; it selects nothing by itself.
    assert_eq!(cfg.ai_provider, AiProviderKind::Deepseek);
}

#[test]
fn unknown_auth_mode_falls_back_to_api_key() {
    let cfg = Config::from_env_map([("GROK_SEARCH_AUTH_MODE", "something_else")]);

    assert_eq!(cfg.grok_auth_mode, AuthMode::ApiKey);
}

#[test]
fn explicit_selection_wins_over_oauth_and_compat_credentials() {
    // The old inference let OAuth force the Responses transport even when
    // OpenAI-compatible credentials were configured. Under explicit
    // selection, auth mode (like any credential) selects nothing.
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_AUTH_MODE", "oauth"),
        ("GROK_SEARCH_AI_PROVIDER", "openai_compatible"),
        ("OPENAI_COMPATIBLE_API_URL", "https://example.com/v1"),
        ("OPENAI_COMPATIBLE_API_KEY", "sk-fake"),
    ]);

    assert_eq!(cfg.grok_auth_mode, AuthMode::OAuth);
    assert_eq!(cfg.ai_provider, AiProviderKind::OpenAiCompatible);
}

#[test]
fn credentials_never_select_the_ai_search_provider() {
    // OAuth mode, a Grok key, or a fully-configured OpenAI-compatible gateway
    // must not change which provider is selected (spec: selection is explicit
    // and credential-independent; the old inference is gone).
    let oauth = Config::from_env_map([("GROK_SEARCH_AUTH_MODE", "oauth")]);
    assert_eq!(oauth.ai_provider, AiProviderKind::Deepseek);

    let grok_key = Config::from_env_map([("GROK_SEARCH_API_KEY", "xai-fake")]);
    assert_eq!(grok_key.ai_provider, AiProviderKind::Deepseek);

    let compat = Config::from_env_map([
        ("OPENAI_COMPATIBLE_API_URL", "https://example.com/v1"),
        ("OPENAI_COMPATIBLE_API_KEY", "sk-fake"),
    ]);
    assert_eq!(compat.ai_provider, AiProviderKind::Deepseek);

    // A TokenHub key never selects Grok, and an explicit selection survives
    // foreign credentials being present.
    let tokenhub = Config::from_env_map([("TOKENHUB_API_KEY", "th-fake")]);
    assert_eq!(tokenhub.ai_provider, AiProviderKind::Deepseek);

    let grok_selected = Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "grok"),
        ("TOKENHUB_API_KEY", "th-fake"),
        ("OPENAI_COMPATIBLE_API_URL", "https://example.com/v1"),
        ("OPENAI_COMPATIBLE_API_KEY", "sk-fake"),
    ]);
    assert_eq!(grok_selected.ai_provider, AiProviderKind::Grok);
}

// A typo must fail loudly instead of silently selecting the default provider.
#[test]
fn invalid_ai_provider_value_fails_service_construction() {
    let cfg = Config::from_env_map([("GROK_SEARCH_AI_PROVIDER", "deepseekg")]);
    assert_eq!(cfg.ai_provider_invalid.as_deref(), Some("deepseekg"));

    let error = match grok_search_rs::service::SearchService::new(cfg) {
        Ok(_) => panic!("an invalid selector must not construct a service"),
        Err(error) => error,
    };
    let message = error.to_string();
    assert!(message.contains("deepseekg"), "{message}");
    assert!(
        message.contains("\"deepseek\", \"grok\", or \"openai_compatible\""),
        "must name the valid values: {message}"
    );
}

// A blank Grok key is no credential: kept as `Some("")` it would construct a
// Grok provider that sends an empty bearer token and 401s on every call,
// instead of failing closed at construction like any other missing key.
#[test]
fn blank_grok_key_reads_as_absent_and_fails_selected_grok_construction() {
    for raw in ["", "   "] {
        let cfg = Config::from_env_map([
            ("GROK_SEARCH_AI_PROVIDER", "grok"),
            ("GROK_SEARCH_API_KEY", raw),
        ]);
        assert_eq!(cfg.grok_api_key, None, "raw value {raw:?} must read as absent");

        let error = grok_search_rs::service::SearchService::new(cfg)
            .err()
            .expect("grok selection with a blank key must fail closed");
        assert!(
            error.to_string().contains("GROK_SEARCH_API_KEY"),
            "{}",
            error
        );
    }

    // Valid credentials still read through untouched.
    let valid = Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "grok"),
        ("GROK_SEARCH_API_KEY", "xai-real"),
    ]);
    assert_eq!(valid.grok_api_key.as_deref(), Some("xai-real"));

    // Unselected-provider behavior is unchanged: a blank Grok key never
    // matters under the default deepseek selection, which still names its own
    // missing key.
    let deepseek = Config::from_env_map([("GROK_SEARCH_API_KEY", "")]);
    let error = grok_search_rs::service::SearchService::new(deepseek)
        .err()
        .expect("deepseek without a TokenHub key must still fail");
    assert!(
        error.to_string().contains("TOKENHUB_API_KEY"),
        "{}",
        error
    );
}

#[test]
fn ai_provider_and_tokenhub_config_load_from_toml_with_env_precedence() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
ai_provider      = "grok"
tokenhub_api_key = "th-from-file"
tokenhub_api_url = "https://tokenhub.example"
tokenhub_model   = "deepseek/from-file"
"#,
    )
    .unwrap();

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);
    assert_eq!(cfg.ai_provider, AiProviderKind::Grok);
    assert_eq!(cfg.tokenhub_api_key.as_deref(), Some("th-from-file"));
    assert_eq!(cfg.tokenhub_api_url, "https://tokenhub.example");
    assert_eq!(cfg.tokenhub_model, "deepseek/from-file");

    let overridden = Config::load_from([
        ("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string()),
        ("GROK_SEARCH_AI_PROVIDER", "deepseek".to_string()),
        ("TOKENHUB_MODEL", "deepseek/deepseek-flash".to_string()),
    ]);
    assert_eq!(overridden.ai_provider, AiProviderKind::Deepseek);
    assert_eq!(overridden.tokenhub_model, "deepseek/deepseek-flash");
    // Untouched file values survive the env overlay.
    assert_eq!(overridden.tokenhub_api_key.as_deref(), Some("th-from-file"));
}

#[test]
fn tokenhub_key_is_redacted_in_debug_and_diagnostics() {
    let cfg = Config::from_env_map([("TOKENHUB_API_KEY", "th-secret-value")]);
    let dbg = format!("{cfg:?}");
    assert!(!dbg.contains("th-secret-value"), "leaked into Debug: {dbg}");
    assert!(dbg.contains("tokenhub_api_key: \"set\""), "{dbg}");
    let diag = cfg.redacted_diagnostics();
    assert!(
        !diag.contains("th-secret-value"),
        "leaked into diagnostics: {diag}"
    );
    assert!(diag.contains("tokenhub_api_key=set"), "{diag}");
    assert!(diag.contains("ai_provider=deepseek"), "{diag}");
}

#[test]
fn config_reads_auth_file_override() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_AUTH_MODE", "oauth"),
        (
            "GROK_SEARCH_AUTH_FILE",
            "C:\\Users\\chen\\.config\\grok-search-rs\\auth.json",
        ),
    ]);

    assert_eq!(cfg.grok_auth_mode, AuthMode::OAuth);
    assert_eq!(
        cfg.grok_auth_file,
        Some(std::path::PathBuf::from(
            "C:\\Users\\chen\\.config\\grok-search-rs\\auth.json"
        ))
    );
}

#[test]
fn config_normalizes_grok_search_url_to_v1_base() {
    let cases = [
        ("https://api.modelverse.cn", "https://api.modelverse.cn/v1"),
        ("https://api.modelverse.cn/", "https://api.modelverse.cn/v1"),
        (
            "https://api.modelverse.cn/v1",
            "https://api.modelverse.cn/v1",
        ),
        (
            "https://api.modelverse.cn/v1/responses",
            "https://api.modelverse.cn/v1",
        ),
    ];

    for (input, expected) in cases {
        let cfg = Config::from_env_map([
            ("GROK_SEARCH_API_KEY", "grok-test-key"),
            ("GROK_SEARCH_URL", input),
        ]);
        assert_eq!(cfg.grok_api_url, expected);
    }
}

#[test]
fn config_enables_x_search_only_when_configured() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_API_KEY", "grok-test-key"),
        ("GROK_SEARCH_X_SEARCH", "true"),
    ]);

    assert!(cfg.x_search_enabled);
}

#[test]
fn config_reads_firecrawl_settings() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_API_KEY", "grok-test-key"),
        ("FIRECRAWL_API_KEY", "fc-test-key"),
        ("FIRECRAWL_API_URL", "https://firecrawl.example/v1"),
        ("FIRECRAWL_ENABLED", "true"),
    ]);

    assert_eq!(cfg.firecrawl_api_url, "https://firecrawl.example/v1");
    assert_eq!(cfg.firecrawl_api_key.as_deref(), Some("fc-test-key"));
    assert!(cfg.firecrawl_enabled);
}

#[test]
fn config_defaults_firecrawl_to_v2_and_preserves_explicit_versions() {
    let defaults = Config::from_env_map(std::iter::empty::<(&str, &str)>());
    assert_eq!(defaults.firecrawl_api_url, "https://api.firecrawl.dev/v2");

    let cases = [
        ("https://firecrawl.example", "https://firecrawl.example/v2"),
        (
            " https://firecrawl.example/ ",
            "https://firecrawl.example/v2",
        ),
        (
            "https://firecrawl.example/v1/",
            "https://firecrawl.example/v1",
        ),
        (
            "https://firecrawl.example/v2/",
            "https://firecrawl.example/v2",
        ),
        (
            "http://localhost:9010/firecrawl",
            "http://localhost:9010/firecrawl/v2",
        ),
        (
            "http://localhost:9010/gateway/firecrawl/v2/",
            "http://localhost:9010/gateway/firecrawl/v2",
        ),
        (
            "http://localhost:9010/gateway/firecrawl/v1/",
            "http://localhost:9010/gateway/firecrawl/v1",
        ),
    ];

    for (input, expected) in cases {
        let cfg = Config::from_env_map([("FIRECRAWL_API_URL", input)]);
        assert_eq!(cfg.firecrawl_api_url, expected, "input: {input}");
    }
}

#[test]
fn config_redacts_grok_tavily_and_firecrawl_keys() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_API_KEY", "grok-1234567890"),
        ("TAVILY_API_KEY", "tvly-abcdefghi"),
        ("FIRECRAWL_API_KEY", "fc-abcdefghi"),
    ]);

    let info = cfg.redacted_diagnostics();
    // Secrets are reported only as a two-state set/unset marker — never any
    // fragment of the value (no prefix or suffix), so diagnostics are safe to
    // surface on a public endpoint.
    assert!(info.contains("grok_api_key=set"));
    assert!(info.contains("tavily_api_key=set"));
    assert!(info.contains("firecrawl_api_key=set"));
    assert!(!info.contains("1234567890"));
    assert!(!info.contains("abcdefghi"));
}

#[test]
fn config_reads_extra_sources_and_fallback_sources_from_env() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_API_KEY", "grok-test-key"),
        ("GROK_SEARCH_EXTRA_SOURCES", "3"),
        ("GROK_SEARCH_FALLBACK_SOURCES", "7"),
    ]);

    assert_eq!(cfg.default_extra_sources, 3);
    assert_eq!(cfg.fallback_sources, 7);
}

#[test]
fn config_reads_timeout_seconds() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_API_KEY", "grok-test-key"),
        ("GROK_SEARCH_TIMEOUT_SECONDS", "90"),
    ]);

    assert_eq!(cfg.timeout.as_secs(), 90);
}

#[test]
fn invalid_source_counts_fall_back_to_safe_defaults() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_API_KEY", "grok-test-key"),
        ("GROK_SEARCH_EXTRA_SOURCES", "not-a-number"),
        ("GROK_SEARCH_FALLBACK_SOURCES", "not-a-number"),
    ]);

    assert_eq!(cfg.default_extra_sources, 3);
    assert_eq!(cfg.fallback_sources, 5);
    assert_eq!(cfg.timeout.as_secs(), 45);
}

#[test]
fn config_file_supplies_values_when_env_absent() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
grok_api_key = "xai-from-file"
grok_model   = "grok-5-test"
tavily_api_key = "tvly-from-file"
default_extra_sources = 7
timeout_seconds = 42
"#,
    )
    .unwrap();

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);

    assert_eq!(cfg.grok_api_key.as_deref(), Some("xai-from-file"));
    assert_eq!(cfg.grok_model, "grok-5-test");
    assert_eq!(cfg.tavily_api_key.as_deref(), Some("tvly-from-file"));
    assert_eq!(cfg.default_extra_sources, 7);
    assert_eq!(cfg.timeout.as_secs(), 42);
}

#[test]
fn env_overrides_config_file_values() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
grok_model = "model-from-file"
default_extra_sources = 7
"#,
    )
    .unwrap();

    let cfg = Config::load_from([
        ("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string()),
        ("GROK_SEARCH_API_KEY", "grok-env-key".into()),
        ("GROK_SEARCH_MODEL", "model-from-env".into()),
        ("GROK_SEARCH_EXTRA_SOURCES", "2".into()),
    ]);

    assert_eq!(cfg.grok_model, "model-from-env");
    assert_eq!(cfg.default_extra_sources, 2);
    assert_eq!(cfg.grok_api_key.as_deref(), Some("grok-env-key"));
}

#[test]
fn missing_config_file_falls_back_to_env_and_defaults() {
    let dir = tempdir().unwrap();
    let nonexistent = dir.path().join("nope.toml");

    let cfg = Config::load_from([
        (
            "GROK_SEARCH_CONFIG",
            nonexistent.to_string_lossy().to_string(),
        ),
        ("GROK_SEARCH_API_KEY", "grok-env-key".into()),
    ]);

    assert_eq!(cfg.grok_api_key.as_deref(), Some("grok-env-key"));
    assert_eq!(cfg.grok_model, "grok-4.3");
    assert_eq!(cfg.default_extra_sources, 3);
}

#[test]
fn config_file_supports_all_documented_keys() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
ai_provider           = "openai_compatible"
grok_api_url          = "https://api.modelverse.cn"
grok_api_key          = "xai-full"
grok_auth_mode        = "oauth"
grok_auth_file        = 'C:\Users\chen\.config\grok-search-rs\auth.json'
grok_model            = "grok-9000"
web_search_enabled    = false
x_search_enabled      = true
tavily_api_url        = "https://tavily.example"
tavily_api_key        = "tvly-full"
tavily_enabled        = false
firecrawl_api_url     = "https://firecrawl.example"
firecrawl_api_key     = "fc-full"
firecrawl_enabled     = false
default_extra_sources = 4
fallback_sources      = 9
fetch_max_chars       = 12345
cache_size            = 128
timeout_seconds       = 30
used_sources_only     = true
"#,
    )
    .unwrap();

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);

    assert_eq!(cfg.ai_provider, AiProviderKind::OpenAiCompatible);
    assert_eq!(cfg.grok_api_url, "https://api.modelverse.cn/v1");
    assert_eq!(cfg.grok_api_key.as_deref(), Some("xai-full"));
    assert_eq!(cfg.grok_auth_mode, AuthMode::OAuth);
    assert_eq!(
        cfg.grok_auth_file,
        Some(std::path::PathBuf::from(
            "C:\\Users\\chen\\.config\\grok-search-rs\\auth.json"
        ))
    );
    assert_eq!(cfg.grok_model, "grok-9000");
    assert!(!cfg.web_search_enabled);
    assert!(cfg.x_search_enabled);
    assert_eq!(cfg.tavily_api_url, "https://tavily.example");
    assert_eq!(cfg.tavily_api_key.as_deref(), Some("tvly-full"));
    assert!(!cfg.tavily_enabled);
    assert_eq!(cfg.firecrawl_api_url, "https://firecrawl.example/v2");
    assert_eq!(cfg.firecrawl_api_key.as_deref(), Some("fc-full"));
    assert!(!cfg.firecrawl_enabled);
    assert_eq!(cfg.default_extra_sources, 4);
    assert_eq!(cfg.fallback_sources, 9);
    assert_eq!(cfg.fetch_max_chars, Some(12345));
    assert_eq!(cfg.cache_size, 128);
    assert_eq!(cfg.timeout.as_secs(), 30);
    assert!(cfg.used_sources_only);
}

#[test]
fn write_template_creates_file_then_is_idempotent() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("nested").join("config.toml");

    let first = config::write_template(&path).unwrap();
    assert_eq!(first, InitOutcome::Created);
    assert!(path.exists(), "template file must exist after first call");

    let body = fs::read_to_string(&path).unwrap();
    assert!(
        body.contains("grok-search-rs global configuration"),
        "template header must be present"
    );

    let second = config::write_template(&path).unwrap();
    assert_eq!(
        second,
        InitOutcome::AlreadyExists,
        "second call must not overwrite"
    );
    // Body unchanged after second call.
    assert_eq!(fs::read_to_string(&path).unwrap(), body);
}

#[test]
fn fresh_template_does_not_override_defaults_or_supply_credentials() {
    // The whole point of commenting out every key in the template is so an
    // un-edited scaffold behaves identically to "no config file at all".
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    config::write_template(&path).unwrap();

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);

    assert!(
        cfg.grok_api_key.is_none(),
        "empty template must NOT set grok_api_key (else onboarding guide gets bypassed)"
    );
    assert!(cfg.tavily_api_key.is_none());
    assert_eq!(cfg.grok_model, "grok-4.3");
    assert_eq!(cfg.grok_api_url, "https://api.x.ai/v1");
    assert_eq!(cfg.default_extra_sources, 3);
    assert_eq!(cfg.fallback_sources, 5);
    assert_eq!(cfg.cache_size, 256);
    assert_eq!(cfg.timeout.as_secs(), 45);
    assert!(cfg.web_search_enabled);
    assert!(!cfg.x_search_enabled);
    assert!(cfg.tavily_enabled);
    assert!(cfg.firecrawl_enabled);
    // The template selects nothing: an un-edited scaffold keeps the deepseek
    // default, supplies no TokenHub credentials, and documents the bare
    // TokenHub base (the provider appends /v1/messages itself).
    assert_eq!(cfg.ai_provider, AiProviderKind::Deepseek);
    assert!(cfg.tokenhub_api_key.is_none());
    assert_eq!(cfg.tokenhub_model, "deepseek/deepseek-flash");
    assert_eq!(cfg.tokenhub_api_url, "https://tokenhub.tencentmaas.com");
}

// The template documents the new selector and TokenHub keys so operators can
// discover them from the scaffold alone.
#[test]
fn template_documents_ai_provider_and_tokenhub_keys() {
    for key in [
        "ai_provider",
        "tokenhub_api_key",
        "tokenhub_api_url",
        "tokenhub_model",
    ] {
        assert!(
            config::CONFIG_TEMPLATE.contains(key),
            "template must document {key}"
        );
    }
}

#[test]
fn config_path_honors_explicit_env_override() {
    let path = config::config_path();
    // Test runs on macOS/Linux where HOME is set; just sanity-check the shape.
    if let Some(p) = path {
        assert!(p.ends_with("config.toml"));
    }
}

#[test]
fn config_path_explicit_override_wins_over_home() {
    let path = config::config_path_for([
        ("GROK_SEARCH_CONFIG", "/tmp/custom/grok.toml"),
        ("HOME", "/home/ignored"),
        ("USERPROFILE", "C:\\Users\\ignored"),
    ])
    .expect("explicit override must resolve");
    assert_eq!(path, std::path::PathBuf::from("/tmp/custom/grok.toml"));
}

#[test]
fn config_path_uses_home_on_unix_layout() {
    let path =
        config::config_path_for([("HOME", "/home/alice")]).expect("HOME must produce a path");
    let expected = std::path::PathBuf::from("/home/alice")
        .join(".config")
        .join("grok-search-rs")
        .join("config.toml");
    assert_eq!(path, expected);
}

#[test]
fn config_path_falls_back_to_userprofile_when_home_missing() {
    let path = config::config_path_for([("USERPROFILE", "C:\\Users\\chen")])
        .expect("USERPROFILE must produce a path on Windows-style env");
    let expected = std::path::PathBuf::from("C:\\Users\\chen")
        .join(".config")
        .join("grok-search-rs")
        .join("config.toml");
    assert_eq!(path, expected);
}

#[test]
fn config_path_prefers_home_over_userprofile_when_both_set() {
    let path =
        config::config_path_for([("HOME", "/home/alice"), ("USERPROFILE", "C:\\Users\\chen")])
            .expect("must resolve");
    assert!(
        path.starts_with("/home/alice"),
        "HOME should win, got {}",
        path.display()
    );
}

#[test]
fn auth_path_uses_config_sibling_by_default() {
    let path =
        config::auth_path_for([("HOME", "/home/alice")]).expect("HOME must produce auth path");
    let expected = std::path::PathBuf::from("/home/alice")
        .join(".config")
        .join("grok-search-rs")
        .join("auth.json");
    assert_eq!(path, expected);
}

#[test]
fn auth_path_falls_back_to_userprofile_when_home_missing() {
    let path = config::auth_path_for([("USERPROFILE", "C:\\Users\\chen")])
        .expect("USERPROFILE must produce auth path");
    let expected = std::path::PathBuf::from("C:\\Users\\chen")
        .join(".config")
        .join("grok-search-rs")
        .join("auth.json");
    assert_eq!(path, expected);
}

#[test]
fn auth_path_honors_explicit_override() {
    let path = config::auth_path_for([
        ("GROK_SEARCH_AUTH_FILE", "/tmp/auth.json"),
        ("HOME", "/home/ignored"),
    ])
    .expect("explicit override must resolve");
    assert_eq!(path, std::path::PathBuf::from("/tmp/auth.json"));
}

#[test]
fn config_path_none_when_no_env_set() {
    let env: [(&str, &str); 0] = [];
    assert!(config::config_path_for(env).is_none());
}

#[test]
fn response_budget_defaults_and_env_overrides() {
    let defaults = Config::from_env_map([] as [(&str, &str); 0]);
    assert_eq!(defaults.max_inline_sources, 5);
    assert_eq!(defaults.response_max_chars, 45_000);
    assert!(!defaults.used_sources_only);

    let overridden = Config::from_env_map([
        ("GROK_SEARCH_MAX_INLINE_SOURCES", "2"),
        ("GROK_SEARCH_RESPONSE_MAX_CHARS", "30000"),
        ("GROK_SEARCH_USED_SOURCES_ONLY", "true"),
    ]);
    assert_eq!(overridden.max_inline_sources, 2);
    assert_eq!(overridden.response_max_chars, 30_000);
    assert!(overridden.used_sources_only);
}

#[test]
fn tinyfish_and_exa_defaults_are_enabled_with_official_endpoints() {
    let cfg = Config::from_env_map([("GROK_SEARCH_API_KEY", "k")]);
    assert_eq!(
        cfg.tinyfish_search_api_url,
        "https://api.search.tinyfish.ai"
    );
    assert_eq!(cfg.tinyfish_fetch_api_url, "https://api.fetch.tinyfish.ai");
    assert_eq!(cfg.tinyfish_api_key, None);
    assert!(cfg.tinyfish_enabled);
    assert_eq!(cfg.exa_api_url, "https://api.exa.ai");
    assert_eq!(cfg.exa_api_key, None);
    assert!(cfg.exa_enabled);
    assert!(cfg.source_providers.is_empty());
}

#[test]
fn blank_tinyfish_and_exa_keys_mean_absent() {
    let cfg = Config::from_env_map([("TINYFISH_API_KEY", "   "), ("EXA_API_KEY", "")]);
    assert_eq!(cfg.tinyfish_api_key, None);
    assert_eq!(cfg.exa_api_key, None);
}

#[test]
fn tinyfish_and_exa_read_keys_urls_and_toggles() {
    let cfg = Config::from_env_map([
        ("TINYFISH_API_KEY", "tf-key"),
        ("TINYFISH_SEARCH_API_URL", "https://search.proxy.example/"),
        ("TINYFISH_FETCH_API_URL", "https://fetch.proxy.example/"),
        ("TINYFISH_ENABLED", "false"),
        ("EXA_API_KEY", "exa-key"),
        ("EXA_API_URL", "https://exa.proxy.example/"),
        ("EXA_ENABLED", "false"),
    ]);
    assert_eq!(cfg.tinyfish_api_key.as_deref(), Some("tf-key"));
    assert_eq!(cfg.tinyfish_search_api_url, "https://search.proxy.example");
    assert_eq!(cfg.tinyfish_fetch_api_url, "https://fetch.proxy.example");
    assert!(!cfg.tinyfish_enabled);
    assert_eq!(cfg.exa_api_key.as_deref(), Some("exa-key"));
    assert_eq!(cfg.exa_api_url, "https://exa.proxy.example");
    assert!(!cfg.exa_enabled);
}

#[test]
fn source_providers_csv_is_trimmed_lowercased_and_deduped() {
    let cfg = Config::from_env_map([(
        "GROK_SEARCH_SOURCE_PROVIDERS",
        " Tavily, exa ,tavily,, TINYFISH ",
    )]);
    assert_eq!(cfg.source_providers, ["tavily", "exa", "tinyfish"]);
}

#[test]
fn config_file_accepts_tinyfish_exa_and_source_providers() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
tinyfish_api_key = "tf-file"
exa_api_key = "exa-file"
source_providers = ["tinyfish", "exa"]
"#,
    )
    .expect("write config");

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);
    assert_eq!(cfg.tinyfish_api_key.as_deref(), Some("tf-file"));
    assert_eq!(cfg.exa_api_key.as_deref(), Some("exa-file"));
    assert_eq!(cfg.source_providers, ["tinyfish", "exa"]);
}

#[test]
fn redacted_diagnostics_masks_tinyfish_and_exa_keys() {
    let cfg = Config::from_env_map([
        ("TINYFISH_API_KEY", "tf-secret-value"),
        ("EXA_API_KEY", "exa-secret-value"),
    ]);
    let diagnostics = cfg.redacted_diagnostics();
    assert!(
        !diagnostics.contains("tf-secret-value") && !diagnostics.contains("exa-secret-value"),
        "keys must never appear in diagnostics: {diagnostics}"
    );
    assert!(diagnostics.contains("tinyfish_api_key="));
    assert!(diagnostics.contains("exa_api_key="));
}

#[test]
fn a_rejected_config_file_is_recorded_with_its_reason() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "grok_api_key = \"xai-typo\"\nnot_a_real_key = 1\n").unwrap();

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);

    // Strictness is deliberate and unchanged: one unknown key voids the whole
    // file rather than half-applying it. What changes is that the rejection is
    // now recorded instead of living only on a stderr line nobody sees.
    assert_eq!(
        cfg.grok_api_key, None,
        "a rejected file must not partially apply"
    );
    assert_eq!(cfg.config_file_path.as_deref(), Some(path.as_path()));
    match &cfg.config_file_state {
        ConfigFileState::Rejected(detail) => {
            assert!(detail.contains("unknown configuration field"), "{detail}");
            assert!(detail.contains("line 2"), "{detail}")
        }
        other => panic!("expected a rejected file, got {other:?}"),
    }
}

#[test]
fn an_absent_config_file_is_not_reported_as_a_failure() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("nothing-here.toml");

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);

    assert_eq!(cfg.config_file_state, ConfigFileState::Absent);
    assert_eq!(
        cfg.config_file_path.as_deref(),
        Some(path.as_path()),
        "the resolved path is worth reporting even when nothing is there"
    );
}

#[test]
fn a_good_config_file_is_recorded_as_loaded() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "grok_api_key = \"xai-good\"\n").unwrap();

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);

    assert_eq!(cfg.config_file_state, ConfigFileState::Loaded);
    assert_eq!(cfg.grok_api_key.as_deref(), Some("xai-good"));
}

#[test]
fn rejected_config_never_echoes_sensitive_toml_in_state_or_stderr() {
    for body in [
        "grok_session_id = \"fictional-session-marker\" trailing\n",
        "grok_session_id = 918273645\n",
        "grok_session_id = [\"fictional-session-marker\"]\n",
        "grok_api_key = \"fictional-key-marker\" trailing\n",
        "fictional-field-marker = 1\n",
    ] {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, body).unwrap();
        let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);
        let detail = cfg.config_file_state.detail().expect("rejected config");
        assert!(
            detail.contains("line 1") && detail.contains("column"),
            "{detail}"
        );
        for marker in [
            "fictional-session-marker",
            "918273645",
            "fictional-key-marker",
            "fictional-field-marker",
        ] {
            assert!(
                !format!("{cfg:?}").contains(marker),
                "config diagnostic leaked {marker}"
            );
        }
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_grok-search-rs"))
            .env_clear()
            .env("GROK_SEARCH_CONFIG", &path)
            .stdin(std::process::Stdio::null())
            .output()
            .expect("run binary with rejected config");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("ignoring malformed config"), "{stderr}");
        for marker in [
            "fictional-session-marker",
            "918273645",
            "fictional-key-marker",
            "fictional-field-marker",
        ] {
            assert!(!stderr.contains(marker), "stderr leaked {marker}");
        }
    }
}

#[test]
fn config_file_ai_provider_selection_and_env_precedence() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");

    // Every accepted value parses from the file.
    for (raw, expected) in [
        ("deepseek", AiProviderKind::Deepseek),
        ("grok", AiProviderKind::Grok),
        ("openai_compatible", AiProviderKind::OpenAiCompatible),
    ] {
        fs::write(&path, format!("ai_provider = \"{raw}\"\n")).unwrap();
        let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);
        assert_eq!(cfg.ai_provider, expected, "toml value {raw}");
        assert_eq!(cfg.ai_provider_invalid, None);
    }

    // Process env still outranks the file.
    fs::write(&path, "ai_provider = \"grok\"\n").unwrap();
    let cfg = Config::load_from([
        ("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string()),
        ("GROK_SEARCH_AI_PROVIDER", "openai_compatible".to_string()),
    ]);
    assert_eq!(cfg.ai_provider, AiProviderKind::OpenAiCompatible);
}

#[test]
fn invalid_ai_provider_from_config_file_fails_service_construction() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "ai_provider = \"deep-seek\"\n").unwrap();

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);
    assert_eq!(cfg.ai_provider_invalid.as_deref(), Some("deep-seek"));
    // The file itself parsed fine — only the value is invalid — so the state
    // is Loaded and the error surfaces when the service is constructed.
    assert_eq!(cfg.config_file_state, ConfigFileState::Loaded);

    let err = match grok_search_rs::service::SearchService::new(cfg) {
        Ok(_) => panic!("an invalid selector must fail closed"),
        Err(err) => err,
    };
    let message = err.to_string();
    assert!(message.contains("GROK_SEARCH_AI_PROVIDER"), "{message}");
    assert!(
        message.contains("\"deepseek\", \"grok\", or \"openai_compatible\""),
        "{message}"
    );
}

#[test]
fn tokenhub_settings_read_from_config_file() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
tokenhub_api_key = "th-from-file"
tokenhub_api_url = "https://tokenhub-intl.tencentmaas.com/v1"
tokenhub_model   = "deepseek/deepseek-chat"
"#,
    )
    .unwrap();

    let cfg = Config::load_from([("GROK_SEARCH_CONFIG", path.to_string_lossy().to_string())]);
    assert_eq!(cfg.tokenhub_api_key.as_deref(), Some("th-from-file"));
    // A /v1 base converges on the bare TokenHub base (the DeepSeek provider
    // appends /v1/messages itself).
    assert_eq!(
        cfg.tokenhub_api_url,
        "https://tokenhub-intl.tencentmaas.com"
    );
    assert_eq!(cfg.tokenhub_model, "deepseek/deepseek-chat");
}

#[test]
fn redacted_diagnostics_report_selection_and_mask_the_tokenhub_key() {
    let cfg = Config::from_env_map([
        ("GROK_SEARCH_AI_PROVIDER", "grok"),
        ("TOKENHUB_API_KEY", "th-secret-value"),
    ]);
    let diagnostics = cfg.redacted_diagnostics();
    assert!(diagnostics.contains("ai_provider=grok"), "{diagnostics}");
    assert!(
        diagnostics.contains("tokenhub_api_key=set"),
        "{diagnostics}"
    );
    assert!(
        !diagnostics.contains("th-secret-value"),
        "tokenhub key must never appear in diagnostics: {diagnostics}"
    );

    // An invalid selector's raw value never reaches diagnostics either.
    let cfg = Config::from_env_map([("GROK_SEARCH_AI_PROVIDER", "secret-typo")]);
    assert!(
        !cfg.redacted_diagnostics().contains("secret-typo"),
        "invalid selector value leaked into diagnostics"
    );
}

#[test]
fn debug_output_does_not_leak_the_tokenhub_key() {
    let cfg = Config::from_env_map([
        ("TOKENHUB_API_KEY", "th-secret-value"),
        ("GROK_SEARCH_AI_PROVIDER", "grok"),
    ]);
    let debug = format!("{cfg:?}");
    assert!(!debug.contains("th-secret-value"), "{debug}");
    assert!(
        debug.contains("tokenhub_api_key: \"set\""),
        "expected masked set marker in: {debug}"
    );
    // The selection stays readable for diagnosis.
    assert!(debug.contains("Grok"), "{debug}");
}
