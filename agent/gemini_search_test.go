package agent

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

const geminiGroundedPayload = `{
  "candidates": [{
    "content": {"parts": [{"text": "Go 1.24 于 2025-02-11 发布。"}]},
    "groundingMetadata": {"groundingChunks": [
      {"web": {"uri": "https://go.dev/blog/go1.24", "title": "go.dev"}},
      {"web": {"uri": "https://go.dev/doc/devel/release", "title": "Release history"}},
      {"web": {"uri": "https://example.test/a"}},
      {"web": {"uri": "https://go.dev/blog/go1.24", "title": "dup"}}
    ]}
  }]
}`

func TestParseGeminiGroundingDedupesAndFallsBackToHost(t *testing.T) {
	got, err := parseGeminiGrounding([]byte(geminiGroundedPayload))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 { // 重复 URI 必须去掉
		t.Fatalf("results = %d: %+v", len(got), got)
	}
	if got[0].Title != "go.dev" || got[0].URL != "https://go.dev/blog/go1.24" || got[0].Position != 1 {
		t.Errorf("first = %+v", got[0])
	}
	if got[2].Title != "example.test" { // 缺 title 回落主机名
		t.Errorf("host fallback = %+v", got[2])
	}
}

func TestParseGeminiGroundingBoundaries(t *testing.T) {
	for _, tc := range []struct{ name, payload, want string }{
		{"invalid json", `{oops`, "invalid JSON"},
		{"no metadata", `{"candidates":[{"content":{}}]}`, "no grounded sources"},
		{"empty chunks", `{"candidates":[{"groundingMetadata":{"groundingChunks":[]}}]}`, "no grounded sources"},
		{"no candidates", `{}`, "no grounded sources"},
		{"blocked", `{"promptFeedback":{"blockReason":"SAFETY"}}`, "blocked"},
		{"web missing", `{"candidates":[{"groundingMetadata":{"groundingChunks":[{"semanticBlock":{}}]}}]}`, "no grounded sources"},
	} {
		if _, err := parseGeminiGrounding([]byte(tc.payload)); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: err = %v, want contain %q", tc.name, err, tc.want)
		}
	}
}

func TestGeminiSearchTextLimitClamp(t *testing.T) {
	res, _ := parseGeminiGrounding([]byte(geminiGroundedPayload))
	if s := geminiSearchText(res, 0); strings.Count(s, "https://") != 3 {
		t.Errorf("limit 0 should default to 5 (all 3 shown): %s", s)
	}
	if s := geminiSearchText(res, 1); strings.Count(s, "https://") != 1 {
		t.Errorf("limit 1 should show one: %s", s)
	}
	if s := geminiSearchText(res, 99); strings.Count(s, "https://") != 3 {
		t.Errorf("limit over clamp must not panic: %s", s)
	}
}

func TestCustomSearchBackendMatrix(t *testing.T) {
	for b, want := range map[string]bool{
		"deepseek": true, "gemini": true, "ddgs": false, "brave-free": false, "tavily": false, "": false,
	} {
		if got := customSearchBackend(b); got != want {
			t.Errorf("customSearchBackend(%q) = %v, want %v", b, got, want)
		}
	}
}

func TestGeminiToolsGating(t *testing.T) {
	for _, opts := range []WebSearchOpts{
		{Enabled: false, Backend: "gemini", GeminiKey: "key"},                // 全局关
		{Enabled: true, Backend: "ddgs", GeminiKey: "key"},                   // 后端不符
		{Enabled: true, Backend: "gemini"},                                   // 无密钥
		{Enabled: true, Backend: "gemini", GeminiKey: "key", Proxy: "::bad"}, // 代理非法宁可无工具
	} {
		if got := geminiTools(opts); len(got) != 0 {
			t.Fatalf("gemini tools enabled for opts %+v", opts)
		}
	}
	got := geminiTools(WebSearchOpts{Enabled: true, Backend: "gemini", GeminiKey: "key"})
	if len(got) != 1 {
		t.Fatalf("want 1 tool, got %d", len(got))
	}
	if got[0].Name() != "web_search" { // 与 norma 内置版同名：EnableWebSearch 必须已关
		t.Errorf("tool name = %q", got[0].Name())
	}
	schema := got[0].InputSchema()
	if req, _ := schema["required"].([]any); len(req) != 1 || req[0] != "query" {
		t.Errorf("schema required = %v", schema["required"])
	}
	if !got[0].IsReadOnly(nil) || !got[0].IsConcurrencySafe(nil) {
		t.Error("search tool must stay read-only/concurrent")
	}
}

type geminiRoundTripper func(*http.Request) (*http.Response, error)

func (f geminiRoundTripper) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestGeminiSearchToolRequestAndRender(t *testing.T) {
	client := &http.Client{Transport: geminiRoundTripper(func(r *http.Request) (*http.Response, error) {
		if r.URL.String() != geminiGenerateURL+geminiSearchModel+":generateContent" {
			t.Errorf("URL = %q", r.URL)
		}
		if r.URL.RawQuery != "" {
			t.Errorf("key must not travel in query string: %q", r.URL.RawQuery)
		}
		if got := r.Header.Get("x-goog-api-key"); got != "test-key" {
			t.Errorf("api key header = %q", got)
		}
		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), `"google_search"`) || !strings.Contains(string(body), "ARTEX") {
			t.Errorf("request body = %s", body)
		}
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(geminiGroundedPayload)), Header: make(http.Header)}, nil
	})}
	tool := geminiSearchTool("test-key", client)
	result, err := tool.Call(context.Background(), []byte(`{"query":"ARTEX","limit":2}`), nil)
	if err != nil {
		t.Fatal(err)
	}
	text := result.Flatten()
	if result.IsError || strings.Count(text, "https://") != 2 || !strings.Contains(text, "Web search results (2)") {
		t.Fatalf("unexpected result: %s", text)
	}
}

func TestGeminiSearchToolErrorPaths(t *testing.T) {
	t.Run("http error clips body", func(t *testing.T) {
		client := &http.Client{Transport: geminiRoundTripper(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: 403, Body: io.NopCloser(strings.NewReader(`{"error":{"message":"permission denied on resource project"}}`)), Header: make(http.Header)}, nil
		})}
		result, err := geminiSearchTool("test-key", client).Call(context.Background(), []byte(`{"query":"x"}`), nil)
		if err != nil {
			t.Fatal(err)
		}
		if !result.IsError || !strings.Contains(result.Flatten(), "HTTP 403") {
			t.Fatalf("expected HTTP 403 error result: %+v", result.Flatten())
		}
	})
	t.Run("empty query rejected before network", func(t *testing.T) {
		client := &http.Client{Transport: geminiRoundTripper(func(*http.Request) (*http.Response, error) {
			t.Error("must not reach network")
			return nil, nil
		})}
		if result, err := geminiSearchTool("k", client).Call(context.Background(), []byte(`{"query":"  "}`), nil); err != nil || !result.IsError {
			t.Fatalf("empty query = %+v %v", result, err)
		}
	})
	t.Run("invalid input rejected", func(t *testing.T) {
		client := &http.Client{Transport: geminiRoundTripper(func(*http.Request) (*http.Response, error) {
			t.Error("must not reach network")
			return nil, nil
		})}
		if result, err := geminiSearchTool("k", client).Call(context.Background(), json.RawMessage(`{`), nil); err != nil || !result.IsError {
			t.Fatalf("bad input = %+v %v", result, err)
		}
	})
}

func TestGeminiSearchProbeBoundaries(t *testing.T) {
	if _, err := GeminiSearchProbe(context.Background(), "", "", "q", 3); err == nil || !strings.Contains(err.Error(), "API Key is required") {
		t.Errorf("missing key: %v", err)
	}
	if _, err := GeminiSearchProbe(context.Background(), "k", "not a url", "q", 3); err == nil || !strings.Contains(err.Error(), "invalid search proxy") {
		t.Errorf("bad proxy: %v", err)
	}
}
