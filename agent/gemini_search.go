package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/Autumn-27/norma/permission"
	actool "github.com/Autumn-27/norma/tool"
)

// Gemini 联网搜索：与 deepseek 后端同模式的 ARTEX 侧自实现工具。不发 SERP 请求——
// Google 没有独立搜索 API，检索只存在于 generateContent 的 google_search grounding
// 工具里，因此每次搜索消耗一次模型调用（成本形态同 deepseek 后端）。配置对齐 omp
// 内置 web_search：端点 generativelanguage.googleapis.com/v1beta，模型 gemini-3.8-flash，
// 密钥经 x-goog-api-key 头传递（不放查询串，错误里的 URL 才不会泄 key）。
const (
	geminiGenerateURL = "https://generativelanguage.googleapis.com/v1beta/models/"
	geminiSearchModel = "gemini-3.8-flash"
	// geminiBackend 与 server 侧 geminiWebSearchBackend 同值（两包各自持有，与
	// "deepseek" 字面量的既有做法一致）。
	geminiBackend = "gemini"
	// geminiSearchInstruction 把模型按「检索器」用：强制调用 google_search、正文压到
	// 一句话，grounding 元数据才是本工具要的产物。
	geminiSearchInstruction = "你是搜索引擎。必须调用 google_search 检索查询，正文只回一句话摘要。"
)

// customSearchBackend 报告该后端是否由 ARTEX 侧工具接管（而非 norma 内置 web_search）。
// 命中时 agentcore.Options 必须关掉 EnableWebSearch，否则 norma 会因未知后端在
// 会话构建期直接报错。
func customSearchBackend(backend string) bool {
	return backend == "deepseek" || backend == geminiBackend
}

// customSearchTools 汇总所有 ARTEX 侧搜索工具，供四类 agent 的装配点一次性追加。
func customSearchTools(opts WebSearchOpts) []actool.CoreTool {
	return append(deepSeekTools(opts), geminiTools(opts)...)
}

// geminiSearchHTTPClient 构造带独立出口代理的客户端；代理 URL 非法则 ok=false
// （宁可不挂工具也不静默直连——与 deepseek 后端的取舍一致）。
func geminiSearchHTTPClient(proxy string) (*http.Client, bool) {
	client := &http.Client{Timeout: 30 * time.Second}
	if p := strings.TrimSpace(proxy); p != "" {
		parsed, err := url.Parse(p)
		if err != nil || parsed.Scheme == "" || parsed.Host == "" {
			return nil, false
		}
		client.Transport = &http.Transport{Proxy: http.ProxyURL(parsed)}
	}
	return client, true
}

// geminiSearchRequest 发一次 grounding 搜索调用；响应体经 parseGeminiGrounding 解析。
func geminiSearchRequest(ctx context.Context, client *http.Client, key, query string) ([]byte, error) {
	body, _ := json.Marshal(map[string]any{
		"contents":          []any{map[string]any{"parts": []any{map[string]any{"text": "查询：" + query}}}},
		"systemInstruction": map[string]any{"parts": []any{map[string]any{"text": geminiSearchInstruction}}},
		"tools":             []any{map[string]any{"google_search": map[string]any{}}},
		"generationConfig":  map[string]any{"maxOutputTokens": 1200},
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, geminiGenerateURL+geminiSearchModel+":generateContent", strings.NewReader(string(body)))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", strings.TrimSpace(key))
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("Gemini search returned HTTP %d: %s", resp.StatusCode, geminiClipBody(data))
	}
	return data, nil
}

type geminiGrounding struct {
	Candidates []struct {
		GroundingMetadata *struct {
			GroundingChunks []struct {
				Web *struct {
					URI   string `json:"uri"`
					Title string `json:"title"`
				} `json:"web"`
			} `json:"groundingChunks"`
		} `json:"groundingMetadata"`
	} `json:"candidates"`
	PromptFeedback *struct {
		BlockReason string `json:"blockReason"`
	} `json:"promptFeedback,omitempty"`
}

// parseGeminiGrounding 从响应里取 groundingChunks 的 (title, uri)，按 URI 去重保序。
// 纯函数，不触网，边界全部由 gemini_search_test.go 覆盖：非法 JSON、无
// groundingMetadata（模型没检索）、空 chunks、缺 title（回落 URI 主机名）、被安全
// 拦截（blockReason）。
func parseGeminiGrounding(data []byte) ([]actool.SearchResult, error) {
	var g geminiGrounding
	if err := json.Unmarshal(data, &g); err != nil {
		return nil, fmt.Errorf("Gemini returned invalid JSON: %v", err)
	}
	if g.PromptFeedback != nil && strings.TrimSpace(g.PromptFeedback.BlockReason) != "" {
		return nil, fmt.Errorf("Gemini blocked the query (%s)", g.PromptFeedback.BlockReason)
	}
	var out []actool.SearchResult
	seen := map[string]bool{}
	for _, cand := range g.Candidates {
		if cand.GroundingMetadata == nil {
			continue
		}
		for _, chunk := range cand.GroundingMetadata.GroundingChunks {
			if chunk.Web == nil {
				continue
			}
			uri := strings.TrimSpace(chunk.Web.URI)
			if uri == "" || seen[uri] {
				continue
			}
			seen[uri] = true
			title := strings.TrimSpace(chunk.Web.Title)
			if title == "" {
				if parsed, err := url.Parse(uri); err == nil && parsed.Host != "" {
					title = parsed.Host
				} else {
					title = uri
				}
			}
			out = append(out, actool.SearchResult{
				Title:    title,
				URL:      uri,
				Position: len(out) + 1,
			})
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("Gemini search returned no grounded sources")
	}
	return out, nil
}

// geminiSearchText 渲染成模型易读的精简列表；limit<=0 用默认 5，上限 10。
func geminiSearchText(results []actool.SearchResult, limit int) string {
	if limit <= 0 {
		limit = 5
	}
	if limit > 10 {
		limit = 10
	}
	if len(results) > limit {
		results = results[:limit]
	}
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("Web search results (%d):\n", len(results)))
	for _, r := range results {
		sb.WriteString(fmt.Sprintf("%d. %s\n   %s\n", r.Position, r.Title, r.URL))
	}
	sb.WriteString("URL 是 Google grounding 跳转链接，WebFetch 会随 302 到达原始页面。")
	return sb.String()
}

func geminiClipBody(b []byte) string {
	const max = 512
	s := strings.TrimSpace(string(b))
	if len(s) > max {
		return s[:max] + "…"
	}
	return s
}

// geminiTools 在 backend=gemini 且已配置密钥时返回 web_search 工具（norma 内置版被
// customSearchBackend 关掉，名字沿用 web_search，提示词与审批语义与其他后端一致）。
func geminiTools(opts WebSearchOpts) []actool.CoreTool {
	if !opts.Enabled || opts.Backend != geminiBackend {
		return nil
	}
	key := strings.TrimSpace(opts.GeminiKey)
	if key == "" {
		return nil
	}
	client, ok := geminiSearchHTTPClient(opts.Proxy)
	if !ok {
		return nil
	}
	return []actool.CoreTool{geminiSearchTool(key, client)}
}

func geminiSearchTool(key string, client *http.Client) actool.CoreTool {
	return actool.Build(actool.Spec{
		Name:        "web_search",
		Description: "Search the web via Google grounding (Gemini) and return ranked titles and URLs — metadata only, up to 5 by default. Use WebFetch to read a result in full. This makes an external network request and spends one model call.",
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{"type": "string", "description": "Search query"},
				"limit": map[string]any{"type": "integer", "description": "Maximum results (1-10, default 5)"},
			},
			"required": []any{"query"},
		},
		ReadOnly:   func(json.RawMessage) bool { return true },
		Concurrent: func(json.RawMessage) bool { return true },
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(ctx context.Context, input json.RawMessage, _ *actool.ToolContext) (actool.Result, error) {
			var args struct {
				Query string `json:"query"`
				Limit int    `json:"limit"`
			}
			if err := json.Unmarshal(input, &args); err != nil {
				return actool.Errorf("invalid input"), nil
			}
			if strings.TrimSpace(args.Query) == "" {
				return actool.Errorf("query is required"), nil
			}
			data, err := geminiSearchRequest(ctx, client, key, strings.TrimSpace(args.Query))
			if err != nil {
				return actool.Errorf(err.Error()), nil
			}
			results, err := parseGeminiGrounding(data)
			if err != nil {
				return actool.Errorf(err.Error()), nil
			}
			return actool.Text(geminiSearchText(results, args.Limit)), nil
		},
	})
}

// GeminiSearchProbe 供设置页「测试」按钮使用：真实发一次搜索并返回条数。
// 与 DeepSeekSearchProbe 同契约：错误只带状态码与截断正文，不带密钥。
func GeminiSearchProbe(ctx context.Context, key, proxy, query string, count int) (int, error) {
	if strings.TrimSpace(key) == "" {
		return 0, fmt.Errorf("Gemini API Key is required")
	}
	client, ok := geminiSearchHTTPClient(proxy)
	if !ok {
		return 0, fmt.Errorf("invalid search proxy URL")
	}
	if strings.TrimSpace(query) == "" {
		query = "Google official website"
	}
	data, err := geminiSearchRequest(ctx, client, key, query)
	if err != nil {
		return 0, err
	}
	results, err := parseGeminiGrounding(data)
	if err != nil {
		return 0, err
	}
	if count > 0 && len(results) > count {
		results = results[:count]
	}
	return len(results), nil
}
