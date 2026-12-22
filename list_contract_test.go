package ai_test

import (
	"context"
	"errors"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/providers/anthropic"
	"github.com/Dzarlax-AI/go-ai/providers/deepseek"
	"github.com/Dzarlax-AI/go-ai/providers/gemini"
	"github.com/Dzarlax-AI/go-ai/providers/openai"
	"github.com/Dzarlax-AI/go-ai/providers/openrouter"
	"github.com/Dzarlax-AI/go-ai/providers/typesafe"
	"github.com/Dzarlax-AI/go-ai/providers/xai"
)

func lister(name string, cfg ai.Config) ai.ModelLister {
	switch name {
	case "openai":
		return openai.New(cfg)
	case "anthropic":
		return anthropic.New(cfg)
	case "gemini":
		return gemini.New(cfg)
	case "xai":
		return xai.New(cfg)
	case "deepseek":
		return deepseek.New(cfg)
	case "openrouter":
		return openrouter.New(cfg)
	}
	return typesafe.New(cfg)
}

type listCase struct {
	name, url, custom, idHeader string
	headers                     map[string]string
	// full has every field the provider reports, bare has the ID only and the others null, and empty has no models.
	full, bare, empty string
	// item wraps one list item into a reply.
	item func(string) string
	want ai.Model
	// bareID is the ID in bare.
	bareID string
}

func listCases() []listCase {
	bearer := map[string]string{"Authorization": "Bearer secret-key"}
	data := func(item string) string { return `{"object":"list","data":[` + item + `]}` }
	models := func(item string) string { return `{"models":[` + item + `]}` }
	day := func(month time.Month, d int) time.Time { return time.Date(2026, month, d, 0, 0, 0, 0, time.UTC) }
	cases := []listCase{
		{name: "openai", url: "https://api.openai.com/v1/models", custom: "/models", idHeader: "x-request-id", headers: bearer, item: data,
			full: `{"id":"m-1","object":"model","created":1767312000,"owned_by":"system","shutdown_date":"2026-10-22"}`,
			bare: `{"id":"m-1","created":null,"shutdown_date":null}`,
			want: ai.Model{ID: "m-1", Created: day(1, 2), Retires: day(10, 22)}},
		{name: "xai", url: "https://api.grok.com/v1/models", custom: "/models", idHeader: "x-request-id", headers: bearer, item: data,
			full: `{"id":"m-1","aliases":["m","m-latest"],"created":1767312000,"context_length":131072}`,
			bare: `{"id":"m-1","aliases":null,"context_length":null}`,
			want: ai.Model{ID: "m-1", Aliases: []string{"m", "m-latest"}, Created: day(1, 2), ContextTokens: ptr(131072)}},
		{name: "deepseek", url: "https://api.deepseek.com/models", custom: "/models", idHeader: "x-ds-request-id", headers: bearer, item: data,
			full: `{"id":"m-1","name":"Model One","context_window":1000000,"max_output_tokens":384000}`,
			bare: `{"id":"m-1","name":null,"context_window":null,"max_output_tokens":0}`,
			want: ai.Model{ID: "m-1", Name: "Model One", ContextTokens: ptr(1000000), MaxOutputTokens: ptr(384000)}},
		{name: "anthropic", url: "https://api.anthropic.com/v1/models?limit=1000", custom: "/models?limit=1000", idHeader: "request-id",
			headers: map[string]string{"X-Api-Key": "secret-key", "Anthropic-Version": "2026-10-21"}, item: data,
			full: `{"type":"model","id":"m-1","display_name":"Model One","created_at":"2026-01-02T00:00:00Z",
			 "retires_at":"2026-10-22T00:00:00Z","max_input_tokens":200000,"max_tokens":64000}`,
			bare: `{"id":"m-1","created_at":"1970-01-01T00:00:00Z","retires_at":null,"max_input_tokens":null}`,
			want: ai.Model{ID: "m-1", Name: "Model One", Created: day(1, 2), Retires: day(10, 22), ContextTokens: ptr(200000), MaxOutputTokens: ptr(64000)}},
		{name: "gemini", url: "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000", custom: "?pageSize=1000",
			idHeader: "x-request-id", headers: map[string]string{"X-Goog-Api-Key": "secret-key"}, item: models,
			full: `{"name":"models/m-1","version":"001","displayName":"Model One","inputTokenLimit":1048576,"outputTokenLimit":65536}`,
			bare: `{"name":"models/m-1","displayName":null,"inputTokenLimit":null}`,
			want: ai.Model{ID: "m-1", Name: "Model One", ContextTokens: ptr(1048576), MaxOutputTokens: ptr(65536)}},
		{name: "openrouter", url: "https://openrouter.ai/api/v1/models/user?output_modalities=text,embeddings,decisions",
			custom: "/models/user?output_modalities=text,embeddings,decisions", idHeader: "x-generation-id", headers: bearer, item: data,
			full: `{"id":"vendor/m-1:free","name":"Model One","created":1767312000,"expiration_date":"2026-10-22","context_length":128000,
			 "top_provider":{"max_completion_tokens":4096}}`,
			bare: `{"id":"vendor/m-1:free","expiration_date":null,"context_length":null,"top_provider":null}`,
			want: ai.Model{ID: "vendor/m-1:free", Name: "Model One", Created: day(1, 2), Retires: day(10, 22), ContextTokens: ptr(128000), MaxOutputTokens: ptr(4096)}},
		{name: "typesafe", url: "https://api.typesafe.ai/v1/models", custom: "/models", idHeader: "x-typesafe-request-id", headers: bearer, item: models,
			full: `{"name":"jev-latest","release_date":"2026-01-02T00:00:00Z"}`,
			bare: `{"name":"jev-latest","release_date":null}`,
			want: ai.Model{ID: "jev-latest", Created: day(1, 2)}},
	}
	for i := range cases {
		c := &cases[i]
		c.bareID = c.want.ID
		c.full, c.bare, c.empty = c.item(c.full), c.item(c.bare), c.item("")
	}
	return cases
}

func replyHeader(key, value string) http.Header {
	h := http.Header{}
	h.Set(key, value)
	return h
}

func TestListModels(t *testing.T) {
	for _, c := range listCases() {
		x := &exchange{reply: c.full, replyHead: replyHeader(c.idHeader, "req-1")}
		got, err := lister(c.name, x.config("")).ListModels(context.Background(), ai.ModelsRequest{})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		want := ai.ModelsResponse{Provider: c.name, RequestID: "req-1", Models: []ai.Model{c.want}}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s:\n got %+v\nwant %+v", c.name, got, want)
		}
		if x.calls != 1 || x.method != http.MethodGet || x.url != c.url || !x.noBody || x.requestHead.Get("Content-Type") != "" {
			t.Errorf("%s: %s %s, %d calls, headers %v", c.name, x.method, x.url, x.calls, x.requestHead)
		}
		for key, value := range c.headers {
			if x.requestHead.Get(key) != value {
				t.Errorf("%s: header %s is %q", c.name, key, x.requestHead.Get(key))
			}
		}

		x = &exchange{reply: c.bare}
		got, err = lister(c.name, x.config("")).ListModels(context.Background(), ai.ModelsRequest{})
		if err != nil || !reflect.DeepEqual(got.Models, []ai.Model{{ID: c.bareID}}) || got.NextPageToken != "" {
			t.Errorf("%s bare: %+v %v", c.name, got, err)
		}

		x = &exchange{reply: c.empty}
		got, err = lister(c.name, x.config("")).ListModels(context.Background(), ai.ModelsRequest{})
		if err != nil || len(got.Models) != 0 || got.NextPageToken != "" {
			t.Errorf("%s empty: %+v %v", c.name, got, err)
		}

		x = &exchange{reply: c.empty}
		custom := "https://proxy.invalid/api/v9"
		if _, err := lister(c.name, x.config(custom+"/")).ListModels(context.Background(), ai.ModelsRequest{}); err != nil || x.url != custom+c.custom {
			t.Errorf("%s custom: %v %s", c.name, err, x.url)
		}
	}
}

// pagedReply is a page with one model that announces the page after token, or claims one without saying where if token
// is empty.
func pagedReply(provider, token string) string {
	quoted := `"` + token + `"`
	switch provider {
	case "gemini":
		return `{"models":[{"name":"models/m-1"}],"nextPageToken":` + quoted + `}`
	case "openrouter":
		return `{"data":[{"id":"m-1"}],"links":{"next":"https://elsewhere.invalid/x?limit=5&output_modalities=all&offset=` + token + `"}}`
	}
	if token == "" {
		return `{"data":[{"id":"m-1"}],"has_more":true,"last_id":null}`
	}
	return `{"data":[{"id":"m-1"}],"has_more":true,"last_id":` + quoted + `}`
}

func TestListModelsPaging(t *testing.T) {
	const special, escaped = "a/b+c&d=e", "a%2Fb%2Bc%26d%3De"
	for _, c := range []struct{ provider, token, second string }{
		{"openai", special, "https://api.openai.com/v1/models?after=" + escaped},
		{"anthropic", special, "https://api.anthropic.com/v1/models?limit=1000&after_id=" + escaped},
		{"gemini", special, "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000&pageToken=" + escaped},
		{"openrouter", "500", "https://openrouter.ai/api/v1/models/user?output_modalities=text,embeddings,decisions&offset=500&limit=1000"},
	} {
		x := &exchange{reply: pagedReply(c.provider, c.token)}
		if c.provider == "anthropic" {
			x.replyHead = replyHeader("request-id", "req-1")
		}
		l := lister(c.provider, x.config(""))
		first, err := l.ListModels(context.Background(), ai.ModelsRequest{})
		if err != nil || first.NextPageToken != c.token || len(first.Models) != 1 {
			t.Fatalf("%s: %+v %v", c.provider, first, err)
		}
		// The same token again would make a caller loop forever.
		got, err := l.ListModels(context.Background(), ai.ModelsRequest{PageToken: first.NextPageToken})
		if kindOf(t, err).Kind != "invalid_response" || got.Models != nil || got.NextPageToken != "" || got.RequestID != "req-1" {
			t.Errorf("%s repeated: %+v %v", c.provider, got, err)
		}
		if x.url != c.second || x.calls != 2 {
			t.Errorf("%s: %s, %d calls", c.provider, x.url, x.calls)
		}
		for _, next := range []string{"", strings.Repeat("9", 5000)} {
			x.reply = pagedReply(c.provider, next)
			got, err := l.ListModels(context.Background(), ai.ModelsRequest{})
			if c.provider == "gemini" && next == "" {
				// An empty nextPageToken is how Gemini marks the last page.
				if err != nil || got.NextPageToken != "" {
					t.Errorf("gemini last page: %+v %v", got, err)
				}
				continue
			}
			if kindOf(t, err).Kind != "invalid_response" || got.Models != nil || got.NextPageToken != "" {
				t.Errorf("%s next of %d bytes: %v", c.provider, len(next), err)
			}
		}
		calls := x.calls
		for _, token := range []string{strings.Repeat("9", 4097), "\xff"} {
			if _, err := l.ListModels(context.Background(), ai.ModelsRequest{PageToken: token}); kindOf(t, err).Kind != "invalid_request" || x.calls != calls {
				t.Errorf("%s bad token: %v", c.provider, err)
			}
		}
	}
	for _, name := range []string{"xai", "deepseek", "typesafe"} {
		x := &exchange{}
		got, err := lister(name, x.config("")).ListModels(context.Background(), ai.ModelsRequest{PageToken: "p"})
		if kindOf(t, err).Kind != "unsupported" || x.calls != 0 || got.Provider != name || got.Models != nil {
			t.Errorf("%s: %+v %v, %d calls", name, got, err, x.calls)
		}
	}
	// A page that cannot be asked for must not look like the end of the list.
	for _, name := range []string{"xai", "deepseek"} {
		x := &exchange{reply: pagedReply("openai", "m-1")}
		if got, err := lister(name, x.config("")).ListModels(context.Background(), ai.ModelsRequest{}); kindOf(t, err).Kind != "invalid_response" || got.Models != nil {
			t.Errorf("%s: %+v %v", name, got, err)
		}
	}
}

// OpenRouter lists such aliases, so every call must accept them.
func TestOpenRouterAliasIDs(t *testing.T) {
	const id = "~vendor/model-latest:free"
	x := &exchange{reply: embedReply("openrouter", `[1]`, `[1]`)}
	c := openrouter.New(x.config(""))
	r := embedRequest()
	r.Model = id
	if _, err := c.Embed(context.Background(), r); err != nil || !strings.Contains(x.body, id) {
		t.Errorf("%v %s", err, x.body)
	}
	x.reply = `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}]}`
	if _, err := c.Generate(context.Background(), ai.Request{Model: id, Prompt: "q"}); err != nil || !strings.Contains(x.body, id) {
		t.Errorf("%v %s", err, x.body)
	}
	calls := x.calls
	for _, bad := range []string{"~model", "vendor/~model", "~~vendor/model", "~/model"} {
		if _, err := c.Generate(context.Background(), ai.Request{Model: bad, Prompt: "q"}); kindOf(t, err).Kind != "configuration" || x.calls != calls {
			t.Errorf("%s: %v", bad, err)
		}
	}
}

func TestListModelsOpenRouterOffsets(t *testing.T) {
	x := &exchange{}
	l := openrouter.New(x.config(""))
	for _, token := range []string{"abc", "0", "-1", "+1", "1.5", " 1", "1&limit=1", "99999999999999999999"} {
		if _, err := l.ListModels(context.Background(), ai.ModelsRequest{PageToken: token}); kindOf(t, err).Kind != "invalid_request" || x.calls != 0 {
			t.Errorf("%q: %v, %d calls", token, err, x.calls)
		}
	}
	for _, links := range []string{`{"next":""}`, `{"next":"/models"}`, `{"next":"/models?offset=0"}`, `{"next":"/models?offset=abc"}`,
		`{"next":"https://elsewhere.invalid/%zz?offset=5"}`, `{"next":5}`} {
		x.reply = `{"data":[{"id":"m-1"}],"links":` + links + `}`
		if got, err := l.ListModels(context.Background(), ai.ModelsRequest{}); kindOf(t, err).Kind != "invalid_response" || got.Models != nil {
			t.Errorf("%s: %+v %v", links, got, err)
		}
	}
	for _, links := range []string{`null`, `{}`, `{"next":null}`} {
		x.reply = `{"data":[{"id":"m-1"}],"links":` + links + `}`
		if got, err := l.ListModels(context.Background(), ai.ModelsRequest{}); err != nil || got.NextPageToken != "" {
			t.Errorf("%s: %+v %v", links, got, err)
		}
	}
	x.reply = `{"error":{"code":429,"message":"upstream secret"}}`
	got, err := l.ListModels(context.Background(), ai.ModelsRequest{})
	if e := kindOf(t, err); e.Kind != "http" || e.StatusCode != 429 || !e.Retryable || e.RequestID != "req-1" || got.Models != nil ||
		got.RequestID != "req-1" || strings.Contains(err.Error(), "secret") {
		t.Errorf("%+v %+v", e, got)
	}
}

func TestListModelsErrors(t *testing.T) {
	for _, c := range listCases() {
		x := &exchange{}
		l := lister(c.name, x.config(""))
		list := func() (ai.ModelsResponse, *ai.Error) {
			t.Helper()
			got, err := l.ListModels(context.Background(), ai.ModelsRequest{})
			e := kindOf(t, err)
			if got.Models != nil || got.NextPageToken != "" || got.Provider != c.name || e.Provider != c.name {
				t.Errorf("%s: %+v %+v", c.name, got, e)
			}
			if text := err.Error(); strings.Contains(text, "secret") {
				t.Errorf("%s leaks: %s", c.name, text)
			}
			return got, e
		}
		check := func(kind string, status int) {
			t.Helper()
			got, e := list()
			if e.Kind != kind || e.StatusCode != status || e.RequestID != "req-1" || got.RequestID != "req-1" {
				t.Errorf("%s %.80q: want %s %d, got %+v %+v", c.name, x.reply, kind, status, e, got)
			}
		}
		x.replyHead = replyHeader(c.idHeader, "req-1")
		x.replyHead.Set("Retry-After", "7")
		x.reply = `{"error":{"message":"upstream secret"}}`
		for _, status := range []int{401, 403, 404, 429, 500} {
			x.status, x.calls = status, 0
			_, e := list()
			if e.Kind != "http" || e.StatusCode != status || e.RequestID != "req-1" || e.Retryable != (status == 429 || status == 500) ||
				e.RetryAfter != 7*time.Second || x.calls != 1 {
				t.Errorf("%s %d: %+v, %d calls", c.name, status, e, x.calls)
			}
		}
		x.status, x.calls = 302, 0
		x.replyHead.Set("Location", "https://elsewhere.invalid/models")
		check("http", 302)
		if x.calls != 1 {
			t.Errorf("%s followed a redirect", c.name)
		}
		x.status = 0
		for _, reply := range []string{`not json`, `{"secret":`, `[]`, `{}`, `{"data":null,"models":null}`, `{"data":{},"models":{}}`,
			c.item(`{}`), c.item(`null`), c.item(`{"id":" ","name":" "}`), c.item(`{"id":5,"name":5}`)} {
			x.reply = reply
			check("invalid_response", 0)
		}
		x.reply = strings.Repeat(" ", 16<<20) + c.full
		check("response_too_large", 0)
		x.reply = strings.Repeat(" ", 3<<20) + c.full
		if got, err := l.ListModels(context.Background(), ai.ModelsRequest{}); err != nil || len(got.Models) != 1 {
			t.Errorf("%s large response: %v", c.name, err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if got, err := l.ListModels(ctx, ai.ModelsRequest{}); !errors.Is(err, context.Canceled) || got.Models != nil {
			t.Errorf("%s: %v", c.name, err)
		}

		x = &exchange{}
		for _, key := range []string{"", "  "} {
			cfg := x.config("")
			cfg.APIKey = key
			got, err := lister(c.name, cfg).ListModels(context.Background(), ai.ModelsRequest{})
			if kindOf(t, err).Kind != "configuration" || x.calls != 0 || got.Provider != c.name {
				t.Errorf("%s: %v, %d calls", c.name, err, x.calls)
			}
		}
		_, err := lister(c.name, x.config("ftp://fake.invalid")).ListModels(context.Background(), ai.ModelsRequest{})
		if kindOf(t, err).Kind != "configuration" || x.calls != 0 {
			t.Errorf("%s base URL: %v", c.name, err)
		}
	}
}

// DeepSeek and TypeSafe name the request ID header their own way, on every call.
func TestOwnRequestIDHeaders(t *testing.T) {
	ctx := context.Background()
	for _, c := range []struct {
		provider, header, reply string
		call                    func(ai.Config) (string, error)
	}{
		{"deepseek", "x-ds-request-id", `{"data":[]}`, func(cfg ai.Config) (string, error) {
			got, err := deepseek.New(cfg).ListModels(ctx, ai.ModelsRequest{})
			return got.RequestID, err
		}},
		{"deepseek", "x-ds-request-id", `{"id":"resp_1","status":"completed","output":[{"content":[{"type":"output_text","text":"ok"}]}]}`,
			func(cfg ai.Config) (string, error) {
				got, err := deepseek.New(cfg).Generate(ctx, ai.Request{Model: "m", Prompt: "hi"})
				return got.RequestID, err
			}},
		{"typesafe", "x-typesafe-request-id", `{"models":[]}`, func(cfg ai.Config) (string, error) {
			got, err := typesafe.New(cfg).ListModels(ctx, ai.ModelsRequest{})
			return got.RequestID, err
		}},
		{"typesafe", "x-typesafe-request-id", `{"answers":{"urgent":{"type":"noul","noul":0.9}}}`, func(cfg ai.Config) (string, error) {
			got, err := typesafe.New(cfg).Decide(ctx, ai.DecisionRequest{Model: "m", Input: "text", Questions: questions[:1]})
			return got.RequestID, err
		}},
	} {
		for _, status := range []int{200, 401} {
			head := replyHeader(c.header, "own-1")
			head.Set("x-request-id", "other-1")
			x := &exchange{status: status, reply: c.reply, replyHead: head}
			for _, want := range []string{"own-1", "other-1"} {
				id, err := c.call(x.config(""))
				if status != 200 {
					e := kindOf(t, err)
					if e.RequestID != id {
						t.Errorf("%s: error has %q, response %q", c.provider, e.RequestID, id)
					}
				} else if err != nil {
					t.Fatalf("%s: %v", c.provider, err)
				}
				if id != want {
					t.Errorf("%s %d: request ID %q, want %q", c.provider, status, id, want)
				}
				head.Del(c.header)
			}
		}
	}
}

func TestOpenRouterAliasesFollowVendorRules(t *testing.T) {
	x := &exchange{}
	c := openrouter.New(x.config(""))
	blocked := []ai.ProviderTool{{Type: ai.ProviderWebSearch, BlockedDomains: []string{"a.example"}}}
	for _, model := range []string{"openai/m", "~openai/m-latest"} {
		if _, err := c.Generate(context.Background(), ai.Request{Model: model, Prompt: "q", ProviderTools: blocked}); kindOf(t, err).Kind != "unsupported" || x.calls != 0 {
			t.Errorf("%s: %v", model, err)
		}
	}
	x.reply = `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}]}`
	for model, marked := range map[string]bool{"anthropic/m": true, "~anthropic/m-latest": true, "~qwen/m-latest": true, "~openai/m-latest": false, "anthropic-x/m": false} {
		if _, err := c.Generate(context.Background(), ai.Request{Model: model, StableInstructions: "S", Prompt: "q"}); err != nil || strings.Contains(x.body, "cache_control") != marked {
			t.Errorf("%s: %v %s", model, err, x.body)
		}
	}
	x.reply = embedReply("openrouter", `[1]`, `[1]`)
	r := embedRequest()
	r.Model, r.Purpose = "~perplexity/m-latest", ai.EmbedQuery
	if _, err := c.Embed(context.Background(), r); err != nil || !strings.Contains(x.body, `"input_type":"query"`) {
		t.Errorf("%v %s", err, x.body)
	}
}

func TestListModelsOpenRouterErrorCode(t *testing.T) {
	for reply, want := range map[string]string{
		`{"error":{"code":400,"message":"secret","metadata":{"error_type":"payment_required"}}}`: ai.CodeQuota,
		`{"error":{"code":400,"message":"secret","type":"insufficient_quota"}}`:                  ai.CodeQuota,
		`{"error":{"code":400,"message":"secret"}}`:                                              ai.CodeInvalidRequest,
	} {
		x := &exchange{reply: reply}
		got, err := openrouter.New(x.config("")).ListModels(context.Background(), ai.ModelsRequest{})
		if e := kindOf(t, err); e.Code != want || e.StatusCode != 400 || got.Models != nil || strings.Contains(err.Error(), "secret") {
			t.Errorf("%s: %+v", reply, e)
		}
	}
	x := &exchange{reply: `{"data":[{"id":"m"}],"links":{"next":"/m?offset=400"}}`}
	if _, err := openrouter.New(x.config("")).ListModels(context.Background(), ai.ModelsRequest{PageToken: "500"}); kindOf(t, err).Kind != "invalid_response" {
		t.Errorf("an offset that goes back: %v", err)
	}
}
