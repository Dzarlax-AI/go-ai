package deepseek

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

type fake struct {
	status int
	resp   string
	req    *http.Request
	raw    string
	calls  int
}

func (f *fake) RoundTrip(r *http.Request) (*http.Response, error) {
	f.calls++
	f.req = r
	b, _ := io.ReadAll(r.Body)
	f.raw = string(b)
	return &http.Response{StatusCode: max(f.status, 200), Header: make(http.Header), Body: io.NopCloser(strings.NewReader(f.resp))}, nil
}

func ask(f *fake, opts Options, r ai.Request) (ai.Response, error) {
	if r.Model == "" {
		r.Model = "deepseek-flash"
	}
	return NewWithOptions(ai.Config{APIKey: "test", HTTPClient: &http.Client{Transport: f}}, opts).Generate(context.Background(), r)
}

func failure(t *testing.T, err error) *ai.Error {
	t.Helper()
	var e *ai.Error
	if !errors.As(err, &e) || e.Provider != "deepseek" {
		t.Fatalf("%v", err)
	}
	return e
}

// DeepSeek sends empty lines while a request waits.
const ok = "\n\n" + `{"id":"r1","status":"completed","model":"deepseek-flash","error":null,"output":[{"type":"message","content":[{"type":"output_text","text":"{}","annotations":[]}]}],
 "usage":{"input_tokens":3475,"input_tokens_details":{"cached_tokens":512},"output_tokens":54,"output_tokens_details":{"reasoning_tokens":4},"total_tokens":3529}}`

func TestRequest(t *testing.T) {
	f, temperature := &fake{resp: ok}, 0.5
	out, err := ask(f, Options{}, ai.Request{Prompt: "hi", Instructions: "sys", Reasoning: &ai.Reasoning{Effort: ai.EffortNone}, Temperature: &temperature,
		Schema: json.RawMessage(`{"type":"object","properties":{"a":{"type":"integer","minimum":1}}}`), Tools: []ai.Tool{{Name: "t"}}, ToolChoice: ai.ToolChoice{Mode: ai.ToolForce, Name: "t"}})
	if err != nil {
		t.Fatal(err)
	}
	if f.req.URL.String() != "https://api.deepseek.com/responses" || f.req.Header.Get("Authorization") != "Bearer test" {
		t.Fatal(f.req.URL, f.req.Header)
	}
	want := `{"input":"hi","instructions":"sys","model":"deepseek-flash","reasoning":{"effort":"none"},"store":false,"temperature":0.5,"text":{"format":{"name":"response","schema":{"additionalProperties":false,"properties":{"a":{"minimum":1,"type":["integer","null"]}},"required":["a"],"type":"object"},"type":"json_schema"}},"tool_choice":{"name":"t","type":"function"},"tools":[{"name":"t","parameters":{"properties":{},"type":"object"},"type":"function"}]}`
	if f.raw != want {
		t.Fatalf("got  %s\nwant %s", f.raw, want)
	}
	if u := out.Usage; out.Text != "{}" || out.RequestID != "r1" || *u.InputTokens != 3475 || *u.CachedInputTokens != 512 || *u.OutputTokens != 54 || *u.ReasoningTokens != 4 {
		t.Fatalf("%+v", out)
	}
}

func TestOptions(t *testing.T) {
	f := &fake{resp: ok}
	if _, err := ask(f, Options{SafetyCheck: true, UserID: "u-1"}, ai.Request{Prompt: "hi"}); err != nil {
		t.Fatal(err)
	}
	if want := `{"input":"hi","model":"deepseek-flash","safety_check":{"level":"high"},"store":false,"user":"u-1"}`; f.raw != want {
		t.Fatal(f.raw)
	}
	// One client's options do not reach another.
	if _, err := ask(f, Options{}, ai.Request{Prompt: "hi"}); err != nil || strings.Contains(f.raw, "u-1") {
		t.Fatal(err, f.raw)
	}
	for _, id := range []string{strings.Repeat("x", 513), "\xff"} {
		f := &fake{resp: ok}
		if _, err := ask(f, Options{UserID: id}, ai.Request{Prompt: "hi"}); failure(t, err).Kind != "invalid_request" || f.calls != 0 {
			t.Fatal(err)
		}
	}
}

// TestIgnoredByDeepSeek: what the API would drop or replace without an error is rejected before the request.
func TestIgnoredByDeepSeek(t *testing.T) {
	const pro = "deepseek-v4-pro"
	temperature, budget := 0.5, 2000
	none := &ai.Reasoning{Effort: ai.EffortNone}
	search, fetch := []ai.ProviderTool{{Type: ai.ProviderWebSearch}}, []ai.ProviderTool{{Type: ai.ProviderWebFetch}}
	tools := []ai.Tool{{Name: "t"}}
	image := []ai.Image{{MIME: "image/png", Data: []byte("x")}}
	user := []ai.Message{{Role: ai.RoleUser, Images: image}}
	result := []ai.Message{{Role: ai.RoleUser, Text: "x"}, {Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c", Name: "t"}}}, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c", Images: image}}}
	safe := Options{SafetyCheck: true}
	for name, c := range map[string]struct {
		opts Options
		r    ai.Request
		sent bool
	}{
		"budget":                       {r: ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{BudgetTokens: &budget}}},
		"minimal":                      {r: ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortMinimal}}},
		"medium":                       {r: ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortMedium}}},
		"xhigh":                        {r: ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortXHigh}}},
		"max":                          {r: ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortMax}}, sent: true},
		"strict tool":                  {r: ai.Request{Prompt: "x", Tools: []ai.Tool{{Name: "t", Strict: true}}}},
		"temperature with thinking":    {r: ai.Request{Prompt: "x", Temperature: &temperature}},
		"temperature with search":      {r: ai.Request{Prompt: "x", Temperature: &temperature, Reasoning: none, ProviderTools: search}},
		"temperature with safety":      {opts: safe, r: ai.Request{Prompt: "x", Temperature: &temperature, Reasoning: none}},
		"temperature":                  {r: ai.Request{Prompt: "x", Temperature: &temperature, Reasoning: none}, sent: true},
		"temperature with search, pro": {r: ai.Request{Model: pro, Prompt: "x", Temperature: &temperature, Reasoning: none, ProviderTools: search}, sent: true},
		"required with search":         {r: ai.Request{Prompt: "x", Tools: tools, ProviderTools: search, ToolChoice: ai.ToolChoice{Mode: ai.ToolRequired}}},
		"required with safety":         {opts: safe, r: ai.Request{Prompt: "x", Tools: tools, ToolChoice: ai.ToolChoice{Mode: ai.ToolRequired}}},
		"named tool with safety":       {opts: safe, r: ai.Request{Prompt: "x", Tools: tools, ToolChoice: ai.ToolChoice{Mode: ai.ToolForce, Name: "t"}}},
		"required":                     {r: ai.Request{Prompt: "x", Reasoning: none, Tools: tools, ToolChoice: ai.ToolChoice{Mode: ai.ToolRequired}}, sent: true},
		"required with search, pro":    {r: ai.Request{Model: pro, Prompt: "x", Reasoning: none, Tools: tools, ProviderTools: search, ToolChoice: ai.ToolChoice{Mode: ai.ToolRequired}}, sent: true},
		"image, pro":                   {r: ai.Request{Model: pro, Messages: user}},
		"image in a tool result, pro":  {r: ai.Request{Model: pro, Messages: result, Tools: tools}},
		"image":                        {r: ai.Request{Messages: user}, sent: true},
		"safety, pro":                  {opts: safe, r: ai.Request{Model: pro, Prompt: "x"}},
		"fetch, pro":                   {r: ai.Request{Model: pro, Prompt: "x", ProviderTools: fetch}},
	} {
		f := &fake{resp: ok}
		_, err := ask(f, c.opts, c.r)
		if c.sent && (err != nil || f.calls != 1) || !c.sent && (failure(t, err).Kind != "unsupported" || f.calls != 0) {
			t.Errorf("%s: %v, %d calls", name, err, f.calls)
		}
	}
}

func TestWebToolNames(t *testing.T) {
	for model, want := range map[string]string{
		"deepseek-flash":  `"tools":[{"type":"deepseek_web_search"},{"type":"deepseek_read_url"}]`,
		"deepseek-v4-pro": `"tools":[{"type":"web_search"}]`,
	} {
		tools := []ai.ProviderTool{{Type: ai.ProviderWebSearch}}
		if model == "deepseek-flash" {
			tools = append(tools, ai.ProviderTool{Type: ai.ProviderWebFetch})
		}
		f := &fake{resp: ok}
		if _, err := ask(f, Options{}, ai.Request{Model: model, Prompt: "x", ProviderTools: tools}); err != nil || !strings.Contains(f.raw, want) {
			t.Errorf("%s: %v %s", model, err, f.raw)
		}
	}
}

// TestReplay: the API requires its readable reasoning back in tool loops, and pages it read are restored from their signature.
func TestReplay(t *testing.T) {
	const reasoning = `{"type":"reasoning","id":"rs","summary":[],"content":[{"type":"reasoning_text","text":"hidden thought"}]}`
	const page = `{"type":"web_search_call","id":"w","status":"completed","kind":"read_link","action":{"type":"open_page","url":"https://a.example"},"signature":"sig"}`
	f := &fake{resp: `{"status":"completed","output":[` + reasoning + `,` + page + `,{"type":"function_call","call_id":"c1","name":"t","arguments":"{\"a\":1}"}]}`}
	tools := []ai.Tool{{Name: "t"}}
	first, err := ask(f, Options{}, ai.Request{Prompt: "go", Tools: tools})
	if err != nil || len(first.ToolCalls) != 1 || strings.Contains(first.Text+first.Message.Text, "hidden") {
		t.Fatal(err, first)
	}
	history := []ai.Message{{Role: ai.RoleUser, Text: "go"}, first.Message, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "done"}}}
	f.resp = ok
	if _, err = ask(f, Options{}, ai.Request{Tools: tools, Messages: history}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(f.raw, reasoning) || !strings.Contains(f.raw, page) {
		t.Fatal(f.raw)
	}
	// An edited turn no longer matches its reasoning.
	history[1].Text = "edited"
	if _, err = ask(f, Options{}, ai.Request{Tools: tools, Messages: history}); err != nil || strings.Contains(f.raw, "hidden") {
		t.Fatal(err, f.raw)
	}
}

// TestReplayAfterLimit: a cut-off turn needs its reasoning back too, but not its unfinished call.
func TestReplayAfterLimit(t *testing.T) {
	const reasoning = `{"type":"reasoning","content":[{"type":"reasoning_text","text":"hidden thought"}]}`
	f := &fake{resp: `{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[` + reasoning + `,{"type":"message","content":[{"type":"output_text","text":"Hal"}]},{"type":"function_call","call_id":"c1","name":"t","arguments":"{}"}]}`}
	first, err := ask(f, Options{}, ai.Request{Prompt: "go", Tools: []ai.Tool{{Name: "t"}}})
	if err != nil || first.Status != ai.Incomplete || first.Message.Text != "Hal" || len(first.ToolCalls)+len(first.Message.ToolCalls) != 0 {
		t.Fatal(err, first)
	}
	f.resp = ok
	_, err = ask(f, Options{}, ai.Request{Tools: []ai.Tool{{Name: "t"}}, Messages: []ai.Message{{Role: ai.RoleUser, Text: "go"}, first.Message, {Role: ai.RoleUser, Text: "go on"}}})
	if err != nil || !strings.Contains(f.raw, reasoning) || strings.Contains(f.raw, "function_call") {
		t.Fatal(err, f.raw)
	}
}

func TestReview(t *testing.T) {
	// What is left of a filtered answer is not replayed, and a turn cut off before any text leaves nothing to append.
	const thought = `{"type":"reasoning","content":[{"type":"reasoning_text","text":"hidden thought"}]}`
	for reply, text := range map[string]string{
		`{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[` + thought + `,{"type":"message","content":[{"type":"output_text","text":"Hal"}]}]}`: "Hal",
		`{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[` + thought + `]}`:                                                                 "",
	} {
		out, err := ask(&fake{resp: reply}, Options{}, ai.Request{Prompt: "x"})
		if err != nil || out.Status != ai.Incomplete || out.Message.Text != text || out.Message.State != nil || (out.Message.Role != "") != (text != "") {
			t.Fatal(err, out)
		}
	}
	f := &fake{status: 400, resp: `{"error":{"message":"Content Exists Risk","type":"invalid_request_error","code":"invalid_request_error"}}`}
	if _, err := ask(f, Options{SafetyCheck: true}, ai.Request{Prompt: "x"}); failure(t, err).Code != ai.CodeContentPolicy {
		t.Fatal(err)
	}
	f = &fake{resp: `{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[]}`}
	if out, err := ask(f, Options{}, ai.Request{Prompt: "x"}); err != nil || out.Status != ai.Incomplete || out.IncompleteReason != ai.IncompleteContentFilter {
		t.Fatal(err, out)
	}
	f = &fake{resp: `{"status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[{"type":"message","content":[{"type":"refusal","refusal":"The following images were blocked"}]}]}`}
	if out, err := ask(f, Options{}, ai.Request{Prompt: "x"}); err != nil || out.Status != ai.Refusal || strings.Contains(out.Text, "blocked") {
		t.Fatal(err, out)
	}
	f = &fake{status: 402, resp: `{"error":{"message":"Insufficient Balance"}}`}
	if _, err := ask(f, Options{}, ai.Request{Prompt: "x"}); failure(t, err).Code != ai.CodeQuota || failure(t, err).Retryable {
		t.Fatal(err)
	}
}
