package anthropic

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

type rt struct {
	calls  int
	req    *http.Request
	body   map[string]any
	raw    []byte
	status int
	resp   string
	header http.Header
}

func (f *rt) RoundTrip(req *http.Request) (*http.Response, error) {
	f.calls++
	f.req = req
	f.raw, _ = io.ReadAll(req.Body)
	f.body = nil
	_ = json.Unmarshal(f.raw, &f.body)
	st := f.status
	if st == 0 {
		st = 200
	}
	h := f.header
	if h == nil {
		h = http.Header{}
	}
	return &http.Response{StatusCode: st, Header: h, Body: io.NopCloser(strings.NewReader(f.resp)), Request: req}, nil
}

func newClient(f *rt) *Client {
	return New(ai.Config{APIKey: "test", HTTPClient: &http.Client{Transport: f}})
}

const okResp = `{"id":"msg_1","model":"claude-x","stop_reason":"end_turn","content":[{"type":"text","text":"hi"}],"usage":{"input_tokens":3,"output_tokens":2}}`

func gen(t *testing.T, f *rt, r ai.Request) (ai.Response, error) {
	t.Helper()
	if f.resp == "" {
		f.resp = okResp
	}
	if r.Model == "" {
		r.Model = "claude-x"
	}
	return newClient(f).Generate(t.Context(), r)
}

func kind(err error) string {
	var e *ai.Error
	if errors.As(err, &e) {
		return e.Kind
	}
	return ""
}

func js(v any) string { b, _ := json.Marshal(v); return string(b) }

func TestBasicRequest(t *testing.T) {
	f := &rt{header: http.Header{"Request-Id": {"req_9"}}}
	resp, err := gen(t, f, ai.Request{Prompt: "hello", Instructions: "be nice"})
	if err != nil {
		t.Fatal(err)
	}
	if f.req.URL.String() != "https://api.anthropic.com/v1/messages" {
		t.Fatal(f.req.URL)
	}
	if f.req.Header.Get("x-api-key") != "test" || f.req.Header.Get("anthropic-version") != "2026-10-21" {
		t.Fatal(f.req.Header)
	}
	if resp.RequestID != "req_9" || resp.Provider != "anthropic" || resp.Text != "hi" || resp.Status != ai.Complete || resp.Model != "claude-x" {
		t.Fatalf("%+v", resp)
	}
	if js(f.body["messages"]) != `[{"content":"hello","role":"user"}]` || f.body["system"] != "be nice" {
		t.Fatal(string(f.raw))
	}
	if f.body["max_tokens"] != float64(32000) {
		t.Fatal(f.body["max_tokens"])
	}
	if _, ok := f.body["output_config"]; ok {
		t.Fatal("unexpected output_config")
	}
}

func TestRequestIDFallbackAndMaxTokens(t *testing.T) {
	f := &rt{}
	n := 100
	resp, err := gen(t, f, ai.Request{Prompt: "x", MaxOutputTokens: &n})
	if err != nil || resp.RequestID != "msg_1" || f.body["max_tokens"] != float64(100) {
		t.Fatal(err, resp.RequestID, f.body["max_tokens"])
	}
}

const toolResp = `{"id":"m","model":"claude-x","stop_reason":"tool_use","content":[
{"type":"thinking","thinking":"hmm","signature":"SIG=="},
{"type":"text","text":"let me check"},
{"type":"tool_use","id":"tu1","name":"a","input":{"x":1}},
{"type":"tool_use","id":"tu2","name":"b","input":{}}],
"usage":{"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":4,"cache_creation_input_tokens":2}}`

func TestToolResponseAndReplay(t *testing.T) {
	f := &rt{resp: toolResp}
	resp, err := gen(t, f, ai.Request{Prompt: "go"})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.ToolCalls) != 2 || resp.ToolCalls[0].ID != "tu1" || resp.ToolCalls[1].Name != "b" || resp.Text != "let me check" || resp.FinishReason != "tool_use" {
		t.Fatalf("%+v", resp)
	}
	if strings.Contains(js(resp), "hmm") && !strings.Contains(string(resp.Message.State), "hmm") {
		t.Fatal("thinking leaked")
	}
	if resp.Message.State == nil {
		t.Fatal("no state")
	}
	u := resp.Usage
	if *u.InputTokens != 16 || *u.CachedInputTokens != 4 || *u.OutputTokens != 5 || u.TotalTokens != nil || u.ReasoningTokens != nil {
		t.Fatalf("%+v", u)
	}

	history := func(m ai.Message) []ai.Message {
		return []ai.Message{
			{Role: ai.RoleUser, Text: "go"}, m,
			{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "tu1", Content: "r1"}},
			{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "tu2", Content: "boom", IsError: true}},
			{Role: ai.RoleUser, Text: "thanks"},
		}
	}
	f2 := &rt{}
	if _, err := gen(t, f2, ai.Request{Messages: history(resp.Message)}); err != nil {
		t.Fatal(err)
	}
	msgs := f2.body["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatal(string(f2.raw))
	}
	asst := js(msgs[1])
	if !strings.Contains(asst, `"signature":"SIG=="`) || !strings.Contains(asst, `"type":"thinking"`) {
		t.Fatal(asst)
	}
	if want := `[{"type":"thinking","thinking":"hmm","signature":"SIG=="}`; !strings.Contains(string(f2.raw), want) {
		t.Fatal("blocks not byte-identical: " + string(f2.raw))
	}
	user := js(msgs[2])
	want := `{"content":[{"content":"r1","tool_use_id":"tu1","type":"tool_result"},{"content":"boom","is_error":true,"tool_use_id":"tu2","type":"tool_result"},{"text":"thanks","type":"text"}],"role":"user"}`
	if user != want {
		t.Fatal(user)
	}

	// Edited text: rebuilt without thinking.
	edited := resp.Message
	edited.Text = "changed"
	f3 := &rt{}
	if _, err := gen(t, f3, ai.Request{Messages: history(edited)}); err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(f3.raw, []byte("thinking")) || bytes.Contains(f3.raw, []byte("SIG")) {
		t.Fatal(string(f3.raw))
	}
	a := js(f3.body["messages"].([]any)[1])
	if a != `{"content":[{"text":"changed","type":"text"},{"id":"tu1","input":{"x":1},"name":"a","type":"tool_use"},{"id":"tu2","input":{},"name":"b","type":"tool_use"}],"role":"assistant"}` {
		t.Fatal(a)
	}
}

func TestToolResultsWithoutFollowingUser(t *testing.T) {
	f := &rt{}
	_, err := gen(t, f, ai.Request{Messages: []ai.Message{
		{Role: ai.RoleUser, Text: "go"},
		{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "a"}}},
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "ok"}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	msgs := f.body["messages"].([]any)
	if len(msgs) != 3 || js(msgs[2]) != `{"content":[{"content":"ok","tool_use_id":"c1","type":"tool_result"}],"role":"user"}` {
		t.Fatal(string(f.raw))
	}
	if !strings.Contains(js(msgs[1]), `"input":{}`) {
		t.Fatal(js(msgs[1]))
	}
}

func TestTools(t *testing.T) {
	f := &rt{}
	_, err := gen(t, f, ai.Request{Prompt: "x", Tools: []ai.Tool{
		{Name: "a", Description: "desc", Parameters: json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}`), Strict: true},
		{Name: "b"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	tools := f.body["tools"].([]any)
	a, b := tools[0].(map[string]any), tools[1].(map[string]any)
	if a["strict"] != true || a["description"] != "desc" || a["input_schema"].(map[string]any)["additionalProperties"] != false {
		t.Fatal(js(a))
	}
	if _, ok := b["strict"]; ok {
		t.Fatal(js(b))
	}
	if _, ok := b["description"]; ok {
		t.Fatal(js(b))
	}
	if js(b["input_schema"]) != `{"properties":{},"type":"object"}` {
		t.Fatal(js(b))
	}
}

func TestToolChoice(t *testing.T) {
	tools := []ai.Tool{{Name: "a"}}
	cases := []struct {
		tc   ai.ToolChoice
		want string
	}{
		{ai.ToolChoice{Mode: ai.ToolAuto}, `{"type":"auto"}`},
		{ai.ToolChoice{Mode: ai.ToolNone}, `{"type":"none"}`},
		{ai.ToolChoice{Mode: ai.ToolRequired}, `{"type":"any"}`},
		{ai.ToolChoice{Mode: ai.ToolForce, Name: "a"}, `{"name":"a","type":"tool"}`},
	}
	for _, c := range cases {
		f := &rt{}
		if _, err := gen(t, f, ai.Request{Prompt: "x", Tools: tools, ToolChoice: c.tc}); err != nil {
			t.Fatal(err)
		}
		if js(f.body["tool_choice"]) != c.want {
			t.Fatal(c.want, js(f.body["tool_choice"]))
		}
	}
	f := &rt{}
	if _, err := gen(t, f, ai.Request{Prompt: "x", Tools: tools}); err != nil || f.calls != 1 {
		t.Fatalf("default tool choice request failed: %v, calls %d", err, f.calls)
	}
	if _, ok := f.body["tool_choice"]; ok {
		t.Fatal("tool_choice should be omitted")
	}
	budget := 2048
	for _, tc := range []ai.ToolChoice{{Mode: ai.ToolRequired}, {Mode: ai.ToolForce, Name: "a"}} {
		f := &rt{}
		if _, err := gen(t, f, ai.Request{Prompt: "x", Tools: tools, ToolChoice: tc, Reasoning: &ai.Reasoning{BudgetTokens: &budget}}); kind(err) != "unsupported" || f.calls != 0 {
			t.Fatalf("budget with %v: %v, calls %d", tc, err, f.calls)
		}
	}
	f = &rt{}
	if _, err := gen(t, f, ai.Request{Prompt: "x", Tools: tools, ToolChoice: ai.ToolChoice{Mode: ai.ToolAuto}, Reasoning: &ai.Reasoning{BudgetTokens: &budget}}); err != nil {
		t.Fatalf("budget with auto: %v", err)
	}
}

func TestReasoning(t *testing.T) {
	f := &rt{}
	gen(t, f, ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortNone}})
	if js(f.body["thinking"]) != `{"type":"disabled"}` {
		t.Fatal(js(f.body["thinking"]))
	}
	f = &rt{}
	gen(t, f, ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortHigh}})
	if js(f.body["output_config"]) != `{"effort":"high"}` {
		t.Fatal(js(f.body["output_config"]))
	}
	if _, ok := f.body["thinking"]; ok {
		t.Fatal("thinking should be omitted")
	}
	f = &rt{}
	_, err := gen(t, f, ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortMinimal}})
	if kind(err) != "unsupported" || f.calls != 0 {
		t.Fatal(err, f.calls)
	}
	budget := func(n int, max *int) (*rt, error) {
		f := &rt{}
		_, err := gen(t, f, ai.Request{Prompt: "x", MaxOutputTokens: max, Reasoning: &ai.Reasoning{BudgetTokens: &n}})
		return f, err
	}
	f, err = budget(2048, nil)
	if err != nil || js(f.body["thinking"]) != `{"budget_tokens":2048,"type":"enabled"}` {
		t.Fatal(err, js(f.body["thinking"]))
	}
	for _, c := range []struct {
		n   int
		max int
	}{{1023, 32000}, {0, 32000}, {2048, 2048}, {4000, 3000}} {
		m := c.max
		f, err = budget(c.n, &m)
		if kind(err) != "invalid_options" || f.calls != 0 {
			t.Fatal(c, err, f.calls)
		}
	}
}

func TestTemperatureUnsupported(t *testing.T) {
	f := &rt{}
	temp := 0.5
	_, err := gen(t, f, ai.Request{Prompt: "x", Temperature: &temp})
	if kind(err) != "unsupported" || f.calls != 0 {
		t.Fatal(err, f.calls)
	}
}

func TestSchema(t *testing.T) {
	f := &rt{resp: `{"stop_reason":"end_turn","content":[{"type":"text","text":"{\"a\":1}"}]}`}
	_, err := gen(t, f, ai.Request{Prompt: "x", Schema: json.RawMessage(`{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}`)})
	if err != nil {
		t.Fatal(err)
	}
	of := f.body["output_config"].(map[string]any)["format"].(map[string]any)
	if of["type"] != "json_schema" || of["schema"].(map[string]any)["additionalProperties"] != false {
		t.Fatal(js(of))
	}
	f = &rt{resp: `{"stop_reason":"end_turn","content":[{"type":"text","text":"nope"}]}`}
	_, err = gen(t, f, ai.Request{Prompt: "x", Schema: json.RawMessage(`{"type":"object","properties":{"a":{"type":"integer"}}}`)})
	if kind(err) != "invalid_json" {
		t.Fatal(err)
	}
	f = &rt{}
	_, err = gen(t, f, ai.Request{Prompt: "x", Schema: json.RawMessage(`[1]`)})
	if kind(err) != "invalid_schema" || f.calls != 0 {
		t.Fatal(err)
	}
}

func TestStopReasons(t *testing.T) {
	f := &rt{resp: `{"stop_reason":"max_tokens","content":[{"type":"text","text":"par"}]}`}
	resp, err := gen(t, f, ai.Request{Prompt: "x"})
	if err != nil || resp.Status != ai.Incomplete || resp.IncompleteReason != ai.IncompleteMaxOutputTokens || resp.Text != "par" || resp.FinishReason != "max_tokens" || resp.Message.Text != "par" || resp.Message.State != nil {
		t.Fatalf("%v %+v", err, resp)
	}
	f = &rt{resp: `{"stop_reason":"pause_turn","content":[]}`}
	resp, err = gen(t, f, ai.Request{Prompt: "x"})
	if err != nil || resp.Status != ai.Incomplete || resp.IncompleteReason != ai.IncompletePaused || resp.Message.Role != "" {
		t.Fatalf("%v %+v", err, resp)
	}
	f = &rt{resp: `{"stop_reason":"refusal","content":[{"type":"text","text":"no"}]}`}
	resp, err = gen(t, f, ai.Request{Prompt: "x"})
	if err != nil || resp.Status != ai.Refusal || resp.Text != "" || resp.FinishReason != "refusal" || resp.Message.Role != "" {
		t.Fatalf("%v %+v", err, resp)
	}
	for _, body := range []string{`{`, `{"stop_reason":"end_turn","content":[]}`, `{"stop_reason":"tool_use","content":[{"type":"tool_use","id":"","name":"a","input":{}}]}`, `{"stop_reason":"tool_use","content":[{"type":"tool_use","id":"i","name":"a","input":[1]}]}`} {
		f = &rt{resp: body}
		_, err = gen(t, f, ai.Request{Prompt: "x"})
		if kind(err) != "invalid_response" {
			t.Fatal(body, err)
		}
	}
}

func TestHTTPErrorSafe(t *testing.T) {
	f := &rt{status: 429, resp: "secret upstream body"}
	_, err := gen(t, f, ai.Request{Prompt: "x"})
	if kind(err) != "http" || strings.Contains(err.Error(), "secret") {
		t.Fatal(err)
	}
}

func TestReplayKeepsThinkingWithHTMLCharacters(t *testing.T) {
	f := &rt{resp: `{"stop_reason":"tool_use","content":[{"type":"thinking","thinking":"","signature":"SIG"},{"type":"tool_use","id":"t1","name":"q","input":{"s":"a & b <c>"}}]}`}
	tools := []ai.Tool{{Name: "q"}}
	resp, err := gen(t, f, ai.Request{Prompt: "x", Tools: tools})
	if err != nil {
		t.Fatal(err)
	}
	req := ai.Request{Tools: tools, Messages: []ai.Message{{Role: ai.RoleUser, Text: "x"}, resp.Message, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "t1", Content: "ok"}}}}
	f.resp = okResp
	if _, err := gen(t, f, req); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(f.raw), `"signature":"SIG"`) {
		t.Fatalf("thinking block lost: %s", f.raw)
	}
}
