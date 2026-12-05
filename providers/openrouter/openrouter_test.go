package openrouter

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

type fakeRT func(*http.Request) (*http.Response, error)

func (f fakeRT) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

type rec struct {
	path, auth string
	body       map[string]any
	raw        string
	calls      int
}

func run(t *testing.T, req ai.Request, status int, resp string) (ai.Response, error, *rec) {
	t.Helper()
	rc := &rec{}
	hc := &http.Client{Transport: fakeRT(func(r *http.Request) (*http.Response, error) {
		rc.calls++
		rc.path = r.URL.Path
		rc.auth = r.Header.Get("Authorization")
		b, _ := io.ReadAll(r.Body)
		rc.raw = string(b)
		_ = json.Unmarshal(b, &rc.body)
		h := make(http.Header)
		h.Set("x-request-id", "req-1")
		return &http.Response{StatusCode: status, Header: h, Body: io.NopCloser(strings.NewReader(resp))}, nil
	})}
	out, err := New(ai.Config{APIKey: "test", BaseURL: "https://fake.invalid/api/v1", HTTPClient: hc}).Generate(context.Background(), req)
	return out, err, rc
}

const okResp = `{"id":"gen-1","model":"vendor/m","choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}]}`

func TestPromptPathAuth(t *testing.T) {
	temp, max := 0.5, 100
	out, err, rc := run(t, ai.Request{Model: "openai/gpt-x", Prompt: "hello", Temperature: &temp, MaxOutputTokens: &max}, 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	if rc.path != "/api/v1/chat/completions" || rc.auth != "Bearer test" {
		t.Fatalf("%s %s", rc.path, rc.auth)
	}
	msgs := rc.body["messages"].([]any)
	if len(msgs) != 1 || msgs[0].(map[string]any)["role"] != "user" || msgs[0].(map[string]any)["content"] != "hello" {
		t.Fatalf("%v", msgs)
	}
	if rc.body["model"] != "openai/gpt-x" || rc.body["max_tokens"] != float64(100) || rc.body["temperature"] != 0.5 {
		t.Fatalf("%v", rc.body)
	}
	if out.Provider != "openrouter" || out.Text != "hi" || out.Status != ai.Complete || out.FinishReason != "stop" || out.Model != "vendor/m" || out.RequestID != "req-1" {
		t.Fatalf("%+v", out)
	}
}

func TestModelValidation(t *testing.T) {
	for _, m := range []string{"openai/gpt-x", "meta-llama/llama-x:free"} {
		if _, err, rc := run(t, ai.Request{Model: m, Prompt: "x"}, 200, okResp); err != nil || rc.calls != 1 {
			t.Fatalf("%s: %v", m, err)
		}
	}
	for _, m := range []string{"a/b/c", ""} {
		_, err, rc := run(t, ai.Request{Model: m, Prompt: "x"}, 200, okResp)
		var e *ai.Error
		if !errors.As(err, &e) || e.Kind != "configuration" || rc.calls != 0 {
			t.Fatalf("%q: %v calls=%d", m, err, rc.calls)
		}
	}
}

func TestRequestIDFallback(t *testing.T) {
	rc := &rec{}
	_ = rc
	hc := &http.Client{Transport: fakeRT(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(okResp))}, nil
	})}
	out, err := New(ai.Config{APIKey: "test", HTTPClient: hc}).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x"})
	if err != nil || out.RequestID != "gen-1" {
		t.Fatalf("%v %q", err, out.RequestID)
	}
}

func TestInstructionsFirst(t *testing.T) {
	_, err, rc := run(t, ai.Request{Model: "m", Instructions: "be nice", Messages: []ai.Message{{Role: ai.RoleUser, Text: "q"}}}, 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	msgs := rc.body["messages"].([]any)
	if len(msgs) != 2 || msgs[0].(map[string]any)["role"] != "system" || msgs[0].(map[string]any)["content"] != "be nice" || msgs[1].(map[string]any)["role"] != "user" {
		t.Fatalf("%v", msgs)
	}
}

func TestFullHistory(t *testing.T) {
	req := ai.Request{Model: "m", Messages: []ai.Message{
		{Role: ai.RoleUser, Text: "go"},
		{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "a", Arguments: json.RawMessage(`{"x":1}`)}, {ID: "c2", Name: "b"}}},
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "ok"}},
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c2", Content: "bad", IsError: true}},
	}}
	_, err, rc := run(t, req, 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	msgs := rc.body["messages"].([]any)
	if len(msgs) != 4 {
		t.Fatalf("%v", msgs)
	}
	as := msgs[1].(map[string]any)
	if v, present := as["content"]; !present || v != nil {
		t.Fatalf("content should be null: %v", as)
	}
	tc := as["tool_calls"].([]any)
	f0 := tc[0].(map[string]any)["function"].(map[string]any)
	f1 := tc[1].(map[string]any)["function"].(map[string]any)
	if tc[0].(map[string]any)["id"] != "c1" || tc[0].(map[string]any)["type"] != "function" || f0["name"] != "a" || f0["arguments"] != `{"x":1}` || f1["arguments"] != "{}" {
		t.Fatalf("%v", tc)
	}
	t1, t2 := msgs[2].(map[string]any), msgs[3].(map[string]any)
	if t1["role"] != "tool" || t1["tool_call_id"] != "c1" || t1["content"] != "ok" || t2["tool_call_id"] != "c2" || t2["content"] != `{"error":"bad"}` {
		t.Fatalf("%v %v", t1, t2)
	}
}

const toolResp = `{"id":"g","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"reasoning":"SECRET THOUGHTS","reasoning_content":"SECRET2","reasoning_details":[{"type":"reasoning.encrypted","data":"abc","index":0}],"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]}}]}`

func TestReasoningDetailsReplay(t *testing.T) {
	out, err, _ := run(t, ai.Request{Model: "m", Prompt: "x"}, 200, toolResp)
	if err != nil {
		t.Fatal(err)
	}
	if len(out.ToolCalls) != 1 || out.ToolCalls[0].ID != "c1" || out.ToolCalls[0].Name != "f" || string(out.ToolCalls[0].Arguments) != `{"a":1}` {
		t.Fatalf("%+v", out.ToolCalls)
	}
	if strings.Contains(string(out.Message.State), "SECRET") || !strings.Contains(string(out.Message.State), "reasoning_details") {
		t.Fatalf("state: %s", out.Message.State)
	}
	if strings.Contains(out.Text, "SECRET") {
		t.Fatal("reasoning exposed")
	}
	hist := []ai.Message{{Role: ai.RoleUser, Text: "x"}, out.Message, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "r"}}}
	_, err, rc := run(t, ai.Request{Model: "m", Messages: hist}, 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	a := rc.body["messages"].([]any)[1].(map[string]any)
	d, _ := json.Marshal(a["reasoning_details"])
	if string(d) != `[{"data":"abc","index":0,"type":"reasoning.encrypted"}]` || a["role"] != "assistant" || strings.Contains(rc.raw, "SECRET") {
		t.Fatalf("%s", rc.raw)
	}

	// Edited replay rebuilds without reasoning_details.
	edited := out.Message
	edited.ToolCalls = []ai.ToolCall{{ID: "c1", Name: "f", Arguments: json.RawMessage(`{"a":2}`)}}
	hist[1] = edited
	_, err, rc = run(t, ai.Request{Model: "m", Messages: hist}, 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(rc.raw, "reasoning_details") || !strings.Contains(rc.raw, `\"a\":2`) {
		t.Fatalf("%s", rc.raw)
	}
}

func TestToolsAndChoice(t *testing.T) {
	tools := []ai.Tool{{Name: "f", Description: "d", Parameters: json.RawMessage(`{"type":"object","properties":{"a":{"type":"string"}}}`), Strict: true}, {Name: "g"}}
	_, err, rc := run(t, ai.Request{Model: "m", Prompt: "x", Tools: tools}, 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := rc.body["tool_choice"]; ok {
		t.Fatal("tool_choice should be omitted")
	}
	ts := rc.body["tools"].([]any)
	f := ts[0].(map[string]any)["function"].(map[string]any)
	g := ts[1].(map[string]any)["function"].(map[string]any)
	if ts[0].(map[string]any)["type"] != "function" || f["name"] != "f" || f["description"] != "d" || f["strict"] != true || f["parameters"] == nil {
		t.Fatalf("%v", f)
	}
	if _, ok := g["strict"]; ok {
		t.Fatal("strict should be omitted")
	}
	if _, ok := g["description"]; ok {
		t.Fatal("description should be omitted")
	}
	for _, m := range []ai.ToolMode{ai.ToolAuto, ai.ToolNone, ai.ToolRequired} {
		_, err, rc := run(t, ai.Request{Model: "m", Prompt: "x", Tools: tools, ToolChoice: ai.ToolChoice{Mode: m}}, 200, okResp)
		if err != nil || rc.body["tool_choice"] != string(m) {
			t.Fatalf("%s: %v %v", m, err, rc.body["tool_choice"])
		}
	}
	_, err, rc = run(t, ai.Request{Model: "m", Prompt: "x", Tools: tools, ToolChoice: ai.ToolChoice{Mode: ai.ToolForce, Name: "f"}}, 200, okResp)
	if err != nil {
		t.Fatal(err)
	}
	tcm := rc.body["tool_choice"].(map[string]any)
	if tcm["type"] != "function" || tcm["function"].(map[string]any)["name"] != "f" {
		t.Fatalf("%v", tcm)
	}
}

func TestReasoningOptions(t *testing.T) {
	for _, e := range []ai.Effort{ai.EffortNone, ai.EffortMinimal, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh} {
		_, err, rc := run(t, ai.Request{Model: "m", Prompt: "x", Reasoning: &ai.Reasoning{Effort: e}}, 200, okResp)
		r := rc.body["reasoning"].(map[string]any)
		if err != nil || r["effort"] != string(e) || len(r) != 1 {
			t.Fatalf("%s: %v", e, r)
		}
	}
	n := 2048
	_, err, rc := run(t, ai.Request{Model: "m", Prompt: "x", Reasoning: &ai.Reasoning{BudgetTokens: &n}}, 200, okResp)
	r := rc.body["reasoning"].(map[string]any)
	if err != nil || r["max_tokens"] != float64(2048) || len(r) != 1 {
		t.Fatalf("%v", r)
	}
	if _, ok := r["exclude"]; ok {
		t.Fatal("exclude must not be set")
	}
}

func TestSchema(t *testing.T) {
	_, err, rc := run(t, ai.Request{Model: "m", Prompt: "x", Schema: json.RawMessage(`{"type":"object","properties":{"a":{"type":"string"}}}`)},
		200, `{"choices":[{"finish_reason":"stop","message":{"content":"{\"a\":\"b\"}"}}]}`)
	if err != nil {
		t.Fatal(err)
	}
	rf := rc.body["response_format"].(map[string]any)
	js := rf["json_schema"].(map[string]any)
	if rf["type"] != "json_schema" || js["name"] != "response" || js["strict"] != true || js["schema"] == nil {
		t.Fatalf("%v", rf)
	}
	_, err, _ = run(t, ai.Request{Model: "m", Prompt: "x", Schema: json.RawMessage(`{"type":"object","properties":{}}`)}, 200, okResp)
	var e *ai.Error
	if !errors.As(err, &e) || e.Kind != "invalid_json" {
		t.Fatalf("%v", err)
	}
	_, err, rc = run(t, ai.Request{Model: "m", Prompt: "x", Schema: json.RawMessage(`[1]`)}, 200, okResp)
	if !errors.As(err, &e) || e.Kind != "invalid_schema" || rc.calls != 0 {
		t.Fatalf("%v", err)
	}
}

func TestEmbeddedErrors(t *testing.T) {
	cases := map[string]struct {
		body   string
		status int
	}{
		"top":        {`{"error":{"code":429,"message":"UPSTREAM SECRET"}}`, 429},
		"topstr":     {`{"error":{"code":"503","message":"UPSTREAM SECRET"}}`, 503},
		"topbad":     {`{"error":{"code":"weird","message":"UPSTREAM SECRET"}}`, 502},
		"choice":     {`{"choices":[{"finish_reason":"stop","error":{"code":402,"message":"UPSTREAM SECRET"},"message":{"content":"x"}}]}`, 402},
		"finish":     {`{"choices":[{"finish_reason":"error","message":{"content":""}}]}`, 502},
		"outofrange": {`{"error":{"code":200,"message":"UPSTREAM SECRET"}}`, 502},
	}
	for n, c := range cases {
		_, err, _ := run(t, ai.Request{Model: "m", Prompt: "x"}, 200, c.body)
		var e *ai.Error
		if !errors.As(err, &e) || e.Kind != "http" || e.StatusCode != c.status || strings.Contains(err.Error(), "SECRET") {
			t.Fatalf("%s: %v", n, err)
		}
		if e.RequestID != "req-1" {
			t.Fatalf("%s: request id %q", n, e.RequestID)
		}
	}
	_, err, _ := run(t, ai.Request{Model: "m", Prompt: "x"}, 200, `{"id":"g"}`)
	var e *ai.Error
	if !errors.As(err, &e) || e.Kind != "invalid_response" {
		t.Fatalf("%v", err)
	}
}

func TestRefusal(t *testing.T) {
	out, err, _ := run(t, ai.Request{Model: "m", Prompt: "x"}, 200, `{"choices":[{"finish_reason":"stop","message":{"content":null,"refusal":"no"}}]}`)
	if err != nil || out.Status != ai.Refusal || out.FinishReason != "refusal" || out.Text != "" || out.Message.Role != "" {
		t.Fatalf("%v %+v", err, out)
	}
}

func TestIncomplete(t *testing.T) {
	for fr, want := range map[string]ai.IncompleteReason{"length": ai.IncompleteMaxOutputTokens, "content_filter": ai.IncompleteContentFilter, "weird": ai.IncompleteOther} {
		out, err, _ := run(t, ai.Request{Model: "m", Prompt: "x"}, 200, `{"choices":[{"finish_reason":"`+fr+`","message":{"content":"par"}}]}`)
		if err != nil || out.Status != ai.Incomplete || out.IncompleteReason != want || out.FinishReason != fr || out.Text != "par" || out.Message.Text != "par" || out.Message.Role != ai.RoleAssistant || out.ToolCalls != nil {
			t.Fatalf("%s: %v %+v", fr, err, out)
		}
	}
	out, _, _ := run(t, ai.Request{Model: "m", Prompt: "x"}, 200, `{"choices":[{"finish_reason":"length","message":{"content":null}}]}`)
	if out.Status != ai.Incomplete || out.Message.Role != "" {
		t.Fatalf("%+v", out)
	}
}

func TestMalformedToolCall(t *testing.T) {
	_, err, _ := run(t, ai.Request{Model: "m", Prompt: "x"}, 200, `{"choices":[{"finish_reason":"tool_calls","message":{"content":null,"tool_calls":[{"id":"","function":{"name":"f","arguments":"{}"}}]}}]}`)
	var e *ai.Error
	if !errors.As(err, &e) || e.Kind != "invalid_response" {
		t.Fatalf("%v", err)
	}
}

func TestUsage(t *testing.T) {
	out, err, _ := run(t, ai.Request{Model: "m", Prompt: "x"}, 200, `{"choices":[{"finish_reason":"stop","message":{"content":"a"}}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14,"prompt_tokens_details":{"cached_tokens":3},"completion_tokens_details":{"reasoning_tokens":2}}}`)
	u := out.Usage
	if err != nil || *u.InputTokens != 10 || *u.OutputTokens != 4 || *u.TotalTokens != 14 || *u.CachedInputTokens != 3 || *u.ReasoningTokens != 2 {
		t.Fatalf("%v %+v", err, u)
	}
	out, _, _ = run(t, ai.Request{Model: "m", Prompt: "x"}, 200, `{"choices":[{"finish_reason":"stop","message":{"content":"a"}}],"usage":{"prompt_tokens":10,"completion_tokens":4}}`)
	u = out.Usage
	if u.InputTokens == nil || u.OutputTokens == nil || u.TotalTokens != nil || u.CachedInputTokens != nil || u.ReasoningTokens != nil {
		t.Fatalf("%+v", u)
	}
	out, _, _ = run(t, ai.Request{Model: "m", Prompt: "x"}, 200, okResp)
	if out.Usage != (ai.Usage{}) {
		t.Fatalf("%+v", out.Usage)
	}
}

func TestUnsignedReasoningTextNotStored(t *testing.T) {
	resp := `{"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}],"reasoning_details":[` +
		`{"type":"reasoning.text","text":"readable plain thoughts","signature":null},` +
		`{"type":"reasoning.encrypted","data":"ENC"},` +
		`{"type":"reasoning.text","text":"signed thoughts","signature":"SIG"}]}}]}`
	out, err, _ := run(t, ai.Request{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "f"}}}, 200, resp)
	if err != nil {
		t.Fatal(err)
	}
	state := string(out.Message.State)
	if strings.Contains(state, "readable plain thoughts") || !strings.Contains(state, "ENC") || !strings.Contains(state, `"signature":"SIG"`) || strings.Index(state, "ENC") > strings.Index(state, "SIG") {
		t.Fatalf("state: %s", state)
	}
}
