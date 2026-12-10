package openai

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

type capture struct {
	calls int
	body  map[string]any
	raw   string
}

func newClient(c *capture, response string) *Client {
	client := &http.Client{Transport: fakeRoundTrip(func(r *http.Request) (*http.Response, error) {
		c.calls++
		b, _ := io.ReadAll(r.Body)
		c.raw = string(b)
		c.body = nil
		_ = json.Unmarshal(b, &c.body)
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(response))}, nil
	})}
	return New(ai.Config{APIKey: "test", BaseURL: "https://fake.invalid", HTTPClient: client})
}

func jsonOf(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

const toolResponse = `{"status":"completed","output":[` +
	`{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque"},` +
	`{"type":"message","id":"msg_1","role":"assistant","phase":"commentary","content":[{"type":"output_text","text":"Checking."}]},` +
	`{"type":"function_call","id":"fc_1","call_id":"call_a","name":"weather","arguments":"{\"city\":\"Belgrade\"}"},` +
	`{"type":"function_call","id":"fc_2","call_id":"call_b","name":"time","arguments":""}]}`

func TestPromptOnlyBodyUnchanged(t *testing.T) {
	c := &capture{}
	_, err := newClient(c, `{"status":"completed","output":[{"content":[{"type":"output_text","text":"ok"}]}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	if c.raw != `{"input":"hi","model":"m","store":false}` {
		t.Fatalf("body changed: %s", c.raw)
	}
}

func TestToolCallsAndReplay(t *testing.T) {
	c := &capture{}
	p := newClient(c, toolResponse)
	tools := []ai.Tool{
		{Name: "weather", Description: "Weather", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string","format":"city","minLength":1}}}`)},
		{Name: "time", Parameters: json.RawMessage(`{"type":"object","properties":{"zone":{"type":"string"}}}`), Strict: true},
	}
	req := ai.Request{Model: "m", Instructions: "Be brief.", Messages: []ai.Message{{Role: ai.RoleUser, Text: "Weather?"}}, Tools: tools, ToolChoice: ai.ToolChoice{Mode: ai.ToolRequired}, Reasoning: &ai.Reasoning{Effort: ai.EffortLow}}
	resp, err := p.Generate(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Status != ai.Complete || resp.Text != "Checking." || len(resp.ToolCalls) != 2 || resp.ToolCalls[0].ID != "call_a" || string(resp.ToolCalls[1].Arguments) != "{}" || len(resp.Message.State) == 0 {
		t.Fatalf("unexpected response %+v", resp)
	}
	if c.body["instructions"] != "Be brief." || c.body["tool_choice"] != "required" || jsonOf(t, c.body["reasoning"]) != `{"effort":"low"}` {
		t.Fatalf("unexpected body %s", c.raw)
	}
	sent := c.body["tools"].([]any)
	weather, timeTool := sent[0].(map[string]any), sent[1].(map[string]any)
	if weather["strict"] != false || !strings.Contains(jsonOf(t, weather["parameters"]), `"minLength":1`) || weather["description"] != "Weather" {
		t.Fatalf("non-strict tool must pass schema through: %v", weather)
	}
	if timeTool["strict"] != true || !strings.Contains(jsonOf(t, timeTool["parameters"]), `"additionalProperties":false`) {
		t.Fatalf("strict tool must be normalized: %v", timeTool)
	}

	history := append(req.Messages, resp.Message,
		ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "call_a", Content: "sunny"}},
		ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "call_b", Content: "clock broken", IsError: true}})
	req.Messages, req.ToolChoice = history, ai.ToolChoice{}
	if _, err := newClient(c, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Sunny."}]}]}`).Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	input := c.body["input"].([]any)
	if len(input) != 7 || input[1].(map[string]any)["type"] != "reasoning" || input[1].(map[string]any)["encrypted_content"] != "opaque" || input[2].(map[string]any)["phase"] != "commentary" {
		t.Fatalf("state not replayed: %s", jsonOf(t, input))
	}
	if out := input[5].(map[string]any); out["type"] != "function_call_output" || out["call_id"] != "call_a" || out["output"] != "sunny" {
		t.Fatalf("tool output: %v", out)
	}
	if out := input[6].(map[string]any); out["output"] != `{"error":"clock broken"}` {
		t.Fatalf("error output: %v", out)
	}
	if _, ok := c.body["tool_choice"]; ok {
		t.Fatal("zero tool choice must be omitted")
	}

	edited := resp.Message
	edited.Text = "Edited."
	req.Messages = append([]ai.Message{req.Messages[0], edited}, req.Messages[2:]...)
	if _, err := newClient(c, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`).Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	input = c.body["input"].([]any)
	if strings.Contains(c.raw, "opaque") || jsonOf(t, input[1]) != `{"content":"Edited.","role":"assistant"}` || input[2].(map[string]any)["type"] != "function_call" {
		t.Fatalf("edited turn must be rebuilt: %s", jsonOf(t, input))
	}

	foreign := resp.Message
	foreign.State = json.RawMessage(strings.Replace(string(resp.Message.State), `"provider":"openai"`, `"provider":"gemini"`, 1))
	if string(foreign.State) == string(resp.Message.State) {
		t.Fatal("provider tag not replaced")
	}
	req.Messages[1] = foreign
	if _, err := newClient(c, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`).Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(c.raw, "opaque") || !strings.Contains(c.raw, `"call_id":"call_a"`) {
		t.Fatalf("foreign state must be ignored: %s", c.raw)
	}
}

func TestToolChoiceForceAndReasoning(t *testing.T) {
	c := &capture{}
	p := newClient(c, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`)
	req := ai.Request{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "a"}}, ToolChoice: ai.ToolChoice{Mode: ai.ToolForce, Name: "a"}}
	if _, err := p.Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if jsonOf(t, c.body["tool_choice"]) != `{"name":"a","type":"function"}` {
		t.Fatalf("force: %s", c.raw)
	}
	for _, e := range []ai.Effort{ai.EffortNone, ai.EffortMinimal, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh} {
		if _, err := p.Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Reasoning: &ai.Reasoning{Effort: e}}); err != nil {
			t.Fatal(err)
		}
		if jsonOf(t, c.body["reasoning"]) != `{"effort":"`+string(e)+`"}` {
			t.Fatalf("effort %s: %s", e, c.raw)
		}
	}
	before := c.calls
	budget := 1000
	_, err := p.Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Reasoning: &ai.Reasoning{BudgetTokens: &budget}})
	var e *ai.Error
	if !errors.As(err, &e) || e.Kind != "unsupported" || e.Retryable || c.calls != before {
		t.Fatalf("budget must be unsupported before HTTP: %v", err)
	}
}

func TestIncompleteReasons(t *testing.T) {
	for reason, want := range map[string]ai.IncompleteReason{"max_output_tokens": ai.IncompleteMaxOutputTokens, "content_filter": ai.IncompleteContentFilter, "max_messages": ai.IncompleteOther} {
		c := &capture{}
		resp, err := newClient(c, `{"status":"incomplete","incomplete_details":{"reason":"`+reason+`"},"output":[{"type":"message","content":[{"type":"output_text","text":"part"}]},{"type":"function_call","call_id":"c","name":"a","arguments":"{\"x\""}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x"})
		if err != nil || resp.Status != ai.Incomplete || resp.IncompleteReason != want || resp.FinishReason != reason || resp.Text != "part" || len(resp.ToolCalls) != 0 || resp.Message.Text != "part" || resp.Message.State != nil {
			t.Fatalf("%s: %+v %v", reason, resp, err)
		}
	}
}

func TestMalformedToolCall(t *testing.T) {
	c := &capture{}
	_, err := newClient(c, `{"status":"completed","output":[{"type":"function_call","call_id":"c","name":"a","arguments":"[1]"}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x"})
	var e *ai.Error
	if !errors.As(err, &e) || e.Kind != "invalid_response" {
		t.Fatalf("expected invalid_response, got %v", err)
	}
}

func TestToolCallsSkipSchemaCheck(t *testing.T) {
	c := &capture{}
	resp, err := newClient(c, `{"status":"completed","output":[{"type":"function_call","call_id":"c","name":"a","arguments":"{}"}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Schema: json.RawMessage(`{"type":"object","properties":{"a":{"type":"string"}}}`), Tools: []ai.Tool{{Name: "a"}}})
	if err != nil || len(resp.ToolCalls) != 1 || resp.Text != "" {
		t.Fatalf("%+v %v", resp, err)
	}
}

func TestReasoningWithoutEncryptedContentIsRebuilt(t *testing.T) {
	c := &capture{}
	resp, err := newClient(c, `{"status":"completed","output":[{"type":"reasoning","id":"rs_1","summary":[]},{"type":"function_call","id":"fc_1","call_id":"call_a","name":"a","arguments":"{\"s\":\"x & y\"}"}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "a"}}})
	if err != nil {
		t.Fatal(err)
	}
	req := ai.Request{Model: "m", Tools: []ai.Tool{{Name: "a"}}, Messages: []ai.Message{{Role: ai.RoleUser, Text: "x"}, resp.Message, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "call_a", Content: "ok"}}}}
	if _, err := newClient(c, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`).Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(c.raw, "rs_1") || strings.Contains(c.raw, "fc_1") || !strings.Contains(c.raw, `"call_id":"call_a"`) {
		t.Fatalf("unreplayable reasoning must be rebuilt without item IDs: %s", c.raw)
	}
}

func TestStableInstructionsJoined(t *testing.T) {
	c := &capture{}
	_, err := newClient(c, `{"status":"completed","output":[{"content":[{"type":"output_text","text":"ok"}]}]}`).Generate(context.Background(),
		ai.Request{Model: "m", Prompt: "hi", StableInstructions: "persona", Instructions: "now"})
	if err != nil {
		t.Fatal(err)
	}
	if c.body["instructions"] != "persona\n\nnow" || strings.Contains(c.raw, "cache_control") {
		t.Fatalf("body: %s", c.raw)
	}
}
