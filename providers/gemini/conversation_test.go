package gemini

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
	client := &http.Client{Transport: usageTransport(func(r *http.Request) (*http.Response, error) {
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

const okText = `{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"ok"}]}}]}`

// Gemini 3 style: the first call carries a provider ID and a thought signature, the second has neither.
const toolResponse = `{"candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[` +
	`{"text":"secret reasoning","thought":true,"thoughtSignature":"sig0"},` +
	`{"text":"Checking."},` +
	`{"functionCall":{"id":"fc-1","name":"weather","args":{"city":"Belgrade"}},"thoughtSignature":"sig1"},` +
	`{"functionCall":{"name":"time"}}]}}]}`

func TestPromptOnlyBodyUnchanged(t *testing.T) {
	c := &capture{}
	if _, err := newClient(c, okText).Generate(context.Background(), ai.Request{Model: "m", Prompt: "hi"}); err != nil {
		t.Fatal(err)
	}
	if c.raw != `{"contents":[{"parts":[{"text":"hi"}],"role":"user"}],"generationConfig":{}}` {
		t.Fatalf("body changed: %s", c.raw)
	}
}

func TestToolCallsSignaturesAndReplay(t *testing.T) {
	c := &capture{}
	tools := []ai.Tool{{Name: "weather", Description: "Weather", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string","minLength":1}}}`)}, {Name: "time"}}
	req := ai.Request{Model: "m", Instructions: "Be brief.", Messages: []ai.Message{{Role: ai.RoleUser, Text: "Weather?"}}, Tools: tools, ToolChoice: ai.ToolChoice{Mode: ai.ToolAuto}}
	resp, err := newClient(c, toolResponse).Generate(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.Status != ai.Complete || resp.Text != "Checking." || len(resp.ToolCalls) != 2 || resp.ToolCalls[0].ID != "fc-1" || !strings.HasPrefix(resp.ToolCalls[1].ID, "local_") || string(resp.ToolCalls[1].Arguments) != "{}" {
		t.Fatalf("unexpected response %+v", resp)
	}
	again, err := newClient(c, toolResponse).Generate(context.Background(), req)
	if err != nil || again.ToolCalls[1].ID == resp.ToolCalls[1].ID {
		t.Fatalf("local IDs must differ across responses: %v %v", again.ToolCalls, err)
	}
	if strings.Contains(string(resp.Message.State), "secret reasoning") || !strings.Contains(string(resp.Message.State), "sig0") {
		t.Fatalf("state must drop thought text but keep signatures: %s", resp.Message.State)
	}
	if jsonOf(t, c.body["systemInstruction"]) != `{"parts":[{"text":"Be brief."}]}` || jsonOf(t, c.body["toolConfig"]) != `{"functionCallingConfig":{"mode":"AUTO"}}` {
		t.Fatalf("unexpected body %s", c.raw)
	}
	decls := c.body["tools"].([]any)[0].(map[string]any)["functionDeclarations"].([]any)
	if !strings.Contains(jsonOf(t, decls[0]), `"minLength":1`) || jsonOf(t, decls[1]) != `{"name":"time","parametersJsonSchema":{"properties":{},"type":"object"}}` {
		t.Fatalf("declarations: %s", jsonOf(t, decls))
	}

	req.Messages = append(req.Messages, resp.Message,
		ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "fc-1", Content: "sunny"}},
		ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: resp.ToolCalls[1].ID, Content: "broken", IsError: true}},
		ai.Message{Role: ai.RoleUser, Text: "Thanks"})
	req.ToolChoice = ai.ToolChoice{}
	if _, err := newClient(c, okText).Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	contents := c.body["contents"].([]any)
	if len(contents) != 4 {
		t.Fatalf("contents: %s", jsonOf(t, contents))
	}
	model := jsonOf(t, contents[1])
	if !strings.Contains(model, `"thoughtSignature":"sig1"`) || !strings.Contains(model, `"thoughtSignature":"sig0"`) || strings.Contains(model, "secret") {
		t.Fatalf("model turn must replay signatures: %s", model)
	}
	results := jsonOf(t, contents[2])
	want := `{"parts":[{"functionResponse":{"id":"fc-1","name":"weather","response":{"output":"sunny"}}},{"functionResponse":{"name":"time","response":{"error":"broken"}}}],"role":"user"}`
	if results != want {
		t.Fatalf("results:\n%s\nwant\n%s", results, want)
	}
	if _, ok := c.body["toolConfig"]; ok {
		t.Fatal("zero tool choice must be omitted")
	}

	edited := resp.Message
	edited.Text = "Edited."
	req.Messages[1] = edited
	if _, err := newClient(c, okText).Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	model = jsonOf(t, c.body["contents"].([]any)[1])
	if model != `{"parts":[{"text":"Edited."},{"functionCall":{"args":{"city":"Belgrade"},"id":"fc-1","name":"weather"}},{"functionCall":{"args":{},"name":"time"}}],"role":"model"}` {
		t.Fatalf("edited turn must be rebuilt: %s", model)
	}
}

func TestToolChoiceReasoningAndUnsupported(t *testing.T) {
	c := &capture{}
	p := newClient(c, okText)
	tools := []ai.Tool{{Name: "a"}, {Name: "b"}}
	for mode, want := range map[ai.ToolChoice]string{
		{Mode: ai.ToolNone}:             `{"functionCallingConfig":{"mode":"NONE"}}`,
		{Mode: ai.ToolRequired}:         `{"functionCallingConfig":{"mode":"ANY"}}`,
		{Mode: ai.ToolForce, Name: "b"}: `{"functionCallingConfig":{"allowedFunctionNames":["b"],"mode":"ANY"}}`,
	} {
		if _, err := p.Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Tools: tools, ToolChoice: mode}); err != nil {
			t.Fatal(err)
		}
		if got := jsonOf(t, c.body["toolConfig"]); got != want {
			t.Fatalf("%v: %s", mode, got)
		}
	}
	budget := 2048
	for r, want := range map[*ai.Reasoning]string{
		{Effort: ai.EffortNone}:    `{"thinkingBudget":0}`,
		{Effort: ai.EffortMinimal}: `{"thinkingLevel":"MINIMAL"}`,
		{Effort: ai.EffortXHigh}:   `{"thinkingLevel":"XHIGH"}`,
		{BudgetTokens: &budget}:    `{"thinkingBudget":2048}`,
	} {
		if _, err := p.Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Reasoning: r}); err != nil {
			t.Fatal(err)
		}
		if got := jsonOf(t, c.body["generationConfig"].(map[string]any)["thinkingConfig"]); got != want {
			t.Fatalf("reasoning %+v: %s", r, got)
		}
	}
	before := c.calls
	_, err := p.Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "a", Strict: true}}})
	var e *ai.Error
	if !errors.As(err, &e) || e.Kind != "unsupported" || c.calls != before {
		t.Fatalf("strict must be unsupported before HTTP: %v", err)
	}
}

func TestIncompleteAndRefusal(t *testing.T) {
	for finish, want := range map[string]ai.IncompleteReason{"MAX_TOKENS": ai.IncompleteMaxOutputTokens, "MALFORMED_FUNCTION_CALL": ai.IncompleteOther, "": ai.IncompleteOther} {
		c := &capture{}
		resp, err := newClient(c, `{"candidates":[{"finishReason":"`+finish+`","content":{"parts":[{"text":"part"},{"functionCall":{"name":"a","args":"bad"}}]}}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x"})
		if err != nil || resp.Status != ai.Incomplete || resp.IncompleteReason != want || resp.Text != "part" || len(resp.ToolCalls) != 0 {
			t.Fatalf("%q: %+v %v", finish, resp, err)
		}
	}
	c := &capture{}
	resp, err := newClient(c, `{"candidates":[{"finishReason":"SAFETY","content":{"parts":[{"text":"blocked text"}]}}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x"})
	if err != nil || resp.Status != ai.Refusal || resp.Text != "" || resp.IncompleteReason != "" || resp.Message.Role != "" {
		t.Fatalf("refusal: %+v %v", resp, err)
	}
}

func TestReplayKeepsSignaturesWithHTMLCharacters(t *testing.T) {
	c := &capture{}
	resp, err := newClient(c, `{"candidates":[{"finishReason":"STOP","content":{"parts":[{"functionCall":{"name":"q","args":{"s":"a & b <c>"}},"thoughtSignature":"SIG"}]}}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "q"}}})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(resp.Message.State), `\u0026`) {
		t.Fatalf("state must not be HTML-escaped: %s", resp.Message.State)
	}
	req := ai.Request{Model: "m", Tools: []ai.Tool{{Name: "q"}}, Messages: []ai.Message{{Role: ai.RoleUser, Text: "x"}, resp.Message, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: resp.ToolCalls[0].ID, Content: "ok"}}}}
	if _, err := newClient(c, okText).Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(c.raw, `"thoughtSignature":"SIG"`) {
		t.Fatalf("signature lost: %s", c.raw)
	}
}

func TestIDlessResultsFollowCallOrder(t *testing.T) {
	c := &capture{}
	resp, err := newClient(c, `{"candidates":[{"finishReason":"STOP","content":{"parts":[{"functionCall":{"name":"weather","args":{"city":"Paris"}}},{"functionCall":{"name":"weather","args":{"city":"London"}}}]}}]}`).Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "weather"}}})
	if err != nil {
		t.Fatal(err)
	}
	paris, london := resp.ToolCalls[0].ID, resp.ToolCalls[1].ID
	req := ai.Request{Model: "m", Tools: []ai.Tool{{Name: "weather"}}, Messages: []ai.Message{{Role: ai.RoleUser, Text: "x"}, resp.Message,
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: london, Content: "London rain"}},
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: paris, Content: "Paris sun"}}}}
	if _, err := newClient(c, okText).Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if strings.Index(c.raw, "Paris sun") > strings.Index(c.raw, "London rain") {
		t.Fatalf("results must follow call order: %s", c.raw)
	}
}

func TestHydrogenLowThinkingLevel(t *testing.T) {
	c := &capture{}
	client := newClient(c, `{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"ok"}]}}]}`)
	_, err := client.Generate(context.Background(), ai.Request{Model: "gemini-4-hydrogen", Prompt: "test", Reasoning: &ai.Reasoning{Effort: ai.EffortLow}})
	if err != nil {
		t.Fatal(err)
	}
	if got := jsonOf(t, c.body["generationConfig"].(map[string]any)["thinkingConfig"]); got != `{"thinkingLevel":"LOW"}` {
		t.Fatal(got)
	}
}

func TestThinkingThatCannotBeTurnedOff(t *testing.T) {
	const ok = `{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"ok"}]}}]}`
	for _, tc := range []struct {
		model  string
		effort ai.Effort
		sent   bool
	}{
		{"gemini-4-neon", ai.EffortNone, false},
		{"gemini-helium", ai.EffortNone, false},
		{"gemini-3.8-flash", ai.EffortNone, false},
		{"gemini-2.5-pro", ai.EffortNone, false},
		{"gemini-2.5-flash-lite", ai.EffortNone, true},
		{"gemini-4-neon", ai.EffortXHigh, true},
		{"gemini-4-neon", ai.EffortMax, false},
	} {
		c := &capture{}
		_, err := newClient(c, ok).Generate(context.Background(), ai.Request{Model: tc.model, Prompt: "x", Reasoning: &ai.Reasoning{Effort: tc.effort}})
		var e *ai.Error
		if tc.sent != (err == nil) || (!tc.sent && (!errors.As(err, &e) || e.Kind != "unsupported" || c.body != nil)) {
			t.Fatalf("%s %s: %v", tc.model, tc.effort, err)
		}
	}
}
