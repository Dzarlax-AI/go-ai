package xai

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
	resp  string
	req   *http.Request
	raw   string
	calls int
}

func (f *fake) RoundTrip(r *http.Request) (*http.Response, error) {
	f.calls++
	f.req = r
	b, _ := io.ReadAll(r.Body)
	f.raw = string(b)
	return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(f.resp))}, nil
}

func gen(f *fake, r ai.Request) (ai.Response, error) {
	r.Model = "grok-4.7"
	return New(ai.Config{APIKey: "test", HTTPClient: &http.Client{Transport: f}}).Generate(context.Background(), r)
}

const ok = `{"id":"r1","status":"completed","model":"grok-4.7","output":[{"type":"message","content":[{"type":"output_text","text":"{}"}]}]}`

func kind(err error) string {
	var e *ai.Error
	if errors.As(err, &e) {
		return e.Provider + "/" + e.Kind
	}
	return ""
}

func TestRequest(t *testing.T) {
	f := &fake{resp: ok}
	out, err := gen(f, ai.Request{Prompt: "hi", Instructions: "sys", Reasoning: &ai.Reasoning{Effort: ai.EffortXHigh},
		Schema: json.RawMessage(`{"type":"object","properties":{"a":{"type":"integer","minimum":1}}}`), Tools: []ai.Tool{{Name: "t", Strict: true}}})
	if err != nil {
		t.Fatal(err)
	}
	if f.req.URL.String() != "https://api.grok.com/v1/responses" || f.req.Header.Get("Authorization") != "Bearer test" {
		t.Fatal(f.req.URL, f.req.Header)
	}
	want := `{"include":["reasoning.encrypted_content"],"input":"hi","instructions":"sys","model":"grok-4.7","reasoning":{"effort":"xhigh"},"store":false,"text":{"format":{"name":"response","schema":{"properties":{"a":{"minimum":1,"type":"integer"}},"type":"object"},"type":"json_schema"}},"tools":[{"name":"t","parameters":{"properties":{},"type":"object"},"type":"function"}]}`
	if f.raw != want {
		t.Fatalf("got  %s\nwant %s", f.raw, want)
	}
	if out.Provider != "xai" || out.RequestID != "r1" || out.Text != "{}" {
		t.Fatalf("%+v", out)
	}
}

func TestUnsupported(t *testing.T) {
	n := 2000
	for name, r := range map[string]ai.Request{
		"budget":  {Prompt: "x", Reasoning: &ai.Reasoning{BudgetTokens: &n}},
		"minimal": {Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortMinimal}},
		"max":     {Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortMax}},
		"gif":     {Messages: []ai.Message{{Role: ai.RoleUser, Images: []ai.Image{{MIME: "image/gif", Data: []byte("G")}}}}},
	} {
		f := &fake{resp: ok}
		if _, err := gen(f, r); kind(err) != "xai/unsupported" || f.calls != 0 {
			t.Fatalf("%s: %v calls=%d", name, err, f.calls)
		}
	}
}

func TestToolLoopReplaysReasoning(t *testing.T) {
	f := &fake{resp: `{"status":"completed","output":[{"type":"reasoning","id":"rs","encrypted_content":"ENC"},{"type":"function_call","call_id":"c1","name":"t","arguments":"{\"a\":1}"}]}`}
	first, err := gen(f, ai.Request{Prompt: "go", Tools: []ai.Tool{{Name: "t"}}})
	if err != nil || len(first.ToolCalls) != 1 {
		t.Fatal(err, first)
	}
	f.resp = ok
	_, err = gen(f, ai.Request{Tools: []ai.Tool{{Name: "t"}}, Messages: []ai.Message{{Role: ai.RoleUser, Text: "go"}, first.Message,
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "done"}}}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(f.raw, `"encrypted_content":"ENC"`) || !strings.Contains(f.raw, `{"call_id":"c1","output":"done","type":"function_call_output"}`) {
		t.Fatal(f.raw)
	}
}

func TestUsageReasoningIsSubsetOfOutput(t *testing.T) {
	n := func(i int) *int { return &i }
	for name, c := range map[string]struct {
		usage  string
		output *int
	}{
		"separate":     {`"input_tokens":32,"output_tokens":9,"total_tokens":151,"output_tokens_details":{"reasoning_tokens":110}`, n(119)},
		"included":     {`"input_tokens":32,"output_tokens":9,"total_tokens":41,"output_tokens_details":{"reasoning_tokens":4}`, n(9)},
		"no total":     {`"input_tokens":32,"output_tokens":9,"output_tokens_details":{"reasoning_tokens":110}`, nil},
		"no input":     {`"output_tokens":9,"total_tokens":151,"output_tokens_details":{"reasoning_tokens":110}`, nil},
		"inconsistent": {`"input_tokens":32,"output_tokens":9,"total_tokens":99,"output_tokens_details":{"reasoning_tokens":110}`, nil},
		"no reasoning": {`"output_tokens":9`, n(9)},
	} {
		f := &fake{resp: strings.TrimSuffix(ok, "}") + `,"usage":{` + c.usage + `}}`}
		out, err := gen(f, ai.Request{Prompt: "x"})
		if err != nil {
			t.Fatal(err)
		}
		if got := out.Usage.OutputTokens; (got == nil) != (c.output == nil) || (got != nil && *got != *c.output) {
			t.Fatalf("%s: %+v", name, out.Usage)
		}
	}
}
