package aitest_test

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/aitest"
)

func TestRepliesInOrder(t *testing.T) {
	p := aitest.New(aitest.Reply("one"), aitest.Reply("two"))
	for _, want := range []string{"one", "two"} {
		resp, err := p.Generate(context.Background(), ai.Request{Model: "m", Prompt: "x"})
		if err != nil {
			t.Fatal(err)
		}
		if resp.Text != want || resp.Provider != "aitest" || resp.Model != "m" || resp.Status != ai.Complete || resp.FinishReason != "stop" {
			t.Fatalf("resp = %+v", resp)
		}
		if resp.Message.Role != ai.RoleAssistant || resp.Message.Text != want {
			t.Fatalf("message = %+v", resp.Message)
		}
	}
	if p.Remaining() != 0 {
		t.Fatalf("remaining = %d", p.Remaining())
	}
}

func TestCallsAssignIDsAndMessage(t *testing.T) {
	p := aitest.New(aitest.Calls(
		ai.ToolCall{Name: "a", Arguments: []byte(`{}`)},
		ai.ToolCall{ID: "keep", Name: "b"},
		ai.ToolCall{Name: "c"},
	))
	resp, err := p.Generate(context.Background(), ai.Request{})
	if err != nil {
		t.Fatal(err)
	}
	ids := []string{resp.ToolCalls[0].ID, resp.ToolCalls[1].ID, resp.ToolCalls[2].ID}
	if ids[0] != "call_1" || ids[1] != "keep" || ids[2] != "call_2" {
		t.Fatalf("ids = %v", ids)
	}
	if resp.Text != "" || resp.Message.Role != ai.RoleAssistant || len(resp.Message.ToolCalls) != 3 || resp.Message.ToolCalls[0].ID != "call_1" {
		t.Fatalf("resp = %+v", resp)
	}
}

func TestRespondKeepsGivenMessage(t *testing.T) {
	msg := ai.Message{Role: ai.RoleAssistant, Text: "custom"}
	p := aitest.New(aitest.Respond(ai.Response{Text: "t", Provider: "p", Model: "mm", Message: msg}))
	resp, _ := p.Generate(context.Background(), ai.Request{Model: "other"})
	if resp.Message.Text != "custom" || resp.Provider != "p" || resp.Model != "mm" {
		t.Fatalf("resp = %+v", resp)
	}
}

func TestRequestsDeepCopy(t *testing.T) {
	temp, max, budget := 0.5, 10, 7
	req := ai.Request{
		Messages: []ai.Message{
			{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "1", Name: "n", Arguments: []byte(`{"a":1}`)}}, State: []byte("st")},
			{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "1", Content: "c"}},
		},
		Tools:           []ai.Tool{{Name: "n", Parameters: []byte(`{"type":"object"}`)}},
		Schema:          []byte(`{"s":1}`),
		Reasoning:       &ai.Reasoning{BudgetTokens: &budget},
		Temperature:     &temp,
		MaxOutputTokens: &max,
	}
	p := aitest.New(aitest.Reply("a"))
	if _, err := p.Generate(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	req.Messages[0].ToolCalls[0].Arguments[2] = 'X'
	req.Messages[0].ToolCalls[0].Name = "changed"
	req.Messages[0].State[0] = 'X'
	req.Messages[1].ToolResult.Content = "changed"
	req.Messages[0].Role = "changed"
	req.Tools[0].Parameters[2] = 'X'
	req.Schema[2] = 'X'
	budget, temp, max = 99, 9, 99
	req.Reasoning.BudgetTokens = nil

	check := func(got ai.Request) {
		t.Helper()
		m := got.Messages
		if string(m[0].ToolCalls[0].Arguments) != `{"a":1}` || m[0].ToolCalls[0].Name != "n" || string(m[0].State) != "st" ||
			m[1].ToolResult.Content != "c" || m[0].Role != ai.RoleAssistant ||
			string(got.Tools[0].Parameters) != `{"type":"object"}` || string(got.Schema) != `{"s":1}` ||
			*got.Reasoning.BudgetTokens != 7 || *got.Temperature != 0.5 || *got.MaxOutputTokens != 10 {
			t.Fatalf("recording changed: %+v", got)
		}
	}
	got := p.Requests()
	if len(got) != 1 {
		t.Fatalf("len = %d", len(got))
	}
	check(got[0])

	got[0].Messages[0].ToolCalls[0].Arguments[2] = 'Y'
	got[0].Messages = nil
	*got[0].Temperature = 3
	check(p.Requests()[0])
}

func TestExhaustion(t *testing.T) {
	p := aitest.New()
	_, err := p.Generate(context.Background(), ai.Request{})
	var ae *ai.Error
	if !errors.As(err, &ae) || ae.Kind != "unexpected_call" || ae.Provider != "aitest" {
		t.Fatalf("err = %v", err)
	}
	if len(p.Requests()) != 1 {
		t.Fatal("request not recorded")
	}
}

func TestCancelledContext(t *testing.T) {
	p := aitest.New(aitest.Reply("x"))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := p.Generate(ctx, ai.Request{})
	var ae *ai.Error
	if !errors.As(err, &ae) || ae.Kind != "cancelled" || ae.Retryable || !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v", err)
	}
	if p.Remaining() != 1 || len(p.Requests()) != 1 {
		t.Fatalf("remaining=%d requests=%d", p.Remaining(), len(p.Requests()))
	}
}

func TestDeadlineContext(t *testing.T) {
	p := aitest.New(aitest.Reply("x"))
	ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	_, err := p.Generate(ctx, ai.Request{})
	var ae *ai.Error
	if !errors.As(err, &ae) || ae.Kind != "timeout" || !ae.Retryable || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if p.Remaining() != 1 {
		t.Fatal("step consumed")
	}
}

func TestFailAndFunc(t *testing.T) {
	boom := errors.New("boom")
	p := aitest.New(aitest.Fail(boom), aitest.Func(func(_ context.Context, r ai.Request) (ai.Response, error) {
		return ai.Response{Text: "echo " + r.Prompt}, nil
	}))
	resp, err := p.Generate(context.Background(), ai.Request{})
	if !errors.Is(err, boom) || resp.Provider != "aitest" {
		t.Fatalf("resp=%+v err=%v", resp, err)
	}
	resp, err = p.Generate(context.Background(), ai.Request{Prompt: "hi"})
	if err != nil || resp.Text != "echo hi" || resp.Message.Text != "echo hi" {
		t.Fatalf("resp=%+v err=%v", resp, err)
	}
}

func TestConcurrent(t *testing.T) {
	const n = 50
	var steps []aitest.Step
	for i := 0; i < n; i++ {
		steps = append(steps, aitest.Calls(ai.ToolCall{Name: "t"}))
	}
	p := aitest.New(steps...)
	var wg sync.WaitGroup
	var mu sync.Mutex
	ids := map[string]bool{}
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, err := p.Generate(context.Background(), ai.Request{})
			if err != nil {
				t.Error(err)
				return
			}
			mu.Lock()
			ids[resp.ToolCalls[0].ID] = true
			mu.Unlock()
			p.Requests()
			p.Remaining()
		}()
	}
	wg.Wait()
	if len(ids) != n || p.Remaining() != 0 || len(p.Requests()) != n {
		t.Fatalf("ids=%d remaining=%d requests=%d", len(ids), p.Remaining(), len(p.Requests()))
	}
}

func TestDefaultsMatchRealProviders(t *testing.T) {
	p := aitest.New(
		aitest.Calls(ai.ToolCall{ID: "call_1", Name: "a"}, ai.ToolCall{Name: "b"}),
		aitest.Respond(ai.Response{Status: ai.Incomplete, Text: "partial"}),
		aitest.Respond(ai.Response{Status: ai.Refusal}),
		aitest.Respond(ai.Response{ToolCalls: []ai.ToolCall{{Name: "a"}}, Message: ai.Message{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{Name: "a"}}}}),
	)
	ctx := context.Background()
	r, err := p.Generate(ctx, ai.Request{Model: "m"})
	if err != nil || r.ToolCalls[0].ID == r.ToolCalls[1].ID || string(r.ToolCalls[1].Arguments) != "{}" || string(r.Message.ToolCalls[0].Arguments) != "{}" {
		t.Fatalf("calls: %+v %v", r.ToolCalls, err)
	}
	r, _ = p.Generate(ctx, ai.Request{Model: "m"})
	if r.Message.Role != ai.RoleAssistant || r.Message.Text != "partial" {
		t.Fatalf("incomplete message: %+v", r.Message)
	}
	r, _ = p.Generate(ctx, ai.Request{Model: "m"})
	if r.Message.Role != "" {
		t.Fatalf("refusal must have no message: %+v", r.Message)
	}
	r, _ = p.Generate(ctx, ai.Request{Model: "m"})
	if r.ToolCalls[0].ID == "" || r.Message.ToolCalls[0].ID != r.ToolCalls[0].ID {
		t.Fatalf("explicit message IDs must match: %+v %+v", r.ToolCalls, r.Message.ToolCalls)
	}
}

func TestRequestCopiesAttachments(t *testing.T) {
	data := []byte("abc")
	file, image := []ai.File{{MIME: "application/pdf", Data: data}}, []ai.Image{{MIME: "image/png", Data: data}}
	p := aitest.New(aitest.Reply("ok"))
	if _, err := p.Generate(context.Background(), ai.Request{Model: "m", Messages: []ai.Message{
		{Role: ai.RoleUser, Files: file, Images: image},
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c", Files: file, Images: image}},
	}}); err != nil {
		t.Fatal(err)
	}
	data[0] = 'x'
	m := p.Requests()[0].Messages
	for _, b := range [][]byte{m[0].Files[0].Data, m[0].Images[0].Data, m[1].ToolResult.Files[0].Data, m[1].ToolResult.Images[0].Data} {
		if string(b) != "abc" {
			t.Errorf("shared data: %q", b)
		}
	}
}

func TestProviderToolsAreCopied(t *testing.T) {
	allowed, tools := []string{"a.example"}, []string{"find"}
	server := &ai.MCPServer{Name: "docs", AllowedTools: tools}
	list := []ai.ProviderTool{{Type: ai.ProviderWebSearch, AllowedDomains: allowed}, {Type: ai.ProviderMCP, MCP: server}}
	p := aitest.New(aitest.Reply("ok"))
	if _, err := p.Generate(context.Background(), ai.Request{Model: "m", Prompt: "x", ProviderTools: list}); err != nil {
		t.Fatal(err)
	}
	list[0].Type, allowed[0], tools[0], server.Name = "x", "x", "x", "x"
	got := p.Requests()[0].ProviderTools
	if got[0].Type != ai.ProviderWebSearch || got[0].AllowedDomains[0] != "a.example" || got[1].MCP.Name != "docs" || got[1].MCP.AllowedTools[0] != "find" {
		t.Errorf("shared: %+v %+v", got, got[1].MCP)
	}
}

func TestResponsesAreCopied(t *testing.T) {
	n := 1
	step := aitest.Respond(ai.Response{Text: "ok", Citations: []ai.Citation{{URL: "u"}}, Usage: ai.Usage{InputTokens: &n},
		Message: ai.Message{Role: ai.RoleAssistant, Text: "ok", State: []byte("abc")}})
	p := aitest.New(step, step)
	r := ai.Request{Model: "m", Prompt: "x"}
	first, _ := p.Generate(context.Background(), r)
	first.Citations[0].URL, first.Message.State[0], *first.Usage.InputTokens = "x", 'x', 2
	second, err := p.Generate(context.Background(), r)
	if err != nil || second.Citations[0].URL != "u" || string(second.Message.State) != "abc" || *second.Usage.InputTokens != 1 {
		t.Errorf("%v %+v", err, second)
	}
}
