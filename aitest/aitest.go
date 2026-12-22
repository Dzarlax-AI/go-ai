// Package aitest provides a scripted fake ai.Provider for tests of code that depends on the ai package.
package aitest

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/Dzarlax-AI/go-ai"
)

const providerName = "aitest"

// Step produces the result of one Generate call.
type Step func(context.Context, ai.Request) (ai.Response, error)

// Provider is a scripted ai.Provider. Each Generate call consumes the next step. It is safe for concurrent use.
type Provider struct {
	mu       sync.Mutex
	steps    []Step
	requests []ai.Request
	nextID   int
}

var (
	_ ai.Provider = (*Provider)(nil)
	_ ai.Streamer = (*Provider)(nil)
)

// New returns a Provider that plays steps in call order.
func New(steps ...Step) *Provider {
	return &Provider{steps: append([]Step(nil), steps...)}
}

// Generate records a copy of r, then runs the next step and applies response defaults.
func (p *Provider) Generate(ctx context.Context, r ai.Request) (ai.Response, error) {
	p.mu.Lock()
	p.requests = append(p.requests, copyRequest(r))
	if err := ctx.Err(); err != nil {
		p.mu.Unlock()
		return ai.Response{}, contextError(err)
	}
	if len(p.steps) == 0 {
		p.mu.Unlock()
		return ai.Response{}, ai.NewError(providerName, "unexpected_call", nil)
	}
	step := p.steps[0]
	p.steps = p.steps[1:]
	p.mu.Unlock()

	resp, err := step(ctx, copyRequest(r))
	if err != nil {
		if resp.Provider == "" {
			resp.Provider = providerName
		}
		return resp, err
	}
	return p.applyDefaults(resp, r), nil
}

// piecesKey is the context key under which Stream collects the pieces a step wants to send.
type piecesKey struct{}

// Stream plays the next step like Generate and reports its text and tool calls as events. The text arrives in one
// piece unless the step is Chunks or Interrupt.
func (p *Provider) Stream(ctx context.Context, r ai.Request, on func(ai.Event) error) (ai.Response, error) {
	if on == nil {
		on = func(ai.Event) error { return nil }
	}
	var pieces []string
	resp, err := p.Generate(context.WithValue(ctx, piecesKey{}, &pieces), r)
	if err == nil && pieces == nil && resp.Text != "" {
		pieces = []string{resp.Text}
	}
	for _, text := range pieces {
		if e := on(ai.Event{Type: ai.EventText, Text: text}); e != nil {
			return ai.Response{Provider: resp.Provider}, e
		}
	}
	if err != nil {
		return resp, err
	}
	for _, c := range copyCalls(resp.ToolCalls) {
		if e := on(ai.Event{Type: ai.EventToolCall, ToolCall: &c}); e != nil {
			return ai.Response{Provider: resp.Provider}, e
		}
	}
	return resp, nil
}

// Requests returns deep copies of every request received, in order.
func (p *Provider) Requests() []ai.Request {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]ai.Request, len(p.requests))
	for i, r := range p.requests {
		out[i] = copyRequest(r)
	}
	return out
}

// Remaining reports how many steps have not been used.
func (p *Provider) Remaining() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.steps)
}

func (p *Provider) applyDefaults(resp ai.Response, r ai.Request) ai.Response {
	if resp.Provider == "" {
		resp.Provider = providerName
	}
	if resp.Model == "" {
		resp.Model = r.Model
	}
	if resp.Status == "" {
		resp.Status = ai.Complete
	}
	resp.Message = copyMessage(resp.Message)
	resp.Citations = slices.Clone(resp.Citations)
	u := &resp.Usage
	for _, n := range []**int{&u.InputTokens, &u.OutputTokens, &u.TotalTokens, &u.CachedInputTokens, &u.CacheWriteTokens, &u.ReasoningTokens} {
		*n = copyPtr(*n)
	}
	resp.ToolCalls = normalizeCalls(resp.ToolCalls)
	resp.Message.ToolCalls = normalizeCalls(resp.Message.ToolCalls)
	used := map[string]bool{}
	for _, c := range append(append([]ai.ToolCall(nil), resp.ToolCalls...), resp.Message.ToolCalls...) {
		if c.ID != "" {
			used[c.ID] = true
		}
	}
	p.mu.Lock()
	next := func() string {
		for {
			p.nextID++
			if id := fmt.Sprintf("call_%d", p.nextID); !used[id] {
				used[id] = true
				return id
			}
		}
	}
	for i := range resp.ToolCalls {
		if resp.ToolCalls[i].ID == "" {
			resp.ToolCalls[i].ID = next()
		}
	}
	// An explicit message's call without an ID takes the ID of the matching response call, so both agree.
	for i := range resp.Message.ToolCalls {
		c := &resp.Message.ToolCalls[i]
		if c.ID == "" {
			if i < len(resp.ToolCalls) && resp.ToolCalls[i].Name == c.Name {
				c.ID = resp.ToolCalls[i].ID
			} else {
				c.ID = next()
			}
		}
	}
	p.mu.Unlock()
	if resp.Message.Role == "" {
		switch {
		case resp.Status == ai.Complete:
			resp.Message = ai.Message{Role: ai.RoleAssistant, Text: resp.Text, ToolCalls: copyCalls(resp.ToolCalls)}
		case resp.Status == ai.Incomplete && resp.Text != "":
			resp.Message = ai.Message{Role: ai.RoleAssistant, Text: resp.Text}
		}
	}
	return resp
}

// normalizeCalls copies calls and replaces empty arguments with an empty JSON object, as real providers do.
func normalizeCalls(c []ai.ToolCall) []ai.ToolCall {
	c = copyCalls(c)
	for i := range c {
		if len(bytes.TrimSpace(c[i].Arguments)) == 0 {
			c[i].Arguments = json.RawMessage("{}")
		}
	}
	return c
}

// Reply returns a complete text response.
func Reply(text string) Step {
	return Respond(ai.Response{Text: text, FinishReason: "stop"})
}

// Calls returns a complete response that requests the given tool calls.
func Calls(calls ...ai.ToolCall) Step {
	return Respond(ai.Response{ToolCalls: calls, FinishReason: "stop"})
}

// Respond returns resp, with the package defaults applied.
func Respond(resp ai.Response) Step {
	return func(context.Context, ai.Request) (ai.Response, error) { return resp, nil }
}

// Chunks is Reply with a text that Stream reports in the given pieces.
func Chunks(pieces ...string) Step {
	return func(ctx context.Context, _ ai.Request) (ai.Response, error) {
		sendPieces(ctx, pieces)
		return ai.Response{Text: strings.Join(pieces, ""), FinishReason: "stop"}, nil
	}
}

// Interrupt returns err after Stream has reported the given pieces of text.
func Interrupt(err error, pieces ...string) Step {
	return func(ctx context.Context, _ ai.Request) (ai.Response, error) {
		sendPieces(ctx, pieces)
		return ai.Response{}, err
	}
}

func sendPieces(ctx context.Context, pieces []string) {
	if p, ok := ctx.Value(piecesKey{}).(*[]string); ok {
		*p = append([]string{}, pieces...)
	}
}

// Fail returns err.
func Fail(err error) Step {
	return func(context.Context, ai.Request) (ai.Response, error) { return ai.Response{}, err }
}

// Func returns fn; it exists for readability.
func Func(fn Step) Step { return fn }

func copyBytes(b []byte) []byte {
	if b == nil {
		return nil
	}
	return append([]byte{}, b...)
}

func copyCalls(c []ai.ToolCall) []ai.ToolCall {
	if c == nil {
		return nil
	}
	out := make([]ai.ToolCall, len(c))
	for i, tc := range c {
		tc.Arguments = copyBytes(tc.Arguments)
		out[i] = tc
	}
	return out
}

func copyPtr[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func copyMessage(m ai.Message) ai.Message {
	m.Images = copyImages(m.Images)
	m.ToolCalls = copyCalls(m.ToolCalls)
	m.Files = copyFiles(m.Files)
	if m.ToolResult = copyPtr(m.ToolResult); m.ToolResult != nil {
		m.ToolResult.Images = copyImages(m.ToolResult.Images)
		m.ToolResult.Files = copyFiles(m.ToolResult.Files)
	}
	m.State = copyBytes(m.State)
	return m
}

func copyRequest(r ai.Request) ai.Request {
	if r.Messages != nil {
		msgs := make([]ai.Message, len(r.Messages))
		for i, m := range r.Messages {
			msgs[i] = copyMessage(m)
		}
		r.Messages = msgs
	}
	if r.Tools != nil {
		tools := make([]ai.Tool, len(r.Tools))
		for i, t := range r.Tools {
			t.Parameters = copyBytes(t.Parameters)
			tools[i] = t
		}
		r.Tools = tools
	}
	if r.ProviderTools != nil {
		tools := make([]ai.ProviderTool, len(r.ProviderTools))
		for i, t := range r.ProviderTools {
			t.AllowedDomains = slices.Clone(t.AllowedDomains)
			t.BlockedDomains = slices.Clone(t.BlockedDomains)
			if t.MCP = copyPtr(t.MCP); t.MCP != nil {
				t.MCP.AllowedTools = slices.Clone(t.MCP.AllowedTools)
			}
			tools[i] = t
		}
		r.ProviderTools = tools
	}
	r.Schema = copyBytes(r.Schema)
	if r.Reasoning != nil {
		rs := *r.Reasoning
		rs.BudgetTokens = copyPtr(rs.BudgetTokens)
		r.Reasoning = &rs
	}
	r.Temperature = copyPtr(r.Temperature)
	r.MaxOutputTokens = copyPtr(r.MaxOutputTokens)
	return r
}
