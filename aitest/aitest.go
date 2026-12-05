// Package aitest provides a scripted fake ai.Provider for tests of code that depends on the ai package.
package aitest

import (
	"context"
	"errors"
	"fmt"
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

var _ ai.Provider = (*Provider)(nil)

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
		e := ai.NewError(providerName, "cancelled", err)
		if errors.Is(err, context.DeadlineExceeded) {
			e.Kind, e.Retryable = "timeout", true
		}
		return ai.Response{}, e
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
	resp.ToolCalls = copyCalls(resp.ToolCalls)
	resp.Message.ToolCalls = copyCalls(resp.Message.ToolCalls)
	p.mu.Lock()
	for i := range resp.ToolCalls {
		if resp.ToolCalls[i].ID == "" {
			p.nextID++
			resp.ToolCalls[i].ID = fmt.Sprintf("call_%d", p.nextID)
		}
	}
	p.mu.Unlock()
	if resp.Status == ai.Complete && resp.Message.Role == "" {
		resp.Message = ai.Message{Role: ai.RoleAssistant, Text: resp.Text, ToolCalls: copyCalls(resp.ToolCalls)}
	}
	return resp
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

func copyRequest(r ai.Request) ai.Request {
	if r.Messages != nil {
		msgs := make([]ai.Message, len(r.Messages))
		for i, m := range r.Messages {
			m.ToolCalls = copyCalls(m.ToolCalls)
			m.ToolResult = copyPtr(m.ToolResult)
			m.State = copyBytes(m.State)
			msgs[i] = m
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
