package ai_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/providers/anthropic"
	"github.com/Dzarlax-AI/go-ai/providers/deepseek"
	"github.com/Dzarlax-AI/go-ai/providers/gemini"
	"github.com/Dzarlax-AI/go-ai/providers/openai"
	"github.com/Dzarlax-AI/go-ai/providers/openrouter"
	"github.com/Dzarlax-AI/go-ai/providers/xai"
)

// TestAllProvidersSharedContract checks behavior every provider must share: validation before any HTTP call,
// one attempt per call, safe HTTP errors, and context errors.
func TestAllProvidersSharedContract(t *testing.T) {
	providers := map[string]func(ai.Config) ai.Provider{
		"openai":     func(c ai.Config) ai.Provider { return openai.New(c) },
		"gemini":     func(c ai.Config) ai.Provider { return gemini.New(c) },
		"anthropic":  func(c ai.Config) ai.Provider { return anthropic.New(c) },
		"xai":        func(c ai.Config) ai.Provider { return xai.New(c) },
		"openrouter": func(c ai.Config) ai.Provider { return openrouter.New(c) },
		"deepseek":   func(c ai.Config) ai.Provider { return deepseek.New(c) },
	}
	for name, build := range providers {
		t.Run(name, func(t *testing.T) {
			var calls atomic.Int32
			status, body := 500, "upstream secret"
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if err := r.Context().Err(); err != nil {
					return nil, err
				}
				calls.Add(1)
				h := http.Header{"Retry-After": []string{"3"}, "Location": []string{"https://elsewhere.invalid"}}
				return &http.Response{StatusCode: status, Header: h, Body: io.NopCloser(strings.NewReader(body))}, nil
			})}
			p := build(ai.Config{APIKey: "secret", BaseURL: "https://fake.invalid", HTTPClient: client})
			kind := func(r ai.Request) string {
				t.Helper()
				before := calls.Load()
				_, err := p.Generate(context.Background(), r)
				var e *ai.Error
				if !errors.As(err, &e) {
					t.Fatalf("expected *ai.Error, got %v", err)
				}
				if calls.Load() != before {
					t.Fatalf("%s reached the provider", e.Kind)
				}
				if e.Provider != name {
					t.Fatalf("provider %q", e.Provider)
				}
				return e.Kind
			}
			user := ai.Message{Role: ai.RoleUser, Text: "hi"}
			call := ai.Message{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "a", Arguments: json.RawMessage(`{}`)}}}
			two := 2
			for want, r := range map[string][]ai.Request{
				"invalid_request": {
					{Model: "m"},
					{Model: "m", Prompt: "x", Messages: []ai.Message{user}},
					{Model: "m", Messages: []ai.Message{{Role: "system", Text: "x"}}},
					{Model: "m", Messages: []ai.Message{user, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "missing"}}}},
					{Model: "m", Messages: []ai.Message{user, {Role: ai.RoleAssistant}}},
					{Model: "m", Messages: []ai.Message{user, {Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c", Name: "a", Arguments: json.RawMessage(`[1]`)}}}}},
					{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "bad name"}}},
					{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "a"}, {Name: "a"}}},
					{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "a"}}, ToolChoice: ai.ToolChoice{Mode: ai.ToolForce, Name: "b"}},
					{Model: "m", Prompt: "x", ToolChoice: ai.ToolChoice{Mode: ai.ToolRequired}},
				},
				"invalid_options": {
					{Model: "m", Prompt: "x", Reasoning: &ai.Reasoning{Effort: "extreme"}},
					{Model: "m", Prompt: "x", Reasoning: &ai.Reasoning{}},
					{Model: "m", Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortLow, BudgetTokens: &two}},
				},
				"invalid_schema": {
					{Model: "m", Prompt: "x", Tools: []ai.Tool{{Name: "a", Parameters: json.RawMessage(`{"type":"string"}`)}}},
				},
			} {
				for i, req := range r {
					if got := kind(req); got != want {
						t.Fatalf("%s case %d: got %s", want, i, got)
					}
				}
			}
			good := ai.Request{Model: "m", Messages: []ai.Message{user, call, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "ok"}}}, Tools: []ai.Tool{{Name: "a"}}}
			for _, code := range []int{400, 401, 408, 429, 500, 503} {
				status = code
				before := calls.Load()
				_, err := p.Generate(context.Background(), good)
				var e *ai.Error
				if !errors.As(err, &e) || e.Kind != "http" || e.StatusCode != code || e.Retryable != (code == 408 || code == 429 || code >= 500) || e.RetryAfter != 3*time.Second || strings.Contains(err.Error(), "secret") || calls.Load() != before+1 {
					t.Fatalf("http %d: %+v", code, err)
				}
			}
			status = 302
			before := calls.Load()
			_, err := p.Generate(context.Background(), good)
			var redirect *ai.Error
			if !errors.As(err, &redirect) || redirect.Kind != "http" || redirect.StatusCode != 302 || calls.Load() != before+1 {
				t.Fatalf("redirect must not be followed: %v, calls %d", err, calls.Load()-before)
			}
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			if _, err := p.Generate(ctx, good); !errors.Is(err, context.Canceled) {
				t.Fatalf("cancel: %v", err)
			}
		})
	}
}
