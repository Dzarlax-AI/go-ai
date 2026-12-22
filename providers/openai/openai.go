// Package openai implements the OpenAI Responses API: text, structured output, conversations and function calling.
package openai

import (
	"context"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/responses"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var api = responses.API{
	Name:       "openai",
	BaseURL:    "https://api.openai.com/v1",
	Schema:     transport.OpenAISchema,
	StrictFlag: true,
	Media:      transport.Media{PDF: true, Audio: true, Results: true},
	Tools: transport.ProviderTools{Types: map[ai.ProviderToolType]bool{ai.ProviderWebSearch: true, ai.ProviderCodeExecution: true,
		ai.ProviderMCP: true}, MaxDomains: 100},
	BlockedKey: "blocked_domains",
	Approval:   true,
	Container:  true,
	Efforts: map[ai.Effort]bool{ai.EffortNone: true, ai.EffortMinimal: true, ai.EffortLow: true, ai.EffortMedium: true,
		ai.EffortHigh: true, ai.EffortXHigh: true, ai.EffortMax: true},
}

type Client struct{ cfg ai.Config }

var (
	_ ai.Provider = (*Client)(nil)
	_ ai.Streamer = (*Client)(nil)
)

func New(cfg ai.Config) *Client { return &Client{cfg: cfg} }

func (c *Client) Generate(ctx context.Context, r ai.Request) (ai.Response, error) {
	return api.Generate(ctx, c.cfg, r)
}

// Stream is Generate that also reports progress; see ai.Streamer.
func (c *Client) Stream(ctx context.Context, r ai.Request, on func(ai.Event) error) (ai.Response, error) {
	return api.Stream(ctx, c.cfg, r, on)
}
