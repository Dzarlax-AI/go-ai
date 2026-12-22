// Package xai implements the xAI (Grok) Responses API: text, structured output, conversations and function calling.
package xai

import (
	"context"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/responses"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

// Grok always enforces schemas, so there is no strict flag to send. No Grok model documents minimal or max effort.
var api = responses.API{
	Name:    "xai",
	BaseURL: "https://api.grok.com/v1",
	Schema:  transport.XAISchema,
	Include: []string{"reasoning.encrypted_content"},
	Efforts: map[ai.Effort]bool{ai.EffortNone: true, ai.EffortLow: true, ai.EffortMedium: true, ai.EffortHigh: true,
		ai.EffortXHigh: true},
	Tools: transport.ProviderTools{Types: map[ai.ProviderToolType]bool{ai.ProviderWebSearch: true, ai.ProviderCodeExecution: true,
		ai.ProviderXSearch: true, ai.ProviderMCP: true}, MaxDomains: 5},
	BlockedKey:        "excluded_domains",
	NoGIF:             true,
	SeparateReasoning: true,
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
