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
	NoGIF:             true,
	SeparateReasoning: true,
}

type Client struct{ cfg ai.Config }

func New(cfg ai.Config) *Client { return &Client{cfg: cfg} }

func (c *Client) Generate(ctx context.Context, r ai.Request) (ai.Response, error) {
	return api.Generate(ctx, c.cfg, r)
}
