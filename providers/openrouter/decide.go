package openrouter

import (
	"context"
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/decisions"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.Decider = (*Client)(nil)

// Decide answers closed questions through the Decisions API, with Jev or another decision model.
func (c *Client) Decide(ctx context.Context, r ai.DecisionRequest) (ai.DecisionResponse, error) {
	out := ai.DecisionResponse{Provider: name, Model: r.Model}
	if err := transport.ValidateDecision(c.cfg, r, name, true, 0); err != nil {
		return out, err
	}
	if len(r.Files) > 0 {
		return out, transport.Unsupported(name)
	}
	var state any
	switch {
	case r.Input != "":
		state = r.Input
	case len(r.Data) > 0:
		state = r.Data
	}
	if len(r.Images) > 0 {
		var parts []any
		if state != nil {
			parts = append(parts, state)
		}
		for _, img := range r.Images {
			// Only PNG and JPEG are documented for decisions.
			if img.MIME != "image/png" && img.MIME != "image/jpeg" {
				return out, transport.Unsupported(name)
			}
			parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]any{"url": transport.DataURL(img)}})
		}
		state = parts
	}
	body := map[string]any{"model": r.Model, "state": state, "questions": decisions.Questions(r.Questions)}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://openrouter.ai/api/v1"
	}
	b, id, err := transport.Do(ctx, c.cfg, name, endpoint+"/decisions", map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}, body, transport.MaxResponse, "x-generation-id", "x-request-id")
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		ID      string                     `json:"id"`
		Model   string                     `json:"model"`
		Error   *apiError                  `json:"error"`
		Answers map[string]json.RawMessage `json:"answers"`
		Usage   struct {
			Input   *int `json:"input_tokens"`
			Output  *int `json:"output_tokens"`
			Details struct {
				Cached *int `json:"cached_tokens"`
			} `json:"input_tokens_details"`
		} `json:"usage"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	if out.RequestID == "" {
		out.RequestID = transport.SafeID(v.ID)
	}
	if v.Error != nil {
		return out, transport.StatusError(name, v.Error.status(), out.RequestID, b)
	}
	if v.Model != "" {
		out.Model = v.Model
	}
	out.Usage = ai.Usage{InputTokens: v.Usage.Input, CachedInputTokens: v.Usage.Details.Cached, OutputTokens: v.Usage.Output}
	out.Decisions, err = decisions.Parse(name, r.Questions, v.Answers)
	return out, err
}
