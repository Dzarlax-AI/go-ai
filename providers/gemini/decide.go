package gemini

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/decisions"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.Decider = (*Client)(nil)

const maxQuestions = 1000

// Decide answers closed questions through the Decisions API, which is in beta. A request that Gemini blocks returns
// every question as refused.
func (c *Client) Decide(ctx context.Context, r ai.DecisionRequest) (ai.DecisionResponse, error) {
	out := ai.DecisionResponse{Provider: name, Model: r.Model}
	if err := transport.ValidateDecision(c.cfg, r, name, false, maxQuestions); err != nil {
		return out, err
	}
	// JSON is documented to be sent as text.
	text := r.Input
	if text == "" {
		text = string(r.Data)
	}
	body := map[string]any{"model": r.Model, "input": text, "questions": decisions.Questions(r.Questions)}
	if len(r.Images)+len(r.Files) > 0 {
		var parts []any
		for _, f := range r.Files {
			kind := "document"
			if transport.IsAudio(f) {
				kind = "audio"
			} else if transport.IsVideo(f) {
				kind = "video"
			}
			parts = append(parts, map[string]any{"type": kind, "mime_type": f.MIME, "data": base64.StdEncoding.EncodeToString(f.Data)})
		}
		for _, img := range r.Images {
			parts = append(parts, map[string]any{"type": "image", "mime_type": img.MIME, "data": base64.StdEncoding.EncodeToString(img.Data)})
		}
		if text != "" {
			parts = append(parts, map[string]any{"type": "text", "text": text})
		}
		body["input"] = parts
	}
	// BaseURL is the models collection; decisions are next to it.
	endpoint := strings.TrimSuffix(strings.TrimRight(c.cfg.BaseURL, "/"), "/models")
	if endpoint == "" {
		endpoint = "https://generativelanguage.googleapis.com/v1beta"
	}
	b, id, err := transport.Do(ctx, c.cfg, name, endpoint+"/decisions", map[string]string{"x-goog-api-key": c.cfg.APIKey}, body, transport.MaxResponse, "x-request-id")
	out.RequestID = id
	if err != nil {
		var e *ai.Error
		if errors.As(err, &e) && e.StatusCode == 400 && e.Code == ai.CodeContentPolicy {
			out.Decisions = decisions.Refuse(r.Questions)
			return out, nil
		}
		return out, err
	}
	var v struct {
		Answers        map[string]json.RawMessage `json:"answers"`
		PromptFeedback struct {
			BlockReason string `json:"block_reason"`
		} `json:"prompt_feedback"`
		Usage struct {
			Input  *int `json:"total_input_tokens"`
			Cached *int `json:"total_cached_tokens"`
			Output *int `json:"total_output_tokens"`
			Total  *int `json:"total_tokens"`
		} `json:"usage"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	out.Usage = ai.Usage{InputTokens: v.Usage.Input, CachedInputTokens: v.Usage.Cached, OutputTokens: v.Usage.Output, TotalTokens: v.Usage.Total}
	if v.PromptFeedback.BlockReason != "" {
		out.Decisions = decisions.Refuse(r.Questions)
		return out, nil
	}
	out.Decisions, err = decisions.Parse(name, r.Questions, v.Answers)
	return out, err
}
