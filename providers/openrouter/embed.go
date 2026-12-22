package openrouter

import (
	"context"
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.Embedder = (*Client)(nil)

// Embed returns one vector per input. Purpose is sent as input_type.
func (c *Client) Embed(ctx context.Context, r ai.EmbedRequest) (ai.EmbedResponse, error) {
	out := ai.EmbedResponse{Provider: name, Model: r.Model}
	if err := transport.ValidateEmbedding(c.cfg, r, name, true); err != nil {
		return out, err
	}
	body := map[string]any{"model": r.Model, "input": r.Inputs, "encoding_format": "float"}
	if r.Dimensions != nil {
		body["dimensions"] = *r.Dimensions
	}
	if r.Purpose != "" {
		// The values are the upstream model's own; Perplexity documents the short form.
		kind := string(r.Purpose)
		if !strings.HasPrefix(r.Model, "perplexity/") {
			kind = "search_" + kind
		}
		body["input_type"] = kind
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://openrouter.ai/api/v1"
	}
	b, id, err := transport.Do(ctx, c.cfg, name, endpoint+"/embeddings", map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}, body, transport.MaxEmbeddingResponse, "x-generation-id", "x-request-id")
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		ID    string                    `json:"id"`
		Model string                    `json:"model"`
		Error *apiError                 `json:"error"`
		Data  []transport.EmbeddingItem `json:"data"`
		Usage struct {
			Input *int `json:"prompt_tokens"`
			Total *int `json:"total_tokens"`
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
	out.Usage = ai.Usage{InputTokens: v.Usage.Input, TotalTokens: v.Usage.Total}
	out.Vectors, err = transport.IndexedVectors(name, r, v.Data)
	return out, err
}
