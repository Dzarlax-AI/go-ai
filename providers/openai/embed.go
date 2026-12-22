package openai

import (
	"context"
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.Embedder = (*Client)(nil)

// Embed returns one vector per input. The API has no setting for Purpose.
func (c *Client) Embed(ctx context.Context, r ai.EmbedRequest) (ai.EmbedResponse, error) {
	out := ai.EmbedResponse{Provider: api.Name, Model: r.Model}
	if err := transport.ValidateEmbedding(c.cfg, r, api.Name, false); err != nil {
		return out, err
	}
	if r.Purpose != "" {
		return out, transport.Unsupported(api.Name)
	}
	body := map[string]any{"model": r.Model, "input": r.Inputs, "encoding_format": "float"}
	if r.Dimensions != nil {
		body["dimensions"] = *r.Dimensions
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = api.BaseURL
	}
	b, id, err := transport.Do(ctx, c.cfg, api.Name, endpoint+"/embeddings", map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}, body, transport.MaxEmbeddingResponse, "x-request-id")
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		Model string                    `json:"model"`
		Data  []transport.EmbeddingItem `json:"data"`
		Usage struct {
			Input *int `json:"prompt_tokens"`
			Total *int `json:"total_tokens"`
		} `json:"usage"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(api.Name, "invalid_response", nil)
	}
	if v.Model != "" {
		out.Model = v.Model
	}
	out.Usage = ai.Usage{InputTokens: v.Usage.Input, TotalTokens: v.Usage.Total}
	out.Vectors, err = transport.IndexedVectors(api.Name, r, v.Data)
	return out, err
}
