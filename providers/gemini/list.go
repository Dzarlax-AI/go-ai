package gemini

import (
	"context"
	"net/url"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.ModelLister = (*Client)(nil)

// ListModels returns a page of up to 1,000 models. IDs come without the "models/" prefix the API puts on them, and
// ContextTokens is the input limit. A custom BaseURL is the models collection itself, so only the query is added to it.
func (c *Client) ListModels(ctx context.Context, r ai.ModelsRequest) (ai.ModelsResponse, error) {
	out := ai.ModelsResponse{Provider: name}
	if err := transport.ValidateList(c.cfg, r, name, true); err != nil {
		return out, err
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://generativelanguage.googleapis.com/v1beta/models"
	}
	endpoint += "?pageSize=1000"
	if r.PageToken != "" {
		endpoint += "&pageToken=" + url.QueryEscape(r.PageToken)
	}
	var v struct {
		Models []struct {
			Name             string          `json:"name"`
			DisplayName      transport.Text  `json:"displayName"`
			InputTokenLimit  transport.Limit `json:"inputTokenLimit"`
			OutputTokenLimit transport.Limit `json:"outputTokenLimit"`
		} `json:"models"`
		NextPageToken string `json:"nextPageToken"`
	}
	id, err := transport.List(ctx, c.cfg, name, endpoint, map[string]string{"x-goog-api-key": c.cfg.APIKey}, &v, "x-request-id")
	out.RequestID = id
	if err != nil {
		return out, err
	}
	out.Models = make([]ai.Model, 0, len(v.Models))
	for _, m := range v.Models {
		out.Models = append(out.Models, ai.Model{ID: strings.TrimPrefix(m.Name, "models/"), Name: string(m.DisplayName),
			ContextTokens: m.InputTokenLimit.Tokens, MaxOutputTokens: m.OutputTokenLimit.Tokens})
	}
	return transport.FinishList(out, r, v.Models != nil, v.NextPageToken != "", v.NextPageToken)
}
