package anthropic

import (
	"context"
	"net/url"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.ModelLister = (*Client)(nil)

// ListModels returns a page of up to 1,000 models. ContextTokens is the input limit the API states. An unknown release
// date, which the API reports as the epoch, reads as zero.
func (c *Client) ListModels(ctx context.Context, r ai.ModelsRequest) (ai.ModelsResponse, error) {
	out := ai.ModelsResponse{Provider: name}
	if err := transport.ValidateList(c.cfg, r, name, true); err != nil {
		return out, err
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://api.anthropic.com/v1"
	}
	// The default page holds only 20 models.
	endpoint += "/models?limit=1000"
	if r.PageToken != "" {
		endpoint += "&after_id=" + url.QueryEscape(r.PageToken)
	}
	var v struct {
		Data []struct {
			ID             string          `json:"id"`
			DisplayName    transport.Text  `json:"display_name"`
			CreatedAt      transport.Date  `json:"created_at"`
			RetiresAt      transport.Date  `json:"retires_at"`
			MaxInputTokens transport.Limit `json:"max_input_tokens"`
			MaxTokens      transport.Limit `json:"max_tokens"`
		} `json:"data"`
		HasMore bool   `json:"has_more"`
		LastID  string `json:"last_id"`
	}
	headers := map[string]string{"x-api-key": c.cfg.APIKey, "anthropic-version": version}
	id, err := transport.List(ctx, c.cfg, name, endpoint, headers, &v, "request-id")
	out.RequestID = id
	if err != nil {
		return out, err
	}
	out.Models = make([]ai.Model, 0, len(v.Data))
	for _, m := range v.Data {
		out.Models = append(out.Models, ai.Model{ID: m.ID, Name: string(m.DisplayName), Created: m.CreatedAt.Time,
			Retires: m.RetiresAt.Time, ContextTokens: m.MaxInputTokens.Tokens, MaxOutputTokens: m.MaxTokens.Tokens})
	}
	return transport.FinishList(out, r, v.Data != nil, v.HasMore, v.LastID)
}
