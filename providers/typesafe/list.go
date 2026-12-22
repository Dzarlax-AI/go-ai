package typesafe

import (
	"context"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.ModelLister = (*Client)(nil)

// ListModels returns the names the key can use as models, which are aliases such as "jev-latest" and not versions.
// Created is the release date; the API reports no other details. It has no pages, so a PageToken is unsupported.
func (c *Client) ListModels(ctx context.Context, r ai.ModelsRequest) (ai.ModelsResponse, error) {
	out := ai.ModelsResponse{Provider: name}
	if err := transport.ValidateList(c.cfg, r, name, false); err != nil {
		return out, err
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://api.typesafe.ai/v1"
	}
	var v struct {
		Models []struct {
			Name        string         `json:"name"`
			ReleaseDate transport.Date `json:"release_date"`
		} `json:"models"`
	}
	headers := map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}
	id, err := transport.List(ctx, c.cfg, name, endpoint+"/models", headers, &v, idHeaders...)
	out.RequestID = id
	if err != nil {
		return out, err
	}
	out.Models = make([]ai.Model, 0, len(v.Models))
	for _, m := range v.Models {
		out.Models = append(out.Models, ai.Model{ID: m.Name, Created: m.ReleaseDate.Time})
	}
	return transport.FinishList(out, r, v.Models != nil, false, "")
}
