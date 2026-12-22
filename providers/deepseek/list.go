package deepseek

import (
	"context"

	ai "github.com/Dzarlax-AI/go-ai"
)

var _ ai.ModelLister = (*Client)(nil)

// ListModels returns the models the key can use. The API has no pages, so a PageToken is unsupported. Options do not
// affect the list.
func (c *Client) ListModels(ctx context.Context, r ai.ModelsRequest) (ai.ModelsResponse, error) {
	return api.ListModels(ctx, c.cfg, r, false)
}
