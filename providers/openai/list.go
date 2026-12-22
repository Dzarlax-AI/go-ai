package openai

import (
	"context"

	ai "github.com/Dzarlax-AI/go-ai"
)

var _ ai.ModelLister = (*Client)(nil)

// ListModels returns the models the key can use. The list also holds image, speech and other models that this library
// cannot call, without marking them, and reports no names or token limits. It is paged only if the API splits it.
func (c *Client) ListModels(ctx context.Context, r ai.ModelsRequest) (ai.ModelsResponse, error) {
	return api.ListModels(ctx, c.cfg, r, true)
}
