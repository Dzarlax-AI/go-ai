package ai

import (
	"context"
	"time"
)

// ModelLister is implemented by providers that report which models are available.
type ModelLister interface {
	// ListModels performs one request and returns one page. The list is the provider's own, except that OpenRouter is asked
	// only for models with text, embedding or decision output. A listed model may not work with this library, and a model
	// that is not listed may still be available.
	ListModels(ctx context.Context, r ModelsRequest) (ModelsResponse, error)
}

// ModelsRequest asks for one page of a provider's models.
type ModelsRequest struct {
	// PageToken is NextPageToken of the previous response. Empty asks for the first page. Providers that return
	// everything at once accept no token and return an "unsupported" error.
	PageToken string
}

// ModelsResponse is one page of models in the provider's order.
type ModelsResponse struct {
	Provider, RequestID string
	Models              []Model
	// NextPageToken is empty on the last page.
	NextPageToken string
}

// Model is what a provider reports about one of its models. Only ID is always set.
type Model struct {
	// ID is written the way requests expect it. Whether a call accepts the model depends on the model and the provider.
	ID, Name string
	// Aliases are other IDs the provider reports for the same model.
	Aliases []string
	// Created and Retires, the announced shutdown date, are zero if unknown.
	Created, Retires time.Time
	// ContextTokens is the context window, or the input limit where the provider states that instead. Nil means not
	// reported, also for MaxOutputTokens.
	ContextTokens, MaxOutputTokens *int
}
