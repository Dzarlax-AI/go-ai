package ai

import "context"

// Embedder is implemented by providers that turn text into vectors.
type Embedder interface {
	Embed(ctx context.Context, r EmbedRequest) (EmbedResponse, error)
}

// EmbedPurpose says what the vectors are for. Models that distinguish queries from documents give better results when
// both sides state their purpose.
type EmbedPurpose string

const (
	// EmbedQuery marks search queries.
	EmbedQuery EmbedPurpose = "query"
	// EmbedDocument marks the texts to be searched.
	EmbedDocument EmbedPurpose = "document"
)

// EmbedRequest asks for one vector per input.
type EmbedRequest struct {
	Model  string
	Inputs []string
	// Dimensions shortens the vectors if the model supports it. Nil keeps the model's default.
	Dimensions *int
	// Purpose is optional; empty means unspecified. Providers without such a setting return an "unsupported" error.
	Purpose EmbedPurpose
}

// EmbedResponse holds one vector for every input, in the order of the inputs.
type EmbedResponse struct {
	Provider, Model, RequestID string
	Vectors                    [][]float32
	Usage                      Usage
}
