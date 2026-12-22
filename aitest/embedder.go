package aitest

import (
	"context"
	"sync"

	ai "github.com/Dzarlax-AI/go-ai"
)

// EmbedStep produces the result of one Embed call.
type EmbedStep func(context.Context, ai.EmbedRequest) (ai.EmbedResponse, error)

// Embedder is a scripted ai.Embedder. Each Embed call consumes the next step. It is safe for concurrent use.
type Embedder struct {
	mu       sync.Mutex
	steps    []EmbedStep
	requests []ai.EmbedRequest
}

var _ ai.Embedder = (*Embedder)(nil)

// NewEmbedder returns an Embedder that plays steps in call order.
func NewEmbedder(steps ...EmbedStep) *Embedder {
	return &Embedder{steps: append([]EmbedStep(nil), steps...)}
}

// Embed records a copy of r and runs the next step. Like real providers, it returns invalid_response unless the step
// returns one vector per input.
func (e *Embedder) Embed(ctx context.Context, r ai.EmbedRequest) (ai.EmbedResponse, error) {
	e.mu.Lock()
	e.requests = append(e.requests, copyEmbedRequest(r))
	if err := ctx.Err(); err != nil {
		e.mu.Unlock()
		return ai.EmbedResponse{}, contextError(err)
	}
	if len(e.steps) == 0 {
		e.mu.Unlock()
		return ai.EmbedResponse{}, ai.NewError(providerName, "unexpected_call", nil)
	}
	step := e.steps[0]
	e.steps = e.steps[1:]
	e.mu.Unlock()
	resp, err := step(ctx, copyEmbedRequest(r))
	if resp.Provider == "" {
		resp.Provider = providerName
	}
	if err != nil {
		return resp, err
	}
	if resp.Model == "" {
		resp.Model = r.Model
	}
	if len(resp.Vectors) != len(r.Inputs) {
		return ai.EmbedResponse{Provider: resp.Provider, Model: resp.Model}, ai.NewError(providerName, "invalid_response", nil)
	}
	return resp, nil
}

// Embeddings returns a step that answers with vectors, in the order of the inputs.
func Embeddings(vectors ...[]float32) EmbedStep {
	vectors = copyVectors(vectors)
	return func(context.Context, ai.EmbedRequest) (ai.EmbedResponse, error) {
		return ai.EmbedResponse{Vectors: copyVectors(vectors)}, nil
	}
}

// EmbedFail returns a step that fails with err.
func EmbedFail(err error) EmbedStep {
	return func(context.Context, ai.EmbedRequest) (ai.EmbedResponse, error) {
		return ai.EmbedResponse{}, err
	}
}

// Requests returns deep copies of every request received, in order.
func (e *Embedder) Requests() []ai.EmbedRequest {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([]ai.EmbedRequest, len(e.requests))
	for i, r := range e.requests {
		out[i] = copyEmbedRequest(r)
	}
	return out
}

// Remaining reports how many steps have not been used.
func (e *Embedder) Remaining() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.steps)
}

func copyVectors(vectors [][]float32) [][]float32 {
	if vectors == nil {
		return nil
	}
	out := make([][]float32, len(vectors))
	for i, v := range vectors {
		out[i] = append([]float32(nil), v...)
	}
	return out
}

func copyEmbedRequest(r ai.EmbedRequest) ai.EmbedRequest {
	r.Inputs = append([]string(nil), r.Inputs...)
	if r.Dimensions != nil {
		d := *r.Dimensions
		r.Dimensions = &d
	}
	return r
}
