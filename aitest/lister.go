package aitest

import (
	"context"
	"slices"
	"sync"

	ai "github.com/Dzarlax-AI/go-ai"
)

// ListStep produces the result of one ListModels call.
type ListStep func(context.Context, ai.ModelsRequest) (ai.ModelsResponse, error)

// Lister is a scripted ai.ModelLister. Each ListModels call consumes the next step. It is safe for concurrent use.
type Lister struct {
	mu       sync.Mutex
	steps    []ListStep
	requests []ai.ModelsRequest
}

var _ ai.ModelLister = (*Lister)(nil)

// NewLister returns a Lister that plays steps in call order.
func NewLister(steps ...ListStep) *Lister {
	return &Lister{steps: append([]ListStep(nil), steps...)}
}

// ListModels records r and runs the next step.
func (l *Lister) ListModels(ctx context.Context, r ai.ModelsRequest) (ai.ModelsResponse, error) {
	l.mu.Lock()
	l.requests = append(l.requests, r)
	if err := ctx.Err(); err != nil {
		l.mu.Unlock()
		return ai.ModelsResponse{}, contextError(err)
	}
	if len(l.steps) == 0 {
		l.mu.Unlock()
		return ai.ModelsResponse{}, ai.NewError(providerName, "unexpected_call", nil)
	}
	step := l.steps[0]
	l.steps = l.steps[1:]
	l.mu.Unlock()
	resp, err := step(ctx, r)
	if resp.Provider == "" {
		resp.Provider = providerName
	}
	return resp, err
}

// Models returns a step that answers with models as the only page.
func Models(models ...ai.Model) ListStep {
	models = copyModels(models)
	return func(context.Context, ai.ModelsRequest) (ai.ModelsResponse, error) {
		return ai.ModelsResponse{Models: copyModels(models)}, nil
	}
}

// ListFail returns a step that fails with err.
func ListFail(err error) ListStep {
	return func(context.Context, ai.ModelsRequest) (ai.ModelsResponse, error) {
		return ai.ModelsResponse{}, err
	}
}

// Requests returns copies of every request received, in order.
func (l *Lister) Requests() []ai.ModelsRequest {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]ai.ModelsRequest(nil), l.requests...)
}

// Remaining reports how many steps have not been used.
func (l *Lister) Remaining() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.steps)
}

func copyModels(models []ai.Model) []ai.Model {
	out := slices.Clone(models)
	for i, m := range out {
		out[i].Aliases = slices.Clone(m.Aliases)
		out[i].ContextTokens = copyInt(m.ContextTokens)
		out[i].MaxOutputTokens = copyInt(m.MaxOutputTokens)
	}
	return out
}

func copyInt(p *int) *int {
	if p == nil {
		return nil
	}
	n := *p
	return &n
}
