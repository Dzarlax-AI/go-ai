package aitest

import (
	"context"
	"errors"
	"sync"

	ai "github.com/Dzarlax-AI/go-ai"
)

// DecisionStep produces the result of one Decide call.
type DecisionStep func(context.Context, ai.DecisionRequest) (ai.DecisionResponse, error)

// Decider is a scripted ai.Decider. Each Decide call consumes the next step. It is safe for concurrent use.
type Decider struct {
	mu       sync.Mutex
	steps    []DecisionStep
	requests []ai.DecisionRequest
}

var _ ai.Decider = (*Decider)(nil)

// NewDecider returns a Decider that plays steps in call order.
func NewDecider(steps ...DecisionStep) *Decider {
	return &Decider{steps: append([]DecisionStep(nil), steps...)}
}

// Decide records a copy of r and runs the next step. Like real providers, it returns invalid_response unless the step
// answers every question.
func (d *Decider) Decide(ctx context.Context, r ai.DecisionRequest) (ai.DecisionResponse, error) {
	d.mu.Lock()
	d.requests = append(d.requests, copyDecisionRequest(r))
	if err := ctx.Err(); err != nil {
		d.mu.Unlock()
		return ai.DecisionResponse{}, contextError(err)
	}
	if len(d.steps) == 0 {
		d.mu.Unlock()
		return ai.DecisionResponse{}, ai.NewError(providerName, "unexpected_call", nil)
	}
	step := d.steps[0]
	d.steps = d.steps[1:]
	d.mu.Unlock()
	resp, err := step(ctx, copyDecisionRequest(r))
	if resp.Provider == "" {
		resp.Provider = providerName
	}
	if err != nil {
		return resp, err
	}
	if resp.Model == "" {
		resp.Model = r.Model
	}
	byName := map[string]ai.Decision{}
	for _, x := range resp.Decisions {
		byName[x.Name] = x
	}
	resp.Decisions = make([]ai.Decision, 0, len(r.Questions))
	for _, q := range r.Questions {
		x, ok := byName[q.Name]
		if !ok || (x.Type != "" && x.Type != q.Type) {
			return ai.DecisionResponse{Provider: resp.Provider, Model: resp.Model}, ai.NewError(providerName, "invalid_response", nil)
		}
		x.Type = q.Type
		resp.Decisions = append(resp.Decisions, x)
	}
	return resp, nil
}

// Decide returns the given decisions, matched to the questions by Name. Type may be left empty.
func Decide(decisions ...ai.Decision) DecisionStep {
	return func(context.Context, ai.DecisionRequest) (ai.DecisionResponse, error) {
		return ai.DecisionResponse{Decisions: decisions}, nil
	}
}

// DecideFail returns err.
func DecideFail(err error) DecisionStep {
	return func(context.Context, ai.DecisionRequest) (ai.DecisionResponse, error) {
		return ai.DecisionResponse{}, err
	}
}

// Requests returns deep copies of every request received, in order.
func (d *Decider) Requests() []ai.DecisionRequest {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := make([]ai.DecisionRequest, len(d.requests))
	for i, r := range d.requests {
		out[i] = copyDecisionRequest(r)
	}
	return out
}

// Remaining reports how many steps have not been used.
func (d *Decider) Remaining() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.steps)
}

func contextError(err error) error {
	e := ai.NewError(providerName, "cancelled", err)
	if errors.Is(err, context.DeadlineExceeded) {
		e.Kind, e.Retryable = "timeout", true
	}
	return e
}

func copyImages(images []ai.Image) []ai.Image {
	if images == nil {
		return nil
	}
	out := make([]ai.Image, len(images))
	for i, img := range images {
		img.Data = copyBytes(img.Data)
		out[i] = img
	}
	return out
}

func copyFiles(files []ai.File) []ai.File {
	if files == nil {
		return nil
	}
	out := make([]ai.File, len(files))
	for i, f := range files {
		f.Data = copyBytes(f.Data)
		out[i] = f
	}
	return out
}

func copyDecisionRequest(r ai.DecisionRequest) ai.DecisionRequest {
	r.Data = copyBytes(r.Data)
	r.Images = copyImages(r.Images)
	r.Files = copyFiles(r.Files)
	if r.Questions != nil {
		questions := make([]ai.Question, len(r.Questions))
		for i, q := range r.Questions {
			q.Options = append([]ai.Option(nil), q.Options...)
			questions[i] = q
		}
		r.Questions = questions
	}
	return r
}
