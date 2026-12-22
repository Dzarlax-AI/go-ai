// Package typesafe implements TypeSafe's System One API, whose Jev models answer closed questions with probabilities.
package typesafe

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/decisions"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

const name = "typesafe"

var idHeaders = []string{"x-typesafe-request-id", "x-request-id"}

// Options turn on features that TypeSafe itself puts behind "danger zone" request headers. They are off by default.
type Options struct {
	// AllowImages permits requests with images.
	AllowImages bool
	// LongContext permits input beyond the standard context size.
	LongContext bool
}

// Client is an ai.Decider for Jev models.
type Client struct {
	cfg  ai.Config
	opts Options
}

var _ ai.Decider = (*Client)(nil)

// New returns a client with the default options. The default endpoint is https://api.typesafe.ai/v1; for data residency
// in the United States set BaseURL to https://api.us.typesafe.ai/v1.
func New(cfg ai.Config) *Client { return NewWithOptions(cfg, Options{}) }

// NewWithOptions returns a client with the given options.
func NewWithOptions(cfg ai.Config, opts Options) *Client { return &Client{cfg: cfg, opts: opts} }

// Decide performs one request. Images must be PNG or JPEG and need Options.AllowImages.
func (c *Client) Decide(ctx context.Context, r ai.DecisionRequest) (ai.DecisionResponse, error) {
	out := ai.DecisionResponse{Provider: name, Model: r.Model}
	if err := transport.ValidateDecision(c.cfg, r, name, false, 0); err != nil {
		return out, err
	}
	if len(r.Files) > 0 {
		return out, transport.Unsupported(name)
	}
	var state any
	switch {
	case r.Input != "":
		state = r.Input
	case len(r.Data) > 0:
		state = r.Data
	}
	body := map[string]any{"model": r.Model, "questions": decisions.Questions(r.Questions)}
	headers := map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}
	if c.opts.LongContext {
		headers["TypeSafe-Danger-Zone-Long-Context"] = "true"
	}
	if len(r.Images) > 0 {
		formats := map[string]string{"image/png": "png", "image/jpeg": "jpeg"}
		var parts []any
		if state != nil {
			parts = append(parts, state)
		}
		assets := map[string]any{}
		// The key of an asset stands for the image wherever it appears in the state, so the input must not contain it.
		random := make([]byte, 12)
		if _, err := rand.Read(random); err != nil {
			return out, ai.NewError(name, "configuration", nil)
		}
		tag := hex.EncodeToString(random)
		for i, img := range r.Images {
			format := formats[img.MIME]
			if !c.opts.AllowImages || format == "" {
				return out, transport.Unsupported(name)
			}
			ref := fmt.Sprintf("image-%s-%d", tag, i+1)
			parts = append(parts, ref)
			assets[ref] = map[string]string{"type": "image", "format": format, "data_base64": base64.StdEncoding.EncodeToString(img.Data)}
		}
		state = parts
		body["assets"] = assets
		headers["TypeSafe-Danger-Zone-Images"] = "true"
	}
	body["state"] = state
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://api.typesafe.ai/v1"
	}
	b, id, err := transport.Do(ctx, c.cfg, name, endpoint+"/systemone", headers, body, transport.MaxResponse, idHeaders...)
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		Model   string                     `json:"model"`
		Answers map[string]json.RawMessage `json:"answers"`
		Usage   struct {
			Input  *int `json:"input_tokens"`
			Output *int `json:"output_tokens"`
		} `json:"usage"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	if v.Model != "" {
		out.Model = v.Model
	}
	out.Usage = ai.Usage{InputTokens: v.Usage.Input, OutputTokens: v.Usage.Output}
	out.Decisions, err = decisions.Parse(name, r.Questions, v.Answers)
	return out, err
}
