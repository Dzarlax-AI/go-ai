package gemini

import (
	"context"
	"encoding/json"
	"maps"
	"math"
	"net/url"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.Embedder = (*Client)(nil)

// fullDimensions is the only size at which gemini-embedding-001 returns normalized vectors.
const fullDimensions = 3072

// Embed returns one vector per input. How Purpose is expressed depends on the model: gemini-embedding-001 takes a task
// type and gemini-embedding-2 a text prefix; other models do not support it.
func (c *Client) Embed(ctx context.Context, r ai.EmbedRequest) (ai.EmbedResponse, error) {
	out := ai.EmbedResponse{Provider: name, Model: r.Model}
	if err := transport.ValidateEmbedding(c.cfg, r, name, false); err != nil {
		return out, err
	}
	old := strings.HasPrefix(r.Model, "gemini-embedding-001")
	config := map[string]any{}
	if r.Dimensions != nil {
		config["outputDimensionality"] = *r.Dimensions
	}
	prefix := ""
	switch {
	case r.Purpose == "":
	case old:
		config["taskType"] = "RETRIEVAL_" + strings.ToUpper(string(r.Purpose))
	case strings.HasPrefix(r.Model, "gemini-embedding-2"):
		prefix = "task: search result | query: "
		if r.Purpose == ai.EmbedDocument {
			prefix = "title: none | text: "
		}
	default:
		return out, transport.Unsupported(name)
	}
	requests := make([]any, len(r.Inputs))
	for i, text := range r.Inputs {
		req := map[string]any{"model": "models/" + r.Model, "content": map[string]any{"parts": []any{map[string]string{"text": prefix + text}}}}
		switch {
		case old: // ignores embedContentConfig without an error
			maps.Copy(req, config)
		case len(config) > 0:
			req["embedContentConfig"] = config
		}
		requests[i] = req
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://generativelanguage.googleapis.com/v1beta/models"
	}
	endpoint += "/" + url.PathEscape(r.Model) + ":batchEmbedContents"
	b, id, err := transport.Do(ctx, c.cfg, name, endpoint, map[string]string{"x-goog-api-key": c.cfg.APIKey}, map[string]any{"requests": requests}, transport.MaxEmbeddingResponse, "x-request-id")
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		Embeddings []struct {
			Values json.RawMessage `json:"values"`
		} `json:"embeddings"`
		Usage struct {
			Input *int `json:"promptTokenCount"`
		} `json:"usageMetadata"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	out.Usage = ai.Usage{InputTokens: v.Usage.Input}
	raw := make([]json.RawMessage, len(v.Embeddings))
	for i, e := range v.Embeddings {
		raw[i] = e.Values
	}
	vectors, err := transport.Vectors(name, r, raw)
	if err != nil {
		return out, err
	}
	if old && len(vectors[0]) < fullDimensions {
		for _, vector := range vectors {
			if !normalize(vector) {
				return out, ai.NewError(name, "invalid_response", nil)
			}
		}
	}
	out.Vectors = vectors
	return out, nil
}

// normalize divides v by its L2 norm. It reports false for a zero vector.
func normalize(v []float32) bool {
	sum := 0.0
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return false
	}
	norm := math.Sqrt(sum)
	for i, x := range v {
		v[i] = float32(float64(x) / norm)
	}
	return true
}
