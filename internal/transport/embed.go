package transport

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode/utf8"

	ai "github.com/Dzarlax-AI/go-ai"
)

// MaxEmbeddingResponse is the response cap for embeddings: a full batch of long vectors does not fit MaxResponse.
const MaxEmbeddingResponse = 64 << 20

const maxInputs = 2048

// ValidateEmbedding rejects malformed embedding requests before any network activity. routed accepts model IDs with a
// vendor prefix.
func ValidateEmbedding(cfg ai.Config, r ai.EmbedRequest, provider string, routed bool) error {
	model := modelID
	if routed {
		model = routedModelID
	}
	if err := validateConfig(cfg, r.Model, provider, model); err != nil {
		return err
	}
	bad := ai.NewError(provider, "invalid_request", nil)
	if len(r.Inputs) == 0 || len(r.Inputs) > maxInputs {
		return bad
	}
	for _, s := range r.Inputs {
		if strings.TrimSpace(s) == "" || !utf8.ValidString(s) {
			return bad
		}
	}
	if r.Purpose != "" && r.Purpose != ai.EmbedQuery && r.Purpose != ai.EmbedDocument {
		return bad
	}
	if r.Dimensions != nil && *r.Dimensions <= 0 {
		return ai.NewError(provider, "invalid_options", nil)
	}
	return nil
}

// EmbeddingItem is one vector of an OpenAI-style embeddings response.
type EmbeddingItem struct {
	Index     *int            `json:"index"`
	Embedding json.RawMessage `json:"embedding"`
}

// IndexedVectors returns the vectors of items in the order of their indexes. There must be one valid vector for each of
// the request's inputs.
func IndexedVectors(provider string, r ai.EmbedRequest, items []EmbeddingItem) ([][]float32, error) {
	if len(items) != len(r.Inputs) {
		return nil, ai.NewError(provider, "invalid_response", nil)
	}
	raw := make([]json.RawMessage, len(items))
	for _, x := range items {
		if x.Index == nil || *x.Index < 0 || *x.Index >= len(raw) || raw[*x.Index] != nil {
			return nil, ai.NewError(provider, "invalid_response", nil)
		}
		raw[*x.Index] = x.Embedding
	}
	return Vectors(provider, r, raw)
}

// Vectors decodes one JSON array per input. All must be non-empty, of the same length, which is Dimensions if set, and
// hold only numbers that fit a finite float32.
func Vectors(provider string, r ai.EmbedRequest, raw []json.RawMessage) ([][]float32, error) {
	bad := ai.NewError(provider, "invalid_response", nil)
	if len(raw) != len(r.Inputs) {
		return nil, bad
	}
	out := make([][]float32, len(raw))
	for i, b := range raw {
		// encoding/json reads a null element as zero, so it is rejected here; out-of-range numbers fail to decode.
		if bytes.Contains(b, []byte("null")) || json.Unmarshal(b, &out[i]) != nil || len(out[i]) == 0 ||
			len(out[i]) != len(out[0]) || r.Dimensions != nil && len(out[i]) != *r.Dimensions {
			return nil, bad
		}
	}
	return out, nil
}
