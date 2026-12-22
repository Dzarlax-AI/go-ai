package openrouter

import (
	"context"
	"encoding/json"
	"net/url"
	"strconv"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.ModelLister = (*Client)(nil)

// ListModels returns the models with text, embedding or decision output that the account's privacy settings and
// guardrails allow. It asks /models/user, because /models does not check the key. A PageToken is an offset into the list.
func (c *Client) ListModels(ctx context.Context, r ai.ModelsRequest) (ai.ModelsResponse, error) {
	out := ai.ModelsResponse{Provider: name}
	if err := transport.ValidateList(c.cfg, r, name, true); err != nil {
		return out, err
	}
	current := offset(r.PageToken)
	if r.PageToken != "" && current == 0 {
		return out, ai.NewError(name, "invalid_request", nil)
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://openrouter.ai/api/v1"
	}
	endpoint += "/models/user?output_modalities=text,embeddings,decisions"
	if r.PageToken != "" {
		endpoint += "&offset=" + r.PageToken + "&limit=1000"
	}
	var v struct {
		Error json.RawMessage `json:"error"`
		Data  []struct {
			ID             string          `json:"id"`
			Name           transport.Text  `json:"name"`
			Created        transport.Date  `json:"created"`
			ExpirationDate transport.Date  `json:"expiration_date"`
			ContextLength  transport.Limit `json:"context_length"`
			TopProvider    struct {
				MaxCompletionTokens transport.Limit `json:"max_completion_tokens"`
			} `json:"top_provider"`
		} `json:"data"`
		Links struct {
			Next *string `json:"next"`
		} `json:"links"`
	}
	headers := map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}
	id, err := transport.List(ctx, c.cfg, name, endpoint, headers, &v, "x-generation-id", "x-request-id")
	out.RequestID = id
	if err != nil {
		return out, err
	}
	if len(v.Error) > 0 && string(v.Error) != "null" {
		var e apiError
		_ = json.Unmarshal(v.Error, &e) // an unreadable error counts as 502
		detail, _ := json.Marshal(map[string]any{"error": v.Error})
		return out, transport.StatusError(name, e.status(), out.RequestID, detail)
	}
	out.Models = make([]ai.Model, 0, len(v.Data))
	for _, m := range v.Data {
		out.Models = append(out.Models, ai.Model{ID: m.ID, Name: string(m.Name), Created: m.Created.Time, Retires: m.ExpirationDate.Time,
			ContextTokens: m.ContextLength.Tokens, MaxOutputTokens: m.TopProvider.MaxCompletionTokens.Tokens})
	}
	next := ""
	if v.Links.Next != nil {
		// Only the offset is taken: the link itself must not decide where the key is sent. It has to grow, so that a
		// caller's loop ends.
		if u, err := url.Parse(*v.Links.Next); err == nil && offset(u.Query().Get("offset")) > current {
			next = u.Query().Get("offset")
		}
	}
	return transport.FinishList(out, r, v.Data != nil, v.Links.Next != nil, next)
}

// offset returns s as a positive integer, or 0 if it is not one.
func offset(s string) uint64 {
	n, err := strconv.ParseUint(s, 10, 63)
	if err != nil {
		return 0
	}
	return n
}
