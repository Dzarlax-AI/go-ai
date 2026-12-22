package responses

import (
	"context"
	"net/url"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

// ListModels performs one request for a page of models. paged says that the provider splits its list into pages.
func (api API) ListModels(ctx context.Context, cfg ai.Config, r ai.ModelsRequest, paged bool) (ai.ModelsResponse, error) {
	out := ai.ModelsResponse{Provider: api.Name}
	if err := transport.ValidateList(cfg, r, api.Name, paged); err != nil {
		return out, err
	}
	endpoint := strings.TrimRight(cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = api.BaseURL
	}
	endpoint += "/models"
	if r.PageToken != "" {
		endpoint += "?after=" + url.QueryEscape(r.PageToken)
	}
	// The providers name their extra fields differently; each one sends only some of them.
	var v struct {
		Data []struct {
			ID              string          `json:"id"`
			Name            transport.Text  `json:"name"`
			Aliases         transport.Texts `json:"aliases"`
			Created         transport.Date  `json:"created"`
			ShutdownDate    transport.Date  `json:"shutdown_date"`
			ContextLength   transport.Limit `json:"context_length"`
			ContextWindow   transport.Limit `json:"context_window"`
			MaxOutputTokens transport.Limit `json:"max_output_tokens"`
		} `json:"data"`
		HasMore bool   `json:"has_more"`
		LastID  string `json:"last_id"`
	}
	headers := map[string]string{"Authorization": "Bearer " + cfg.APIKey}
	id, err := transport.List(ctx, cfg, api.Name, endpoint, headers, &v, api.idHeaders()...)
	out.RequestID = id
	if err != nil {
		return out, err
	}
	out.Models = make([]ai.Model, 0, len(v.Data))
	for _, m := range v.Data {
		window := m.ContextLength.Tokens
		if window == nil {
			window = m.ContextWindow.Tokens
		}
		out.Models = append(out.Models, ai.Model{ID: m.ID, Name: string(m.Name), Aliases: m.Aliases, Created: m.Created.Time,
			Retires: m.ShutdownDate.Time, ContextTokens: window, MaxOutputTokens: m.MaxOutputTokens.Tokens})
	}
	if !paged {
		v.LastID = "" // could not be sent back, so an announced page is an error instead of a list cut short
	}
	return transport.FinishList(out, r, v.Data != nil, v.HasMore, v.LastID)
}
