package responses

import (
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

// providerTool encodes a tool that the provider runs itself.
func (api API) providerTool(t ai.ProviderTool) map[string]any {
	switch t.Type {
	case ai.ProviderCodeExecution:
		tool := map[string]any{"type": "code_interpreter"}
		if api.Container {
			tool["container"] = map[string]any{"type": "auto"}
		}
		return tool
	case ai.ProviderMCP:
		tool := map[string]any{"type": "mcp", "server_label": t.MCP.Name, "server_url": t.MCP.URL, "allowed_tools": t.MCP.AllowedTools}
		if t.MCP.AuthToken != "" {
			tool["authorization"] = t.MCP.AuthToken
		}
		if api.Approval {
			// The caller has approved the listed tools by listing them.
			tool["require_approval"] = "never"
		}
		return tool
	}
	kind := string(t.Type)
	if s, ok := api.ToolTypes[t.Type]; ok {
		kind = s
	}
	tool := map[string]any{"type": kind}
	if len(t.AllowedDomains) > 0 {
		tool["filters"] = map[string]any{"allowed_domains": t.AllowedDomains}
	} else if len(t.BlockedDomains) > 0 {
		tool["filters"] = map[string]any{api.BlockedKey: t.BlockedDomains}
	}
	return tool
}

// citations collects the URL citations of the answer. Their indexes count characters within one text part.
func citations(items []json.RawMessage) []ai.Citation {
	var out []ai.Citation
	base := 0
	for _, raw := range items {
		var item struct {
			Type    string `json:"type"`
			Content []struct {
				Type        string            `json:"type"`
				Text        string            `json:"text"`
				Annotations []json.RawMessage `json:"annotations"`
			} `json:"content"`
		}
		if json.Unmarshal(raw, &item) != nil || item.Type != "message" && item.Type != "" {
			continue
		}
		for _, part := range item.Content {
			if part.Type != "output_text" {
				continue
			}
			index := transport.NewCharIndex(part.Text)
			for _, raw := range part.Annotations {
				var a struct {
					Type  string `json:"type"`
					URL   string `json:"url"`
					Title string `json:"title"`
					Start int    `json:"start_index"`
					End   int    `json:"end_index"`
				}
				if json.Unmarshal(raw, &a) != nil || a.Type != "url_citation" || a.URL == "" {
					continue
				}
				c := ai.Citation{URL: a.URL, Title: a.Title}
				if start, end := index.Bytes(a.Start, a.End); end > 0 {
					c.Start, c.End = base+start, base+end
					if strings.HasPrefix(part.Text[start:end], "[["+a.Title+"]](") {
						c.Title = "" // xAI repeats the number of its link here
					}
				}
				out = append(out, c)
			}
			base += len(part.Text)
		}
	}
	return out
}
