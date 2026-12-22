package anthropic

import (
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
)

const mcpBeta = "mcp-client-2026-11-21"

// providerTool encodes a tool that Claude's API runs. The web tools are the basic versions: they need no code
// execution and stay eligible for zero data retention.
func providerTool(t ai.ProviderTool) map[string]any {
	var tool map[string]any
	switch t.Type {
	case ai.ProviderMCP:
		configs := map[string]any{}
		for _, allowed := range t.MCP.AllowedTools {
			configs[allowed] = map[string]any{"enabled": true}
		}
		return map[string]any{"type": "mcp_toolset", "mcp_server_name": t.MCP.Name, "default_config": map[string]any{"enabled": false}, "configs": configs}
	case ai.ProviderCodeExecution:
		return map[string]any{"type": "code_execution_20250825", "name": "code_execution"}
	case ai.ProviderWebFetch:
		tool = map[string]any{"type": "web_fetch_20250910", "name": "web_fetch"}
	default:
		tool = map[string]any{"type": "web_search_20250305", "name": "web_search"}
	}
	if len(t.AllowedDomains) > 0 {
		tool["allowed_domains"] = t.AllowedDomains
	}
	if len(t.BlockedDomains) > 0 {
		tool["blocked_domains"] = t.BlockedDomains
	}
	return tool
}

func mcpServer(s ai.MCPServer) map[string]any {
	server := map[string]any{"type": "url", "name": s.Name, "url": s.URL}
	if s.AuthToken != "" {
		server["authorization_token"] = s.AuthToken
	}
	return server
}

// citations collects the web sources of the answer. Claude attaches them to the text block they support.
func citations(blocks []json.RawMessage) []ai.Citation {
	var out []ai.Citation
	n := 0
	for _, raw := range blocks {
		var blk struct {
			Type      string `json:"type"`
			Text      string `json:"text"`
			Citations []struct {
				URL   string `json:"url"`
				Title string `json:"title"`
				Cited string `json:"cited_text"`
			} `json:"citations"`
		}
		if json.Unmarshal(raw, &blk) != nil || blk.Type != "text" {
			continue
		}
		for _, c := range blk.Citations {
			if c.URL != "" {
				out = append(out, ai.Citation{URL: c.URL, Title: c.Title, CitedText: c.Cited, Start: n, End: n + len(blk.Text)})
			}
		}
		n += len(blk.Text)
	}
	return out
}

// planReplay returns, for each message, the saved turn to send back, or nil if the message is rebuilt from its fields.
//
// A call of Claude's own tool can be open at the end of a turn: its result then starts the next assistant turn. The
// API rejects a call without its result and a result without its call, and accepts an open call only while the turn
// goes on. Turns linked this way are therefore replayed together or not at all.
func planReplay(messages []ai.Message) []*savedTurn {
	plan := make([]*savedTurn, len(messages))
	for i, m := range messages {
		if m.Role == ai.RoleAssistant {
			if turn, ok := replayed(m); ok {
				plan[i] = &turn
			}
		}
	}
	for i := 0; i < len(messages); i++ {
		if messages[i].Role != ai.RoleAssistant {
			continue
		}
		first, valid := i, true
		var open map[string]bool
		for {
			if plan[i] == nil {
				valid, open = false, nil
			} else {
				var ok bool
				open, ok = openCalls(plan[i].Content, open)
				valid = valid && ok
			}
			next := i + 1
			for next < len(messages) && messages[next].Role == ai.RoleTool {
				next++
			}
			if next == len(messages) {
				break
			}
			linked := len(open) > 0
			if messages[next].Role == ai.RoleAssistant {
				if !linked && plan[next] != nil {
					_, complete := openCalls(plan[next].Content, nil)
					linked = !complete
				}
				if linked {
					i = next
					continue
				}
			} else if linked {
				valid = false // the user went on without the result
			}
			break
		}
		if !valid {
			for j := first; j <= i; j++ {
				plan[j] = nil
			}
		}
	}
	return plan
}

// openCalls returns the calls of Claude's own tools that have no result yet, given those open before blocks. ok is
// false if a result has no call.
func openCalls(blocks []json.RawMessage, before map[string]bool) (open map[string]bool, ok bool) {
	open = map[string]bool{}
	for id := range before {
		open[id] = true
	}
	for _, raw := range blocks {
		var blk struct {
			Type  string `json:"type"`
			ID    string `json:"id"`
			UseID string `json:"tool_use_id"`
		}
		if json.Unmarshal(raw, &blk) != nil {
			continue
		}
		switch {
		case blk.Type == "server_tool_use" || blk.Type == "mcp_tool_use":
			open[blk.ID] = true
		case strings.HasSuffix(blk.Type, "_tool_result"):
			if !open[blk.UseID] {
				return open, false
			}
			delete(open, blk.UseID)
		}
	}
	return open, true
}

// openContainer returns the sandbox of the turn in progress, which has to continue in it. A new turn gets a new
// sandbox: an old one can have expired, and the request would fail.
func openContainer(r ai.Request, plan []*savedTurn) string {
	code := false
	for _, t := range r.ProviderTools {
		code = code || t.Type == ai.ProviderCodeExecution
	}
	for i := len(r.Messages) - 1; code && i >= 0 && r.Messages[i].Role != ai.RoleUser; i-- {
		if plan[i] != nil && plan[i].Container != "" {
			return plan[i].Container
		}
	}
	return ""
}
