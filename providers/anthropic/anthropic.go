// Package anthropic implements the Claude Messages API: text, structured output, conversations and tool use.
package anthropic

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

const (
	name    = "anthropic"
	version = "2026-10-21"
	// defaultMaxTokens leaves room for thinking, which counts toward the limit and is always on in current models.
	defaultMaxTokens = 32000
)

var media = transport.Media{PDF: true, Results: true}

var providerTools = transport.ProviderTools{Types: map[ai.ProviderToolType]bool{ai.ProviderWebSearch: true, ai.ProviderWebFetch: true,
	ai.ProviderCodeExecution: true, ai.ProviderMCP: true}}

type Client struct{ cfg ai.Config }

var (
	_ ai.Provider = (*Client)(nil)
	_ ai.Streamer = (*Client)(nil)
)

func New(cfg ai.Config) *Client { return &Client{cfg: cfg} }

func (c *Client) Generate(ctx context.Context, r ai.Request) (ai.Response, error) {
	return c.generate(ctx, r, nil)
}

// Stream is Generate that also reports progress; see ai.Streamer.
func (c *Client) Stream(ctx context.Context, r ai.Request, on func(ai.Event) error) (ai.Response, error) {
	if on == nil {
		on = func(ai.Event) error { return nil }
	}
	return c.generate(ctx, r, on)
}

// generate performs one request. It streams if on is not nil.
func (c *Client) generate(ctx context.Context, r ai.Request, on transport.Emitter) (ai.Response, error) {
	out := ai.Response{Provider: name, Model: r.Model}
	if err := transport.Validate(c.cfg, r, name); err != nil {
		return out, err
	}
	if err := media.Check(name, r.Messages); err != nil {
		return out, err
	}
	if err := providerTools.Check(name, r.ProviderTools); err != nil {
		return out, err
	}
	if r.Temperature != nil {
		return out, transport.Unsupported(name)
	}
	schema, err := transport.Schema(r.Schema, transport.ClaudeSchema)
	if err != nil {
		return out, ai.NewError(name, "invalid_schema", nil)
	}
	maxTokens := defaultMaxTokens
	if r.MaxOutputTokens != nil {
		maxTokens = *r.MaxOutputTokens
	}
	body := map[string]any{"model": r.Model, "max_tokens": maxTokens}
	cache := r.StableInstructions != ""
	switch {
	case cache:
		// Cache order is tools, system, messages: a mark on the stable block covers the tools too.
		system := []any{withCache(textBlock(r.StableInstructions))}
		if r.Instructions != "" {
			system = append(system, textBlock(r.Instructions))
		}
		body["system"] = system
	case r.Instructions != "":
		body["system"] = r.Instructions
	}
	if len(r.Tools)+len(r.ProviderTools) > 0 {
		tools := make([]any, 0, len(r.Tools)+len(r.ProviderTools))
		for _, t := range r.Tools {
			params, err := transport.ToolSchema(t.Parameters, transport.ClaudeSchema, t.Strict)
			if err != nil {
				return out, ai.NewError(name, "invalid_schema", nil)
			}
			tool := map[string]any{"name": t.Name, "input_schema": params}
			if t.Description != "" {
				tool["description"] = t.Description
			}
			if t.Strict {
				tool["strict"] = true
			}
			tools = append(tools, tool)
		}
		var servers []any
		for _, t := range r.ProviderTools {
			tools = append(tools, providerTool(t))
			if t.MCP != nil {
				servers = append(servers, mcpServer(*t.MCP))
			}
		}
		body["tools"] = tools
		if len(servers) > 0 {
			body["mcp_servers"] = servers
		}
	}
	prefix := newFingerprint(r, body["tools"])
	if len(r.Messages) == 0 {
		messages := []any{map[string]any{"role": "user", "content": r.Prompt}}
		prefix.addMessage(messages[0])
		body["messages"] = messages
	} else {
		plan := planReplay(r.Messages)
		messages, saved, ok := buildMessages(r.Messages, plan)
		if !ok {
			return out, ai.NewError(name, "invalid_request", nil)
		}
		if id := openContainer(r, plan); id != "" {
			body["container"] = id
		}
		// Models with a thinking budget predate the prefix check and need the open turn's thinking back.
		messages = bindThinking(prefix, messages, saved, r.Reasoning == nil || r.Reasoning.BudgetTokens == nil)
		if cache {
			// A mark on the last block lets the next call of a tool loop reuse the whole conversation.
			markLast(messages)
		}
		body["messages"] = messages
	}
	switch r.ToolChoice.Mode {
	case ai.ToolAuto:
		body["tool_choice"] = map[string]any{"type": "auto"}
	case ai.ToolNone:
		body["tool_choice"] = map[string]any{"type": "none"}
	case ai.ToolRequired:
		body["tool_choice"] = map[string]any{"type": "any"}
	case ai.ToolForce:
		body["tool_choice"] = map[string]any{"type": "tool", "name": r.ToolChoice.Name}
	}
	outputConfig := map[string]any{}
	if schema != nil {
		outputConfig["format"] = map[string]any{"type": "json_schema", "schema": schema}
	}
	if rs := r.Reasoning; rs != nil {
		if rs.BudgetTokens != nil {
			n := *rs.BudgetTokens
			if n < 1024 || n >= maxTokens {
				return out, ai.NewError(name, "invalid_options", nil)
			}
			// Manual extended thinking accepts only auto or none tool choice.
			if r.ToolChoice.Mode == ai.ToolRequired || r.ToolChoice.Mode == ai.ToolForce {
				return out, transport.Unsupported(name)
			}
			body["thinking"] = map[string]any{"type": "enabled", "budget_tokens": n}
		} else {
			switch rs.Effort {
			case ai.EffortNone:
				body["thinking"] = map[string]any{"type": "disabled"}
			case ai.EffortMinimal:
				return out, transport.Unsupported(name)
			case ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax:
				outputConfig["effort"] = string(rs.Effort)
			}
		}
	}
	if len(outputConfig) > 0 {
		body["output_config"] = outputConfig
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://api.anthropic.com/v1"
	}
	headers := map[string]string{"x-api-key": c.cfg.APIKey, "anthropic-version": version}
	if body["mcp_servers"] != nil {
		headers["anthropic-beta"] = mcpBeta
	}
	endpoint += "/messages"
	var b []byte
	var id string
	if on == nil {
		b, id, err = transport.Do(ctx, c.cfg, name, endpoint, headers, body, transport.ResponseLimit(r), "request-id")
	} else {
		body["stream"] = true
		b, id, err = transport.Stream(ctx, c.cfg, name, endpoint, headers, body, transport.ResponseLimit(r), &assembler{on: on}, "request-id")
	}
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		Type  string `json:"type"`
		Error struct {
			Type string `json:"type"`
		} `json:"error"`
		ID         string            `json:"id"`
		Model      string            `json:"model"`
		StopReason string            `json:"stop_reason"`
		Content    []json.RawMessage `json:"content"`
		Container  struct {
			ID string `json:"id"`
		} `json:"container"`
		Usage *struct {
			Input         *int `json:"input_tokens"`
			Output        *int `json:"output_tokens"`
			CacheRead     *int `json:"cache_read_input_tokens"`
			CacheCreation *int `json:"cache_creation_input_tokens"`
			OutputDetails *struct {
				Thinking *int `json:"thinking_tokens"`
			} `json:"output_tokens_details"`
		} `json:"usage"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	if v.Type == "error" {
		return out, bodyError(v.Error.Type, out.RequestID, b)
	}
	if out.RequestID == "" {
		out.RequestID = transport.SafeID(v.ID)
	}
	if v.Model != "" {
		out.Model = v.Model
	}
	if v.Usage != nil {
		if v.Usage.Input != nil {
			read, created := 0, 0
			if v.Usage.CacheRead != nil {
				read = *v.Usage.CacheRead
			}
			if v.Usage.CacheCreation != nil {
				created = *v.Usage.CacheCreation
			}
			in := *v.Usage.Input + read + created
			out.Usage.InputTokens = &in
			out.Usage.CachedInputTokens = &read
			out.Usage.CacheWriteTokens = &created
		}
		if v.Usage.OutputDetails != nil {
			out.Usage.ReasoningTokens = v.Usage.OutputDetails.Thinking
		}
		out.Usage.OutputTokens = v.Usage.Output
	}
	out.FinishReason = v.StopReason
	if v.StopReason == "refusal" {
		out.Status = ai.Refusal
		return out, nil
	}
	text, calls, ok := parseContent(v.Content)
	out.Citations = citations(v.Content)
	state := transport.WrapBoundState(name, transport.Bound{Prefix: prefix.sum(), Container: v.Container.ID}, v.Content)
	switch v.StopReason {
	case "end_turn", "stop_sequence", "tool_use":
		if !ok || (text == "" && len(calls) == 0) {
			return out, ai.NewError(name, "invalid_response", nil)
		}
		if len(calls) == 0 && schema != nil && !json.Valid([]byte(text)) {
			return out, ai.NewError(name, "invalid_json", nil)
		}
		out.Status = ai.Complete
		out.Text = text
		out.ToolCalls = calls
		out.Message = ai.Message{Role: ai.RoleAssistant, Text: text, ToolCalls: calls, State: state}
	case "pause_turn":
		if !ok || len(calls) > 0 {
			return out, ai.NewError(name, "invalid_response", nil)
		}
		out.Status = ai.Incomplete
		out.IncompleteReason = ai.IncompletePaused
		out.Text = text
		if len(v.Content) > 0 {
			out.Message = ai.Message{Role: ai.RoleAssistant, Text: text, State: state}
		}
	default:
		out.Status = ai.Incomplete
		if v.StopReason == "max_tokens" {
			out.IncompleteReason = ai.IncompleteMaxOutputTokens
		} else {
			out.IncompleteReason = ai.IncompleteOther
		}
		out.Text = text
		if text != "" {
			out.Message = ai.Message{Role: ai.RoleAssistant, Text: text}
		}
	}
	return out, nil
}

// parseContent extracts text and tool calls from content blocks. ok is false if a block is malformed.
// Thinking, redacted thinking and unknown blocks contribute nothing.
func parseContent(blocks []json.RawMessage) (text string, calls []ai.ToolCall, ok bool) {
	ok = true
	for _, raw := range blocks {
		var blk struct {
			Type  string          `json:"type"`
			Text  string          `json:"text"`
			ID    string          `json:"id"`
			Name  string          `json:"name"`
			Input json.RawMessage `json:"input"`
		}
		if json.Unmarshal(raw, &blk) != nil {
			ok = false
			continue
		}
		switch blk.Type {
		case "text":
			text += blk.Text
		case "tool_use":
			args, valid := transport.ParseArguments(string(blk.Input))
			if !valid || blk.ID == "" || blk.Name == "" || strings.TrimSpace(string(blk.Input)) == "" {
				ok = false
				continue
			}
			calls = append(calls, ai.ToolCall{ID: blk.ID, Name: blk.Name, Arguments: args})
		case "server_tool_use", "mcp_tool_use":
			ok = ok && blk.ID != "" && json.Valid(blk.Input)
		}
	}
	return text, calls, ok
}

func textBlock(s string) map[string]any { return map[string]any{"type": "text", "text": s} }

func withCache(blk map[string]any) map[string]any {
	blk["cache_control"] = map[string]any{"type": "ephemeral"}
	return blk
}

// markLast puts a cache mark on the last content block of the last message, if it is a block this package built.
func markLast(messages []any) {
	if len(messages) == 0 {
		return
	}
	msg, _ := messages[len(messages)-1].(map[string]any)
	content, _ := msg["content"].([]any)
	if len(content) == 0 {
		return
	}
	if blk, ok := content[len(content)-1].(map[string]any); ok {
		withCache(blk)
	}
}

// buildMessages encodes the conversation. saved holds, for each encoded message, the prefix recorded in its State. ok is
// false if a turn has nothing to send, which happens to a paused turn that cannot be replayed.
func buildMessages(messages []ai.Message, plan []*savedTurn) (out []any, saved []string, ok bool) {
	out = make([]any, 0, len(messages))
	for i := 0; i < len(messages); i++ {
		m := messages[i]
		switch m.Role {
		case ai.RoleUser:
			out = append(out, map[string]any{"role": "user", "content": userContent(m)})
		case ai.RoleAssistant:
			if turn := plan[i]; turn != nil {
				out = append(out, map[string]any{"role": "assistant", "content": turn.Content})
				saved = append(saved, turn.Prefix)
				continue
			}
			content := rebuiltContent(m)
			if len(content) == 0 {
				if i+1 < len(messages) && messages[i+1].Role == ai.RoleAssistant {
					continue // the next message goes on with the turn
				}
				return nil, nil, false
			}
			out = append(out, map[string]any{"role": "assistant", "content": content})
		case ai.RoleTool:
			var content []any
			for ; i < len(messages) && messages[i].Role == ai.RoleTool; i++ {
				tr := messages[i].ToolResult
				blk := map[string]any{"type": "tool_result", "tool_use_id": tr.CallID, "content": resultContent(*tr)}
				if tr.IsError && len(tr.Images)+len(tr.Files) == 0 {
					blk["is_error"] = true
				}
				content = append(content, blk)
			}
			if i < len(messages) && messages[i].Role == ai.RoleUser {
				content = append(content, userContent(messages[i])...)
			} else {
				i--
			}
			out = append(out, map[string]any{"role": "user", "content": content})
		}
		saved = append(saved, "")
	}
	return out, saved, true
}

// resultContent encodes a tool result: a string, or blocks if it has attachments. The API has rejected images in
// results marked as errors, so there the text reports the error instead.
func resultContent(r ai.ToolResult) any {
	if len(r.Images)+len(r.Files) == 0 {
		return r.Content
	}
	var content []any
	if text := transport.ResultText(r); text != "" {
		content = append(content, textBlock(text))
	}
	return append(content, attachments(r.Files, r.Images)...)
}

// attachments encodes files (PDF only) and images.
func attachments(files []ai.File, images []ai.Image) []any {
	content := make([]any, 0, len(files)+len(images)+1)
	source := func(mime string, data []byte) map[string]any {
		return map[string]any{"type": "base64", "media_type": mime, "data": base64.StdEncoding.EncodeToString(data)}
	}
	for _, f := range files {
		blk := map[string]any{"type": "document", "source": source(f.MIME, f.Data)}
		if f.Name != "" {
			blk["title"] = f.Name
		}
		content = append(content, blk)
	}
	for _, img := range images {
		content = append(content, map[string]any{"type": "image", "source": source(img.MIME, img.Data)})
	}
	return content
}

// userContent encodes a user message: attachments first, then a text block if there is text.
func userContent(m ai.Message) []any {
	content := attachments(m.Files, m.Images)
	if m.Text != "" || len(content) == 0 {
		// A text-only message keeps its text block even when empty, as before images.
		content = append(content, textBlock(m.Text))
	}
	return content
}

// rebuiltContent encodes an assistant message from its fields, without provider state.
func rebuiltContent(m ai.Message) []any {
	var content []any
	if m.Text != "" {
		content = append(content, textBlock(m.Text))
	}
	for _, c := range m.ToolCalls {
		content = append(content, map[string]any{"type": "tool_use", "id": c.ID, "name": c.Name, "input": transport.Arguments(c.Arguments)})
	}
	return content
}
