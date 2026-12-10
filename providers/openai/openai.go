// Package openai implements the Responses API: text, structured output, conversations and function calling.
package openai

import (
	"context"
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

const name = "openai"

type Client struct{ cfg ai.Config }

func New(cfg ai.Config) *Client { return &Client{cfg: cfg} }

func (c *Client) Generate(ctx context.Context, r ai.Request) (ai.Response, error) {
	out := ai.Response{Provider: name, Model: r.Model}
	if err := transport.Validate(c.cfg, r, name); err != nil {
		return out, err
	}
	schema, err := transport.Schema(r.Schema, true)
	if err != nil {
		return out, ai.NewError(name, "invalid_schema", nil)
	}
	body := map[string]any{"model": r.Model, "store": false}
	if len(r.Messages) == 0 {
		body["input"] = r.Prompt
	} else {
		input, err := buildInput(r.Messages)
		if err != nil {
			return out, err
		}
		body["input"] = input
	}
	if sys := r.SystemText(); sys != "" {
		body["instructions"] = sys
	}
	if r.Temperature != nil {
		body["temperature"] = *r.Temperature
	}
	if r.MaxOutputTokens != nil {
		body["max_output_tokens"] = *r.MaxOutputTokens
	}
	if schema != nil {
		body["text"] = map[string]any{"format": map[string]any{"type": "json_schema", "name": "response", "strict": true, "schema": schema}}
	}
	if len(r.Tools) > 0 {
		tools := make([]any, 0, len(r.Tools))
		for _, t := range r.Tools {
			params, err := transport.ToolSchema(t.Parameters, t.Strict)
			if err != nil {
				return out, ai.NewError(name, "invalid_schema", nil)
			}
			tool := map[string]any{"type": "function", "name": t.Name, "parameters": params, "strict": t.Strict}
			if t.Description != "" {
				tool["description"] = t.Description
			}
			tools = append(tools, tool)
		}
		body["tools"] = tools
	}
	switch r.ToolChoice.Mode {
	case ai.ToolAuto, ai.ToolNone, ai.ToolRequired:
		body["tool_choice"] = string(r.ToolChoice.Mode)
	case ai.ToolForce:
		body["tool_choice"] = map[string]any{"type": "function", "name": r.ToolChoice.Name}
	}
	if r.Reasoning != nil {
		if r.Reasoning.BudgetTokens != nil {
			return out, transport.Unsupported(name)
		}
		body["reasoning"] = map[string]any{"effort": string(r.Reasoning.Effort)}
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://api.openai.com/v1"
	}
	b, id, err := transport.Do(ctx, c.cfg, name, endpoint+"/responses", map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}, "x-request-id", body)
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		Status            string `json:"status"`
		Model             string `json:"model"`
		IncompleteDetails struct {
			Reason string `json:"reason"`
		} `json:"incomplete_details"`
		Output []json.RawMessage `json:"output"`
		Usage  *struct {
			Total        *int `json:"total_tokens"`
			Input        *int `json:"input_tokens"`
			Output       *int `json:"output_tokens"`
			InputDetails *struct {
				Cached *int `json:"cached_tokens"`
			} `json:"input_tokens_details"`
			OutputDetails *struct {
				Reasoning *int `json:"reasoning_tokens"`
			} `json:"output_tokens_details"`
		} `json:"usage"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	if v.Model != "" {
		out.Model = v.Model
	}
	if v.Usage != nil {
		out.Usage.TotalTokens = v.Usage.Total
		out.Usage.InputTokens = v.Usage.Input
		out.Usage.OutputTokens = v.Usage.Output
		if v.Usage.InputDetails != nil {
			out.Usage.CachedInputTokens = v.Usage.InputDetails.Cached
		}
		if v.Usage.OutputDetails != nil {
			out.Usage.ReasoningTokens = v.Usage.OutputDetails.Reasoning
		}
	}
	text, calls, refusal, ok := parseOutput(v.Output)
	if refusal {
		out.Status = ai.Refusal
		out.FinishReason = "refusal"
		return out, nil
	}
	out.Text = text
	if v.Status == "incomplete" {
		out.Status = ai.Incomplete
		out.FinishReason = v.IncompleteDetails.Reason
		switch v.IncompleteDetails.Reason {
		case "max_output_tokens":
			out.IncompleteReason = ai.IncompleteMaxOutputTokens
		case "content_filter":
			out.IncompleteReason = ai.IncompleteContentFilter
		default:
			out.IncompleteReason = ai.IncompleteOther
		}
		if text != "" {
			out.Message = ai.Message{Role: ai.RoleAssistant, Text: text}
		}
		return out, nil
	}
	if !ok || v.Status != "completed" || (text == "" && len(calls) == 0) {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	if len(calls) == 0 && schema != nil && !json.Valid([]byte(text)) {
		return out, ai.NewError(name, "invalid_json", nil)
	}
	out.Status = ai.Complete
	out.FinishReason = "completed"
	out.ToolCalls = calls
	out.Message = ai.Message{Role: ai.RoleAssistant, Text: text, ToolCalls: calls, State: transport.WrapState(name, v.Output)}
	return out, nil
}

// parseOutput extracts text and function calls from Responses output items. ok is false if a call is malformed.
func parseOutput(items []json.RawMessage) (text string, calls []ai.ToolCall, refusal, ok bool) {
	ok = true
	for _, raw := range items {
		var item struct {
			Type      string `json:"type"`
			CallID    string `json:"call_id"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
			Content   []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		if json.Unmarshal(raw, &item) != nil {
			ok = false
			continue
		}
		if item.Type == "function_call" {
			args, valid := transport.ParseArguments(item.Arguments)
			if !valid || item.CallID == "" || item.Name == "" {
				ok = false
				continue
			}
			calls = append(calls, ai.ToolCall{ID: item.CallID, Name: item.Name, Arguments: args})
			continue
		}
		for _, part := range item.Content {
			if part.Type == "refusal" {
				return "", nil, true, true
			}
			if part.Type == "output_text" {
				text += part.Text
			}
		}
	}
	return text, calls, false, ok
}

func buildInput(messages []ai.Message) ([]any, error) {
	input := make([]any, 0, len(messages))
	for _, m := range messages {
		switch m.Role {
		case ai.RoleUser:
			if len(m.Images) == 0 {
				input = append(input, map[string]any{"role": "user", "content": m.Text})
				break
			}
			parts := make([]any, 0, len(m.Images)+1)
			for _, img := range m.Images {
				parts = append(parts, map[string]any{"type": "input_image", "image_url": transport.DataURL(img)})
			}
			if m.Text != "" {
				parts = append(parts, map[string]any{"type": "input_text", "text": m.Text})
			}
			input = append(input, map[string]any{"role": "user", "content": parts})
		case ai.RoleAssistant:
			if data, ok := transport.UnwrapState(name, m.State); ok {
				var items []json.RawMessage
				if json.Unmarshal(data, &items) == nil {
					if text, calls, refusal, valid := parseOutput(items); valid && !refusal && replayable(items) && transport.SameTurn(m, text, calls) {
						for _, item := range items {
							input = append(input, item)
						}
						continue
					}
				}
			}
			if m.Text != "" {
				input = append(input, map[string]any{"role": "assistant", "content": m.Text})
			}
			for _, c := range m.ToolCalls {
				input = append(input, map[string]any{"type": "function_call", "call_id": c.ID, "name": c.Name, "arguments": string(transport.Arguments(c.Arguments))})
			}
		case ai.RoleTool:
			input = append(input, map[string]any{"type": "function_call_output", "call_id": m.ToolResult.CallID, "output": transport.ResultText(*m.ToolResult)})
		}
	}
	return input, nil
}

// replayable reports whether output items can be sent back with store:false: every reasoning item must carry its
// encrypted content, because the API cannot look up unstored items by ID.
func replayable(items []json.RawMessage) bool {
	for _, raw := range items {
		var item struct {
			Type      string `json:"type"`
			Encrypted string `json:"encrypted_content"`
		}
		if json.Unmarshal(raw, &item) != nil || (item.Type == "reasoning" && item.Encrypted == "") {
			return false
		}
	}
	return true
}
