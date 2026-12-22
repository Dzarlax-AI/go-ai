// Package responses implements the Responses API shape shared by OpenAI, xAI and DeepSeek: text, structured output,
// conversations and function calling.
package responses

import (
	"context"
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

// API describes one provider's variant of the Responses API.
type API struct {
	// Name is the provider name used in results, errors and saved state.
	Name string
	// BaseURL is the default API collection.
	BaseURL string
	// Schema is the JSON Schema subset the provider enforces.
	Schema transport.Dialect
	// StrictFlag sends the "strict" field on tools and response formats. Without it the provider always enforces schemas.
	StrictFlag bool
	// NoStrictTools rejects strict functions, which the provider cannot enforce.
	NoStrictTools bool
	// Fields are added to every request.
	Fields map[string]any
	// Include is the "include" field, if any.
	Include []string
	// Efforts are the reasoning efforts the API knows. Which of them a model accepts is left to the provider.
	Efforts map[ai.Effort]bool
	// Media lists the accepted attachments.
	Media transport.Media
	// Tools are the tools the provider runs itself.
	Tools transport.ProviderTools
	// ToolTypes are the provider's names of its tools, where they differ from ours.
	ToolTypes map[ai.ProviderToolType]string
	// BlockedKey is the name of the filter for blocked domains.
	BlockedKey string
	// Approval says that remote MCP tools wait for an approval unless the request waives it.
	Approval bool
	// Container says that code execution needs a container setting.
	Container bool
	// NoGIF rejects GIF images, which the provider does not support.
	NoGIF bool
	// SeparateReasoning handles usage that reports reasoning tokens outside output tokens; see usage.parse.
	SeparateReasoning bool
	// PlainThinking says that reasoning items carry readable text, which is sent back, instead of encrypted content.
	PlainThinking bool
	// IDHeader is the provider's own header for the request ID, preferred to "x-request-id".
	IDHeader string
}

func (api API) idHeaders() []string {
	if api.IDHeader == "" {
		return []string{"x-request-id"}
	}
	return []string{api.IDHeader, "x-request-id"}
}

// Generate performs one request.
func (api API) Generate(ctx context.Context, cfg ai.Config, r ai.Request) (ai.Response, error) {
	return api.generate(ctx, cfg, r, nil)
}

// Stream is Generate that also reports progress; see ai.Streamer.
func (api API) Stream(ctx context.Context, cfg ai.Config, r ai.Request, on func(ai.Event) error) (ai.Response, error) {
	if on == nil {
		on = func(ai.Event) error { return nil }
	}
	return api.generate(ctx, cfg, r, on)
}

func (api API) generate(ctx context.Context, cfg ai.Config, r ai.Request, on transport.Emitter) (ai.Response, error) {
	name := api.Name
	out := ai.Response{Provider: name, Model: r.Model}
	if err := transport.ValidateTuned(cfg, r, name); err != nil {
		return out, err
	}
	if err := api.Media.Check(name, r.Messages); err != nil {
		return out, err
	}
	if err := api.Tools.Check(name, r.ProviderTools); err != nil {
		return out, err
	}
	schema, err := transport.Schema(r.Schema, api.Schema)
	if err != nil {
		return out, ai.NewError(name, "invalid_schema", nil)
	}
	body := map[string]any{"model": r.Model, "store": false}
	for k, v := range api.Fields {
		body[k] = v
	}
	if len(r.Messages) == 0 {
		body["input"] = r.Prompt
	} else {
		input, err := api.buildInput(r.Messages)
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
		format := map[string]any{"type": "json_schema", "name": "response", "schema": schema}
		if api.StrictFlag {
			format["strict"] = true
		}
		body["text"] = map[string]any{"format": format}
	}
	if len(r.Tools)+len(r.ProviderTools) > 0 {
		tools := make([]any, 0, len(r.Tools)+len(r.ProviderTools))
		for _, t := range r.Tools {
			if t.Strict && api.NoStrictTools {
				return out, transport.Unsupported(name)
			}
			params, err := transport.ToolSchema(t.Parameters, api.Schema, t.Strict)
			if err != nil {
				return out, ai.NewError(name, "invalid_schema", nil)
			}
			tool := map[string]any{"type": "function", "name": t.Name, "parameters": params}
			if api.StrictFlag {
				tool["strict"] = t.Strict
			}
			if t.Description != "" {
				tool["description"] = t.Description
			}
			tools = append(tools, tool)
		}
		for _, t := range r.ProviderTools {
			tools = append(tools, api.providerTool(t))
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
		if r.Reasoning.BudgetTokens != nil || !api.Efforts[r.Reasoning.Effort] {
			return out, transport.Unsupported(name)
		}
		body["reasoning"] = map[string]any{"effort": string(r.Reasoning.Effort)}
	}
	if len(api.Include) > 0 {
		body["include"] = api.Include
	}
	endpoint := strings.TrimRight(cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = api.BaseURL
	}
	endpoint += "/responses"
	headers := map[string]string{"Authorization": "Bearer " + cfg.APIKey}
	var b []byte
	var id string
	if on == nil {
		b, id, err = transport.Do(ctx, cfg, name, endpoint, headers, body, transport.ResponseLimit(r), api.idHeaders()...)
	} else {
		body["stream"] = true
		b, id, err = transport.Stream(ctx, cfg, name, endpoint, headers, body, transport.ResponseLimit(r), &assembler{provider: name, on: on}, api.idHeaders()...)
	}
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		ID                string          `json:"id"`
		Error             json.RawMessage `json:"error"`
		Status            string          `json:"status"`
		Model             string          `json:"model"`
		IncompleteDetails struct {
			Reason string `json:"reason"`
		} `json:"incomplete_details"`
		Output []json.RawMessage `json:"output"`
		Usage  *usage            `json:"usage"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	if out.RequestID == "" {
		out.RequestID = transport.SafeID(v.ID)
	}
	if v.Model != "" {
		out.Model = v.Model
	}
	if v.Usage != nil {
		out.Usage = v.Usage.parse(api.SeparateReasoning)
	}
	if v.Status == "" && len(v.Error) > 0 && string(v.Error) != "null" {
		return out, streamError(name, out.RequestID, b)
	}
	if v.Status == "failed" {
		var failure struct {
			Code string `json:"code"`
			Type string `json:"type"`
		}
		_ = json.Unmarshal(v.Error, &failure)
		detail, _ := json.Marshal(map[string]any{"error": v.Error})
		return out, transport.StatusError(name, failedStatus(failure.Code, failure.Type), out.RequestID, detail)
	}
	text, calls, refusal, ok := parseOutput(v.Output)
	if refusal {
		out.Status = ai.Refusal
		out.FinishReason = "refusal"
		return out, nil
	}
	out.Text = text
	out.Citations = citations(v.Output)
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
			// A filtered answer must not be replayed.
			if api.PlainThinking && out.IncompleteReason == ai.IncompleteMaxOutputTokens {
				out.Message.State = transport.WrapState(name, withoutCalls(v.Output))
			}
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

type usage struct {
	Total        *int `json:"total_tokens"`
	Input        *int `json:"input_tokens"`
	Output       *int `json:"output_tokens"`
	InputDetails *struct {
		Cached     *int `json:"cached_tokens"`
		CacheWrite *int `json:"cache_write_tokens"`
	} `json:"input_tokens_details"`
	OutputDetails *struct {
		Reasoning *int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

// parse converts usage. ReasoningTokens must be a subset of OutputTokens, but with separateReasoning the provider may
// count them outside the output. The reported total shows which it is; without that evidence the output is unknown.
func (u *usage) parse(separateReasoning bool) ai.Usage {
	out := ai.Usage{TotalTokens: u.Total, InputTokens: u.Input, OutputTokens: u.Output}
	if u.InputDetails != nil {
		out.CachedInputTokens = u.InputDetails.Cached
		out.CacheWriteTokens = u.InputDetails.CacheWrite
	}
	if u.OutputDetails != nil {
		out.ReasoningTokens = u.OutputDetails.Reasoning
	}
	if !separateReasoning || u.Output == nil || out.ReasoningTokens == nil || *out.ReasoningTokens == 0 {
		return out
	}
	reasoning := *out.ReasoningTokens
	out.OutputTokens = nil
	if u.Total != nil && u.Input != nil {
		switch *u.Total - *u.Input {
		case *u.Output:
			out.OutputTokens = u.Output
		case *u.Output + reasoning:
			n := *u.Output + reasoning
			out.OutputTokens = &n
		}
	}
	return out
}

// failedStatus maps the error code and type of a failure that arrives with HTTP 200 to the HTTP status the same
// failure has elsewhere. Unknown ones count as server failures.
func failedStatus(code, kind string) int {
	switch code {
	case "rate_limit_exceeded":
		return 429
	case "invalid_api_key", "api_key_invalid":
		return 401
	case "invalid_prompt", "context_length_exceeded", "content_policy_violation":
		return 400
	}
	if strings.Contains(code, "image") {
		return 400
	}
	for _, s := range []string{kind, code} {
		if status := transport.TypeStatus(s); status != 0 {
			return status
		}
	}
	return 500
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
		}
		var message struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		}
		var kind struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(raw, &kind) != nil {
			ok = false
			continue
		}
		// Other items are reasoning and the provider's own tools, whose fields have other types.
		if kind.Type != "function_call" && kind.Type != "message" && kind.Type != "" {
			continue
		}
		if json.Unmarshal(raw, &item) != nil || json.Unmarshal(raw, &message) != nil {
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
		for _, part := range message.Content {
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

func (api API) buildInput(messages []ai.Message) ([]any, error) {
	name := api.Name
	input := make([]any, 0, len(messages))
	for _, m := range messages {
		switch m.Role {
		case ai.RoleUser:
			if len(m.Images)+len(m.Files) == 0 {
				input = append(input, map[string]any{"role": "user", "content": m.Text})
				break
			}
			parts, err := api.attachments(m.Files, m.Images)
			if err != nil {
				return nil, err
			}
			if m.Text != "" {
				parts = append(parts, map[string]any{"type": "input_text", "text": m.Text})
			}
			input = append(input, map[string]any{"role": "user", "content": parts})
		case ai.RoleAssistant:
			if data, ok := transport.UnwrapState(name, m.State); ok {
				var items []json.RawMessage
				if json.Unmarshal(data, &items) == nil {
					if text, calls, refusal, valid := parseOutput(items); valid && !refusal && (api.PlainThinking || replayable(items)) && transport.SameTurn(m, text, calls) {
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
			res := *m.ToolResult
			var output any = transport.ResultText(res)
			if len(res.Images)+len(res.Files) > 0 {
				parts, err := api.attachments(res.Files, res.Images)
				if err != nil {
					return nil, err
				}
				if output != "" {
					parts = append([]any{map[string]any{"type": "input_text", "text": output}}, parts...)
				}
				output = parts
			}
			input = append(input, map[string]any{"type": "function_call_output", "call_id": res.CallID, "output": output})
		}
	}
	return input, nil
}

func (api API) attachments(files []ai.File, images []ai.Image) ([]any, error) {
	parts := make([]any, 0, len(files)+len(images)+1)
	for _, f := range files {
		if transport.IsAudio(f) {
			parts = append(parts, map[string]any{"type": "input_audio", "audio_url": transport.FileURL(f)})
		} else {
			parts = append(parts, map[string]any{"type": "input_file", "filename": transport.FileName(f), "file_data": transport.FileURL(f)})
		}
	}
	for _, img := range images {
		if api.NoGIF && img.MIME == "image/gif" {
			return nil, transport.Unsupported(api.Name)
		}
		parts = append(parts, map[string]any{"type": "input_image", "image_url": transport.DataURL(img)})
	}
	return parts, nil
}

// withoutCalls drops function calls: those of an unfinished answer are not reported, so they must not be sent back.
func withoutCalls(items []json.RawMessage) []json.RawMessage {
	kept := make([]json.RawMessage, 0, len(items))
	for _, raw := range items {
		var item struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(raw, &item) == nil && item.Type != "function_call" {
			kept = append(kept, raw)
		}
	}
	return kept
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
