// Package openrouter implements OpenRouter's Chat Completions API: text, structured output, conversations and function calling.
package openrouter

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"strconv"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

const name = "openrouter"

var media = transport.Media{PDF: true, Audio: true, Video: true}

var providerTools = transport.ProviderTools{Types: map[ai.ProviderToolType]bool{ai.ProviderWebSearch: true}}

type Client struct{ cfg ai.Config }

var (
	_ ai.Provider = (*Client)(nil)
	_ ai.Streamer = (*Client)(nil)
)

func New(cfg ai.Config) *Client { return &Client{cfg: cfg} }

// vendor returns the vendor part of a model ID, also of an alias such as "~vendor/model-latest", or "" without one.
func vendor(model string) string {
	v, _, ok := strings.Cut(strings.TrimPrefix(model, "~"), "/")
	if !ok {
		return ""
	}
	return v
}

// cachesOnRequest reports whether the upstream caches prompts only where the request marks them.
func cachesOnRequest(model string) bool {
	v := vendor(model)
	return v == "anthropic" || v == "qwen"
}

func cachedText(s string) map[string]any {
	return map[string]any{"type": "text", "text": s, "cache_control": map[string]any{"type": "ephemeral"}}
}

// markLastUser puts a cache mark on the text of the latest user message, so a tool loop reuses the conversation up to
// it. OpenRouter documents marks on text parts only, so tool results are not marked.
func markLastUser(messages []any) {
	for i := len(messages) - 1; i >= 0; i-- {
		msg, ok := messages[i].(map[string]any)
		if !ok || msg["role"] != "user" {
			continue
		}
		switch content := msg["content"].(type) {
		case string:
			msg["content"] = []any{cachedText(content)}
		case []any:
			if part, ok := content[len(content)-1].(map[string]any); ok && part["type"] == "text" {
				content[len(content)-1] = cachedText(part["text"].(string))
			}
		}
		return
	}
}

type apiError struct {
	Code     json.RawMessage `json:"code"`
	Message  json.RawMessage `json:"message,omitempty"`
	Metadata json.RawMessage `json:"metadata,omitempty"`
}

// status returns the HTTP status to report for an upstream error object: its code if within 400..599, else 502.
func (e *apiError) status() int {
	if e != nil {
		var n int
		if json.Unmarshal(e.Code, &n) == nil && n >= 400 && n <= 599 {
			return n
		}
		var s string
		if json.Unmarshal(e.Code, &s) == nil {
			if m, err := strconv.Atoi(s); err == nil && m >= 400 && m <= 599 {
				return m
			}
		}
	}
	return 502
}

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
	if err := transport.ValidateRouted(c.cfg, r, name); err != nil {
		return out, err
	}
	if err := media.Check(name, r.Messages); err != nil {
		return out, err
	}
	if err := providerTools.Check(name, r.ProviderTools); err != nil {
		return out, err
	}
	schema, err := transport.Schema(r.Schema, transport.OpenAISchema)
	if err != nil {
		return out, ai.NewError(name, "invalid_schema", nil)
	}
	messages := make([]any, 0, len(r.Messages)+2)
	mark := r.StableInstructions != "" && cachesOnRequest(r.Model)
	if mark {
		parts := []any{cachedText(r.StableInstructions)}
		if r.Instructions != "" {
			parts = append(parts, map[string]any{"type": "text", "text": r.Instructions})
		}
		messages = append(messages, map[string]any{"role": "system", "content": parts})
	} else if sys := r.SystemText(); sys != "" {
		messages = append(messages, map[string]any{"role": "system", "content": sys})
	}
	if len(r.Messages) == 0 {
		messages = append(messages, map[string]any{"role": "user", "content": r.Prompt})
	} else {
		messages = append(messages, buildMessages(r.Messages)...)
		if mark {
			markLastUser(messages)
		}
	}
	body := map[string]any{"model": r.Model, "messages": messages}
	if r.Temperature != nil {
		body["temperature"] = *r.Temperature
	}
	if r.MaxOutputTokens != nil {
		body["max_tokens"] = *r.MaxOutputTokens
	}
	if schema != nil {
		body["response_format"] = map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "response", "strict": true, "schema": schema}}
	}
	if len(r.Tools)+len(r.ProviderTools) > 0 {
		tools := make([]any, 0, len(r.Tools)+len(r.ProviderTools))
		for _, t := range r.Tools {
			params, err := transport.ToolSchema(t.Parameters, transport.OpenAISchema, t.Strict)
			if err != nil {
				return out, ai.NewError(name, "invalid_schema", nil)
			}
			fn := map[string]any{"name": t.Name, "parameters": params}
			if t.Description != "" {
				fn["description"] = t.Description
			}
			if t.Strict {
				fn["strict"] = true
			}
			tools = append(tools, map[string]any{"type": "function", "function": fn})
		}
		for _, t := range r.ProviderTools {
			// OpenAI's own search silently ignores blocked domains here.
			if len(t.BlockedDomains) > 0 && vendor(r.Model) == "openai" {
				return out, transport.Unsupported(name)
			}
			tool := map[string]any{"type": "openrouter:web_search"}
			if len(t.AllowedDomains) > 0 {
				tool["parameters"] = map[string]any{"allowed_domains": t.AllowedDomains}
			} else if len(t.BlockedDomains) > 0 {
				tool["parameters"] = map[string]any{"excluded_domains": t.BlockedDomains}
			}
			tools = append(tools, tool)
		}
		body["tools"] = tools
	}
	switch r.ToolChoice.Mode {
	case ai.ToolAuto, ai.ToolNone, ai.ToolRequired:
		body["tool_choice"] = string(r.ToolChoice.Mode)
	case ai.ToolForce:
		body["tool_choice"] = map[string]any{"type": "function", "function": map[string]any{"name": r.ToolChoice.Name}}
	}
	if r.Reasoning != nil {
		reasoning := map[string]any{}
		if r.Reasoning.BudgetTokens != nil {
			reasoning["max_tokens"] = *r.Reasoning.BudgetTokens
		} else if r.Reasoning.Effort != "" {
			reasoning["effort"] = string(r.Reasoning.Effort)
		}
		if len(reasoning) > 0 {
			body["reasoning"] = reasoning
		}
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://openrouter.ai/api/v1"
	}
	endpoint += "/chat/completions"
	headers := map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}
	var b []byte
	var id string
	if on == nil {
		b, id, err = transport.Do(ctx, c.cfg, name, endpoint, headers, body, transport.ResponseLimit(r), "x-generation-id", "x-request-id")
	} else {
		body["stream"] = true
		b, id, err = transport.Stream(ctx, c.cfg, name, endpoint, headers, body, transport.ResponseLimit(r), &assembler{on: on}, "x-generation-id", "x-request-id")
	}
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		ID      string    `json:"id"`
		Model   string    `json:"model"`
		Error   *apiError `json:"error"`
		Choices []struct {
			FinishReason *string         `json:"finish_reason"`
			Message      json.RawMessage `json:"message"`
			Error        *apiError       `json:"error"`
		} `json:"choices"`
		Usage *struct {
			Prompt        *int `json:"prompt_tokens"`
			Completion    *int `json:"completion_tokens"`
			Total         *int `json:"total_tokens"`
			PromptDetails *struct {
				Cached     *int `json:"cached_tokens"`
				CacheWrite *int `json:"cache_write_tokens"`
			} `json:"prompt_tokens_details"`
			CompletionDetails *struct {
				Reasoning *int `json:"reasoning_tokens"`
			} `json:"completion_tokens_details"`
		} `json:"usage"`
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
	if v.Error != nil {
		return out, transport.StatusError(name, v.Error.status(), out.RequestID, b)
	}
	if len(v.Choices) == 0 {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	choice := v.Choices[0]
	finish := ""
	if choice.FinishReason != nil {
		finish = *choice.FinishReason
	}
	if choice.Error != nil || finish == "error" {
		detail, _ := json.Marshal(map[string]any{"error": choice.Error})
		return out, transport.StatusError(name, choice.Error.status(), out.RequestID, detail)
	}
	if v.Usage != nil {
		out.Usage.InputTokens = v.Usage.Prompt
		out.Usage.OutputTokens = v.Usage.Completion
		out.Usage.TotalTokens = v.Usage.Total
		if v.Usage.PromptDetails != nil {
			out.Usage.CachedInputTokens = v.Usage.PromptDetails.Cached
			out.Usage.CacheWriteTokens = v.Usage.PromptDetails.CacheWrite
		}
		if v.Usage.CompletionDetails != nil {
			out.Usage.ReasoningTokens = v.Usage.CompletionDetails.Reasoning
		}
	}
	text, calls, refusal, ok := parseMessage(choice.Message)
	if refusal {
		out.Status = ai.Refusal
		out.FinishReason = "refusal"
		return out, nil
	}
	out.FinishReason = finish
	out.Citations = citations(choice.Message, text)
	if finish != "stop" && finish != "tool_calls" {
		out.Status = ai.Incomplete
		out.Text = text
		switch finish {
		case "length":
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
	if !ok || (text == "" && len(calls) == 0) {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	if len(calls) == 0 && schema != nil && !json.Valid([]byte(text)) {
		return out, ai.NewError(name, "invalid_json", nil)
	}
	var stored map[string]json.RawMessage
	if json.Unmarshal(choice.Message, &stored) != nil || stored == nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	delete(stored, "reasoning")
	delete(stored, "reasoning_content")
	if details, ok := stored["reasoning_details"]; ok {
		stored["reasoning_details"] = signedDetails(details)
	}
	stored["role"] = json.RawMessage(`"assistant"`)
	out.Status = ai.Complete
	out.Text = text
	out.ToolCalls = calls
	out.Message = ai.Message{Role: ai.RoleAssistant, Text: text, ToolCalls: calls, State: transport.WrapState(name, stored)}
	return out, nil
}

// parseMessage extracts text and function calls from a Chat Completions message. Reasoning text is never exposed.
// ok is false if the message or a call is malformed.
func parseMessage(raw json.RawMessage) (text string, calls []ai.ToolCall, refusal, ok bool) {
	var m struct {
		Content   json.RawMessage `json:"content"`
		Refusal   *string         `json:"refusal"`
		ToolCalls []struct {
			ID       string `json:"id"`
			Function struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"function"`
		} `json:"tool_calls"`
	}
	if json.Unmarshal(raw, &m) != nil {
		return "", nil, false, false
	}
	if m.Refusal != nil && *m.Refusal != "" {
		return "", nil, true, true
	}
	if len(m.Content) > 0 && string(m.Content) != "null" {
		if json.Unmarshal(m.Content, &text) != nil {
			return "", nil, false, false
		}
	}
	ok = true
	for _, c := range m.ToolCalls {
		args, valid := transport.ParseArguments(c.Function.Arguments)
		if !valid || c.ID == "" || c.Function.Name == "" {
			ok = false
			continue
		}
		calls = append(calls, ai.ToolCall{ID: c.ID, Name: c.Function.Name, Arguments: args})
	}
	return text, calls, false, ok
}

// citations collects the URL citations of a message. The unit of their indexes is not documented; characters are assumed.
func citations(message json.RawMessage, text string) []ai.Citation {
	type fields struct {
		URL     string `json:"url"`
		Title   string `json:"title"`
		Content string `json:"content"`
		Start   int    `json:"start_index"`
		End     int    `json:"end_index"`
	}
	var m struct {
		Annotations []json.RawMessage `json:"annotations"`
	}
	if json.Unmarshal(message, &m) != nil {
		return nil
	}
	var out []ai.Citation
	index := transport.NewCharIndex(text)
	for _, raw := range m.Annotations {
		var a struct {
			Type string `json:"type"`
			fields
			Nested *fields `json:"url_citation"`
		}
		if json.Unmarshal(raw, &a) != nil || a.Type != "url_citation" {
			continue
		}
		f := a.fields
		if a.Nested != nil {
			f = *a.Nested
		}
		if f.URL == "" {
			continue
		}
		c := ai.Citation{URL: f.URL, Title: f.Title, CitedText: f.Content}
		c.Start, c.End = index.Bytes(f.Start, f.End)
		out = append(out, c)
	}
	return out
}

func buildMessages(messages []ai.Message) []any {
	out := make([]any, 0, len(messages))
	for _, m := range messages {
		switch m.Role {
		case ai.RoleUser:
			if len(m.Images)+len(m.Files) == 0 {
				out = append(out, map[string]any{"role": "user", "content": m.Text})
				break
			}
			parts := make([]any, 0, len(m.Images)+len(m.Files)+1)
			for _, f := range m.Files {
				parts = append(parts, filePart(f))
			}
			for _, img := range m.Images {
				parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]any{"url": transport.DataURL(img)}})
			}
			if m.Text != "" {
				parts = append(parts, map[string]any{"type": "text", "text": m.Text})
			}
			out = append(out, map[string]any{"role": "user", "content": parts})
		case ai.RoleAssistant:
			if data, ok := transport.UnwrapState(name, m.State); ok {
				if text, calls, refusal, valid := parseMessage(data); valid && !refusal && transport.SameTurn(m, text, calls) {
					out = append(out, json.RawMessage(data))
					continue
				}
			}
			if m.Text == "" && len(m.ToolCalls) == 0 {
				break // only another provider's State
			}
			msg := map[string]any{"role": "assistant", "content": nil}
			if m.Text != "" {
				msg["content"] = m.Text
			}
			if len(m.ToolCalls) > 0 {
				calls := make([]any, 0, len(m.ToolCalls))
				for _, c := range m.ToolCalls {
					calls = append(calls, map[string]any{"id": c.ID, "type": "function", "function": map[string]any{"name": c.Name, "arguments": string(transport.Arguments(c.Arguments))}})
				}
				msg["tool_calls"] = calls
			}
			out = append(out, msg)
		case ai.RoleTool:
			out = append(out, map[string]any{"role": "tool", "tool_call_id": m.ToolResult.CallID, "content": transport.ResultText(*m.ToolResult)})
		}
	}
	return out
}

func filePart(f ai.File) map[string]any {
	switch {
	case transport.IsAudio(f):
		format := "wav"
		if f.MIME == "audio/mpeg" {
			format = "mp3"
		}
		return map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": base64.StdEncoding.EncodeToString(f.Data), "format": format}}
	case transport.IsVideo(f):
		return map[string]any{"type": "video_url", "video_url": map[string]any{"url": transport.FileURL(f)}}
	}
	return map[string]any{"type": "file", "file": map[string]any{"filename": transport.FileName(f), "file_data": transport.FileURL(f)}}
}

// signedDetails drops unsigned readable reasoning text, which providers do not need back, and keeps encrypted,
// summary and signed text entries unchanged and in order.
func signedDetails(raw json.RawMessage) json.RawMessage {
	var items []json.RawMessage
	if json.Unmarshal(raw, &items) != nil {
		return raw
	}
	kept := make([]json.RawMessage, 0, len(items))
	for _, item := range items {
		var d struct {
			Type      string  `json:"type"`
			Signature *string `json:"signature"`
		}
		if json.Unmarshal(item, &d) == nil && d.Type == "reasoning.text" && (d.Signature == nil || *d.Signature == "") {
			continue
		}
		kept = append(kept, item)
	}
	b, err := json.Marshal(kept)
	if err != nil {
		return raw
	}
	return b
}
