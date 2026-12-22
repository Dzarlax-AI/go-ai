// Package gemini implements native generateContent: text, structured output, conversations and function calling.
package gemini

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"net/url"
	"regexp"
	"sort"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

const name = "gemini"

// localPrefix marks call IDs generated here because Gemini returned none; they are never sent back to Gemini.
const localPrefix = "local_"

var localIDs = regexp.MustCompile(`^local_[0-9a-f]+_[0-9]+$`)

var providerTools = transport.ProviderTools{Types: map[ai.ProviderToolType]bool{ai.ProviderWebSearch: true, ai.ProviderWebFetch: true,
	ai.ProviderCodeExecution: true}, MaxDomains: -1}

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
	// Function responses with media need Gemini 3 or later.
	media := transport.Media{PDF: true, Audio: true, Video: true, NoResultGIF: true, Results: !strings.HasPrefix(r.Model, "gemini-1") && !strings.HasPrefix(r.Model, "gemini-2")}
	if err := media.Check(name, r.Messages); err != nil {
		return out, err
	}
	if err := providerTools.Check(name, r.ProviderTools); err != nil {
		return out, err
	}
	schema, err := transport.Schema(r.Schema, transport.GeminiSchema)
	if err != nil {
		return out, ai.NewError(name, "invalid_schema", nil)
	}
	config := map[string]any{}
	if r.Temperature != nil {
		config["temperature"] = *r.Temperature
	}
	if r.MaxOutputTokens != nil {
		config["maxOutputTokens"] = *r.MaxOutputTokens
	}
	if schema != nil {
		config["responseMimeType"] = "application/json"
		config["responseJsonSchema"] = schema
	}
	if rs := r.Reasoning; rs != nil {
		switch {
		case rs.BudgetTokens != nil:
			config["thinkingConfig"] = map[string]any{"thinkingBudget": *rs.BudgetTokens}
		case rs.Effort == ai.EffortMax || (rs.Effort == ai.EffortNone && alwaysThinks(r.Model)):
			return out, transport.Unsupported(name)
		case rs.Effort == ai.EffortNone:
			config["thinkingConfig"] = map[string]any{"thinkingBudget": 0}
		default:
			config["thinkingConfig"] = map[string]any{"thinkingLevel": strings.ToUpper(string(rs.Effort))}
		}
	}
	var contents []any
	if len(r.Messages) == 0 {
		contents = []any{map[string]any{"role": "user", "parts": []any{map[string]string{"text": r.Prompt}}}}
	} else {
		contents = buildContents(r.Messages)
	}
	body := map[string]any{"contents": contents, "generationConfig": config}
	if sys := r.SystemText(); sys != "" {
		body["systemInstruction"] = map[string]any{"parts": []any{map[string]string{"text": sys}}}
	}
	var tools []any
	if len(r.Tools) > 0 {
		decls := make([]any, 0, len(r.Tools))
		for _, t := range r.Tools {
			if t.Strict {
				return out, transport.Unsupported(name)
			}
			params, err := transport.ToolSchema(t.Parameters, transport.GeminiSchema, false)
			if err != nil {
				return out, ai.NewError(name, "invalid_schema", nil)
			}
			decl := map[string]any{"name": t.Name, "parametersJsonSchema": params}
			if t.Description != "" {
				decl["description"] = t.Description
			}
			decls = append(decls, decl)
		}
		tools = append(tools, map[string]any{"functionDeclarations": decls})
	}
	for _, t := range r.ProviderTools {
		key := map[ai.ProviderToolType]string{ai.ProviderWebSearch: "googleSearch", ai.ProviderWebFetch: "urlContext", ai.ProviderCodeExecution: "codeExecution"}[t.Type]
		tools = append(tools, map[string]any{key: map[string]any{}})
	}
	if len(tools) > 0 {
		body["tools"] = tools
	}
	if mode := r.ToolChoice.Mode; len(r.ProviderTools) > 0 {
		// The mode governs functions only: "none" would not stop the provider's tools, and a combination allows neither
		// AUTO nor, as far as documented, a forced call.
		if mode != "" && mode != ai.ToolAuto {
			return out, transport.Unsupported(name)
		}
		if len(r.Tools) > 0 {
			body["toolConfig"] = map[string]any{"includeServerSideToolInvocations": true, "functionCallingConfig": map[string]any{"mode": "VALIDATED"}}
		}
	} else if mode != "" {
		fc := map[string]any{}
		switch mode {
		case ai.ToolAuto:
			fc["mode"] = "AUTO"
		case ai.ToolNone:
			fc["mode"] = "NONE"
		case ai.ToolRequired:
			fc["mode"] = "ANY"
		case ai.ToolForce:
			fc["mode"] = "ANY"
			fc["allowedFunctionNames"] = []string{r.ToolChoice.Name}
		}
		body["toolConfig"] = map[string]any{"functionCallingConfig": fc}
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = "https://generativelanguage.googleapis.com/v1beta/models"
	}
	endpoint += "/" + url.PathEscape(r.Model)
	headers := map[string]string{"x-goog-api-key": c.cfg.APIKey}
	batch := newBatch()
	var b []byte
	var id string
	if on == nil {
		b, id, err = transport.Do(ctx, c.cfg, name, endpoint+":generateContent", headers, body, transport.ResponseLimit(r), "x-request-id")
	} else {
		b, id, err = transport.Stream(ctx, c.cfg, name, endpoint+":streamGenerateContent?alt=sse", headers, body, transport.ResponseLimit(r), &assembler{on: on, batch: batch}, "x-request-id")
	}
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		Error          *apiError `json:"error"`
		Model          string    `json:"modelVersion"`
		ID             string    `json:"responseId"`
		PromptFeedback struct {
			BlockReason string `json:"blockReason"`
		} `json:"promptFeedback"`
		Candidates []struct {
			FinishReason string `json:"finishReason"`
			Content      struct {
				Parts []map[string]json.RawMessage `json:"parts"`
			} `json:"content"`
			Grounding json.RawMessage `json:"groundingMetadata"`
		} `json:"candidates"`
		Usage *struct {
			Total     *int `json:"totalTokenCount"`
			Input     *int `json:"promptTokenCount"`
			Output    *int `json:"candidatesTokenCount"`
			Cached    *int `json:"cachedContentTokenCount"`
			Reasoning *int `json:"thoughtsTokenCount"`
		} `json:"usageMetadata"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	if out.RequestID == "" {
		out.RequestID = transport.SafeID(v.ID)
	}
	if v.Error != nil {
		return out, v.Error.convert(out.RequestID, b)
	}
	if v.Model != "" {
		out.Model = v.Model
	}
	if v.Usage != nil {
		out.Usage.TotalTokens = v.Usage.Total
		out.Usage.InputTokens = v.Usage.Input
		if v.Usage.Input != nil {
			cached := 0
			if v.Usage.Cached != nil {
				cached = *v.Usage.Cached
			}
			out.Usage.CachedInputTokens = &cached
		}
		if v.Usage.Output != nil {
			reasoning := 0
			if v.Usage.Reasoning != nil {
				reasoning = *v.Usage.Reasoning
			}
			out.Usage.ReasoningTokens = &reasoning
			output := *v.Usage.Output + reasoning
			out.Usage.OutputTokens = &output
		} else if v.Usage.Input != nil && v.Usage.Total != nil && v.Usage.Reasoning != nil && *v.Usage.Input+*v.Usage.Reasoning == *v.Usage.Total {
			// The output limit ended the response before any answer: the total shows that thoughts are the whole output.
			out.Usage.ReasoningTokens = v.Usage.Reasoning
			out.Usage.OutputTokens = v.Usage.Reasoning
		}
	}
	if v.PromptFeedback.BlockReason != "" {
		out.Status = ai.Refusal
		out.FinishReason = v.PromptFeedback.BlockReason
		return out, nil
	}
	if len(v.Candidates) == 0 {
		return out, ai.NewError(name, "invalid_response", nil)
	}
	candidate := v.Candidates[0]
	out.FinishReason = candidate.FinishReason
	parts := stripThoughts(candidate.Content.Parts)
	text, calls, ok := parseParts(parts, batch)
	switch candidate.FinishReason {
	case "STOP":
		out.Status = ai.Complete
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII":
		out.Status = ai.Refusal
		return out, nil
	default:
		out.Status = ai.Incomplete
	}
	out.Text = text
	var sources grounding
	_ = json.Unmarshal(candidate.Grounding, &sources) // malformed fields only cost their citations
	out.Citations = sources.citations(candidate.Content.Parts, text)
	if out.Status == ai.Incomplete {
		if candidate.FinishReason == "MAX_TOKENS" {
			out.IncompleteReason = ai.IncompleteMaxOutputTokens
		} else {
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
	out.ToolCalls = calls
	out.Message = ai.Message{Role: ai.RoleAssistant, Text: text, ToolCalls: calls, State: transport.WrapState(name, savedTurn{Parts: parts, Batch: batch})}
	return out, nil
}

// alwaysThinks reports whether thinking cannot be turned off for model: a zero budget is accepted, but the model may
// still think. This is documented for Gemini 4 and was seen in live responses of the other two.
func alwaysThinks(model string) bool {
	for _, prefix := range []string{"gemini-4", "gemini-helium", "gemini-3.8-flash", "gemini-2.5-pro"} {
		if strings.HasPrefix(model, prefix) {
			return true
		}
	}
	return false
}

// stripThoughts blanks thought text but keeps the parts, so their thought signatures can be replayed.
func stripThoughts(parts []map[string]json.RawMessage) []map[string]json.RawMessage {
	out := make([]map[string]json.RawMessage, 0, len(parts))
	for _, p := range parts {
		var thought bool
		if raw, ok := p["thought"]; ok && json.Unmarshal(raw, &thought) == nil && thought {
			q := make(map[string]json.RawMessage, len(p))
			for k, v := range p {
				q[k] = v
			}
			if _, ok := q["text"]; ok {
				q["text"] = json.RawMessage(`""`)
			}
			p = q
		}
		out = append(out, p)
	}
	return out
}

// savedTurn is the State of a model turn: its parts (thought text blanked) and the tag used for local call IDs.
type savedTurn struct {
	Parts []map[string]json.RawMessage `json:"parts"`
	Batch string                       `json:"batch"`
}

// newBatch returns a random tag that makes local call IDs unique across responses.
func newBatch() string {
	b := make([]byte, 6)
	if _, err := rand.Read(b); err != nil {
		return "0"
	}
	return hex.EncodeToString(b)
}

// parseParts extracts non-thought text and function calls. Calls without a provider ID get local IDs made from batch,
// which is stored in State so replay derives the same IDs.
func parseParts(parts []map[string]json.RawMessage, batch string) (text string, calls []ai.ToolCall, ok bool) {
	ok = true
	for _, p := range parts {
		var thought bool
		if raw, exists := p["thought"]; exists && json.Unmarshal(raw, &thought) != nil {
			ok = false
			continue
		}
		if raw, exists := p["functionCall"]; exists {
			var fc struct {
				ID   string          `json:"id"`
				Name string          `json:"name"`
				Args json.RawMessage `json:"args"`
			}
			if json.Unmarshal(raw, &fc) != nil || fc.Name == "" {
				ok = false
				continue
			}
			args, valid := transport.ParseArguments(string(fc.Args))
			if !valid {
				ok = false
				continue
			}
			id := fc.ID
			if id == "" {
				id = localID(batch, len(calls))
			}
			calls = append(calls, ai.ToolCall{ID: id, Name: fc.Name, Arguments: args})
			continue
		}
		if raw, exists := p["text"]; exists && !thought {
			var s string
			if json.Unmarshal(raw, &s) != nil {
				ok = false
				continue
			}
			text += s
		}
	}
	return text, calls, ok
}

func providerID(id string) string {
	if localIDs.MatchString(id) {
		return ""
	}
	return id
}

func buildContents(messages []ai.Message) []any {
	var contents []any
	var responses []orderedResponse
	flush := func() {
		if len(responses) > 0 {
			// Gemini pairs results without IDs with calls by name and order, so send results in call order.
			sort.SliceStable(responses, func(a, b int) bool { return responses[a].pos.less(responses[b].pos) })
			parts := make([]any, len(responses))
			for i, r := range responses {
				parts[i] = r.part
			}
			contents = append(contents, map[string]any{"role": "user", "parts": parts})
			responses = nil
		}
	}
	for i, m := range messages {
		if m.Role != ai.RoleTool {
			flush()
		}
		switch m.Role {
		case ai.RoleUser:
			parts := attachments(m.Files, m.Images)
			if m.Text != "" {
				parts = append(parts, map[string]string{"text": m.Text})
			}
			contents = append(contents, map[string]any{"role": "user", "parts": parts})
		case ai.RoleAssistant:
			if data, ok := transport.UnwrapState(name, m.State); ok {
				var saved savedTurn
				if json.Unmarshal(data, &saved) == nil && len(saved.Parts) > 0 {
					if text, calls, valid := parseParts(saved.Parts, saved.Batch); valid && transport.SameTurn(m, text, calls) {
						contents = append(contents, map[string]any{"role": "model", "parts": saved.Parts})
						continue
					}
				}
			}
			var parts []any
			if m.Text != "" {
				parts = append(parts, map[string]string{"text": m.Text})
			}
			for _, c := range m.ToolCalls {
				fc := map[string]any{"name": c.Name, "args": transport.Arguments(c.Arguments)}
				if id := providerID(c.ID); id != "" {
					fc["id"] = id
				}
				parts = append(parts, map[string]any{"functionCall": fc})
			}
			if len(parts) > 0 { // otherwise it holds only another provider's State
				contents = append(contents, map[string]any{"role": "model", "parts": parts})
			}
		case ai.RoleTool:
			res := m.ToolResult
			call, pos := findCall(messages, i, res.CallID)
			key := "output"
			if res.IsError {
				key = "error"
			}
			fr := map[string]any{"name": call.Name, "response": map[string]string{key: res.Content}}
			if id := providerID(res.CallID); id != "" {
				fr["id"] = id
			}
			if len(res.Images)+len(res.Files) > 0 {
				fr["parts"] = attachments(res.Files, res.Images)
			}
			responses = append(responses, orderedResponse{pos: pos, part: map[string]any{"functionResponse": fr}})
		}
	}
	flush()
	return contents
}

// attachments encodes files and images as inline parts.
func attachments(files []ai.File, images []ai.Image) []any {
	parts := make([]any, 0, len(files)+len(images)+1)
	add := func(mime, name string, data []byte) {
		blob := map[string]string{"mimeType": mime, "data": base64.StdEncoding.EncodeToString(data)}
		if name != "" {
			blob["displayName"] = name
		}
		parts = append(parts, map[string]any{"inlineData": blob})
	}
	for _, f := range files {
		add(f.MIME, f.Name, f.Data)
	}
	for _, img := range images {
		add(img.MIME, "", img.Data)
	}
	return parts
}

type callPos struct{ message, index int }

func (p callPos) less(q callPos) bool {
	return p.message < q.message || (p.message == q.message && p.index < q.index)
}

type orderedResponse struct {
	pos  callPos
	part map[string]any
}

// findCall returns the tool call with id from the assistant messages before index before, and its position.
func findCall(messages []ai.Message, before int, id string) (ai.ToolCall, callPos) {
	for i := before - 1; i >= 0; i-- {
		for j, c := range messages[i].ToolCalls {
			if c.ID == id {
				return c, callPos{i, j}
			}
		}
	}
	return ai.ToolCall{}, callPos{}
}
