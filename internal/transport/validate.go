package transport

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"regexp"

	ai "github.com/Dzarlax-AI/go-ai"
)

var toolName = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

const maxCallID = 256

// MaxImages is the most images one request may carry.
const MaxImages = 8

var imageMIME = map[string]bool{"image/jpeg": true, "image/png": true, "image/webp": true, "image/gif": true}

// DataURL is the data: URL form of an image, as OpenAI and OpenRouter expect.
func DataURL(img ai.Image) string {
	return "data:" + img.MIME + ";base64," + base64.StdEncoding.EncodeToString(img.Data)
}

func validImages(images []ai.Image) bool {
	for _, img := range images {
		if !imageMIME[img.MIME] || len(img.Data) == 0 {
			return false
		}
	}
	return len(images) <= MaxImages
}

// validateConversation checks messages, tools, tool choice and reasoning before any network activity.
func validateConversation(r ai.Request, provider string) error {
	bad := func() error { return ai.NewError(provider, "invalid_request", nil) }
	if (r.Prompt != "") == (len(r.Messages) > 0) {
		return bad()
	}
	calls := map[string]bool{}
	images, files, size := 0, 0, 0
	tooLarge := ai.NewError(provider, "request_too_large_or_invalid", nil)
	for i, m := range r.Messages {
		if m.Role != ai.RoleUser && len(m.Images)+len(m.Files) > 0 {
			return bad()
		}
		switch m.Role {
		case ai.RoleUser:
			if (m.Text == "" && len(m.Images)+len(m.Files) == 0) || len(m.ToolCalls) > 0 || m.ToolResult != nil {
				return bad()
			}
			images += len(m.Images)
			files += len(m.Files)
			if !validImages(m.Images) || !validFiles(m.Files) {
				return bad()
			}
			if !fits(m.Images, m.Files, &size) {
				return tooLarge
			}
		case ai.RoleAssistant:
			// A turn that carries only State is left out of the request if the next message goes on with it.
			continued := len(m.State) > 0 && i+1 < len(r.Messages) && r.Messages[i+1].Role == ai.RoleAssistant
			if (m.Text == "" && len(m.ToolCalls) == 0 && !continued && !pausedTurn(provider, m)) || m.ToolResult != nil {
				return bad()
			}
			for _, c := range m.ToolCalls {
				if c.ID == "" || len(c.ID) > maxCallID || !toolName.MatchString(c.Name) || !jsonObjectOrEmpty(c.Arguments) {
					return bad()
				}
				calls[c.ID] = true
			}
		case ai.RoleTool:
			if m.ToolResult == nil || m.Text != "" || len(m.ToolCalls) > 0 || !calls[m.ToolResult.CallID] {
				return bad()
			}
			images += len(m.ToolResult.Images)
			files += len(m.ToolResult.Files)
			if !validImages(m.ToolResult.Images) || !validFiles(m.ToolResult.Files) {
				return bad()
			}
			if !fits(m.ToolResult.Images, m.ToolResult.Files, &size) {
				return tooLarge
			}
		default:
			return bad()
		}
	}
	if images > MaxImages || files > MaxFiles {
		return bad()
	}
	names := map[string]bool{}
	for _, t := range r.Tools {
		if !toolName.MatchString(t.Name) || names[t.Name] {
			return bad()
		}
		names[t.Name] = true
	}
	if !validProviderTools(r.ProviderTools) {
		return bad()
	}
	switch r.ToolChoice.Mode {
	case "":
		if r.ToolChoice.Name != "" {
			return bad()
		}
	case ai.ToolAuto, ai.ToolNone, ai.ToolRequired:
		if r.ToolChoice.Name != "" || len(r.Tools) == 0 && (r.ToolChoice.Mode == ai.ToolRequired || len(r.ProviderTools) == 0) {
			return bad()
		}
	case ai.ToolForce:
		if !names[r.ToolChoice.Name] {
			return bad()
		}
	default:
		return bad()
	}
	if rs := r.Reasoning; rs != nil {
		switch rs.Effort {
		case "", ai.EffortNone, ai.EffortMinimal, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax:
		default:
			return ai.NewError(provider, "invalid_options", nil)
		}
		if (rs.Effort == "") == (rs.BudgetTokens == nil) || (rs.BudgetTokens != nil && *rs.BudgetTokens < 0) {
			return ai.NewError(provider, "invalid_options", nil)
		}
	}
	return nil
}

func jsonObjectOrEmpty(raw json.RawMessage) bool {
	if len(bytes.TrimSpace(raw)) == 0 {
		return true
	}
	var v map[string]json.RawMessage
	return json.Unmarshal(raw, &v) == nil && v != nil
}

// Unsupported is the error for a request feature the provider cannot honour.
func Unsupported(provider string) *ai.Error { return ai.NewError(provider, "unsupported", nil) }
