package transport

import (
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
)

// maxErrorBody bounds how much of an error body is read to classify it.
const maxErrorBody = 64 << 10

// classify maps a provider error to one of the fixed ai.Code values. The body is only matched against known
// identifiers and phrases; nothing from it is returned, so upstream text cannot leak.
func classify(provider string, status int, body []byte) string {
	ids, message := errorFields(body)
	has := func(names ...string) bool {
		for _, n := range names {
			if ids[n] {
				return true
			}
		}
		return false
	}
	says := func(phrases ...string) bool {
		for _, p := range phrases {
			if strings.Contains(message, p) {
				return true
			}
		}
		return false
	}
	switch {
	case has("context_length_exceeded", "token_limit_exceeded", "max_tokens_exceeded") ||
		says("prompt is too long", "maximum context length", "exceed context limit", "exceeds the context window", "exceeds the maximum number of tokens allowed"):
		return ai.CodeContextLength
	case says("bound to a different conversation", "thought_signature", "thought signature") ||
		provider == "deepseek" && says("must be passed back to the api"):
		return ai.CodeInvalidHistory
	case has("invalid_json_schema", "invalid_function_parameters") ||
		says("output_config.format.schema", "schema is too complex", "response_json_schema", "responsejsonschema", "invalid schema for"):
		return ai.CodeInvalidSchema
	case status == 402 || has("insufficient_quota", "credit_balance_exhausted", "billing_error", "payment_required",
		"organization_spend_limit_exceeded", "project_spend_limit_exceeded", "api_key_spend_limit_exceeded",
		"organization_usage_limit_exceeded") || says("credit balance is too low"):
		return ai.CodeQuota
	case has("content_policy_violation", "misalignment_policy_violation",
		"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked") ||
		provider == "deepseek" && says("content exists risk"):
		return ai.CodeContentPolicy
	case status == 401 || has("authentication_error", "invalid_api_key", "api_key_invalid"):
		return ai.CodeAuth
	case status == 403:
		return ai.CodePermission
	case status == 404 ||
		provider == "deepseek" && says("supported api model names are") || provider == "openrouter" && says("is not a valid model id"):
		return ai.CodeNotFound
	case status == 408 || status == 504 || status == 524:
		return ai.CodeTimeout
	case status == 413:
		return ai.CodeRequestTooLarge
	case status == 429:
		return ai.CodeRateLimit
	case status == 503 || status == 529 || has("server_is_overloaded", "overloaded_error"):
		return ai.CodeOverloaded
	case status >= 500:
		return ai.CodeServer
	case status == 400 || status == 422:
		return ai.CodeInvalidRequest
	}
	return ""
}

// errorFields collects lower-case identifiers (code, type, status, reason, error_type) and the message from the error
// shapes the supported APIs use. The error is an "error" object, an "error" or "detail" string, a "detail" object, or
// the top-level object itself.
func errorFields(body []byte) (map[string]bool, string) {
	ids := map[string]bool{}
	var top map[string]any
	if json.Unmarshal(body, &top) != nil {
		return ids, ""
	}
	var message string
	collect := func(m map[string]any) {
		for _, k := range []string{"code", "type", "status", "reason", "error_type"} {
			if s, ok := m[k].(string); ok {
				ids[strings.ToLower(s)] = true
			}
		}
		if s, ok := m["message"].(string); ok {
			message += " " + strings.ToLower(s)
		}
	}
	collect(top)
	switch d := top["detail"].(type) {
	case string:
		ids[strings.ToLower(d)] = true
		message += " " + strings.ToLower(d)
	case map[string]any:
		collect(d)
	}
	switch e := top["error"].(type) {
	case string:
		message += " " + strings.ToLower(e)
	case map[string]any:
		collect(e)
		if meta, ok := e["metadata"].(map[string]any); ok {
			collect(meta)
		}
		if details, ok := e["details"].([]any); ok {
			for _, d := range details {
				if m, ok := d.(map[string]any); ok {
					collect(m)
				}
			}
		}
	}
	return ids, message
}
