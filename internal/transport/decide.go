package transport

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode"
	"unicode/utf8"

	ai "github.com/Dzarlax-AI/go-ai"
)

const (
	maxChoices     = 255
	maxLevels      = 10
	maxChoiceValue = 128
)

// ValidateDecision rejects malformed decision requests before any network activity. routed accepts model IDs with a
// vendor prefix. maxQuestions is the provider's documented limit, or 0.
func ValidateDecision(cfg ai.Config, r ai.DecisionRequest, provider string, routed bool, maxQuestions int) error {
	model := modelID
	if routed {
		model = routedModelID
	}
	if err := validateConfig(cfg, r.Model, provider, model); err != nil {
		return err
	}
	bad := ai.NewError(provider, "invalid_request", nil)
	if r.Input != "" && len(r.Data) > 0 || r.Input == "" && len(r.Data) == 0 && len(r.Images)+len(r.Files) == 0 {
		return bad
	}
	if len(r.Data) > 0 && !validData(r.Data) || !validImages(r.Images) || !validFiles(r.Files) {
		return bad
	}
	if size := 0; !fits(r.Images, r.Files, &size) {
		return ai.NewError(provider, "request_too_large_or_invalid", nil)
	}
	if len(r.Questions) == 0 || maxQuestions > 0 && len(r.Questions) > maxQuestions {
		return bad
	}
	names := map[string]bool{}
	for _, q := range r.Questions {
		if !toolName.MatchString(q.Name) || names[q.Name] || strings.TrimSpace(q.Instructions) == "" || !validOptions(q) {
			return bad
		}
		names[q.Name] = true
	}
	return nil
}

func validData(raw json.RawMessage) bool {
	first := bytes.TrimLeft(raw, " \t\r\n")
	return json.Valid(raw) && (first[0] == '{' || first[0] == '[')
}

func validOptions(q ai.Question) bool {
	switch q.Type {
	case ai.QuestionYesNo:
		return len(q.Options) == 0
	case ai.QuestionChoice:
		if len(q.Options) < 2 || len(q.Options) > maxChoices {
			return false
		}
	case ai.QuestionScore:
		if len(q.Options) < 2 || len(q.Options) > maxLevels {
			return false
		}
	default:
		return false
	}
	seen := map[string]bool{}
	for _, o := range q.Options {
		if strings.TrimSpace(o.Value) == "" || seen[o.Value] {
			return false
		}
		seen[o.Value] = true
		if q.Type == ai.QuestionChoice && (!utf8.ValidString(o.Value) || utf8.RuneCountInString(o.Value) > maxChoiceValue ||
			strings.TrimSpace(o.Value) != o.Value || strings.ContainsFunc(o.Value, unicode.IsControl)) {
			return false
		}
	}
	return true
}
