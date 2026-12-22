package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/decisions"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

var _ ai.Decider = (*Client)(nil)

const (
	maxQuestions = 400
	// Documented limits of an input_json part.
	maxInputJSON   = 256 << 10
	maxInputLevels = 32
	maxInputValues = 10000
)

// Decide answers closed questions through the Decisions API.
func (c *Client) Decide(ctx context.Context, r ai.DecisionRequest) (ai.DecisionResponse, error) {
	out := ai.DecisionResponse{Provider: api.Name, Model: r.Model}
	if err := transport.ValidateDecision(c.cfg, r, api.Name, false, maxQuestions); err != nil {
		return out, err
	}
	if len(r.Files) > 0 {
		return out, transport.Unsupported(api.Name)
	}
	body := map[string]any{"model": r.Model, "questions": encodeQuestions(r.Questions)}
	if len(r.Images) == 0 && r.Input != "" {
		body["input"] = r.Input
	} else {
		var parts []any
		for _, img := range r.Images {
			parts = append(parts, map[string]any{"type": "input_image", "image_url": transport.DataURL(img)})
		}
		switch {
		case r.Input != "":
			parts = append(parts, map[string]any{"type": "input_text", "text": r.Input})
		case len(r.Data) > 0:
			parts = append(parts, dataPart(r.Data))
		}
		body["input"] = []any{map[string]any{"role": "user", "content": parts}}
	}
	endpoint := strings.TrimRight(c.cfg.BaseURL, "/")
	if endpoint == "" {
		endpoint = api.BaseURL
	}
	b, id, err := transport.Do(ctx, c.cfg, api.Name, endpoint+"/decisions", map[string]string{"Authorization": "Bearer " + c.cfg.APIKey}, body, transport.MaxResponse, "x-request-id")
	out.RequestID = id
	if err != nil {
		return out, err
	}
	var v struct {
		Model   string `json:"model"`
		Answers []struct {
			Type          string          `json:"type"`
			Name          string          `json:"name"`
			Probability   *float64        `json:"probability"`
			Choice        json.RawMessage `json:"choice"`
			Score         *float64        `json:"score"`
			Confidence    *float64        `json:"confidence"`
			Probabilities []struct {
				Value       json.RawMessage `json:"value"`
				Label       string          `json:"label"`
				Probability *float64        `json:"probability"`
			} `json:"probabilities"`
		} `json:"answers"`
		Usage *struct {
			Input   *int `json:"input_tokens"`
			Output  *int `json:"output_tokens"`
			Total   *int `json:"total_tokens"`
			Details struct {
				Cached     *int `json:"cached_tokens"`
				CacheWrite *int `json:"cache_write_tokens"`
			} `json:"input_tokens_details"`
			OutputDetails struct {
				Reasoning *int `json:"reasoning_tokens"`
			} `json:"output_tokens_details"`
		} `json:"usage"`
	}
	if json.Unmarshal(b, &v) != nil {
		return out, ai.NewError(api.Name, "invalid_response", nil)
	}
	if v.Model != "" {
		out.Model = v.Model
	}
	if u := v.Usage; u != nil {
		out.Usage = ai.Usage{InputTokens: u.Input, OutputTokens: u.Output, TotalTokens: u.Total, CachedInputTokens: u.Details.Cached,
			CacheWriteTokens: u.Details.CacheWrite, ReasoningTokens: u.OutputDetails.Reasoning}
	}
	answers := make(map[string]decisions.Answer, len(v.Answers))
	for _, a := range v.Answers {
		answer := decisions.Answer{Refused: a.Type == "refusal", Probability: a.Probability, Score: a.Score, Confidence: a.Confidence}
		switch a.Type {
		case "predicate":
			answer.Type = ai.QuestionYesNo
		case "choice":
			answer.Type = ai.QuestionChoice
			_ = json.Unmarshal(a.Choice, &answer.Choice)
		case "score":
			answer.Type = ai.QuestionScore
		}
		if len(a.Probabilities) > 0 {
			answer.Probabilities = make(map[string]*float64, len(a.Probabilities))
		}
		for _, p := range a.Probabilities {
			key := p.Label
			if a.Type == "choice" {
				_ = json.Unmarshal(p.Value, &key)
			} else if level := -1; json.Unmarshal(p.Value, &level) != nil || !isLevel(r.Questions, a.Name, level, p.Label) {
				return out, ai.NewError(api.Name, "invalid_response", nil)
			}
			if _, twice := answer.Probabilities[key]; twice {
				return out, ai.NewError(api.Name, "invalid_response", nil)
			}
			answer.Probabilities[key] = p.Probability
		}
		if _, twice := answers[a.Name]; twice {
			return out, ai.NewError(api.Name, "invalid_response", nil)
		}
		answers[a.Name] = answer
	}
	out.Decisions, err = decisions.Resolve(api.Name, r.Questions, answers)
	return out, err
}

// isLevel reports whether label is the given level of the question's scale.
func isLevel(questions []ai.Question, name string, level int, label string) bool {
	for _, q := range questions {
		if q.Name == name {
			return level >= 0 && level < len(q.Options) && q.Options[level].Value == label
		}
	}
	return false
}

func encodeQuestions(questions []ai.Question) []any {
	out := make([]any, len(questions))
	for i, q := range questions {
		v := map[string]any{"name": q.Name, "instructions": q.Instructions}
		kind, list, key := "predicate", "", ""
		switch q.Type {
		case ai.QuestionChoice:
			kind, list, key = "choice", "choices", "value"
		case ai.QuestionScore:
			kind, list, key = "score", "levels", "label"
		}
		v["type"] = kind
		if list != "" {
			options := make([]any, len(q.Options))
			for j, o := range q.Options {
				option := map[string]any{key: o.Value}
				if o.Description != "" {
					option["description"] = o.Description
				}
				options[j] = option
			}
			v[list] = options
		}
		out[i] = v
	}
	return out
}

// dataPart sends JSON as input_json, which takes an object or an array of objects of limited size, or else as text.
func dataPart(raw json.RawMessage) map[string]any {
	var compact bytes.Buffer
	_ = json.Compact(&compact, raw)
	var v any
	_ = json.Unmarshal(raw, &v)
	if compact.Len() <= maxInputJSON && objects(v) && levels(v) <= maxInputLevels && values(v) <= maxInputValues {
		return map[string]any{"type": "input_json", "data": json.RawMessage(compact.Bytes())}
	}
	return map[string]any{"type": "input_text", "text": compact.String()}
}

// objects reports whether v is an object or an array of objects.
func objects(v any) bool {
	if list, ok := v.([]any); ok {
		for _, x := range list {
			if _, ok := x.(map[string]any); !ok {
				return false
			}
		}
		return true
	}
	_, ok := v.(map[string]any)
	return ok
}

func levels(v any) int {
	deepest := 0
	switch v := v.(type) {
	case map[string]any:
		for _, x := range v {
			deepest = max(deepest, levels(x))
		}
	case []any:
		for _, x := range v {
			deepest = max(deepest, levels(x))
		}
	default:
		return 0
	}
	return deepest + 1
}

// values counts v and everything in it.
func values(v any) int {
	n := 1
	switch v := v.(type) {
	case map[string]any:
		for _, x := range v {
			n += values(x)
		}
	case []any:
		for _, x := range v {
			n += values(x)
		}
	}
	return n
}
