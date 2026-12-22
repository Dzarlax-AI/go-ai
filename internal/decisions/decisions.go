// Package decisions holds what the decision APIs share: checking answers against questions, and the question format of
// TypeSafe, Gemini and OpenRouter.
package decisions

import (
	"bytes"
	"encoding/json"
	"strconv"

	ai "github.com/Dzarlax-AI/go-ai"
)

// Answer is a provider's answer before it is checked.
type Answer struct {
	Refused       bool
	Type          ai.QuestionType
	Probability   *float64
	Choice        string
	Score         *float64
	Confidence    *float64
	Probabilities map[string]*float64 // by option value; nil if the provider reports none
}

// tolerance absorbs rounding in reported numbers.
const tolerance = 1e-6

// within returns v clamped to 0..limit. ok is false if v is missing or beyond the tolerance.
func within(v *float64, limit float64) (value float64, ok bool) {
	if v == nil || *v < -tolerance || *v > limit+tolerance {
		return 0, false
	}
	return min(max(*v, 0), limit), true
}

// Resolve matches answers to questions. A missing, mistyped or impossible answer makes the whole response invalid,
// so that it cannot be read as a "no".
func Resolve(provider string, questions []ai.Question, answers map[string]Answer) ([]ai.Decision, error) {
	invalid := ai.NewError(provider, "invalid_response", nil)
	out := make([]ai.Decision, 0, len(questions))
	for _, q := range questions {
		a, ok := answers[q.Name]
		if !ok {
			return nil, invalid
		}
		d := ai.Decision{Name: q.Name, Type: q.Type}
		if a.Refused {
			d.Refused = true
			out = append(out, d)
			continue
		}
		if a.Type != q.Type {
			return nil, invalid
		}
		if a.Confidence != nil {
			c, ok := within(a.Confidence, 1)
			if !ok {
				return nil, invalid
			}
			d.Confidence = &c
		}
		// A distribution is complete or absent; a gap would read as a zero.
		if len(a.Probabilities) > 0 {
			if len(a.Probabilities) != len(q.Options) {
				return nil, invalid
			}
			for _, o := range q.Options {
				p, ok := within(a.Probabilities[o.Value], 1)
				if !ok {
					return nil, invalid
				}
				d.Probabilities = append(d.Probabilities, ai.OptionProbability{Value: o.Value, Probability: p})
			}
		}
		switch q.Type {
		case ai.QuestionYesNo:
			if d.Probability, ok = within(a.Probability, 1); !ok {
				return nil, invalid
			}
		case ai.QuestionChoice:
			found := false
			for _, o := range q.Options {
				found = found || o.Value == a.Choice
			}
			if !found {
				return nil, invalid
			}
			d.Choice = a.Choice
		case ai.QuestionScore:
			if d.Score, ok = within(a.Score, float64(len(q.Options)-1)); !ok {
				return nil, invalid
			}
		}
		out = append(out, d)
	}
	return out, nil
}

// Refuse returns a refusal for every question.
func Refuse(questions []ai.Question) []ai.Decision {
	out := make([]ai.Decision, len(questions))
	for i, q := range questions {
		out[i] = ai.Decision{Name: q.Name, Type: q.Type, Refused: true}
	}
	return out
}

// Questions encodes questions as the object that TypeSafe, Gemini and OpenRouter share. It keeps their order and the
// order of the options.
func Questions(questions []ai.Question) json.RawMessage {
	keys := make([]string, len(questions))
	values := make([]any, len(questions))
	for i, q := range questions {
		keys[i] = q.Name
		v := map[string]any{"instructions": q.Instructions}
		switch q.Type {
		case ai.QuestionYesNo:
			v["type"] = "noul"
		case ai.QuestionChoice:
			v["type"] = "choice"
			names := make([]string, len(q.Options))
			descriptions := make([]any, len(q.Options))
			for j, o := range q.Options {
				names[j] = o.Value
				// Not every provider documents an empty description, but the value describes itself.
				descriptions[j] = o.Description
				if o.Description == "" {
					descriptions[j] = o.Value
				}
			}
			v["criteria"] = ordered(names, descriptions)
		case ai.QuestionScore:
			v["type"] = "score"
			levels := make([]string, len(q.Options))
			for j, o := range q.Options {
				levels[j] = o.Value
				if o.Description != "" {
					levels[j] += ": " + o.Description
				}
			}
			v["criteria"] = levels
		}
		values[i] = v
	}
	return ordered(keys, values)
}

// ordered encodes a JSON object with its keys in the given order.
func ordered(keys []string, values []any) json.RawMessage {
	var b bytes.Buffer
	b.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		key, _ := json.Marshal(k)
		value, _ := json.Marshal(values[i])
		b.Write(key)
		b.WriteByte(':')
		b.Write(value)
	}
	b.WriteByte('}')
	return b.Bytes()
}

// Parse reads answers in the format that TypeSafe, Gemini and OpenRouter share.
func Parse(provider string, questions []ai.Question, raw map[string]json.RawMessage) ([]ai.Decision, error) {
	answers := make(map[string]Answer, len(raw))
	for _, q := range questions {
		data, ok := raw[q.Name]
		if !ok {
			continue
		}
		var v struct {
			Type          string              `json:"type"`
			Noul          *float64            `json:"noul"`
			Choice        string              `json:"choice"`
			Score         *float64            `json:"score"`
			Confidence    *float64            `json:"confidence"`
			Probabilities map[string]*float64 `json:"probabilities"`
		}
		if json.Unmarshal(data, &v) != nil {
			return nil, ai.NewError(provider, "invalid_response", nil)
		}
		a := Answer{Refused: v.Type == "refusal", Probability: v.Noul, Choice: v.Choice, Score: v.Score, Confidence: v.Confidence, Probabilities: v.Probabilities}
		switch v.Type {
		case "noul":
			a.Type = ai.QuestionYesNo
		case "choice":
			a.Type = ai.QuestionChoice
		case "score":
			a.Type = ai.QuestionScore
			// Score probabilities are keyed by level number.
			a.Probabilities = make(map[string]*float64, len(v.Probabilities))
			for key, p := range v.Probabilities {
				n, err := strconv.Atoi(key)
				if err != nil || n < 0 || n >= len(q.Options) {
					return nil, ai.NewError(provider, "invalid_response", nil)
				}
				a.Probabilities[q.Options[n].Value] = p
			}
		}
		answers[q.Name] = a
	}
	return Resolve(provider, questions, answers)
}
