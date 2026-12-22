package gemini

import (
	"encoding/json"
	"fmt"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

type part = map[string]json.RawMessage

// assembler joins stream chunks, each of which is a partial GenerateContentResponse.
type assembler struct {
	on        transport.Emitter
	batch     string
	calls     int
	top       map[string]json.RawMessage
	parts     []part
	text      strings.Builder // text of the last part while merging
	open      bool            // the last part is still open for merging
	grounding groundingParts
	finish    string
	block     bool
}

// apiError is an error that arrives with HTTP status 200.
type apiError struct {
	Code int `json:"code"`
}

func (e *apiError) convert(id string, data []byte) error {
	status := e.Code
	if status < 400 || status > 599 {
		status = 500
	}
	return transport.StatusError(name, status, id, data)
}

func (a *assembler) Event(data []byte) (bool, error) {
	var chunk struct {
		Error          *apiError `json:"error"`
		PromptFeedback struct {
			BlockReason string `json:"blockReason"`
		} `json:"promptFeedback"`
		Candidates []struct {
			FinishReason string `json:"finishReason"`
			Content      struct {
				Parts []part `json:"parts"`
			} `json:"content"`
			Grounding json.RawMessage `json:"groundingMetadata"`
		} `json:"candidates"`
	}
	var top map[string]json.RawMessage
	if json.Unmarshal(data, &chunk) != nil || json.Unmarshal(data, &top) != nil {
		return false, ai.NewError(name, "invalid_response", nil)
	}
	if chunk.Error != nil {
		return false, chunk.Error.convert("", data)
	}
	if a.top == nil {
		a.top = map[string]json.RawMessage{}
	}
	// The latest usage and model win; candidates are rebuilt from their parts.
	for k, v := range top {
		if k != "candidates" {
			a.top[k] = v
		}
	}
	a.block = a.block || chunk.PromptFeedback.BlockReason != ""
	if len(chunk.Candidates) == 0 {
		return false, nil
	}
	c := chunk.Candidates[0]
	if c.FinishReason != "" {
		a.finish = c.FinishReason
	}
	var g groundingParts
	_ = json.Unmarshal(c.Grounding, &g)
	a.grounding.Chunks = append(a.grounding.Chunks, g.Chunks...)
	a.grounding.Supports = append(a.grounding.Supports, g.Supports...)
	for _, p := range c.Content.Parts {
		if err := a.add(p); err != nil {
			return false, err
		}
	}
	return false, nil
}

// add appends a part. Only plain text parts of the same kind are merged: a part with a thought signature has to go
// back to the model exactly as it came.
func (a *assembler) add(p part) error {
	var s string
	var thought bool
	raw, isText := p["text"]
	plain := isText && json.Unmarshal(raw, &s) == nil
	for k, v := range p {
		switch k {
		case "text":
		case "thought":
			plain = plain && json.Unmarshal(v, &thought) == nil
		default:
			plain = false
		}
	}
	if plain {
		if s == "" {
			return nil
		}
		if thought {
			s = "" // thought text is never kept, but the part shows that there was a thought
		}
		var last bool
		if a.open {
			_ = json.Unmarshal(a.parts[len(a.parts)-1]["thought"], &last)
		}
		if !a.open || last != thought {
			a.closeText()
			a.parts = append(a.parts, p)
			a.open = true
		}
		a.text.WriteString(s)
		return a.on.Text(s)
	}
	a.closeText()
	// Events must show the same argument bytes as the response, which is encoded again.
	for k, v := range p {
		if b, err := transport.Marshal(v); err == nil {
			p[k] = b
		}
	}
	a.parts = append(a.parts, p)
	text, calls, _ := parseParts([]part{p}, a.batch)
	if err := a.on.Text(text); err != nil {
		return err
	}
	for _, c := range calls {
		// The same ID that parseParts derives for the whole turn.
		var fc struct {
			ID string `json:"id"`
		}
		if json.Unmarshal(p["functionCall"], &fc) == nil && fc.ID == "" {
			c.ID = localID(a.batch, a.calls)
		}
		a.calls++
		if err := a.on.Call(c); err != nil {
			return err
		}
	}
	return nil
}

func (a *assembler) closeText() {
	if a.open {
		b, _ := transport.Marshal(a.text.String())
		a.parts[len(a.parts)-1]["text"] = b
		a.text.Reset()
		a.open = false
	}
}

// Body needs a finish reason, because the stream has no terminal event.
func (a *assembler) Body() ([]byte, bool) {
	if a.finish == "" && !a.block {
		return nil, false
	}
	a.closeText()
	if a.finish != "" {
		c, err := transport.Marshal([]any{map[string]any{"finishReason": a.finish, "content": map[string]any{"role": "model", "parts": a.parts}, "groundingMetadata": a.grounding}})
		if err != nil {
			return nil, false
		}
		a.top["candidates"] = c
	}
	b, err := transport.Marshal(a.top)
	return b, err == nil
}

// localID is the ID of the n-th call of a turn when Gemini gives none.
func localID(batch string, n int) string { return fmt.Sprintf("%s%s_%d", localPrefix, batch, n) }
