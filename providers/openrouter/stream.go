package openrouter

import (
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

type callDelta struct {
	Index    *int   `json:"index"`
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type partialCall struct {
	id, name string
	args     strings.Builder
}

// detail is a reasoning entry whose text may still grow.
type detail struct {
	fields map[string]json.RawMessage
	text   map[string]*strings.Builder
}

func (d *detail) add(fields map[string]json.RawMessage) {
	for k, v := range fields {
		switch {
		case !present(v):
		case k == "text" || k == "summary":
			if d.text == nil {
				d.text = map[string]*strings.Builder{}
			}
			if d.text[k] == nil {
				d.text[k] = &strings.Builder{}
			}
			d.text[k].WriteString(field(fields, k))
		default:
			d.fields[k] = v
		}
	}
}

func (d *detail) build() map[string]json.RawMessage {
	for k, s := range d.text {
		d.fields[k], _ = transport.Marshal(s.String())
	}
	return d.fields
}

// assembler rebuilds a chat completion from its chunks.
type assembler struct {
	on          transport.Emitter
	id, model   string
	content     strings.Builder
	refusal     strings.Builder
	calls       []*partialCall
	callIndex   map[int]*partialCall
	details     []*detail
	detailIndex map[string]*detail // readable entries by type and index
	annotations []json.RawMessage
	finish      string
	choiceError json.RawMessage
	usage       json.RawMessage
	done        bool
}

func (a *assembler) Event(data []byte) (bool, error) {
	if string(data) == "[DONE]" {
		a.done = true
		return true, nil
	}
	var chunk struct {
		ID      string          `json:"id"`
		Model   string          `json:"model"`
		Error   *apiError       `json:"error"`
		Usage   json.RawMessage `json:"usage"`
		Choices []struct {
			FinishReason *string         `json:"finish_reason"`
			Error        json.RawMessage `json:"error"`
			Delta        struct {
				Content     *string                      `json:"content"`
				Refusal     *string                      `json:"refusal"`
				ToolCalls   []callDelta                  `json:"tool_calls"`
				Details     []map[string]json.RawMessage `json:"reasoning_details"`
				Annotations []json.RawMessage            `json:"annotations"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if json.Unmarshal(data, &chunk) != nil {
		return false, ai.NewError(name, "invalid_response", nil)
	}
	if a.id == "" {
		a.id = chunk.ID
	}
	if chunk.Error != nil {
		return false, transport.StatusError(name, chunk.Error.status(), transport.SafeID(a.id), data)
	}
	if chunk.Model != "" {
		a.model = chunk.Model
	}
	if present(chunk.Usage) {
		a.usage = chunk.Usage
	}
	if len(chunk.Choices) == 0 {
		return false, nil
	}
	c := chunk.Choices[0]
	for _, d := range c.Delta.Details {
		a.addDetail(d)
	}
	a.annotations = append(a.annotations, c.Delta.Annotations...)
	if c.Delta.Refusal != nil {
		a.refusal.WriteString(*c.Delta.Refusal)
	}
	for _, d := range c.Delta.ToolCalls {
		a.addCall(d)
	}
	if c.Delta.Content != nil {
		a.content.WriteString(*c.Delta.Content)
		if err := a.on.Text(*c.Delta.Content); err != nil {
			return false, err
		}
	}
	if present(c.Error) {
		a.choiceError = c.Error
		a.done = true
		return true, nil
	}
	if c.FinishReason != nil && *c.FinishReason != "" && a.finish == "" {
		a.finish = *c.FinishReason
		if a.finish == "stop" || a.finish == "tool_calls" {
			return false, a.reportCalls()
		}
	}
	return false, nil
}

func present(raw json.RawMessage) bool { return len(raw) > 0 && string(raw) != "null" }

// addCall merges a tool call fragment. The first fragment of a call carries its ID and name, later ones only arguments.
func (a *assembler) addCall(d callDelta) {
	var call *partialCall
	if d.Index != nil {
		call = a.callIndex[*d.Index]
	} else if d.ID == "" && len(a.calls) > 0 {
		call = a.calls[len(a.calls)-1]
	}
	if call == nil {
		call = &partialCall{}
		a.calls = append(a.calls, call)
		if d.Index != nil {
			if a.callIndex == nil {
				a.callIndex = map[int]*partialCall{}
			}
			a.callIndex[*d.Index] = call
		}
	}
	if call.id == "" {
		call.id = d.ID
	}
	if call.name == "" {
		call.name = d.Function.Name
	}
	call.args.WriteString(d.Function.Arguments)
}

// addDetail merges the fragments of one readable reasoning entry: the text comes in pieces and the signature last.
// Entries are told apart by type and index or, without an index, by ID and signature. Encrypted entries are kept as they come.
func (a *assembler) addDetail(d map[string]json.RawMessage) {
	kind := field(d, "type")
	if kind != "reasoning.text" && kind != "reasoning.summary" {
		a.details = append(a.details, &detail{fields: d})
		delete(a.detailIndex, "reasoning.text") // without an index, the next fragment starts a new entry
		delete(a.detailIndex, "reasoning.summary")
		return
	}
	key := kind + string(d["index"])
	entry := a.detailIndex[key]
	if entry != nil && !present(d["index"]) {
		id, signature := field(d, "id"), field(d, "signature")
		oldID, oldSignature := field(entry.fields, "id"), field(entry.fields, "signature")
		if id != "" && oldID != "" && id != oldID || oldSignature != "" && signature != oldSignature && (signature != "" || field(d, "text") != "") {
			entry = nil
		}
	}
	if entry == nil {
		entry = &detail{fields: map[string]json.RawMessage{}}
		a.details = append(a.details, entry)
		if a.detailIndex == nil {
			a.detailIndex = map[string]*detail{}
		}
		a.detailIndex[key] = entry
	}
	entry.add(d)
}

func field(m map[string]json.RawMessage, key string) string {
	var s string
	_ = json.Unmarshal(m[key], &s)
	return s
}

func (a *assembler) message() map[string]any {
	m := map[string]any{"role": "assistant", "content": nil}
	if a.content.Len() > 0 {
		m["content"] = a.content.String()
	}
	if a.refusal.Len() > 0 {
		m["refusal"] = a.refusal.String()
	}
	if len(a.calls) > 0 {
		calls := make([]any, len(a.calls))
		for i, c := range a.calls {
			calls[i] = map[string]any{"id": c.id, "type": "function", "function": map[string]any{"name": c.name, "arguments": c.args.String()}}
		}
		m["tool_calls"] = calls
	}
	if len(a.details) > 0 {
		details := make([]any, len(a.details))
		for i, d := range a.details {
			details[i] = d.build()
		}
		m["reasoning_details"] = details
	}
	if len(a.annotations) > 0 {
		m["annotations"] = a.annotations
	}
	return m
}

func (a *assembler) reportCalls() error {
	raw, err := transport.Marshal(a.message())
	if err != nil {
		return ai.NewError(name, "invalid_response", nil)
	}
	_, calls, _, _ := parseMessage(raw)
	for _, c := range calls {
		if err := a.on.Call(c); err != nil {
			return err
		}
	}
	return nil
}

func (a *assembler) Body() ([]byte, bool) {
	if !a.done || (a.finish == "" && a.choiceError == nil) {
		return nil, false
	}
	choice := map[string]any{"finish_reason": a.finish, "message": a.message()}
	if a.choiceError != nil {
		choice["error"] = a.choiceError
	}
	v := map[string]any{"id": a.id, "model": a.model, "choices": []any{choice}}
	if a.usage != nil {
		v["usage"] = a.usage
	}
	b, err := transport.Marshal(v)
	return b, err == nil
}
