package transport

import (
	"bytes"
	"encoding/json"
	"errors"
	"reflect"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
)

// Bound is what State records besides the provider's data. It sits next to the data, so versions that do not know it
// still read the data.
type Bound struct {
	// Prefix is a fingerprint of the request before the turn. The data is valid only after the same prefix.
	Prefix string `json:"prefix,omitempty"`
	// Container is the ID of the sandbox in which the provider ran code.
	Container string `json:"container,omitempty"`
}

type state struct {
	Provider string `json:"provider"`
	Bound
	Data json.RawMessage `json:"data"`
}

// WrapState tags provider data so it is only replayed to the provider that produced it. HTML escaping is disabled so
// the provider's bytes, including tool arguments, survive unchanged.
func WrapState(provider string, data any) json.RawMessage {
	return WrapBoundState(provider, Bound{}, data)
}

// WrapBoundState is WrapState that also records bound.
func WrapBoundState(provider string, bound Bound, data any) json.RawMessage {
	b, err := Marshal(data)
	if err != nil {
		return nil
	}
	out, err := Marshal(state{Provider: provider, Bound: bound, Data: b})
	if err != nil {
		return nil
	}
	return out
}

// Marshal encodes v without HTML escaping, so provider bytes such as tool arguments keep their form and size.
func Marshal(v any) (json.RawMessage, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return json.RawMessage(bytes.TrimRight(buf.Bytes(), "\n")), nil
}

// UnwrapState returns the provider's data from raw, or false if raw is absent, malformed or belongs to another provider.
func UnwrapState(provider string, raw json.RawMessage) (json.RawMessage, bool) {
	data, _, ok := UnwrapBoundState(provider, raw)
	return data, ok
}

// UnwrapBoundState is UnwrapState that also returns what was recorded besides the data.
func UnwrapBoundState(provider string, raw json.RawMessage) (json.RawMessage, Bound, bool) {
	if len(raw) == 0 {
		return nil, Bound{}, false
	}
	var s state
	if json.Unmarshal(raw, &s) != nil || s.Provider != provider || len(s.Data) == 0 {
		return nil, Bound{}, false
	}
	return s.Data, s.Bound, true
}

// SameTurn reports whether text and calls, decoded from saved state, still match the message the caller sent back.
func SameTurn(m ai.Message, text string, calls []ai.ToolCall) bool {
	if m.Text != text || len(m.ToolCalls) != len(calls) {
		return false
	}
	for i, c := range calls {
		got := m.ToolCalls[i]
		if got.ID != c.ID || got.Name != c.Name || !sameJSON(got.Arguments, c.Arguments) {
			return false
		}
	}
	return true
}

// sameJSON compares JSON values semantically, ignoring escaping and key order. Numbers are compared by their exact
// text, so large integers never collapse to the same float64; a differently written number only forces a rebuild.
func sameJSON(a, b json.RawMessage) bool {
	x, okX := decodeExact(Arguments(a))
	y, okY := decodeExact(Arguments(b))
	return okX && okY && reflect.DeepEqual(x, y)
}

func decodeExact(raw json.RawMessage) (any, bool) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if dec.Decode(&v) != nil || !atEOF(dec) {
		return nil, false
	}
	return v, true
}

// Arguments returns raw, or an empty JSON object when raw is empty.
func Arguments(raw json.RawMessage) json.RawMessage {
	if len(bytes.TrimSpace(raw)) == 0 {
		return json.RawMessage("{}")
	}
	return raw
}

// ParseArguments validates provider-supplied call arguments (a JSON object, possibly empty).
func ParseArguments(raw string) (json.RawMessage, bool) {
	if strings.TrimSpace(raw) == "" {
		return json.RawMessage("{}"), true
	}
	var v map[string]json.RawMessage
	if json.Unmarshal([]byte(raw), &v) != nil || v == nil {
		return nil, false
	}
	return json.RawMessage(raw), true
}

// ResultText encodes a tool result for providers without an error flag: content as is, or {"error": content}.
func ResultText(r ai.ToolResult) string {
	if !r.IsError {
		return r.Content
	}
	b, _ := json.Marshal(map[string]string{"error": r.Content})
	return string(b)
}

// ToolSchema converts tool parameters. Strict tools use the bounded Schema normalization of d; other tools only need a
// JSON object with type "object" within size and depth limits and are passed through unchanged, because tool schemas
// (for example from MCP servers) commonly use keywords that structured output rejects.
func ToolSchema(raw json.RawMessage, d Dialect, strict bool) (map[string]any, error) {
	if len(bytes.TrimSpace(raw)) == 0 {
		raw = json.RawMessage(`{"type":"object","properties":{}}`)
	}
	if strict {
		root, err := Schema(raw, d)
		if err == nil && root["type"] != "object" {
			err = errors.New("root must be object")
		}
		return root, err
	}
	if len(raw) > MaxSchema {
		return nil, errors.New("schema too large")
	}
	root, ok := decodeObject(raw)
	if !ok {
		return nil, errors.New("invalid schema")
	}
	if t, _ := root["type"].(string); strings.ToLower(t) != "object" {
		return nil, errors.New("root must be object")
	}
	count := 0
	if !withinLimits(root, 0, &count) {
		return nil, errors.New("schema limit")
	}
	return root, nil
}

func withinLimits(v any, depth int, count *int) bool {
	*count++
	if depth > 32 || *count > 20000 {
		return false
	}
	switch x := v.(type) {
	case map[string]any:
		for _, c := range x {
			if !withinLimits(c, depth+1, count) {
				return false
			}
		}
	case []any:
		for _, c := range x {
			if !withinLimits(c, depth+1, count) {
				return false
			}
		}
	}
	return true
}
