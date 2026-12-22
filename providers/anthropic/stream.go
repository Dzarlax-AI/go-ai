package anthropic

import (
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

type object map[string]json.RawMessage

func (o object) str(key string) string {
	var s string
	_ = json.Unmarshal(o[key], &s)
	return s
}

func (o object) set(key string, v any) {
	if b, err := json.Marshal(v); err == nil {
		o[key] = b
	}
}

// block is a content block under construction. Deltas extend the fields that its start event carried.
type block struct {
	fields    object
	text      map[string]*strings.Builder // appended string fields, by key
	input     strings.Builder             // partial JSON of a tool input
	citations []json.RawMessage
	closed    bool
}

func (b *block) add(key, s string) {
	if b.text == nil {
		b.text = map[string]*strings.Builder{}
	}
	if b.text[key] == nil {
		b.text[key] = &strings.Builder{}
		b.text[key].WriteString(b.fields.str(key))
	}
	b.text[key].WriteString(s)
}

// build returns the finished block. An input that is cut off is left out, which parseContent treats as malformed.
func (b *block) build() object {
	for key, s := range b.text {
		b.fields.set(key, s.String())
	}
	if len(b.citations) > 0 {
		b.fields.set("citations", b.citations)
	}
	if _, ok := b.fields["input"]; ok {
		if in := b.input.String(); in != "" && json.Valid([]byte(in)) {
			b.fields["input"] = json.RawMessage(in)
		} else if in != "" || !b.closed {
			delete(b.fields, "input")
		}
	}
	return b.fields
}

// assembler rebuilds a Message from its stream events.
type assembler struct {
	on      transport.Emitter
	message object
	usage   object
	blocks  []*block
	stopped bool
}

func (a *assembler) Event(data []byte) (bool, error) {
	var e struct {
		Type    string `json:"type"`
		Index   int    `json:"index"`
		Message object `json:"message"`
		Block   object `json:"content_block"`
		Delta   object `json:"delta"`
		Usage   object `json:"usage"`
		Error   struct {
			Type string `json:"type"`
		} `json:"error"`
	}
	invalid := func() (bool, error) { return false, ai.NewError(name, "invalid_response", nil) }
	if json.Unmarshal(data, &e) != nil {
		return invalid()
	}
	switch e.Type {
	case "message_start":
		if e.Message == nil || a.message != nil {
			return invalid()
		}
		a.message, a.usage = e.Message, object{}
		var usage object
		_ = json.Unmarshal(e.Message["usage"], &usage)
		a.mergeUsage(usage)
	case "content_block_start":
		if a.message == nil || e.Block == nil || e.Index != len(a.blocks) {
			return invalid()
		}
		a.blocks = append(a.blocks, &block{fields: e.Block})
		if e.Block.str("type") == "text" {
			return false, a.on.Text(e.Block.str("text"))
		}
	case "content_block_delta":
		if e.Index < 0 || e.Index >= len(a.blocks) || a.blocks[e.Index].closed {
			return invalid()
		}
		b := a.blocks[e.Index]
		switch e.Delta.str("type") {
		case "text_delta":
			s := e.Delta.str("text")
			b.add("text", s)
			return false, a.on.Text(s)
		case "input_json_delta":
			b.input.WriteString(e.Delta.str("partial_json"))
		case "thinking_delta":
			b.add("thinking", e.Delta.str("thinking"))
		case "signature_delta":
			b.add("signature", e.Delta.str("signature"))
		case "citations_delta":
			if c := e.Delta["citation"]; c != nil {
				b.citations = append(b.citations, c)
			}
		}
	case "content_block_stop":
		if e.Index < 0 || e.Index >= len(a.blocks) || a.blocks[e.Index].closed {
			return invalid()
		}
		b := a.blocks[e.Index]
		b.closed = true
		if b.fields.str("type") != "tool_use" {
			return false, nil
		}
		raw, err := json.Marshal(b.build())
		if err != nil {
			return invalid()
		}
		if _, calls, ok := parseContent([]json.RawMessage{raw}); ok {
			for _, c := range calls {
				if err := a.on.Call(c); err != nil {
					return false, err
				}
			}
		}
	case "message_delta":
		if a.message == nil {
			return invalid()
		}
		for k, v := range e.Delta {
			a.message[k] = v
		}
		a.mergeUsage(e.Usage)
	case "message_stop":
		a.stopped = a.message != nil
		return true, nil
	case "error":
		return false, transport.StatusError(name, errorStatus(e.Error.Type), "", data)
	}
	return false, nil
}

// mergeUsage takes newer counts. They are cumulative, and later events repeat only some of them.
func (a *assembler) mergeUsage(u object) {
	for k, v := range u {
		if string(v) != "null" {
			a.usage[k] = v
		}
	}
}

func (a *assembler) Body() ([]byte, bool) {
	if !a.stopped {
		return nil, false
	}
	content := make([]object, len(a.blocks))
	for i, b := range a.blocks {
		content[i] = b.build()
	}
	a.message.set("content", content)
	a.message.set("usage", a.usage)
	b, err := json.Marshal(a.message)
	return b, err == nil
}

// errorStatus returns the HTTP status that an error type has outside a stream.
func errorStatus(kind string) int {
	switch kind {
	case "invalid_request_error":
		return 400
	case "authentication_error":
		return 401
	case "billing_error":
		return 402
	case "permission_error":
		return 403
	case "not_found_error":
		return 404
	case "request_too_large":
		return 413
	case "rate_limit_error":
		return 429
	case "timeout_error":
		return 504
	case "overloaded_error":
		return 529
	}
	return 500
}
