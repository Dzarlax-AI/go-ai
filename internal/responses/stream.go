package responses

import (
	"encoding/json"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

// assembler takes the response from the terminal event, which carries it whole. Earlier events only report progress.
type assembler struct {
	provider string
	on       transport.Emitter
	reported map[string]bool
	body     []byte
}

func (a *assembler) Event(data []byte) (bool, error) {
	if string(data) == "[DONE]" {
		return true, nil
	}
	var e struct {
		Type     string          `json:"type"`
		Delta    json.RawMessage `json:"delta"`
		Item     json.RawMessage `json:"item"`
		Response json.RawMessage `json:"response"`
	}
	if json.Unmarshal(data, &e) != nil {
		return false, ai.NewError(a.provider, "invalid_response", nil)
	}
	switch e.Type {
	case "response.output_text.delta":
		var s string
		if json.Unmarshal(e.Delta, &s) != nil {
			return false, ai.NewError(a.provider, "invalid_response", nil)
		}
		return false, a.on.Text(s)
	case "response.output_item.done":
		return false, a.reportCalls([]json.RawMessage{e.Item})
	case "response.completed", "response.incomplete", "response.failed":
		var r struct {
			Status string            `json:"status"`
			Output []json.RawMessage `json:"output"`
		}
		if json.Unmarshal(e.Response, &r) != nil || r.Status == "" {
			return false, ai.NewError(a.provider, "invalid_response", nil)
		}
		a.body = e.Response
		if r.Status == "completed" {
			return true, a.reportCalls(r.Output)
		}
		return true, nil
	case "error":
		return false, streamError(a.provider, "", data)
	}
	return false, nil
}

// reportCalls reports the finished tool calls among items, each once.
func (a *assembler) reportCalls(items []json.RawMessage) error {
	for _, item := range items {
		var state struct {
			Status string `json:"status"`
		}
		if json.Unmarshal(item, &state) != nil || state.Status == "incomplete" {
			continue
		}
		_, calls, _, _ := parseOutput([]json.RawMessage{item})
		for _, c := range calls {
			if a.reported[c.ID] {
				continue
			}
			if a.reported == nil {
				a.reported = map[string]bool{}
			}
			a.reported[c.ID] = true
			if err := a.on.Call(c); err != nil {
				return err
			}
		}
	}
	return nil
}

// streamError converts an error event, or an error body that arrives with HTTP status 200. The documentation shows its fields both at the top level and in an "error" object.
func streamError(provider, id string, data []byte) error {
	type fields struct {
		Type string `json:"type"`
		Code any    `json:"code"`
	}
	var e struct {
		fields
		Status any    `json:"status"`
		Error  fields `json:"error"`
	}
	_ = json.Unmarshal(data, &e)
	code, _ := e.Error.Code.(string)
	if code == "" {
		code, _ = e.Code.(string)
	}
	status := failedStatus(code, e.Error.Type)
	if n, ok := e.Status.(float64); ok && n >= 400 && n <= 599 {
		status = int(n)
	}
	return transport.StatusError(provider, status, id, data)
}

func (a *assembler) Body() ([]byte, bool) { return a.body, a.body != nil }
