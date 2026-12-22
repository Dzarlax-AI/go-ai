package openrouter

import (
	"encoding/json"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

func TestCacheMarksOnlyWhereNeeded(t *testing.T) {
	history := []ai.Message{{Role: ai.RoleUser, Text: "a"}, {Role: ai.RoleAssistant, Text: "b"}, {Role: ai.RoleUser, Text: "c"},
		{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "1", Name: "t"}}}, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "1", Content: "r"}}}
	send := func(r ai.Request) []any {
		t.Helper()
		_, err, rc := run(t, r, 200, okResp)
		if err != nil {
			t.Fatal(err)
		}
		return rc.body["messages"].([]any)
	}
	str := func(v any) string { b, _ := json.Marshal(v); return string(b) }
	m := send(ai.Request{Model: "anthropic/claude-x", StableInstructions: "S", Instructions: "I", Messages: history})
	if got := str(m[0]); got != `{"content":[{"cache_control":{"type":"ephemeral"},"text":"S","type":"text"},{"text":"I","type":"text"}],"role":"system"}` {
		t.Fatal(got)
	}
	if got := str(m[1]); got != `{"content":"a","role":"user"}` {
		t.Fatal(got)
	}
	if got := str(m[3]); got != `{"content":[{"cache_control":{"type":"ephemeral"},"text":"c","type":"text"}],"role":"user"}` {
		t.Fatal(got)
	}
	m = send(ai.Request{Model: "openai/gpt-x", StableInstructions: "S", Instructions: "I", Messages: history})
	if str(m[0]) != `{"content":"S\n\nI","role":"system"}` || str(m[3]) != `{"content":"c","role":"user"}` {
		t.Fatal(str(m))
	}
}
