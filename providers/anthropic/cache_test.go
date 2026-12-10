package anthropic

import (
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

func TestCacheMarks(t *testing.T) {
	f := &rt{}
	msgs := []ai.Message{
		{Role: ai.RoleUser, Text: "q"},
		{Role: ai.RoleAssistant, ToolCalls: []ai.ToolCall{{ID: "c1", Name: "look", Arguments: []byte(`{}`)}}},
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "c1", Content: "data"}},
	}
	if _, err := gen(t, f, ai.Request{StableInstructions: "persona", Instructions: "now: 18:18", Messages: msgs,
		Tools: []ai.Tool{{Name: "look"}}}); err != nil {
		t.Fatal(err)
	}
	if got := js(f.body["system"]); got != `[{"cache_control":{"type":"ephemeral"},"text":"persona","type":"text"},{"text":"now: 18:18","type":"text"}]` {
		t.Fatal(got)
	}
	m := f.body["messages"].([]any)
	if got := js(m[len(m)-1]); got != `{"content":[{"cache_control":{"type":"ephemeral"},"content":"data","tool_use_id":"c1","type":"tool_result"}],"role":"user"}` {
		t.Fatal(got)
	}
	if got := js(m[0]); got != `{"content":[{"text":"q","type":"text"}],"role":"user"}` {
		t.Fatal("only the last message is marked:", got)
	}
	// Stable part only.
	if _, err := gen(t, f, ai.Request{StableInstructions: "persona", Prompt: "hi"}); err != nil {
		t.Fatal(err)
	}
	if got := js(f.body["system"]); got != `[{"cache_control":{"type":"ephemeral"},"text":"persona","type":"text"}]` {
		t.Fatal(got)
	}
	// Without StableInstructions nothing is marked and the body is as before.
	if _, err := gen(t, f, ai.Request{Instructions: "be nice", Messages: msgs}); err != nil {
		t.Fatal(err)
	}
	if f.body["system"] != "be nice" || js(f.body["messages"]) == "" || strings.Contains(string(f.raw), "cache_control") {
		t.Fatal(string(f.raw))
	}
}
