package anthropic

import (
	"encoding/json"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

func thinkingTurn(sig, id string) string {
	return `{"stop_reason":"tool_use","content":[{"type":"thinking","thinking":"","signature":"` + sig + `"},{"type":"tool_use","id":"` + id + `","name":"look","input":{"q":"a&b"}}]}`
}

func result(id string) ai.Message {
	return ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: id, Content: "r"}}
}

func TestThinkingBoundToPrefix(t *testing.T) {
	tools := []ai.Tool{{Name: "look"}}
	base := ai.Request{StableInstructions: "persona", Instructions: "now 18:18", Prompt: "go", Tools: tools}
	f := &rt{resp: thinkingTurn("SIG1", "t1")}
	first, err := gen(t, f, base)
	if err != nil {
		t.Fatal(err)
	}
	// Prompt in the first request and the same text in Messages are the same prefix.
	second := base
	second.Prompt = ""
	second.Messages = []ai.Message{{Role: ai.RoleUser, Text: "go"}, first.Message, result("t1")}
	f.resp = thinkingTurn("SIG2", "t2")
	next, err := gen(t, f, second)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(f.raw), "SIG1") {
		t.Fatalf("unchanged prefix must keep thinking: %s", f.raw)
	}
	f.resp = okResp
	third := func(edit func(*ai.Request)) string {
		t.Helper()
		r := second
		r.Messages = append(append([]ai.Message{}, second.Messages...), next.Message, result("t2"))
		edit(&r)
		if _, err := gen(t, f, r); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(f.raw), `"id":"t1"`) && len(r.Messages) == 5 {
			t.Fatalf("tool calls must survive: %s", f.raw)
		}
		return string(f.raw)
	}
	has := func(raw, sig string) bool { return strings.Contains(raw, sig) }

	if raw := third(func(*ai.Request) {}); !has(raw, "SIG1") || !has(raw, "SIG2") {
		t.Fatal(raw)
	}
	// Options outside system, tools and messages do not count.
	if raw := third(func(r *ai.Request) { r.Reasoning = &ai.Reasoning{Effort: ai.EffortLow} }); !has(raw, "SIG1") || !has(raw, "SIG2") {
		t.Fatal(raw)
	}
	for name, edit := range map[string]func(*ai.Request){
		"instructions": func(r *ai.Request) { r.Instructions = "now 18:19" },
		"tools":        func(r *ai.Request) { r.Tools = []ai.Tool{{Name: "look", Description: "new"}} },
		"history": func(r *ai.Request) {
			r.Messages = append([]ai.Message{{Role: ai.RoleUser, Text: "changed"}}, r.Messages[1:]...)
		},
		"trimmed": func(r *ai.Request) { r.Messages = append([]ai.Message{r.Messages[0]}, r.Messages[3:]...) },
	} {
		if raw := third(edit); has(raw, "SIG1") || has(raw, "SIG2") {
			t.Fatalf("%s: stale thinking sent: %s", name, raw)
		}
	}
	// A change between the turns invalidates only the thinking after it, but the run must stay unbroken from its start.
	raw := third(func(r *ai.Request) {
		r.Messages[2] = ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: "t1", Content: "edited"}}
	})
	if has(raw, "SIG2") {
		t.Fatalf("stale thinking sent: %s", raw)
	}
	// Thinking budgets exist only on older models, which do not check the prefix and need the thinking back.
	n := 2048
	if raw := third(func(r *ai.Request) { r.Instructions = "x"; r.Reasoning = &ai.Reasoning{BudgetTokens: &n} }); !has(raw, "SIG1") {
		t.Fatal(raw)
	}
}

func TestThinkingAfterPrefixChangeIsKept(t *testing.T) {
	f := &rt{resp: thinkingTurn("SIG1", "t1")}
	tools := []ai.Tool{{Name: "look"}}
	first, _ := gen(t, f, ai.Request{Instructions: "old", Prompt: "go", Tools: tools})
	r := ai.Request{Instructions: "new", Tools: tools, Messages: []ai.Message{{Role: ai.RoleUser, Text: "go"}, first.Message, result("t1")}}
	f.resp = thinkingTurn("SIG2", "t2")
	second, err := gen(t, f, r)
	if err != nil {
		t.Fatal(err)
	}
	r.Messages = append(r.Messages, second.Message, result("t2"))
	f.resp = okResp
	if _, err := gen(t, f, r); err != nil {
		t.Fatal(err)
	}
	if raw := string(f.raw); strings.Contains(raw, "SIG1") || !strings.Contains(raw, "SIG2") {
		t.Fatal(raw)
	}
}

func TestStateFromEarlierVersionsIsReplayed(t *testing.T) {
	old := transport.WrapState(name, []json.RawMessage{json.RawMessage(`{"type":"thinking","thinking":"","signature":"OLD"}`), json.RawMessage(`{"type":"text","text":"hi"}`)})
	f := &rt{}
	if _, err := gen(t, f, ai.Request{Messages: []ai.Message{{Role: ai.RoleUser, Text: "a"}, {Role: ai.RoleAssistant, Text: "hi", State: old}, {Role: ai.RoleUser, Text: "b"}}}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(f.raw), "OLD") {
		t.Fatal(string(f.raw))
	}
}

func TestUsageDetails(t *testing.T) {
	f := &rt{resp: `{"stop_reason":"end_turn","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":1,"cache_creation_input_tokens":7,"output_tokens":9,"output_tokens_details":{"thinking_tokens":5}}}`}
	resp, err := gen(t, f, ai.Request{Prompt: "x", Reasoning: &ai.Reasoning{Effort: ai.EffortMax}})
	if err != nil {
		t.Fatal(err)
	}
	if u := resp.Usage; *u.InputTokens != 8 || *u.CacheWriteTokens != 7 || *u.ReasoningTokens != 5 || *u.OutputTokens != 9 {
		t.Fatalf("%+v", u)
	}
	if got := js(f.body["output_config"]); got != `{"effort":"max"}` {
		t.Fatal(got)
	}
}

// v0.4 reads State as {"provider", "data": [blocks]}; new State keeps that shape, so a rollback does not lose thinking.
func TestStateIsReadableByEarlierVersions(t *testing.T) {
	f := &rt{resp: thinkingTurn("SIG1", "t1")}
	resp, err := gen(t, f, ai.Request{Prompt: "go", Tools: []ai.Tool{{Name: "look"}}})
	if err != nil {
		t.Fatal(err)
	}
	var old struct {
		Provider string            `json:"provider"`
		Data     []json.RawMessage `json:"data"`
	}
	if err := json.Unmarshal(resp.Message.State, &old); err != nil || old.Provider != name || len(old.Data) != 2 {
		t.Fatalf("%v %s", err, resp.Message.State)
	}
}
