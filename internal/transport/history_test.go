package transport

import (
	"encoding/json"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

func TestSameTurnArguments(t *testing.T) {
	call := func(args string) []ai.ToolCall {
		return []ai.ToolCall{{ID: "c", Name: "a", Arguments: json.RawMessage(args)}}
	}
	m := ai.Message{Text: "t", ToolCalls: call(`{"n":9007199254740993,"s":"a & b"}`)}
	for args, want := range map[string]bool{
		`{"s":"a & b","n":9007199254740993}`: true,
		`{"n":9007199254740992,"s":"a & b"}`: false,
		`{"n":9007199254740993,"s":"a & c"}`: false,
	} {
		if got := SameTurn(m, "t", call(args)); got != want {
			t.Fatalf("%s: got %v", args, got)
		}
	}
}

func TestLargeNumbers(t *testing.T) {
	for _, strict := range []bool{false, true} {
		s, err := ToolSchema(json.RawMessage(`{"type":"object","properties":{"n":{"type":"integer","enum":[9007199254740993]}}}`), strict)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(s)
		if !strings.Contains(string(b), "9007199254740993") {
			t.Fatalf("strict=%v: number changed: %s", strict, b)
		}
	}
	if _, ok := ParseArguments(`{"n":1e400}`); !ok {
		t.Fatal("valid JSON number rejected")
	}
	if !jsonObjectOrEmpty(json.RawMessage(`{"n":1e400}`)) || jsonObjectOrEmpty(json.RawMessage(`[1]`)) || jsonObjectOrEmpty(json.RawMessage(`null`)) {
		t.Fatal("object check")
	}
}
