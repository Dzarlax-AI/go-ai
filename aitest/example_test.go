package aitest_test

import (
	"context"
	"fmt"

	"github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/aitest"
)

func Example() {
	p := aitest.New(
		aitest.Calls(ai.ToolCall{Name: "weather", Arguments: []byte(`{"city":"Paris"}`)}),
		aitest.Reply("It is sunny in Paris."),
	)
	ctx := context.Background()
	msgs := []ai.Message{{Role: ai.RoleUser, Text: "Weather in Paris?"}}

	resp, _ := p.Generate(ctx, ai.Request{Messages: msgs})
	call := resp.ToolCalls[0]
	fmt.Println("tool call:", call.Name, call.ID)

	msgs = append(msgs, resp.Message, ai.Message{
		Role:       ai.RoleTool,
		ToolResult: &ai.ToolResult{CallID: call.ID, Content: "sunny"},
	})
	resp, _ = p.Generate(ctx, ai.Request{Messages: msgs})
	fmt.Println("answer:", resp.Text)
	fmt.Println("requests:", len(p.Requests()), "remaining:", p.Remaining())
	// Output:
	// tool call: weather call_1
	// answer: It is sunny in Paris.
	// requests: 2 remaining: 0
}
