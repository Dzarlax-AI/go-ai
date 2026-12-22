// Package examples demonstrates generation with a synthetic HTTP transport.
package examples_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/providers/openai"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func client(response string) *openai.Client {
	return openai.New(ai.Config{APIKey: "example-key", HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(response))}, nil
	})}})
}

func Example_text() {
	c := client(`{"status":"completed","output":[{"content":[{"type":"output_text","text":"Hello!"}]}]}`)
	response, err := c.Generate(context.Background(), ai.Request{Model: "example-model", Prompt: "Say hello."})
	if err != nil {
		panic(err)
	}
	fmt.Println(response.Text)
	// Output: Hello!
}

func Example_structuredJSON() {
	c := client(`{"status":"completed","output":[{"content":[{"type":"output_text","text":"{\"greeting\":\"Hello!\"}"}]}]}`)
	schema := json.RawMessage(`{"type":"object","properties":{"greeting":{"type":"string"}},"required":["greeting"]}`)
	response, err := c.Generate(context.Background(), ai.Request{Model: "example-model", Prompt: "Return a greeting.", Schema: schema})
	if err != nil {
		panic(err)
	}
	var result struct {
		Greeting string `json:"greeting"`
	}
	if err := json.Unmarshal([]byte(response.Text), &result); err != nil {
		panic(err)
	}
	fmt.Println(result.Greeting)
	// Output: Hello!
}

// Example_streaming shows text as it arrives; only the returned response is final.
func Example_streaming() {
	c := client("data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}\n\n" +
		"data: {\"type\":\"response.output_text.delta\",\"delta\":\"lo!\"}\n\n" +
		"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"content\":[{\"type\":\"output_text\",\"text\":\"Hello!\"}]}]}}\n\n")
	response, err := c.Stream(context.Background(), ai.Request{Model: "example-model", Prompt: "Say hello."}, func(e ai.Event) error {
		fmt.Printf("%s|", e.Text)
		return nil
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(response.Text)
	// Output: Hel|lo!|Hello!
}

// Example_toolLoop shows a caller-driven tool loop: the library performs one request per call and never runs tools.
func Example_toolLoop() {
	responses := []string{
		`{"status":"completed","output":[{"type":"function_call","call_id":"call_1","name":"weather","arguments":"{\"city\":\"Belgrade\"}"}]}`,
		`{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"It is sunny in Belgrade."}]}]}`,
	}
	c := openai.New(ai.Config{APIKey: "example-key", HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		body := responses[0]
		responses = responses[1:]
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}, nil
	})}})
	weather := ai.Tool{Name: "weather", Description: "Current weather for a city.", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)}
	request := ai.Request{Model: "example-model", Instructions: "Answer briefly.", Tools: []ai.Tool{weather}, Messages: []ai.Message{{Role: ai.RoleUser, Text: "Weather in Belgrade?"}}}
	for round := 0; round < 4; round++ {
		response, err := c.Generate(context.Background(), request)
		if err != nil {
			panic(err)
		}
		if len(response.ToolCalls) == 0 {
			fmt.Println(response.Text)
			return
		}
		request.Messages = append(request.Messages, response.Message)
		for _, call := range response.ToolCalls {
			var args struct{ City string }
			if err := json.Unmarshal(call.Arguments, &args); err != nil {
				panic(err)
			}
			request.Messages = append(request.Messages, ai.Message{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: call.ID, Content: "sunny in " + args.City}})
		}
	}
	// Output: It is sunny in Belgrade.
}
