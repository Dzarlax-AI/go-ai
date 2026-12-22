package ai_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"testing/iotest"
	"time"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/providers/anthropic"
	"github.com/Dzarlax-AI/go-ai/providers/deepseek"
	"github.com/Dzarlax-AI/go-ai/providers/gemini"
	"github.com/Dzarlax-AI/go-ai/providers/openai"
	"github.com/Dzarlax-AI/go-ai/providers/openrouter"
	"github.com/Dzarlax-AI/go-ai/providers/xai"
)

type streamingProvider interface {
	ai.Provider
	ai.Streamer
}

// answer is one synthetic answer in both wire forms.
type answer struct {
	provider, name string
	plain          string
	events         []string // the data of each event
}

const responsesPlain = `{"id":"resp_1","status":"completed","model":"m-1","output":[
 {"type":"reasoning","id":"rs_1","encrypted_content":"enc","summary":[]},
 {"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"Héllo <b>","annotations":[]}]},
 {"type":"function_call","id":"fc_1","call_id":"c1","name":"look","arguments":"{\"q\":\"<&\"}","status":"completed"}],
 "usage":{"input_tokens":10,"output_tokens":7,"total_tokens":17,"input_tokens_details":{"cached_tokens":2,"cache_write_tokens":0},"output_tokens_details":{"reasoning_tokens":3}}}`

func compact(s string) string {
	var b bytes.Buffer
	if err := json.Compact(&b, []byte(s)); err != nil {
		panic(err)
	}
	return b.String()
}

func answers() []answer {
	responsesEvents := []string{
		`{"type":"response.created","response":{"id":"resp_1","status":"in_progress","output":[]}}`,
		`{"type":"response.output_text.delta","delta":"Héllo"}`,
		`{"type":"response.output_text.delta","delta":" <b>"}`,
		`{"type":"response.function_call_arguments.delta","delta":"{\"q\""}`,
		`{"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"c1","name":"look","arguments":"{\"q\":\"<&\"}","status":"completed"}}`,
		`{"type":"response.completed","response":` + compact(responsesPlain) + `}`,
	}
	incomplete := `{"id":"resp_1","status":"incomplete","model":"m-1","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","content":[{"type":"output_text","text":"Hal"}]}],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}`
	return []answer{
		{"openai", "complete", responsesPlain, responsesEvents},
		{"xai", "complete", responsesPlain, responsesEvents},
		{"deepseek", "complete", responsesPlain, responsesEvents},
		{"openai", "incomplete", incomplete, []string{
			`{"type":"response.output_text.delta","delta":"Hal"}`,
			`{"type":"response.incomplete","response":` + incomplete + `}`}},
		{"anthropic", "complete", `{"id":"msg_1","type":"message","role":"assistant","model":"m-1","content":[
		  {"type":"thinking","thinking":"hm","signature":"sig"},
		  {"type":"redacted_thinking","data":"red"},
		  {"type":"text","text":"Héllo <b>"},
		  {"type":"tool_use","id":"c1","name":"look","input":{"q":"<&"}},
		  {"type":"tool_use","id":"c2","name":"stop","input":{}}],
		  "stop_reason":"tool_use","usage":{"input_tokens":10,"cache_read_input_tokens":4,"cache_creation_input_tokens":1,"output_tokens":7,"output_tokens_details":{"thinking_tokens":3}}}`, []string{
			`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m-1","content":[],"stop_reason":null,"usage":{"input_tokens":10,"cache_read_input_tokens":4,"cache_creation_input_tokens":1,"output_tokens":1}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`,
			`{"type":"ping"}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"h"}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"m"}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"red"}}`,
			`{"type":"content_block_stop","index":1}`,
			`{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`,
			`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Héllo"}}`,
			`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":" <b>"}}`,
			`{"type":"content_block_stop","index":2}`,
			`{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"c1","name":"look","input":{}}}`,
			`{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":""}}`,
			`{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"q\""}}`,
			`{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":":\"<&\"}"}}`,
			`{"type":"content_block_stop","index":3}`,
			`{"type":"content_block_start","index":4,"content_block":{"type":"tool_use","id":"c2","name":"stop","input":{}}}`,
			`{"type":"content_block_stop","index":4}`,
			`{"type":"a_future_event"}`,
			`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":null,"output_tokens":7,"output_tokens_details":{"thinking_tokens":3}}}`,
			`{"type":"message_stop"}`}},
		{"anthropic", "cut off", `{"id":"msg_1","role":"assistant","model":"m-1","content":[{"type":"text","text":"Hal"},{"type":"tool_use","id":"c1","name":"look"}],"stop_reason":"max_tokens","usage":{"input_tokens":1,"output_tokens":2}}`, []string{
			`{"type":"message_start","message":{"id":"msg_1","role":"assistant","model":"m-1","content":[],"usage":{"input_tokens":1,"output_tokens":1}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"H"}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"al"}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"c1","name":"look","input":{}}}`,
			`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"q\""}}`,
			`{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":2}}`,
			`{"type":"message_stop"}`}},
		{"anthropic", "open tool block", `{"id":"msg_1","role":"assistant","model":"m-1","content":[{"type":"tool_use","id":"c1","name":"look","input":{"q":"<&"}}],"stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":2}}`, []string{
			`{"type":"message_start","message":{"id":"msg_1","role":"assistant","model":"m-1","content":[],"usage":{"input_tokens":1,"output_tokens":1}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c1","name":"look","input":{}}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":\"<&\"}"}}`,
			`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}`,
			`{"type":"message_stop"}`}},
		{"anthropic", "open tool block without input", `{"id":"msg_1","role":"assistant","model":"m-1","content":[{"type":"tool_use","id":"c1","name":"look","input":{"q":1}},{"type":"tool_use","id":"c2","name":"stop","input":{}}],"stop_reason":"tool_use","usage":{"input_tokens":1,"output_tokens":2}}`, []string{
			`{"type":"message_start","message":{"id":"msg_1","role":"assistant","model":"m-1","content":[],"usage":{"input_tokens":1,"output_tokens":1}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c1","name":"look","input":{}}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":1}"}}`,
			`{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"c2","name":"stop","input":{}}}`,
			`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}`,
			`{"type":"message_stop"}`}},
		{"openrouter", "reasoning without index", `{"id":"gen-1","model":"m-1","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"look","arguments":"{}"}}],
		  "reasoning_details":[{"type":"reasoning.text","text":"ab","signature":"s1"},{"type":"reasoning.text","text":"c","signature":"s2"},{"type":"reasoning.text","id":"r3","text":"d"},{"type":"reasoning.text","id":"r4","text":"ef"}]}}]}`, []string{
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"a"}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"b"},{"type":"reasoning.text","signature":"s1"}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"c","signature":"s2"},{"type":"reasoning.text","id":"r3","text":"d"}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","id":"r4","text":"e"},{"type":"reasoning.text","text":"f"}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"look","arguments":"{}"}}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{},"finish_reason":"tool_calls"}]}`, `[DONE]`}},
		{"anthropic", "provider tools", claudeSearch, []string{
			`{"type":"message_start","message":{"id":"msg_1","role":"assistant","model":"m-1","content":[],"container":null,"usage":{"input_tokens":1,"output_tokens":1}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search"}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"é\"}"}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"content_block_start","index":1,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","url":"https://a.example","encrypted_content":"enc"}]}}`,
			`{"type":"content_block_stop","index":1}`,
			`{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`,
			`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Sé: "}}`,
			`{"type":"content_block_stop","index":2}`,
			`{"type":"content_block_start","index":3,"content_block":{"type":"text","text":"","citations":[]}}`,
			`{"type":"content_block_delta","index":3,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://a.example","title":"A","encrypted_index":"i","cited_text":"src"}}}`,
			`{"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"yes"}}`,
			`{"type":"content_block_stop","index":3}`,
			`{"type":"message_delta","delta":{"stop_reason":"pause_turn","container":{"id":"cont_1"}},"usage":{"output_tokens":2}}`,
			`{"type":"message_stop"}`}},
		{"gemini", "grounding", geminiSearch, []string{
			`{"candidates":[{"content":{"parts":[{"text":"Sé: "}]},"groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://a.example","title":"A"}}]}}]}`,
			`{"candidates":[{"content":{"parts":[{"text":"yes. No"}]},"finishReason":"STOP","groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://b.example","title":"B"}},{"web":{"uri":"https://c.example"}}],"groundingSupports":[{"segment":{"startIndex":5,"endIndex":9,"text":"yes."},"groundingChunkIndices":[0,1]}]}}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"totalTokenCount":3}}`}},
		{"openrouter", "citations", openRouterSearch, []string{
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"content":"Sé: yes"}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"annotations":[{"type":"url_citation","url_citation":{"url":"https://a.example","title":"A","content":"src","start_index":4,"end_index":7}}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{},"finish_reason":"stop"}]}`, `[DONE]`}},
		{"openai", "provider tools", openAISearch, []string{
			`{"type":"response.output_text.delta","delta":"Sé: é yes"}`,
			`{"type":"response.completed","response":` + compact(openAISearch) + `}`}},
		{"gemini", "complete", `{"modelVersion":"m-1","responseId":"r","candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[
		  {"text":"secret thought","thought":true},
		  {"text":"Héllo <b>"},
		  {"functionCall":{"id":"c1","name":"look","args":{"q":"<&"}},"thoughtSignature":"sig"},
		  {"text":"","thoughtSignature":"sig2"}]}}],
		  "usageMetadata":{"promptTokenCount":10,"cachedContentTokenCount":2,"candidatesTokenCount":4,"thoughtsTokenCount":3,"totalTokenCount":17}}`, []string{
			`{"modelVersion":"m-1","responseId":"r","candidates":[{"content":{"role":"model","parts":[{"text":"secret","thought":true}]}}],"usageMetadata":{"promptTokenCount":10,"totalTokenCount":10}}`,
			`{"modelVersion":"m-1","candidates":[{"content":{"parts":[{"text":" thought","thought":true}]}}]}`,
			`{"modelVersion":"m-1","candidates":[{"content":{"parts":[{"text":"Héllo"}]}}]}`,
			`{"modelVersion":"m-1","candidates":[{"content":{"parts":[{"text":" <b>"},{"functionCall":{"id":"c1","name":"look","args":{"q":"<&"}},"thoughtSignature":"sig"}]}}]}`,
			`{"modelVersion":"m-1","candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"","thoughtSignature":"sig2"}]}}],"usageMetadata":{"promptTokenCount":10,"cachedContentTokenCount":2,"candidatesTokenCount":4,"thoughtsTokenCount":3,"totalTokenCount":17}}`}},
		{"gemini", "blocked", `{"modelVersion":"m-1","promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":3,"totalTokenCount":3}}`, []string{
			`{"modelVersion":"m-1","promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":3,"totalTokenCount":3}}`}},
		{"openrouter", "complete", `{"id":"gen-1","model":"m-1","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":"Héllo <b>","reasoning":"hm",
		  "reasoning_details":[{"type":"reasoning.text","index":0,"text":"hm","signature":"sig"},{"type":"reasoning.encrypted","index":1,"data":"d1"},{"type":"reasoning.text","index":2,"text":"B","signature":"sigB"}],
		  "tool_calls":[{"id":"c1","type":"function","function":{"name":"look","arguments":"{\"q\":\"<&\"}"}},{"id":"c2","type":"function","function":{"name":"stop","arguments":""}}]}}],
		  "usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17,"prompt_tokens_details":{"cached_tokens":2,"cache_write_tokens":1},"completion_tokens_details":{"reasoning_tokens":3}}}`, []string{
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"role":"assistant","content":"","reasoning":"h","reasoning_details":[{"type":"reasoning.text","index":0,"text":"h","signature":null}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","index":0,"text":"m"},{"type":"reasoning.encrypted","index":1,"data":"d1"},{"type":"reasoning.text","index":2,"text":""}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","index":0,"signature":"sig"}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","index":2,"text":"B"}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","index":2,"signature":"sigB"}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"content":"Héllo"}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"content":" <b>"},"finish_reason":null}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"look","arguments":""}}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"q\""}},{"index":1,"id":"c2","function":{"name":"stop"}}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":\"<&\"}"}}]}}]}`,
			`{"id":"gen-1","model":"m-1","choices":[{"delta":{"content":""},"finish_reason":"tool_calls"}],"usage":null}`,
			`{"id":"gen-1","model":"m-1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17,"prompt_tokens_details":{"cached_tokens":2,"cache_write_tokens":1},"completion_tokens_details":{"reasoning_tokens":3}}}`,
			`[DONE]`}},
	}
}

func sse(events []string, eol string) string {
	var b strings.Builder
	b.WriteString(": OPENROUTER PROCESSING" + eol + eol)
	for _, e := range events {
		b.WriteString("event: ignored" + eol + "data: " + e + eol + eol)
	}
	return b.String()
}

func streamer(name string, body func(*http.Request) io.Reader) streamingProvider {
	cfg := ai.Config{APIKey: "secret", BaseURL: "https://fake.invalid", HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		h := http.Header{"X-Request-Id": []string{"req-1"}, "Request-Id": []string{"req-1"}}
		return &http.Response{StatusCode: 200, Header: h, Body: io.NopCloser(body(r))}, nil
	})}}
	switch name {
	case "openai":
		return openai.New(cfg)
	case "xai":
		return xai.New(cfg)
	case "deepseek":
		return deepseek.New(cfg)
	case "anthropic":
		return anthropic.New(cfg)
	case "gemini":
		return gemini.New(cfg)
	}
	return openrouter.New(cfg)
}

var streamRequest = ai.Request{Model: "m", Prompt: "hi", Tools: []ai.Tool{{Name: "look"}, {Name: "stop"}}}

// normal makes two responses comparable: State must hold the same JSON apart from Gemini's random call tag.
func normal(t *testing.T, r ai.Response) (ai.Response, any) {
	t.Helper()
	var state any
	if len(r.Message.State) > 0 {
		if err := json.Unmarshal(r.Message.State, &state); err != nil {
			t.Fatal(err)
		}
	}
	var scrub func(any)
	scrub = func(v any) {
		switch v := v.(type) {
		case map[string]any:
			delete(v, "batch")
			for _, x := range v {
				scrub(x)
			}
		case []any:
			for _, x := range v {
				scrub(x)
			}
		}
	}
	scrub(state)
	r.Message.State = nil
	return r, state
}

func TestStreamEqualsGenerate(t *testing.T) {
	for _, a := range answers() {
		t.Run(a.provider+" "+a.name, func(t *testing.T) {
			want, err := streamer(a.provider, func(*http.Request) io.Reader { return strings.NewReader(a.plain) }).Generate(context.Background(), streamRequest)
			if err != nil {
				t.Fatal(err)
			}
			for _, eol := range []string{"\n", "\r\n", "\r"} {
				var text string
				var calls []ai.ToolCall
				got, err := streamer(a.provider, func(r *http.Request) io.Reader {
					b, _ := io.ReadAll(r.Body)
					if a.provider == "gemini" {
						if !strings.HasSuffix(r.URL.String(), ":streamGenerateContent?alt=sse") {
							t.Errorf("URL %s", r.URL)
						}
					} else if !bytes.Contains(b, []byte(`"stream":true`)) {
						t.Errorf("body %s", b)
					}
					return iotest.OneByteReader(strings.NewReader(sse(a.events, eol)))
				}).Stream(context.Background(), streamRequest, func(e ai.Event) error {
					switch e.Type {
					case ai.EventText:
						text += e.Text
					case ai.EventToolCall:
						calls = append(calls, *e.ToolCall)
					}
					return nil
				})
				if err != nil {
					t.Fatal(err)
				}
				if text != want.Text {
					t.Errorf("events say %q, response %q", text, want.Text)
				}
				if !reflect.DeepEqual(calls, want.ToolCalls) {
					t.Errorf("call events %+v, response %+v", calls, want.ToolCalls)
				}
				w, ws := normal(t, want)
				g, gs := normal(t, got)
				if !reflect.DeepEqual(g, w) {
					t.Errorf("stream  %+v\ngenerate %+v", g, w)
				}
				if !reflect.DeepEqual(gs, ws) {
					t.Errorf("stream state  %v\ngenerate state %v", gs, ws)
				}
			}
		})
	}
}

func kindOf(t *testing.T, err error) *ai.Error {
	t.Helper()
	var e *ai.Error
	if !errors.As(err, &e) {
		t.Fatalf("expected *ai.Error, got %v", err)
	}
	return e
}

func TestStreamInterrupted(t *testing.T) {
	for _, a := range answers() {
		if a.name != "complete" {
			continue
		}
		full := sse(a.events, "\n")
		end := strings.LastIndex(full, "event: ignored")
		run := func(r io.Reader) (ai.Response, error) {
			return streamer(a.provider, func(*http.Request) io.Reader { return r }).Stream(context.Background(), streamRequest, nil)
		}
		for cut := 0; cut < len(full); cut++ {
			// The answer is complete once the last event's data is.
			complete := cut >= len(full)-2
			for name, r := range map[string]io.Reader{
				"closed": strings.NewReader(full[:cut]),
				"failed": io.MultiReader(strings.NewReader(full[:cut]), iotest.ErrReader(errors.New("secret"))),
			} {
				resp, err := run(r)
				if err == nil {
					if !complete {
						t.Fatalf("%s %s at %d of %d: %+v", a.provider, name, cut, end, resp)
					}
					continue
				}
				if e := kindOf(t, err); e.Kind != "stream_interrupted" || !e.Retryable || e.RequestID != "req-1" || strings.Contains(err.Error(), "secret") {
					t.Fatalf("%s %s at %d: %+v", a.provider, name, cut, e)
				}
				if resp.Text != "" || resp.Status != "" {
					t.Fatalf("%s: partial answer returned: %+v", a.provider, resp)
				}
			}
		}
	}
}

func TestStreamErrors(t *testing.T) {
	overloaded := map[string][]string{
		"openai":     {`{"type":"error","code":"server_is_overloaded","message":"secret"}`, `{"type":"error","error":{"type":"server_error","code":"server_is_overloaded","message":"secret"}}`, `{"type":"response.failed","response":{"status":"failed","output":[],"error":{"code":"server_is_overloaded","message":"secret"}}}`},
		"xai":        {`{"type":"error","code":"server_is_overloaded","message":"secret"}`},
		"deepseek":   {`{"type":"response.failed","response":{"status":"failed","output":[],"error":{"code":"server_is_overloaded","message":"secret"}}}`},
		"anthropic":  {`{"type":"error","error":{"type":"overloaded_error","message":"secret"}}`},
		"gemini":     {`{"error":{"code":503,"status":"UNAVAILABLE","message":"secret"}}`},
		"openrouter": {`{"id":"gen-1","error":{"code":503,"message":"secret"},"choices":[{"delta":{"content":""},"finish_reason":"error"}]}`},
	}
	for provider, events := range overloaded {
		for _, data := range events {
			_, err := streamer(provider, func(*http.Request) io.Reader { return strings.NewReader(sse([]string{data}, "\n")) }).Stream(context.Background(), streamRequest, nil)
			if e := kindOf(t, err); e.Kind != "http" || e.Code != ai.CodeOverloaded || !e.Retryable || e.RequestID != "req-1" || strings.Contains(err.Error(), "secret") {
				t.Errorf("%s: %+v", provider, e)
			}
		}
		_, err := streamer(provider, func(*http.Request) io.Reader { return strings.NewReader("data: {broken}\n\n") }).Stream(context.Background(), streamRequest, nil)
		if e := kindOf(t, err); e.Kind != "invalid_response" {
			t.Errorf("%s malformed event: %+v", provider, e)
		}
		_, err = streamer(provider, func(*http.Request) io.Reader {
			return io.MultiReader(strings.NewReader("data: "), strings.NewReader(strings.Repeat("x", 5<<20)))
		}).Stream(context.Background(), streamRequest, nil)
		if e := kindOf(t, err); e.Kind != "response_too_large" {
			t.Errorf("%s large event: %+v", provider, e)
		}
	}
}

func TestStreamCallback(t *testing.T) {
	stop := errors.New("enough")
	for _, a := range answers() {
		if a.name != "complete" {
			continue
		}
		body := func(*http.Request) io.Reader { return strings.NewReader(sse(a.events, "\n")) }
		for _, want := range []error{stop, ai.NewError("caller", "own", nil)} {
			n := 0
			_, err := streamer(a.provider, body).Stream(context.Background(), streamRequest, func(ai.Event) error { n++; return want })
			if err != want || n != 1 {
				t.Errorf("%s: %v after %d events", a.provider, err, n)
			}
			if e, ok := want.(*ai.Error); ok && e.RequestID != "" {
				t.Errorf("%s: the caller's error was changed", a.provider)
			}
		}
	}
}

// TestStreamRequestErrors: an error that a retry cannot fix must not look like a server failure.
func TestStreamRequestErrors(t *testing.T) {
	for _, c := range []struct {
		provider, contentType, body string
		status                      int
	}{
		{"openai", "", `data: {"type":"error","error":{"type":"invalid_request_error","code":"unsupported_value"}}`, 400},
		{"openai", "", `data: {"type":"error","error":{"type":"authentication_error","code":"invalid_api_key"}}`, 401},
		{"openai", "", `data: {"type":"error","code":"rate_limit_exceeded"}`, 429},
		{"anthropic", "", `data: {"type":"error","error":{"type":"request_too_large"}}`, 413},
		{"anthropic", "", `data: {"type":"error","error":{"type":"new_error"}}`, 500},
		{"openrouter", "", `data: {"id":"gen-1","choices":[{"delta":{},"finish_reason":"error","error":{"code":400}}]}`, 400},
		{"openrouter", "application/json; charset=utf-8", `{"id":"gen-1","error":{"code":400}}`, 400},
		{"openai", "", `data: {"type":"error","code":"invalid_api_key"}`, 401},
		{"openai", "", `data: {"type":"error","code":"api_key_invalid"}`, 401},
		{"openai", "", `data: {"type":"error","code":"new_code"}`, 500},
		{"openai", "application/json", `{"error":{"type":"invalid_request_error","code":null}}`, 400},
		{"anthropic", "application/json", `{"type":"error","error":{"type":"authentication_error"}}`, 401},
		{"gemini", "application/json", `{"error":{"code":400,"status":"INVALID_ARGUMENT"}}`, 400},
	} {
		cfg := ai.Config{APIKey: "k", HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{c.contentType}}, Body: io.NopCloser(strings.NewReader(c.body + "\n\n"))}, nil
		})}}
		p := ai.Streamer(openai.New(cfg))
		switch c.provider {
		case "anthropic":
			p = anthropic.New(cfg)
		case "gemini":
			p = gemini.New(cfg)
		case "openrouter":
			p = openrouter.New(cfg)
		}
		_, err := p.Stream(context.Background(), streamRequest, nil)
		if e := kindOf(t, err); e.Kind != "http" || e.StatusCode != c.status || e.Retryable != (c.status == 429 || c.status == 500) || c.provider == "openrouter" && e.RequestID != "gen-1" {
			t.Errorf("%s %s: %+v", c.provider, c.body, e)
		}
	}
}

type closeRecorder struct {
	io.Reader
	closed bool
}

func (c *closeRecorder) Close() error { c.closed = true; return nil }

// TestStreamLimits: markup does not count more than other text, and the body is always closed.
func TestStreamLimits(t *testing.T) {
	for size, want := range map[int]string{1 << 20: "", 3 << 20: "response_too_large"} {
		body := &closeRecorder{Reader: strings.NewReader(`data: {"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"` + strings.Repeat("<", size) + `"}]}}]}` + "\n\n")}
		p := gemini.New(ai.Config{APIKey: "k", HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: 200, Header: http.Header{}, Body: body}, nil
		})}})
		resp, err := p.Stream(context.Background(), streamRequest, nil)
		if want == "" {
			if err != nil || len(resp.Text) != size {
				t.Errorf("%d: %v, %d bytes", size, err, len(resp.Text))
			}
		} else if kindOf(t, err).Kind != want {
			t.Errorf("%d: %v", size, err)
		}
		if !body.closed {
			t.Error("body not closed")
		}
	}
}

// TestStreamCancelled cancels while the body is being read.
func TestStreamCancelled(t *testing.T) {
	for _, a := range answers() {
		if a.name != "complete" {
			continue
		}
		ctx, cancel := context.WithCancel(context.Background())
		_, err := streamer(a.provider, func(r *http.Request) io.Reader {
			return io.MultiReader(strings.NewReader(sse(a.events[:len(a.events)-1], "\n")), readerFunc(func([]byte) (int, error) {
				select {
				case <-r.Context().Done():
					return 0, r.Context().Err()
				case <-time.After(5 * time.Second):
					return 0, errors.New("not cancelled")
				}
			}))
		}).Stream(ctx, streamRequest, func(ai.Event) error { cancel(); return nil })
		if e := kindOf(t, err); e.Kind != "cancelled" || e.Retryable || !errors.Is(err, context.Canceled) {
			t.Errorf("%s: %+v", a.provider, e)
		}
	}
}

type readerFunc func([]byte) (int, error)

func (f readerFunc) Read(p []byte) (int, error) { return f(p) }

// TestGeminiStreamLocalIDs: calls without a provider ID have the same local ID in events and in the response, and the
// turn can be replayed.
func TestGeminiStreamLocalIDs(t *testing.T) {
	events := []string{
		`{"candidates":[{"content":{"parts":[{"functionCall":{"name":"look","args":{}},"thoughtSignature":"s"}]}}]}`,
		`{"candidates":[{"finishReason":"STOP","content":{"parts":[{"functionCall":{"name":"stop"}},{"functionCall":{"id":"local_x","name":"stop"}}]}}]}`,
	}
	var ids []string
	resp, err := streamer("gemini", func(*http.Request) io.Reader { return strings.NewReader(sse(events, "\n")) }).Stream(context.Background(), streamRequest, func(e ai.Event) error {
		ids = append(ids, e.ToolCall.ID)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) != 3 || len(resp.ToolCalls) != 3 || ids[2] != "local_x" || resp.ToolCalls[2].ID != "local_x" || ids[0] != resp.ToolCalls[0].ID || ids[1] != resp.ToolCalls[1].ID || ids[0] == ids[1] {
		t.Fatalf("events %v, response %+v", ids, resp.ToolCalls)
	}
	var sent string
	next := ai.Request{Model: "m", Tools: streamRequest.Tools, Messages: []ai.Message{{Role: ai.RoleUser, Text: "hi"}, resp.Message,
		{Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: ids[0], Content: "a"}}, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: ids[1], Content: "b"}}, {Role: ai.RoleTool, ToolResult: &ai.ToolResult{CallID: ids[2], Content: "c"}}}}
	_, _ = streamer("gemini", func(r *http.Request) io.Reader {
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		return strings.NewReader("{}")
	}).Generate(context.Background(), next)
	if !strings.Contains(sent, `"thoughtSignature":"s"`) || strings.Count(sent, "local_") != 2 {
		t.Fatalf("replay: %s", sent)
	}
}
