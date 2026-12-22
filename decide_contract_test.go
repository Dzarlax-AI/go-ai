package ai_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/providers/gemini"
	"github.com/Dzarlax-AI/go-ai/providers/openai"
	"github.com/Dzarlax-AI/go-ai/providers/openrouter"
	"github.com/Dzarlax-AI/go-ai/providers/typesafe"
)

type exchange struct {
	status      int
	reply       string
	calls       int
	url, body   string
	requestHead http.Header
	method      string
	noBody      bool
	// replyHead replaces the default response headers.
	replyHead http.Header
}

func (x *exchange) config(base string) ai.Config {
	return ai.Config{APIKey: "secret-key", BaseURL: base, HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if err := r.Context().Err(); err != nil {
			return nil, err
		}
		x.calls++
		var b []byte
		if r.Body != nil {
			b, _ = io.ReadAll(r.Body)
		}
		x.url, x.body, x.requestHead = r.URL.String(), string(b), r.Header
		x.method, x.noBody = r.Method, r.Body == nil
		status := x.status
		if status == 0 {
			status = 200
		}
		head := x.replyHead
		if head == nil {
			head = http.Header{"X-Request-Id": []string{"req-1"}}
		}
		return &http.Response{StatusCode: status, Header: head, Body: io.NopCloser(strings.NewReader(x.reply))}, nil
	})}}
}

func decider(name string, cfg ai.Config) ai.Decider {
	switch name {
	case "openai":
		return openai.New(cfg)
	case "gemini":
		return gemini.New(cfg)
	case "openrouter":
		return openrouter.New(cfg)
	}
	return typesafe.NewWithOptions(cfg, typesafe.Options{AllowImages: true})
}

var decideProviders = []string{"openai", "gemini", "openrouter", "typesafe"}

func ptr[T any](v T) *T { return &v }

var questions = []ai.Question{
	{Name: "urgent", Type: ai.QuestionYesNo, Instructions: "Is it urgent?"},
	{Name: "team", Type: ai.QuestionChoice, Instructions: "Who owns it?", Options: []ai.Option{{Value: "sales"}, {Value: "billing", Description: "Money & invoices"}}},
	{Name: "mood", Type: ai.QuestionScore, Instructions: "How angry?", Options: []ai.Option{{Value: "calm"}, {Value: "cross", Description: "a bit"}, {Value: "furious"}}},
}

const sharedQuestions = `{"urgent":{"instructions":"Is it urgent?","type":"noul"},"team":{"criteria":{"sales":"sales","billing":"Money \u0026 invoices"},"instructions":"Who owns it?","type":"choice"},"mood":{"criteria":["calm","cross: a bit","furious"],"instructions":"How angry?","type":"score"}}`

const sharedAnswers = `"answers":{"mood":{"type":"score","score":1.5,"confidence":0.6,"legend":{},"probabilities":{"0":0.1,"1":0.3,"2":0.6}},
 "urgent":{"type":"noul","noul":0.9},"team":{"type":"choice","choice":"billing","confidence":0.8,"probabilities":{"billing":0.8,"sales":0.2}}}`

func TestDecide(t *testing.T) {
	replies := map[string]string{
		"openai": `{"model":"m-1","answers":[{"type":"predicate","name":"urgent","probability":0.9},
		 {"type":"choice","name":"team","choice":"billing","confidence":0.8,"probabilities":[{"value":"billing","probability":0.8},{"value":"sales","probability":0.2}]},
		 {"type":"score","name":"mood","score":1.5,"confidence":0.6,"probabilities":[{"value":0,"label":"calm","probability":0.1},{"value":1,"label":"cross","probability":0.3},{"value":2,"label":"furious","probability":0.6}]}],
		 "usage":{"input_tokens":42,"output_tokens":0,"total_tokens":42,"input_tokens_details":{"cached_tokens":1,"cache_write_tokens":2},"output_tokens_details":{"reasoning_tokens":0}}}`,
		"gemini":     `{` + sharedAnswers + `,"usage":{"total_input_tokens":42,"total_cached_tokens":1,"total_output_tokens":0,"total_tokens":42}}`,
		"openrouter": `{"id":"gen-dec-1","model":"m-1","provider":"X",` + sharedAnswers + `,"usage":{"input_tokens":42,"output_tokens":0,"input_tokens_details":{"cached_tokens":1}}}`,
		"typesafe":   `{"model":"m-1",` + sharedAnswers + `,"usage":{"input_tokens":42,"output_tokens":0}}`,
	}
	usage := map[string]ai.Usage{
		"openai":     {InputTokens: ptr(42), CachedInputTokens: ptr(1), CacheWriteTokens: ptr(2), OutputTokens: ptr(0), ReasoningTokens: ptr(0), TotalTokens: ptr(42)},
		"gemini":     {InputTokens: ptr(42), CachedInputTokens: ptr(1), OutputTokens: ptr(0), TotalTokens: ptr(42)},
		"openrouter": {InputTokens: ptr(42), CachedInputTokens: ptr(1), OutputTokens: ptr(0)},
		"typesafe":   {InputTokens: ptr(42), OutputTokens: ptr(0)},
	}
	bodies := map[string]string{
		"openai": `{"model":"m","input":"text","questions":[{"type":"predicate","name":"urgent","instructions":"Is it urgent?"},
		 {"type":"choice","name":"team","instructions":"Who owns it?","choices":[{"value":"sales"},{"value":"billing","description":"Money & invoices"}]},
		 {"type":"score","name":"mood","instructions":"How angry?","levels":[{"label":"calm"},{"label":"cross","description":"a bit"},{"label":"furious"}]}]}`,
		"gemini":     `{"model":"m","input":"text","questions":` + sharedQuestions + `}`,
		"openrouter": `{"model":"m","state":"text","questions":` + sharedQuestions + `}`,
		"typesafe":   `{"model":"m","state":"text","questions":` + sharedQuestions + `}`,
	}
	urls := map[string]string{
		"openai": "https://api.openai.com/v1/decisions", "gemini": "https://generativelanguage.googleapis.com/v1beta/decisions",
		"openrouter": "https://openrouter.ai/api/v1/decisions", "typesafe": "https://api.typesafe.ai/v1/systemone",
	}
	for _, name := range decideProviders {
		x := &exchange{reply: replies[name]}
		got, err := decider(name, x.config("")).Decide(context.Background(), ai.DecisionRequest{Model: "m", Input: "text", Questions: questions})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		model := "m-1"
		if name == "gemini" {
			model = "m" // the response names no model
		}
		want := ai.DecisionResponse{Provider: name, Model: model, RequestID: "req-1", Usage: usage[name], Decisions: []ai.Decision{
			{Name: "urgent", Type: ai.QuestionYesNo, Probability: 0.9},
			{Name: "team", Type: ai.QuestionChoice, Choice: "billing", Confidence: ptr(0.8), Probabilities: []ai.OptionProbability{{Value: "sales", Probability: 0.2}, {Value: "billing", Probability: 0.8}}},
			{Name: "mood", Type: ai.QuestionScore, Score: 1.5, Confidence: ptr(0.6), Probabilities: []ai.OptionProbability{{Value: "calm", Probability: 0.1}, {Value: "cross", Probability: 0.3}, {Value: "furious", Probability: 0.6}}},
		}}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s:\n got %+v\nwant %+v", name, got, want)
		}
		if !sameJSONText(t, x.body, bodies[name]) {
			t.Errorf("%s body: %s", name, x.body)
		}
		// Models can depend on the order of questions and options.
		if strings.Index(x.body, "sales") > strings.Index(x.body, "billing") || strings.Index(x.body, `"urgent"`) > strings.Index(x.body, `"mood"`) {
			t.Errorf("%s changed the order: %s", name, x.body)
		}
		if x.url != urls[name] {
			t.Errorf("%s url %s", name, x.url)
		}
		for h := range x.requestHead {
			if strings.Contains(strings.ToLower(h), "danger") {
				t.Errorf("%s sent %s", name, h)
			}
		}
	}
}

func sameJSONText(t *testing.T, a, b string) bool {
	t.Helper()
	var x, y any
	if err := json.Unmarshal([]byte(a), &x); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal([]byte(b), &y); err != nil {
		t.Fatal(err)
	}
	return reflect.DeepEqual(x, y)
}

func TestDecideInputs(t *testing.T) {
	one := questions[:1]
	png := ai.Image{MIME: "image/png", Data: []byte("img")}
	many := `{"a":[0` + strings.Repeat(",0", 10000) + `]}`
	deep := strings.Repeat(`{"a":`, 33) + "0" + strings.Repeat("}", 33)
	large := `{"a":"` + strings.Repeat("x", 256<<10) + `"}`
	tag := regexp.MustCompile("image-[0-9a-f]{24}-")
	for _, c := range []struct {
		provider, field, want string
		r                     ai.DecisionRequest
	}{
		{"openai", "input", `[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,aW1n"},{"type":"input_text","text":"t"}]}]`, ai.DecisionRequest{Input: "t", Images: []ai.Image{png}}},
		{"openai", "input", `[{"role":"user","content":[{"type":"input_json","data":{"a":1}}]}]`, ai.DecisionRequest{Data: json.RawMessage(` {"a": 1}`)}},
		{"openai", "input", `[{"role":"user","content":[{"type":"input_json","data":[{"a":1}]}]}]`, ai.DecisionRequest{Data: json.RawMessage(`[{"a":1}]`)}},
		{"openai", "input", `[{"role":"user","content":[{"type":"input_text","text":"[1,null]"}]}]`, ai.DecisionRequest{Data: json.RawMessage(`[1, null]`)}},
		{"gemini", "input", `[{"type":"image","mime_type":"image/png","data":"aW1n"},{"type":"text","text":"t"}]`, ai.DecisionRequest{Input: "t", Images: []ai.Image{png}}},
		{"gemini", "input", `"{\"a\":1}"`, ai.DecisionRequest{Data: json.RawMessage(`{"a":1}`)}},
		{"openrouter", "state", `["t",{"type":"image_url","image_url":{"url":"data:image/png;base64,aW1n"}}]`, ai.DecisionRequest{Input: "t", Images: []ai.Image{png}}},
		{"openrouter", "state", `{"a":1}`, ai.DecisionRequest{Data: json.RawMessage(`{"a":1}`)}},
		{"typesafe", "state", `[{"a":1},"image-TAG-1"]`, ai.DecisionRequest{Data: json.RawMessage(`{"a":1}`), Images: []ai.Image{png}}},
		{"typesafe", "assets", `{"image-TAG-1":{"type":"image","format":"png","data_base64":"aW1n"}}`, ai.DecisionRequest{Images: []ai.Image{png}}},
		{"openai", "input", `[{"role":"user","content":[{"type":"input_text","text":` + strconv.Quote(many) + `}]}]`, ai.DecisionRequest{Data: json.RawMessage(many)}},
		{"openai", "input", `[{"role":"user","content":[{"type":"input_text","text":` + strconv.Quote(deep) + `}]}]`, ai.DecisionRequest{Data: json.RawMessage(deep)}},
		{"openai", "input", `[{"role":"user","content":[{"type":"input_text","text":` + strconv.Quote(large) + `}]}]`, ai.DecisionRequest{Data: json.RawMessage(large)}},
	} {
		x := &exchange{reply: `{}`}
		c.r.Model, c.r.Questions = "m", one
		_, _ = decider(c.provider, x.config("")).Decide(context.Background(), c.r)
		var body map[string]json.RawMessage
		if err := json.Unmarshal([]byte(x.body), &body); err != nil {
			t.Fatalf("%s: %q", c.provider, x.body)
		}
		if !sameJSONText(t, tag.ReplaceAllString(string(body[c.field]), "image-TAG-"), c.want) {
			t.Errorf("%s %s: %s", c.provider, c.field, body[c.field])
		}
		if c.provider == "typesafe" && x.requestHead.Get("TypeSafe-Danger-Zone-Images") != "true" {
			t.Error("images need the header")
		}
	}
	webp := ai.DecisionRequest{Model: "m", Images: []ai.Image{{MIME: "image/webp", Data: []byte("x")}}, Questions: one}
	x := &exchange{}
	for _, d := range []ai.Decider{openrouter.New(x.config("")), decider("typesafe", x.config("")), typesafe.New(x.config(""))} {
		if _, err := d.Decide(context.Background(), webp); kindOf(t, err).Kind != "unsupported" {
			t.Error(err)
		}
	}
	webp.Images[0].MIME = "image/png"
	if _, err := typesafe.New(x.config("")).Decide(context.Background(), webp); kindOf(t, err).Kind != "unsupported" || x.calls != 0 {
		t.Errorf("images must be opt-in: %v, %d calls", err, x.calls)
	}
	long := &exchange{}
	_, _ = typesafe.NewWithOptions(long.config(""), typesafe.Options{LongContext: true}).Decide(context.Background(), ai.DecisionRequest{Model: "m", Input: "t", Questions: one})
	if long.requestHead.Get("TypeSafe-Danger-Zone-Long-Context") != "true" || long.requestHead.Get("TypeSafe-Danger-Zone-Images") != "" {
		t.Errorf("headers %v", long.requestHead)
	}
	custom := &exchange{}
	_, _ = gemini.New(custom.config("https://proxy.invalid/v1/models/")).Decide(context.Background(), ai.DecisionRequest{Model: "m", Input: "t", Questions: one})
	if custom.url != "https://proxy.invalid/v1/decisions" {
		t.Errorf("url %s", custom.url)
	}
}

func TestDecideRefusals(t *testing.T) {
	r := ai.DecisionRequest{Model: "m", Input: "t", Questions: questions[:2]}
	refused := func(q ai.Question) ai.Decision { return ai.Decision{Name: q.Name, Type: q.Type, Refused: true} }
	both := []ai.Decision{refused(questions[0]), refused(questions[1])}
	partial := []ai.Decision{refused(questions[0]), {Name: "team", Type: ai.QuestionChoice, Choice: "sales"}}
	for _, c := range []struct {
		provider string
		status   int
		reply    string
		want     []ai.Decision
	}{
		{"openai", 200, `{"answers":[{"type":"refusal","name":"urgent"},{"type":"choice","name":"team","choice":"sales"}]}`, partial},
		{"openrouter", 200, `{"answers":{"urgent":{"type":"refusal"},"team":{"type":"choice","choice":"sales"}}}`, partial},
		{"gemini", 200, `{"answers":{},"prompt_feedback":{"block_reason":"safety"}}`, both},
		{"gemini", 400, `{"error":{"code":"safety","message":"secret"}}`, both},
		{"gemini", 400, `{"error":{"code":"prohibited_content"}}`, both},
		{"gemini", 400, `{"error":{"code":"blocklist"}}`, both},
		{"gemini", 400, `{"error":{"code":"image_safety"}}`, both},
		{"gemini", 400, `{"error":{"code":"content_blocked"}}`, both},
	} {
		x := &exchange{status: c.status, reply: c.reply}
		got, err := decider(c.provider, x.config("")).Decide(context.Background(), r)
		if err != nil || !reflect.DeepEqual(got.Decisions, c.want) {
			t.Errorf("%s %s: %+v %v", c.provider, c.reply, got.Decisions, err)
		}
	}
}

// TestDecideInvalidAnswers: an answer that cannot be trusted is an error, never a zero probability.
func TestDecideInvalidAnswers(t *testing.T) {
	shared := []string{`not json`, `{}`, `{"answers":{"other":{"type":"noul","noul":0.5}}}`, `{"answers":{"q":{"type":"noul"}}}`, `{"answers":{"q":{"type":"noul","noul":1.5}}}`,
		`{"answers":{"q":{"type":"score","score":0.5}}}`, `{"answers":{"q":{"type":"mystery","noul":0.5}}}`}
	replies := map[string][]string{"gemini": shared, "openrouter": shared, "typesafe": shared,
		"openai": {`not json`, `{}`, `{"answers":[{"type":"predicate","name":"q"}]}`, `{"answers":[{"type":"predicate","name":"q","probability":-1}]}`, `{"answers":[{"type":"score","name":"q","score":1}]}`}}
	for _, name := range decideProviders {
		for _, reply := range replies[name] {
			x := &exchange{reply: reply}
			resp, err := decider(name, x.config("")).Decide(context.Background(), ai.DecisionRequest{Model: "m", Input: "t", Questions: []ai.Question{{Name: "q", Type: ai.QuestionYesNo, Instructions: "?"}}})
			if e := kindOf(t, err); e.Kind != "invalid_response" || resp.Decisions != nil {
				t.Errorf("%s %s: %v %+v", name, reply, err, resp)
			}
		}
	}
	// The same bad choice and score answers in both formats.
	choice, score := questions[1:2], questions[2:3]
	for _, c := range []struct {
		q              []ai.Question
		shared, openai string
	}{
		{choice, `{"type":"choice","choice":"nobody"}`, `{"type":"choice","name":"team","choice":"nobody"}`},
		{choice, `{"type":"choice"}`, `{"type":"choice","name":"team","choice":true}`},
		{choice, `{"type":"choice","choice":"sales","confidence":1.5}`, `{"type":"choice","name":"team","choice":"sales","confidence":1.5}`},
		{choice, `{"type":"choice","choice":"sales","probabilities":{"sales":0.5,"nobody":0.5}}`, `{"type":"choice","name":"team","choice":"sales","probabilities":[{"value":"sales","probability":0.5},{"value":"nobody","probability":0.5}]}`},
		{choice, `{"type":"choice","choice":"sales","probabilities":{"billing":0.9}}`, `{"type":"choice","name":"team","choice":"sales","probabilities":[{"value":"billing","probability":0.9}]}`},
		{choice, `{"type":"choice","choice":"sales","probabilities":{"sales":1,"billing":null}}`, `{"type":"choice","name":"team","choice":"sales","probabilities":[{"value":"sales","probability":1},{"value":"billing"}]}`},
		{choice, `{"type":"choice","choice":"sales","probabilities":{"sales":1.2,"billing":0}}`, `{"type":"choice","name":"team","choice":"sales","probabilities":[{"value":"sales","probability":1.2},{"value":"billing","probability":0}]}`},
		{score, `{"type":"score","score":3}`, `{"type":"score","name":"mood","score":3}`},
		{score, `{"type":"score"}`, `{"type":"score","name":"mood"}`},
		{score, `{"type":"score","score":1,"probabilities":{"0":0,"1":1,"3":0}}`, `{"type":"score","name":"mood","score":1,"probabilities":[{"value":0,"label":"calm","probability":0},{"value":1,"label":"cross","probability":1},{"value":2,"label":"cross","probability":0}]}`},
		{score, `{"type":"score","score":1,"probabilities":{"0":0,"1":1}}`, `{"type":"score","name":"mood","score":1,"probabilities":[{"value":1,"label":"calm","probability":0},{"value":0,"label":"cross","probability":1},{"value":2,"label":"furious","probability":0}]}`},
		{questions[:1], `{"type":"noul","noul":null}`, `{"type":"refusal","name":"urgent"},{"type":"predicate","name":"urgent","probability":0.01}`},
	} {
		for _, name := range decideProviders {
			reply := `{"answers":{"` + c.q[0].Name + `":` + c.shared + `}}`
			if name == "openai" {
				reply = `{"answers":[` + c.openai + `]}`
			}
			x := &exchange{reply: reply}
			got, err := decider(name, x.config("")).Decide(context.Background(), ai.DecisionRequest{Model: "m", Input: "t", Questions: c.q})
			if err == nil {
				t.Errorf("%s %s: accepted as %+v", name, reply, got.Decisions)
			} else if e := kindOf(t, err); e.Kind != "invalid_response" {
				t.Errorf("%s %s: %v", name, reply, err)
			}
		}
	}
	x := &exchange{reply: `{"answers":{"urgent":{"type":"noul","noul":-0.0000001}}}`}
	if got, err := decider("typesafe", x.config("")).Decide(context.Background(), ai.DecisionRequest{Model: "m", Input: "t", Questions: questions[:1]}); err != nil || got.Decisions[0].Probability != 0 {
		t.Errorf("rounding: %+v %v", got, err)
	}
}

// options returns n different options whose values have at least the given length.
func options(n, length int) []ai.Option {
	out := make([]ai.Option, n)
	for i := range out {
		out[i].Value = fmt.Sprintf("%0*d", length, i)
	}
	return out
}

func TestDecideContract(t *testing.T) {
	yes := func(name string) ai.Question {
		return ai.Question{Name: name, Type: ai.QuestionYesNo, Instructions: "?"}
	}
	choice := func(o ...ai.Option) ai.Question {
		return ai.Question{Name: "q", Type: ai.QuestionChoice, Instructions: "?", Options: o}
	}
	a, b := ai.Option{Value: "a"}, ai.Option{Value: "b"}
	for _, name := range decideProviders {
		x := &exchange{}
		d := decider(name, x.config("https://fake.invalid"))
		for i, r := range []ai.DecisionRequest{
			{Questions: []ai.Question{yes("q")}},
			{Input: "t", Data: json.RawMessage(`{}`), Questions: []ai.Question{yes("q")}},
			{Data: json.RawMessage(`"t"`), Questions: []ai.Question{yes("q")}},
			{Data: json.RawMessage(`{`), Questions: []ai.Question{yes("q")}},
			{Input: "t"},
			{Input: "t", Questions: []ai.Question{yes("q"), yes("q")}},
			{Input: "t", Questions: []ai.Question{yes("bad name")}},
			{Input: "t", Questions: []ai.Question{{Name: "q", Type: ai.QuestionYesNo}}},
			{Input: "t", Questions: []ai.Question{{Name: "q", Instructions: "?"}}},
			{Input: "t", Questions: []ai.Question{{Name: "q", Type: ai.QuestionYesNo, Instructions: "?", Options: []ai.Option{a, b}}}},
			{Input: "t", Questions: []ai.Question{choice(a)}},
			{Input: "t", Questions: []ai.Question{choice(a, a)}},
			{Input: "t", Questions: []ai.Question{choice(a, ai.Option{Value: " b"})}},
			{Input: "t", Questions: []ai.Question{choice(a, ai.Option{Value: ""})}},
			{Input: "t", Questions: []ai.Question{{Name: "q", Type: ai.QuestionScore, Instructions: "?", Options: options(11, 1)}}},
			{Input: "t", Questions: []ai.Question{choice(options(256, 1)...)}},
			{Input: "t", Questions: []ai.Question{choice(options(2, 129)...)}},
			{Input: "t", Images: []ai.Image{{MIME: "text/plain", Data: []byte("x")}}, Questions: []ai.Question{yes("q")}},
		} {
			r.Model = "m"
			if _, err := d.Decide(context.Background(), r); kindOf(t, err).Kind != "invalid_request" {
				t.Errorf("%s case %d: %v", name, i, err)
			}
		}
		if _, err := d.Decide(context.Background(), ai.DecisionRequest{Input: "t", Questions: []ai.Question{yes("q")}}); kindOf(t, err).Kind != "configuration" || x.calls != 0 {
			t.Errorf("%s: %v, %d calls", name, err, x.calls)
		}
		good := ai.DecisionRequest{Model: "m", Input: "t", Questions: []ai.Question{yes("q")}}
		for _, status := range []int{401, 422, 429, 500, 529} {
			x.status, x.reply, x.calls = status, `{"detail":"upstream secret"}`, 0
			_, err := d.Decide(context.Background(), good)
			e := kindOf(t, err)
			if e.Kind != "http" || e.StatusCode != status || e.Retryable != (status == 429 || status >= 500) || e.RequestID != "req-1" || x.calls != 1 || strings.Contains(err.Error(), "secret") {
				t.Errorf("%s %d: %+v, %d calls", name, status, e, x.calls)
			}
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := d.Decide(ctx, good); !errors.Is(err, context.Canceled) {
			t.Errorf("%s: %v", name, err)
		}
	}
	many := make([]ai.Question, 1001)
	for i := range many {
		many[i] = yes("q" + strings.Repeat("x", i%50) + string(rune('a'+i/50)))
	}
	x := &exchange{}
	for name, limit := range map[string]int{"openai": 400, "gemini": 1000} {
		if _, err := decider(name, x.config("")).Decide(context.Background(), ai.DecisionRequest{Model: "m", Input: "t", Questions: many[:limit+1]}); kindOf(t, err).Kind != "invalid_request" || x.calls != 0 {
			t.Errorf("%s limit: %v", name, err)
		}
	}
	tooLong := &exchange{status: 400, reply: `{"detail":"max_tokens_exceeded"}`}
	_, err := decider("typesafe", tooLong.config("")).Decide(context.Background(), ai.DecisionRequest{Model: "m", Input: "t", Questions: []ai.Question{yes("q")}})
	if kindOf(t, err).Code != ai.CodeContextLength {
		t.Errorf("%+v", err)
	}
}
