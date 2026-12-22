package aitest

import (
	"context"
	"errors"
	"reflect"
	"testing"
	"time"

	ai "github.com/Dzarlax-AI/go-ai"
)

func TestLister(t *testing.T) {
	boom := errors.New("boom")
	l := NewLister(Models(ai.Model{ID: "a"}, ai.Model{ID: "b"}), Models(), ListFail(boom))
	ctx := context.Background()
	got, err := l.ListModels(ctx, ai.ModelsRequest{})
	if err != nil || got.Provider != "aitest" || got.NextPageToken != "" || len(got.Models) != 2 || got.Models[1].ID != "b" {
		t.Fatalf("%+v %v", got, err)
	}
	if got, err := l.ListModels(ctx, ai.ModelsRequest{PageToken: "p"}); err != nil || len(got.Models) != 0 {
		t.Fatalf("%+v %v", got, err)
	}
	if got, err := l.ListModels(ctx, ai.ModelsRequest{}); err != boom || got.Models != nil || got.Provider != "aitest" {
		t.Fatal(got, err)
	}
	var x *ai.Error
	if _, err := l.ListModels(ctx, ai.ModelsRequest{}); !errors.As(err, &x) || x.Kind != "unexpected_call" || l.Remaining() != 0 {
		t.Fatal(err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := l.ListModels(canceled, ai.ModelsRequest{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	requests := l.Requests()
	if len(requests) != 5 || requests[1].PageToken != "p" {
		t.Fatalf("%+v", requests)
	}
	requests[1].PageToken = "changed"
	if l.Requests()[1].PageToken != "p" {
		t.Error("Requests must return copies")
	}
}

func TestModelsAreCopied(t *testing.T) {
	window, output := 100, 10
	day := time.Date(2026, 1, 2, 0, 0, 0, 0, time.UTC)
	script := []ai.Model{{ID: "a", Name: "A", Aliases: []string{"x"}, Created: day, Retires: day, ContextTokens: &window, MaxOutputTokens: &output}}
	step := Models(script...)
	l := NewLister(step, step)
	script[0].ID, script[0].Aliases[0], window, output = "changed", "changed", 1, 1
	first, _ := l.ListModels(context.Background(), ai.ModelsRequest{})
	n, m := 100, 10
	want := []ai.Model{{ID: "a", Name: "A", Aliases: []string{"x"}, Created: day, Retires: day, ContextTokens: &n, MaxOutputTokens: &m}}
	if !reflect.DeepEqual(first.Models, want) {
		t.Fatalf("%+v", first.Models)
	}
	first.Models[0].Aliases[0], *first.Models[0].ContextTokens, *first.Models[0].MaxOutputTokens = "changed", 1, 1
	if second, err := l.ListModels(context.Background(), ai.ModelsRequest{}); err != nil || !reflect.DeepEqual(second.Models, want) {
		t.Errorf("%v %+v", err, second.Models)
	}
}
