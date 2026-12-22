package aitest

import (
	"context"
	"errors"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

func TestEmbedder(t *testing.T) {
	boom := errors.New("boom")
	script := []float32{1, 2}
	e := NewEmbedder(Embeddings(script), Embeddings(), EmbedFail(boom))
	script[0] = 9
	dims := 2
	r := ai.EmbedRequest{Model: "m", Inputs: []string{"a"}, Dimensions: &dims}
	resp, err := e.Embed(context.Background(), r)
	if err != nil || resp.Provider != "aitest" || resp.Model != "m" || len(resp.Vectors) != 1 || resp.Vectors[0][0] != 1 {
		t.Fatalf("%+v %v", resp, err)
	}
	var x *ai.Error
	if _, err := e.Embed(context.Background(), r); !errors.As(err, &x) || x.Kind != "invalid_response" {
		t.Fatalf("missing vector: %v", err)
	}
	if _, err := e.Embed(context.Background(), r); err != boom {
		t.Fatal(err)
	}
	if _, err := e.Embed(context.Background(), r); !errors.As(err, &x) || x.Kind != "unexpected_call" || e.Remaining() != 0 {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := e.Embed(ctx, r); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	r.Inputs[0], dims = "changed", 7
	got := e.Requests()
	if len(got) != 5 || got[0].Inputs[0] != "a" || *got[0].Dimensions != 2 {
		t.Fatalf("%+v", got)
	}
	got[0].Inputs[0] = "changed"
	if e.Requests()[0].Inputs[0] != "a" {
		t.Error("Requests must return copies")
	}
}

func TestEmbeddingsAreCopied(t *testing.T) {
	step := Embeddings([]float32{1})
	e := NewEmbedder(step, step)
	r := ai.EmbedRequest{Model: "m", Inputs: []string{"a"}}
	first, _ := e.Embed(context.Background(), r)
	first.Vectors[0][0] = 9
	if second, err := e.Embed(context.Background(), r); err != nil || second.Vectors[0][0] != 1 {
		t.Errorf("%v %+v", err, second)
	}
}
