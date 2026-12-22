package aitest

import (
	"context"
	"errors"
	"reflect"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

func TestStream(t *testing.T) {
	broken := ai.NewError("aitest", "stream_interrupted", nil)
	p := New(Reply("whole"), Chunks("a", "b"), Calls(ai.ToolCall{Name: "look"}), Interrupt(broken, "par", "tial"), Chunks("x", "y"), Chunks("c", "d"))
	var got []string
	on := func(e ai.Event) error {
		if e.Type == ai.EventToolCall {
			got = append(got, e.ToolCall.Name+":"+e.ToolCall.ID)
		} else {
			got = append(got, e.Text)
		}
		return nil
	}
	r := ai.Request{Model: "m", Prompt: "x"}
	for i, want := range []string{"whole", "ab", ""} {
		resp, err := p.Stream(context.Background(), r, on)
		if err != nil || resp.Text != want || resp.Status != ai.Complete {
			t.Fatalf("step %d: %+v %v", i, resp, err)
		}
	}
	if _, err := p.Stream(context.Background(), r, on); err != broken {
		t.Fatal(err)
	}
	if want := []string{"whole", "a", "b", "look:call_1", "par", "tial"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("%q", got)
	}
	stop := errors.New("stop")
	if _, err := p.Stream(context.Background(), r, func(ai.Event) error { return stop }); err != stop {
		t.Fatal(err)
	}
	if resp, err := p.Generate(context.Background(), r); err != nil || resp.Text != "cd" {
		t.Fatalf("%+v %v", resp, err)
	}
}
