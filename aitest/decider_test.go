package aitest

import (
	"context"
	"errors"
	"testing"

	ai "github.com/Dzarlax-AI/go-ai"
)

func TestDecider(t *testing.T) {
	boom := errors.New("boom")
	d := NewDecider(Decide(ai.Decision{Name: "b", Probability: 0.2}, ai.Decision{Name: "a", Refused: true}), Decide(), DecideFail(boom))
	r := ai.DecisionRequest{Model: "m", Data: []byte(`{}`), Questions: []ai.Question{{Name: "a", Type: ai.QuestionYesNo}, {Name: "b", Type: ai.QuestionYesNo}}}
	resp, err := d.Decide(context.Background(), r)
	if err != nil || resp.Provider != "aitest" || resp.Model != "m" || len(resp.Decisions) != 2 || !resp.Decisions[0].Refused || resp.Decisions[1].Probability != 0.2 || resp.Decisions[1].Type != ai.QuestionYesNo {
		t.Fatalf("%+v %v", resp, err)
	}
	var e *ai.Error
	if _, err := d.Decide(context.Background(), r); !errors.As(err, &e) || e.Kind != "invalid_response" {
		t.Fatalf("unanswered question: %v", err)
	}
	if _, err := d.Decide(context.Background(), r); err != boom {
		t.Fatal(err)
	}
	if _, err := d.Decide(context.Background(), r); !errors.As(err, &e) || e.Kind != "unexpected_call" || d.Remaining() != 0 {
		t.Fatal(err)
	}
	r.Data[0] = 'x'
	r.Questions[0].Name = "changed"
	if got := d.Requests(); len(got) != 4 || string(got[0].Data) != "{}" || got[0].Questions[0].Name != "a" {
		t.Fatalf("%+v", got)
	}
}

func TestDeciderCopiesFiles(t *testing.T) {
	data := []byte("abc")
	d := NewDecider(DecideFail(context.Canceled))
	_, _ = d.Decide(context.Background(), ai.DecisionRequest{Files: []ai.File{{Data: data}}})
	data[0] = 'x'
	if got := string(d.Requests()[0].Files[0].Data); got != "abc" {
		t.Errorf("shared data: %q", got)
	}
}
