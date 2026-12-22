package models_test

import (
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/models"
)

var providers = []string{"openai", "gemini", "anthropic", "xai", "deepseek", "typesafe"}

func TestLookup(t *testing.T) {
	info, ok := models.Lookup("anthropic", "claude-haiku-4-5-20251001")
	if !ok || info.Provider != "anthropic" || info.Model != "claude-haiku-4-5-20251001" {
		t.Fatalf("hit: %+v, %v", info, ok)
	}
	for _, miss := range [][2]string{
		{"anthropic", "claude-haiku-4-5"},
		{"anthropic", "claude-haiku-4-5-20251001-x"},
		{"openai", "claude-haiku-4-5-20251001"},
		{"openrouter", "gpt-6-luna"},
		{"OpenAI", "gpt-6-luna"},
		{"", ""},
	} {
		if info, ok := models.Lookup(miss[0], miss[1]); ok || !reflect.DeepEqual(info, models.Info{}) {
			t.Errorf("Lookup(%q, %q) = %+v, %v", miss[0], miss[1], info, ok)
		}
	}
}

// scramble overwrites everything an entry refers to.
func scramble(i models.Info) {
	for _, p := range []*int{i.ContextTokens, i.MaxOutputTokens} {
		if p != nil {
			*p = -1
		}
	}
	for n := range i.Inputs {
		i.Inputs[n] = "changed"
	}
	for n := range i.Efforts {
		i.Efforts[n] = "changed"
	}
	for n := range i.Tools {
		i.Tools[n] = "changed"
	}
}

func TestResultsAreCopies(t *testing.T) {
	for _, provider := range providers {
		want := models.List(provider)
		for _, info := range models.List(provider) {
			scramble(info)
			one, _ := models.Lookup(provider, info.Model)
			scramble(one)
		}
		if got := models.List(provider); !reflect.DeepEqual(got, want) {
			t.Errorf("%s: a caller changed the table", provider)
		}
	}
}

func TestNilAndEmptyEffortsAreKept(t *testing.T) {
	unknown, _ := models.Lookup("xai", "grok-4.20-0309-reasoning")
	if unknown.Efforts != nil {
		t.Errorf("unknown efforts = %#v, want nil", unknown.Efforts)
	}
	none, _ := models.Lookup("xai", "grok-4.20-0309-non-reasoning")
	if none.Efforts == nil || len(none.Efforts) != 0 {
		t.Errorf("no efforts = %#v, want empty and non-nil", none.Efforts)
	}
}

func TestNilAndEmptyToolsAreKept(t *testing.T) {
	unknown, _ := models.Lookup("typesafe", "jev-1.16.0")
	if unknown.Tools != nil {
		t.Errorf("unknown tools = %#v, want nil", unknown.Tools)
	}
	none, _ := models.Lookup("gemini", "gemini-decision-2")
	if none.Tools == nil || len(none.Tools) != 0 {
		t.Errorf("no tools = %#v, want empty and non-nil", none.Tools)
	}
}

func TestList(t *testing.T) {
	for _, provider := range providers {
		list := models.List(provider)
		if len(list) == 0 {
			t.Errorf("%s: no entries", provider)
		}
		if !slices.IsSortedFunc(list, func(a, b models.Info) int { return strings.Compare(a.Model, b.Model) }) {
			t.Errorf("%s: not sorted by model ID", provider)
		}
		seen := map[string]bool{}
		for _, info := range list {
			if info.Provider != provider || info.Model == "" {
				t.Errorf("%s: bad identity in %+v", provider, info)
			}
			if seen[info.Model] {
				t.Errorf("%s: %s is listed twice", provider, info.Model)
			}
			seen[info.Model] = true
		}
	}
	for _, provider := range []string{"", "openrouter", "unknown"} {
		if list := models.List(provider); len(list) != 0 {
			t.Errorf("List(%q) = %+v", provider, list)
		}
	}
}

func TestValues(t *testing.T) {
	inputs := []models.Input{models.InputText, models.InputImage, models.InputFile, models.InputAudio, models.InputVideo}
	efforts := []ai.Effort{ai.EffortNone, ai.EffortMinimal, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}
	tools := []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderXSearch, ai.ProviderMCP}
	for _, provider := range providers {
		for _, info := range models.List(provider) {
			name := provider + "/" + info.Model
			for _, p := range []*int{info.ContextTokens, info.MaxOutputTokens} {
				if p != nil && *p <= 0 {
					t.Errorf("%s: token limit %d is not positive", name, *p)
				}
			}
			if info.ContextTokens != nil && info.MaxOutputTokens != nil && *info.MaxOutputTokens > *info.ContextTokens {
				t.Errorf("%s: output %d exceeds context %d", name, *info.MaxOutputTokens, *info.ContextTokens)
			}
			if info.Inputs != nil && len(info.Inputs) == 0 {
				t.Errorf("%s: inputs are empty; unknown must be nil", name)
			}
			seen := map[models.Input]bool{}
			for _, in := range info.Inputs {
				if !slices.Contains(inputs, in) || seen[in] {
					t.Errorf("%s: unknown or repeated input %q", name, in)
				}
				seen[in] = true
			}
			previous := -1
			for _, e := range info.Efforts {
				n := slices.Index(efforts, e)
				if n <= previous {
					t.Errorf("%s: efforts %v are unknown, repeated or out of order", name, info.Efforts)
				}
				previous = n
			}
			listed := map[ai.ProviderToolType]bool{}
			for _, tool := range info.Tools {
				if !slices.Contains(tools, tool) || listed[tool] {
					t.Errorf("%s: unknown or repeated tool %q", name, tool)
				}
				listed[tool] = true
			}
		}
	}
}

func TestUpdated(t *testing.T) {
	if _, err := time.Parse(time.DateOnly, models.Updated); err != nil {
		t.Fatal(err)
	}
}
