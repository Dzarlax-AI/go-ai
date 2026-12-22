// Package models is a small catalog of the limits, input kinds, reasoning
// efforts and provider tools of models from OpenAI, Gemini, Anthropic, xAI,
// DeepSeek and TypeSafe.
//
// The table is maintained by hand from provider documentation and may be out of
// date; [Updated] says when it was last checked. The providers in this library
// never consult it, so it has no effect on requests. A value that the
// documentation does not state is nil.
//
// Only exact model IDs are listed: aliases, deprecated models and models with
// restricted access are left out. For what a key can use right now, ask the
// provider with [ai.ModelLister]. OpenRouter is not covered because it has its
// own models API.
package models

import (
	"cmp"
	"slices"

	ai "github.com/Dzarlax-AI/go-ai"
)

// Updated is the date the table was last checked, as YYYY-MM-DD.
const Updated = "2026-12-22"

// Input is a kind of content a model accepts.
type Input string

// Input kinds.
const (
	InputText  Input = "text"
	InputImage Input = "image"
	InputFile  Input = "file" // PDF
	InputAudio Input = "audio"
	InputVideo Input = "video"
)

// Info describes one model.
type Info struct {
	Provider, Model string
	// ContextTokens is the context window, or the input limit where the
	// provider states that instead. Limits that need an opt-in are not listed.
	// MaxOutputTokens is the limit of an ordinary request, without opt-ins.
	// Nil means not documented.
	ContextTokens, MaxOutputTokens *int
	// Inputs are the accepted input kinds. Nil means unknown.
	Inputs []Input
	// Efforts are the accepted reasoning efforts in ascending order. Nil means
	// unknown; empty and non-nil means the model accepts none. For Claude,
	// [ai.EffortNone] means thinking can be disabled, which some models allow
	// only up to a certain effort.
	Efforts []ai.Effort
	// Tools are the provider-run tools the model accepts, as far as this
	// library supports them. Nil means unknown; empty and non-nil means none.
	Tools []ai.ProviderToolType
}

// Lookup returns the entry with exactly this provider and model ID. The result
// is a copy.
func Lookup(provider, model string) (Info, bool) {
	for _, info := range table {
		if info.Provider == provider && info.Model == model {
			return info.clone(), true
		}
	}
	return Info{}, false
}

// List returns copies of the provider's entries, sorted by model ID.
func List(provider string) []Info {
	var out []Info
	for _, info := range table {
		if info.Provider == provider {
			out = append(out, info.clone())
		}
	}
	slices.SortFunc(out, func(a, b Info) int { return cmp.Compare(a.Model, b.Model) })
	return out
}

// clone copies everything the entry points to. Nil and empty slices stay as
// they are.
func (i Info) clone() Info {
	i.ContextTokens = cloneInt(i.ContextTokens)
	i.MaxOutputTokens = cloneInt(i.MaxOutputTokens)
	i.Inputs = slices.Clone(i.Inputs)
	i.Efforts = slices.Clone(i.Efforts)
	i.Tools = slices.Clone(i.Tools)
	return i
}

func cloneInt(p *int) *int {
	if p == nil {
		return nil
	}
	return tokens(*p)
}

func tokens(n int) *int { return &n }

var table = []Info{
	// openai
	{Provider: "openai", Model: "gpt-6.3-astra", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile, InputAudio}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-6.2-astra", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: nil, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-6.2-sol", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: nil, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-6.1-sol", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-6.1-terra", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-6-astra", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-6-sol", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-6-luna", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.6-sol", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.6-terra", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.6-luna", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.5", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.5-pro", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.4", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.4-pro", ContextTokens: tokens(1_050_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.4-mini", ContextTokens: tokens(400_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.2", ContextTokens: tokens(400_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "openai", Model: "gpt-5.2-pro", ContextTokens: tokens(400_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderMCP}},
	// gemini
	{Provider: "gemini", Model: "gemini-4-carbon", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(65_536), Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution}},
	{Provider: "gemini", Model: "gemini-4-neon", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(65_536), Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution}},
	{Provider: "gemini", Model: "gemini-4-hydrogen", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(65_536), Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution}},
	{Provider: "gemini", Model: "gemini-helium", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(65_536), Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{ai.EffortMinimal, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution}},
	{Provider: "gemini", Model: "gemini-3.8-flash", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(65_536), Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution}},
	{Provider: "gemini", Model: "gemini-3.6-flash", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(65_536), Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{ai.EffortMinimal, ai.EffortLow, ai.EffortMedium, ai.EffortHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution}},
	{Provider: "gemini", Model: "gemini-3.5-flash-lite", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(65_536), Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{ai.EffortMinimal, ai.EffortLow, ai.EffortMedium, ai.EffortHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution}},
	{Provider: "gemini", Model: "gemini-3.1-flash-lite", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(65_536), Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{ai.EffortMinimal, ai.EffortLow, ai.EffortMedium, ai.EffortHigh}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution}},
	{Provider: "gemini", Model: "gemini-decision-1", ContextTokens: tokens(262_144), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{}, Tools: []ai.ProviderToolType{}},
	{Provider: "gemini", Model: "gemini-decision-2", ContextTokens: tokens(262_144), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage, InputFile, InputAudio, InputVideo}, Efforts: []ai.Effort{}, Tools: []ai.ProviderToolType{}},
	// anthropic
	{Provider: "anthropic", Model: "claude-fable-5-2", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-opus-5-6", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-sonnet-5-6", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-fable-5-1", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-opus-5-5", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-sonnet-5-5", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-fable-5", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-haiku-5-5", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-opus-5", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-sonnet-5", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-opus-4-8", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-opus-4-7", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-opus-4-6", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-sonnet-4-6", ContextTokens: tokens(1_000_000), MaxOutputTokens: tokens(128_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	{Provider: "anthropic", Model: "claude-haiku-4-5-20251001", ContextTokens: tokens(200_000), MaxOutputTokens: tokens(64_000), Inputs: []Input{InputText, InputImage, InputFile}, Efforts: []ai.Effort{ai.EffortNone}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch, ai.ProviderCodeExecution, ai.ProviderMCP}},
	// xai
	{Provider: "xai", Model: "grok-4.7", ContextTokens: tokens(500_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: nil},
	{Provider: "xai", Model: "grok-4.6", ContextTokens: tokens(500_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: nil},
	{Provider: "xai", Model: "grok-4.5", ContextTokens: tokens(500_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: []ai.Effort{ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: nil},
	{Provider: "xai", Model: "grok-4.3", ContextTokens: tokens(1_000_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortMedium, ai.EffortHigh, ai.EffortXHigh}, Tools: nil},
	{Provider: "xai", Model: "grok-4.20-0309-reasoning", ContextTokens: tokens(1_000_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: nil, Tools: nil},
	{Provider: "xai", Model: "grok-4.20-0309-non-reasoning", ContextTokens: tokens(1_000_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: []ai.Effort{}, Tools: nil},
	// deepseek
	{Provider: "deepseek", Model: "deepseek-flash", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(393_216), Inputs: []Input{InputText, InputImage}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch, ai.ProviderWebFetch}},
	{Provider: "deepseek", Model: "deepseek-v4-pro", ContextTokens: tokens(1_048_576), MaxOutputTokens: tokens(393_216), Inputs: []Input{InputText}, Efforts: []ai.Effort{ai.EffortNone, ai.EffortLow, ai.EffortHigh, ai.EffortMax}, Tools: []ai.ProviderToolType{ai.ProviderWebSearch}},
	// typesafe
	{Provider: "typesafe", Model: "jev-1.13.0", ContextTokens: tokens(64_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: nil, Tools: nil},
	{Provider: "typesafe", Model: "jev-1.14.0", ContextTokens: tokens(64_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: nil, Tools: nil},
	{Provider: "typesafe", Model: "jev-1.16.0", ContextTokens: tokens(64_000), MaxOutputTokens: nil, Inputs: []Input{InputText, InputImage}, Efforts: nil, Tools: nil},
}
