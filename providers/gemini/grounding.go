package gemini

import (
	"encoding/json"
	"strings"

	ai "github.com/Dzarlax-AI/go-ai"
)

// grounding lists the sources of an answer (chunks) and which passages of the answer they support.
type grounding struct {
	Chunks []struct {
		Web struct {
			URI   string `json:"uri"`
			Title string `json:"title"`
		} `json:"web"`
	} `json:"groundingChunks"`
	Supports []struct {
		Segment struct {
			Part  int    `json:"partIndex"`
			Start int    `json:"startIndex"`
			End   int    `json:"endIndex"`
			Text  string `json:"text"`
		} `json:"segment"`
		Chunks []int `json:"groundingChunkIndices"`
	} `json:"groundingSupports"`
}

// citations returns one citation for each supported passage and source, then the sources that support no passage.
func (g grounding) citations(parts []part, text string) []ai.Citation {
	var out []ai.Citation
	offsets := textOffsets(parts)
	used := make([]bool, len(g.Chunks))
	budget := maxSearch
	for _, s := range g.Supports {
		seg := s.Segment
		base := 0
		if seg.Part >= 0 && seg.Part < len(offsets) {
			base = offsets[seg.Part]
		}
		start, end := locate(&budget, text, seg.Text, base+seg.Start, base+seg.End, seg.Start, seg.End)
		for _, i := range s.Chunks {
			if i < 0 || i >= len(g.Chunks) || g.Chunks[i].Web.URI == "" {
				continue
			}
			used[i] = true
			out = append(out, ai.Citation{URL: g.Chunks[i].Web.URI, Title: g.Chunks[i].Web.Title, Start: start, End: end})
		}
	}
	for i, c := range g.Chunks {
		if !used[i] && c.Web.URI != "" {
			out = append(out, ai.Citation{URL: c.Web.URI, Title: c.Web.Title})
		}
	}
	return out
}

// textOffsets returns where each part's text begins in the answer text.
func textOffsets(parts []part) []int {
	out := make([]int, len(parts))
	n := 0
	for i, p := range parts {
		out[i] = n
		text, _, _ := parseParts([]part{p}, "")
		n += len(text)
	}
	return out
}

// maxSearch bounds the bytes that locate searches for one answer, so that a broken answer cannot take minutes.
const maxSearch = 64 << 20

// locate finds passage in text. The documentation does not say how part indexes count in a stream, so a range is
// accepted only if it holds the passage: first the one within the part, then the one within the whole text, then the
// only occurrence.
func locate(budget *int, text, passage string, start, end, wholeStart, wholeEnd int) (int, int) {
	if passage == "" {
		return 0, 0
	}
	for _, r := range [][2]int{{start, end}, {wholeStart, wholeEnd}} {
		if r[0] >= 0 && r[0] < r[1] && r[1] <= len(text) && text[r[0]:r[1]] == passage {
			return r[0], r[1]
		}
	}
	if *budget -= len(text); *budget < 0 {
		return 0, 0
	}
	if i := strings.Index(text, passage); i >= 0 && i == strings.LastIndex(text, passage) {
		return i, i + len(passage)
	}
	return 0, 0
}

// groundingParts accumulates grounding metadata over a stream: each chunk holds only what is new, and indexes refer to
// the whole.
type groundingParts struct {
	Chunks   []json.RawMessage `json:"groundingChunks,omitempty"`
	Supports []json.RawMessage `json:"groundingSupports,omitempty"`
}
