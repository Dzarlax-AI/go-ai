package anthropic

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"hash"

	ai "github.com/Dzarlax-AI/go-ai"
	"github.com/Dzarlax-AI/go-ai/internal/transport"
)

// Claude binds each thinking block to everything sent before it: system, tools and earlier messages. If any of that
// changes, current models reject the block with HTTP 400. State therefore records a fingerprint of the prefix, and
// thinking whose prefix changed is left out on replay.

// savedTurn is the replayable form of an assistant turn. Prefix is empty in State written before v0.5.
type savedTurn struct {
	transport.Bound
	Content []json.RawMessage
}

// replayed returns the saved turn of an assistant message if its content still matches the message.
func replayed(m ai.Message) (savedTurn, bool) {
	data, bound, ok := transport.UnwrapBoundState(name, m.State)
	if !ok {
		return savedTurn{}, false
	}
	turn := savedTurn{Bound: bound}
	if json.Unmarshal(data, &turn.Content) != nil {
		return savedTurn{}, false
	}
	text, calls, valid := parseContent(turn.Content)
	return turn, valid && transport.SameTurn(m, text, calls)
}

// fingerprint accumulates the parts of a request that thinking blocks are bound to.
type fingerprint struct{ h hash.Hash }

func newFingerprint(r ai.Request, tools any) fingerprint {
	f := fingerprint{sha256.New()}
	var system []any
	for _, s := range []string{r.StableInstructions, r.Instructions} {
		if s != "" {
			system = append(system, textBlock(s))
		}
	}
	f.add(system)
	f.add(tools)
	return f
}

// add hashes the canonical JSON of v, so formatting and key order do not matter.
func (f fingerprint) add(v any) {
	b, err := json.Marshal(v)
	if err == nil {
		dec := json.NewDecoder(bytes.NewReader(b))
		dec.UseNumber()
		var canonical any
		if dec.Decode(&canonical) == nil {
			b, _ = json.Marshal(canonical)
		}
	}
	f.h.Write(b)
	f.h.Write([]byte{'\n'})
}

// addMessage hashes one encoded message. Thinking blocks are not part of the prefix, and string content is the same
// as one text block.
func (f fingerprint) addMessage(message any) {
	msg, _ := message.(map[string]any)
	content := msg["content"]
	switch c := content.(type) {
	case string:
		content = []any{textBlock(c)}
	case []json.RawMessage:
		content = withoutThinking(c)
	}
	f.add(msg["role"])
	f.add(content)
}

func (f fingerprint) sum() string { return hex.EncodeToString(f.h.Sum(nil)) }

func withoutThinking(blocks []json.RawMessage) []json.RawMessage {
	kept := make([]json.RawMessage, 0, len(blocks))
	for _, raw := range blocks {
		var blk struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(raw, &blk) == nil && (blk.Type == "thinking" || blk.Type == "redacted_thinking") {
			continue
		}
		kept = append(kept, raw)
	}
	return kept
}

// bindThinking adds messages to f and removes thinking whose prefix changed. Blocks must form an unbroken run, so all
// thinking up to the last changed turn goes; later turns stay valid. saved holds the prefix recorded for each message,
// or "" if there is none. A paused turn that held nothing else is left out.
func bindThinking(f fingerprint, messages []any, saved []string, drop bool) []any {
	last := -1
	for i, m := range messages {
		if saved[i] != "" && saved[i] != f.sum() {
			last = i
		}
		f.addMessage(m)
	}
	if !drop {
		return messages
	}
	kept := messages[:0]
	for i, m := range messages {
		msg, _ := m.(map[string]any)
		if blocks, ok := msg["content"].([]json.RawMessage); ok && i <= last {
			blocks = withoutThinking(blocks)
			if len(blocks) == 0 {
				continue
			}
			msg["content"] = blocks
		}
		kept = append(kept, m)
	}
	return kept
}
