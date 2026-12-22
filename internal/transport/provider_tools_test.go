package transport

import (
	"strings"
	"testing"
)

func TestCharIndex(t *testing.T) {
	text := strings.Repeat("aé😀\xff", 300)
	x := NewCharIndex(text)
	var offsets []int
	for i := range text {
		offsets = append(offsets, i)
	}
	offsets = append(offsets, len(text))
	for i := 0; i+1 < len(offsets); i++ {
		if start, end := x.Bytes(i, i+1); start != offsets[i] || end != offsets[i+1] {
			t.Fatalf("%d: %d-%d", i, start, end)
		}
	}
	for _, r := range [][2]int{{-1, 2}, {2, 2}, {3, 2}, {0, len(offsets)}, {1 << 62, 1<<63 - 1}} {
		if start, end := x.Bytes(r[0], r[1]); start != 0 || end != 0 {
			t.Errorf("%v: %d-%d", r, start, end)
		}
	}
	if start, end := NewCharIndex("").Bytes(0, 1); start != 0 || end != 0 {
		t.Error(start, end)
	}
}
