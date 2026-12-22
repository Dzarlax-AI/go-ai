package transport

import (
	"encoding/json"
	"slices"
	"testing"
	"time"
)

func TestDate(t *testing.T) {
	day := time.Date(2026, 10, 22, 0, 0, 0, 0, time.UTC)
	for in, want := range map[string]time.Time{
		`1792627200`:                  day,
		`"2026-10-22"`:                day,
		`"2026-10-22T02:00:00+02:00"`: day,
		`"1970-01-01T00:00:00Z"`:      {},
		`0`:                           {},
		`-5`:                          {},
		`null`:                        {},
		`"soon"`:                      {},
		`{"a":1}`:                     {},
	} {
		var d Date
		if err := json.Unmarshal([]byte(in), &d); err != nil || d.Time != want {
			t.Errorf("%s: %v %v", in, d.Time, err)
		}
	}
}

func TestLimit(t *testing.T) {
	for in, want := range map[string]int{`128000`: 128000, `1e6`: 1000000, `0`: 0, `-1`: 0, `1.5`: 0, `1e30`: 0, `null`: 0, `"9"`: 0, `[]`: 0} {
		var l Limit
		if err := json.Unmarshal([]byte(in), &l); err != nil {
			t.Errorf("%s: %v", in, err)
		}
		if got := l.Tokens; want == 0 && got != nil || want != 0 && (got == nil || *got != want) {
			t.Errorf("%s: %v", in, got)
		}
	}
}

func TestTexts(t *testing.T) {
	var v struct {
		A, B, C Text
		L, M, N Texts
	}
	if err := json.Unmarshal([]byte(`{"a":"x","b":5,"c":null,"l":["p",null,"",7,"q"],"m":"p","n":null}`), &v); err != nil {
		t.Fatal(err)
	}
	if v.A != "x" || v.B != "" || v.C != "" || !slices.Equal(v.L, Texts{"p", "q"}) || v.M != nil || v.N != nil {
		t.Errorf("%+v", v)
	}
}

// A repeated key decodes into the same value, so nothing of the first may remain.
func TestRepeatedOptionalFields(t *testing.T) {
	var v struct {
		L Limit
		D Date
		T Text
		A Texts
	}
	in := `{"l":1,"l":null,"d":1792627200,"d":"soon","t":"x","t":5,"a":["p"],"a":["q"]}`
	if err := json.Unmarshal([]byte(in), &v); err != nil {
		t.Fatal(err)
	}
	if v.L.Tokens != nil || !v.D.Time.IsZero() || v.T != "" || !slices.Equal(v.A, Texts{"q"}) {
		t.Errorf("%+v", v)
	}
}
