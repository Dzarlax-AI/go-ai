package ai

import "testing"

func TestSystemText(t *testing.T) {
	for _, c := range []struct{ stable, dyn, want string }{
		{"", "", ""}, {"", "b", "b"}, {"a", "", "a"}, {"a", "b", "a\n\nb"},
	} {
		if got := (Request{StableInstructions: c.stable, Instructions: c.dyn}).SystemText(); got != c.want {
			t.Errorf("%q+%q = %q", c.stable, c.dyn, got)
		}
	}
}
