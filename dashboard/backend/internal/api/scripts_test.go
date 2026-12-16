package api

import (
	"os"
	"path/filepath"
	"testing"
)

func TestScriptRoots(t *testing.T) {
	base := t.TempDir()
	allowed := filepath.Join(base, "train")
	if err := os.Mkdir(allowed, 0700); err != nil {
		t.Fatal(err)
	}
	inside, outside := filepath.Join(allowed, "entry.py"), filepath.Join(base, "other.py")
	for _, p := range []string{inside, outside} {
		if err := os.WriteFile(p, []byte("pass"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	var server Server
	if server.trustedScript(inside) {
		t.Fatal("empty roots must disable launch")
	}
	server.cfg.ScriptRoots = []string{allowed}
	if !server.trustedScript(inside) || server.trustedScript(outside) {
		t.Fatal("incorrect script scope")
	}
	link := filepath.Join(allowed, "link.py")
	if err := os.Symlink(outside, link); err != nil {
		t.Skip(err)
	}
	if server.trustedScript(link) {
		t.Fatal("target outside script roots")
	}
}
