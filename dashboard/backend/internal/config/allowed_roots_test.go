package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDefaultAllowedRootsIncludesUserHome(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("user home directory unavailable: %v", err)
	}
	roots := DefaultAllowedRoots()
	foundHome := false
	for _, root := range roots {
		if root == home {
			foundHome = true
		}
	}
	if !foundHome {
		t.Fatalf("default allowed roots %v should include user home %s", roots, home)
	}
	if len(roots) == 0 {
		t.Fatal("default allowed roots must not be empty")
	}
}

func TestExplicitAllowedRootsAreResolvedRelativeToConfig(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "projects")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}
	configPath := filepath.Join(base, "config.json")
	if err := os.WriteFile(configPath, []byte(`{"listen_addr":"127.0.0.1:8765","project_root":".","python_executable":"python","allowed_roots":["projects"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(configPath)
	if err != nil {
		t.Fatal(err)
	}
	if len(loaded.AllowedRoots) != 1 {
		t.Fatalf("allowed roots = %v, want one explicit root", loaded.AllowedRoots)
	}
	resolved, err := filepath.Abs(loaded.AllowedRoots[0])
	if err != nil {
		t.Fatal(err)
	}
	want, err := filepath.Abs(root)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Clean(resolved) != filepath.Clean(want) {
		t.Fatalf("explicit allowed root = %s, want %s (must not fall back to defaults)", resolved, want)
	}
}
