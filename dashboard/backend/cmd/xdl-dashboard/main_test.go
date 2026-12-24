package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/config"
)

func TestListenOverrides(t *testing.T) {
	for _, test := range []struct {
		name, address, host, port, want string
		invalid                         bool
	}{
		{name: "port only", address: "[::1]:8765", port: "8766", want: "[::1]:8766"},
		{name: "host only", address: "127.0.0.1:8765", host: "::1", want: "[::1]:8765"},
		{name: "both", address: "invalid", host: "localhost", port: "8766", want: "localhost:8766"},
		{name: "invalid port", address: "127.0.0.1:8765", port: "65536", invalid: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, err := overrideListenAddr(test.address, test.host, test.port)
			if got != test.want || (err != nil) != test.invalid {
				t.Fatalf("address = %q, error = %v", got, err)
			}
		})
	}
}

func TestOverridesResolveBeforeValidation(t *testing.T) {
	root := t.TempDir()
	configPath := filepath.Join(root, "dashboard.json")
	const original = "{\"listen_addr\":\"0.0.0.0:8765\",\"database_path\":\"original.sqlite\"}"
	if err := os.WriteFile(configPath, []byte(original), 0o600); err != nil {
		t.Fatal(err)
	}
	project := filepath.Join(root, "project")
	cfg, err := config.LoadWithOverrides(configPath, func(cfg *config.Config) error {
		cfg.ProjectRoot = project
		cfg.DatabasePath = "runs/second.sqlite"
		cfg.ListenAddr = "127.0.0.1:8766"
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(project, "runs", "second.sqlite"); cfg.DatabasePath != want {
		t.Errorf("database = %q, want %q", cfg.DatabasePath, want)
	}
	if want := filepath.Join(project, "others", "dashboard", "runs"); cfg.OutputRoot != want {
		t.Errorf("output root = %q, want %q", cfg.OutputRoot, want)
	}
	if data, err := os.ReadFile(configPath); err != nil || string(data) != original {
		t.Fatalf("expected original configuration, got %q, %v", data, err)
	}
}
