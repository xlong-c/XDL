package projects

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolveRuntimeReadsDeclaredPathsAndImports(t *testing.T) {
	root := t.TempDir()
	descriptor := "version: 1\nproject_id: p\nname: P\npython_paths:\n  - src\n  - lib\nbootstrap_imports:\n  - mypkg.bootstrap\n"
	if err := os.WriteFile(filepath.Join(root, DescriptorName), []byte(descriptor), 0o644); err != nil {
		t.Fatal(err)
	}
	runtime, err := ResolveRuntime(root)
	if err != nil {
		t.Fatal(err)
	}
	if len(runtime.PythonPaths) != 2 || runtime.PythonPaths[0] != filepath.Join(root, "src") || runtime.PythonPaths[1] != filepath.Join(root, "lib") {
		t.Fatalf("python paths = %#v", runtime.PythonPaths)
	}
	if len(runtime.BootstrapImports) != 1 || runtime.BootstrapImports[0] != "mypkg.bootstrap" {
		t.Fatalf("bootstrap imports = %#v", runtime.BootstrapImports)
	}
}

func TestResolveRuntimeRejectsEscapesAndInvalidImports(t *testing.T) {
	root := t.TempDir()
	cases := []string{
		"python_paths:\n  - ../outside\n",
		"python_paths:\n  - /absolute\n",
		"python_paths:\n  - \"\"\n",
		"bootstrap_imports:\n  - \"bad-module\"\n",
		"bootstrap_imports:\n  - \"pkg.mod name\"\n",
		"python_paths: not-a-list\n",
	}
	for _, content := range cases {
		if err := os.WriteFile(filepath.Join(root, DescriptorName), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := ResolveRuntime(root); err == nil || !strings.Contains(err.Error(), DescriptorName) {
			t.Fatalf("content %q: err = %v", content, err)
		}
	}
}

func TestResolveRuntimeMissingDescriptorIsEmpty(t *testing.T) {
	runtime, err := ResolveRuntime(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(runtime.PythonPaths) != 0 || len(runtime.BootstrapImports) != 0 {
		t.Fatalf("runtime = %#v", runtime)
	}
}
