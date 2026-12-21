package templates

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const sampleEditDefinition = `version: 1
id: demo
label: Demo
fields:
  - path: trainer.max_epochs
    type: integer
    label: Epochs
    min: 1
    default: 1 # retain this comment
`

const sampleEditSource = "trainer:\n  max_epochs: 1\n"

func writeEditFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func openEditStore(t *testing.T, root, definition, source string) (*Store, Definition) {
	t.Helper()
	catalogFile := filepath.Join(root, "templates", "catalog.json")
	writeEditFile(t, catalogFile, `{"version":1,"templates":[{"id":"demo","definition":"`+definition+`","source_config":"`+source+`","allowed_overrides":["trainer.max_epochs"]}]}`)
	store, err := Open(catalogFile, root, filepath.Join(root, "data"))
	if err != nil {
		t.Fatal(err)
	}
	catalog, _ := store.Current()
	return store, catalog.List()[0]
}

func TestTemplateEditRejectsExternalChangeDuringPreflight(t *testing.T) {
	for _, kind := range []string{"definition", "source"} {
		t.Run(kind, func(t *testing.T) {
			root := t.TempDir()
			definitionFile := filepath.Join(root, "templates", "demo.yaml")
			sourceFile := filepath.Join(root, "source.yaml")
			writeEditFile(t, definitionFile, sampleEditDefinition)
			writeEditFile(t, sourceFile, sampleEditSource)
			store, initial := openEditStore(t, root, "templates/demo.yaml", "source.yaml")
			want := sampleEditDefinition
			validate := func(context.Context, string, map[string]any, []string) error {
				if kind == "source" {
					writeEditFile(t, sourceFile, strings.Replace(sampleEditSource, "1", "8", 1))
				} else {
					want = strings.Replace(sampleEditDefinition, "default: 1", "default: 8", 1)
					writeEditFile(t, definitionFile, want)
				}
				return nil
			}
			if _, err := store.Edit(t.Context(), "demo", initial.Revision, "trainer.max_epochs: 5", true, validate); !errors.Is(err, ErrTemplateChanged) {
				t.Fatalf("expected template_changed, got %v", err)
			}
			if body, err := os.ReadFile(definitionFile); err != nil || string(body) != want {
				t.Fatalf("external edit was lost: %s (%v)", body, err)
			}
			if catalog, _ := store.Current(); catalog.List()[0].Revision == initial.Revision {
				t.Fatal("stale catalog after external edit")
			}
		})
	}
}

func TestTemplateEditConfinesCatalogWrites(t *testing.T) {
	for _, kind := range []string{"registered-outside", "definition-symlink", "source-symlink"} {
		t.Run(kind, func(t *testing.T) {
			root := t.TempDir()
			outside := t.TempDir()
			definition, source := "templates/demo.yaml", "source.yaml"
			switch kind {
			case "registered-outside":
				definition = "sibling/demo.yaml"
				writeEditFile(t, filepath.Join(root, definition), sampleEditDefinition)
				writeEditFile(t, filepath.Join(root, source), sampleEditSource)
			case "definition-symlink":
				writeEditFile(t, filepath.Join(outside, "demo.yaml"), sampleEditDefinition)
				writeEditFile(t, filepath.Join(root, source), sampleEditSource)
				if err := os.MkdirAll(filepath.Join(root, "templates"), 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(filepath.Join(outside, "demo.yaml"), filepath.Join(root, definition)); err != nil {
					t.Skipf("symlinks unavailable: %v", err)
				}
			case "source-symlink":
				writeEditFile(t, filepath.Join(root, definition), sampleEditDefinition)
				writeEditFile(t, filepath.Join(outside, "source.yaml"), sampleEditSource)
				if err := os.Symlink(filepath.Join(outside, "source.yaml"), filepath.Join(root, source)); err != nil {
					t.Skipf("symlinks unavailable: %v", err)
				}
			}
			store, initial := openEditStore(t, root, definition, source)
			validate := func(context.Context, string, map[string]any, []string) error {
				t.Fatal("out-of-scope template reached worker")
				return nil
			}
			if _, err := store.Edit(t.Context(), "demo", initial.Revision, "trainer.max_epochs: 5", true, validate); !errors.Is(err, ErrTemplateNotEditable) {
				t.Fatalf("expected not editable, got %v", err)
			}
			if body, err := os.ReadFile(filepath.Join(root, definition)); err != nil || string(body) != sampleEditDefinition {
				t.Fatalf("out-of-scope definition changed: %s (%v)", body, err)
			}
		})
	}
}
