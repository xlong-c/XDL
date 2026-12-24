package templates

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func TestOpenBuiltinRejectsTemplateEdits(t *testing.T) {
	root := t.TempDir()
	catalogPath := filepath.Join(root, "dashboard", "templates", "catalog.json")
	write := func(path, body string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(catalogPath, `{"version":1,"templates":[{"id":"demo","definition":"templates/demo.yaml","source_config":"train.yaml"}]}`)
	write(filepath.Join(root, "dashboard", "templates", "demo.yaml"), "version: 1\nid: demo\nlabel: Demo\nfields: []\n")
	write(filepath.Join(root, "train.yaml"), "trainer:\n  max_epochs: 1\n")
	catalog, err := OpenBuiltin(catalogPath, root, filepath.Join(root, "data"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := catalog.Edit(context.Background(), "demo", "", "", true, nil); !errors.Is(err, ErrTemplateNotEditable) {
		t.Fatalf("edit built-in template: got %v, want %v", err, ErrTemplateNotEditable)
	}
}

func TestReloadRetainsValidSnapshotAndPinsSource(t *testing.T) {
	root := t.TempDir()
	folder := filepath.Join(root, "templates")
	if err := os.Mkdir(folder, 0o700); err != nil {
		t.Fatal(err)
	}
	write := func(path, body string) {
		t.Helper()
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	catalogPath := filepath.Join(folder, "catalog.json")
	definitionPath := filepath.Join(folder, "demo.yaml")
	sourcePath := filepath.Join(root, "train.yaml")
	write(catalogPath, `{"version":1,"templates":[{"id":"demo","definition":"templates/demo.yaml","source_config":"train.yaml"}]}`)
	write(definitionPath, "version: 1\nid: demo\nlabel: Old\n")
	write(sourcePath, "config_version: 1\nold: true\n")
	s, err := Open(catalogPath, root, filepath.Join(root, "data"))
	if err != nil {
		t.Fatal(err)
	}
	original, _ := s.Current()
	write(definitionPath, "version: 1\nid: demo\nlabel: New\n")
	write(sourcePath, "broken: [\n")
	s.nextCheck = time.Time{}
	if snapshot, err := s.Current(); err == nil || snapshot != original {
		t.Fatalf("invalid source did not retain previous catalog: %v", err)
	}
	write(sourcePath, "config_version: 1\nnew: true\n")
	s.nextCheck = time.Time{}
	var readers sync.WaitGroup
	for range 12 {
		readers.Add(1)
		go func() {
			defer readers.Done()
			snapshot, err := s.Current()
			if err != nil || snapshot.List()[0].Label != "New" || snapshot.List()[0].Revision == original.List()[0].Revision {
				t.Errorf("new catalog was not published: %v", err)
			}
		}()
	}
	readers.Wait()
	pinned := filepath.Join(root, "pinned.yaml")
	if err := original.WriteSourceSnapshot("demo", pinned); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(pinned)
	if err != nil || string(data) != "config_version: 1\nold: true\n" {
		t.Fatalf("previous source changed: %s, %v", data, err)
	}
}
