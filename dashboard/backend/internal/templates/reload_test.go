package templates

import (
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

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
