package templates

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadCatalogAndValidateDataRoot(t *testing.T) {
	root, err := filepath.Abs(filepath.Join("..", "..", "..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	dataRoot := t.TempDir()
	store, err := Open(
		filepath.Join(root, "dashboard", "templates", "catalog.json"),
		root,
		dataRoot,
	)
	if err != nil {
		t.Fatal(err)
	}
	catalog, _ := store.Current()
	if _, _, ok := catalog.Get("synthetic-classification"); !ok {
		t.Fatal("synthetic template is missing")
	}
	values, err := catalog.ValidateParameters("classification-cifar100", map[string]any{
		"runtime.experiment_name": "test-run",
		"runtime.data_dir":        "datasets/cifar",
		"trainer.max_epochs":      float64(3),
	})
	if err != nil {
		t.Fatal(err)
	}
	if values["runtime.data_dir"] != filepath.Join(dataRoot, "datasets", "cifar") {
		t.Fatalf("unexpected data path: %v", values["runtime.data_dir"])
	}
}

func TestCatalogRejectsPathEscapeAndUnknownField(t *testing.T) {
	root, err := filepath.Abs(filepath.Join("..", "..", "..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	dataRoot := t.TempDir()
	store, err := Open(
		filepath.Join(root, "dashboard", "templates", "catalog.json"),
		root,
		dataRoot,
	)
	if err != nil {
		t.Fatal(err)
	}
	catalog, _ := store.Current()
	if _, err := catalog.ValidateParameters("classification-cifar100", map[string]any{
		"runtime.data_dir": "../../etc",
	}); err == nil {
		t.Fatal("path escape was accepted")
	}
	if _, err := catalog.ValidateParameters("classification-cifar100", map[string]any{
		"model.target": "unsafe",
	}); err == nil {
		t.Fatal("unknown field was accepted")
	}
}

func TestDataDirectoryChecksResolvedParents(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "data")
	external := filepath.Join(base, "external")
	sibling := filepath.Join(base, "external-extra")
	for _, dir := range []string{root, external, sibling} {
		if err := os.Mkdir(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	for alias, target := range map[string]string{
		"polyp": external, "outside": sibling, "dangling": filepath.Join(external, "absent"),
	} {
		if err := os.Symlink(target, filepath.Join(root, alias)); err != nil {
			t.Skipf("symlinks unavailable: %v", err)
		}
	}
	strict := &Catalog{dataRoot: root}
	if _, err := strict.resolveDataDirectory("polyp/missing"); err == nil {
		t.Fatal("missing suffix skipped strict symlink authorization")
	}
	allowed := &Catalog{dataRoot: root, dataRoots: []string{external}}
	for input, want := range map[string]string{
		".": root, "dataset/new": filepath.Join(root, "dataset", "new"),
		"polyp": external, "polyp/new": filepath.Join(external, "new"),
	} {
		if got, err := allowed.resolveDataDirectory(input); err != nil || got != want {
			t.Errorf("%q -> %q, %v; want %q", input, got, err, want)
		}
	}
	for _, input := range []string{"", "../external", external, "outside/new", "dangling/new"} {
		if _, err := allowed.resolveDataDirectory(input); err == nil {
			t.Errorf("accepted %q", input)
		}
	}
}
