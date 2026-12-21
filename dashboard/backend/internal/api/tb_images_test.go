package api

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/png"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/config"
)

func tbBytes(b []byte, field uint64, value []byte) []byte {
	b = tbVarint(b, field<<3|2)
	b = tbVarint(b, uint64(len(value)))
	return append(b, value...)
}

func tbPNG(t *testing.T) []byte {
	t.Helper()
	var pngBytes bytes.Buffer
	if err := png.Encode(&pngBytes, image.NewRGBA(image.Rect(0, 0, 2, 3))); err != nil {
		t.Fatal(err)
	}
	return pngBytes.Bytes()
}

func tbImageEvent(data []byte) []byte {
	img := tbBytes(nil, 4, data)
	value := tbBytes(tbBytes(nil, 1, []byte("val/sample")), 4, img)
	event := binary.LittleEndian.AppendUint64(tbVarint(nil, 1<<3|1), math.Float64bits(1000))
	event = tbVarint(tbVarint(event, 2<<3), 5)
	return tbFrame(tbBytes(event, 5, tbBytes(nil, 1, value)))
}

func tbImagesPath(dir, run string) string {
	return "/api/tb/images?" + (url.Values{"dir": {dir}, "run": {run}}).Encode()
}

func TestTBImageEndpointsListPreviewAndRejectChangedContent(t *testing.T) {
	root := t.TempDir()
	server := &Server{cfg: config.Config{TBRoots: []string{root}}}
	run := "samples & runs"
	runDir := filepath.Join(root, run)
	if err := os.Mkdir(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	p := tbPNG(t)
	blob := append(tbImageEvent([]byte("<svg/>")), tbImageEvent(p)...)
	file := filepath.Join(runDir, "events.out.tfevents.1.host")
	if err := os.WriteFile(file, blob, 0o644); err != nil {
		t.Fatal(err)
	}
	response := do(t, server, http.MethodGet, tbImagesPath(root, run), nil)
	var listing struct {
		Artifacts []struct {
			URL      string         `json:"url"`
			Metadata map[string]any `json:"metadata"`
		} `json:"artifacts"`
		Truncated bool `json:"truncated"`
	}
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &listing) != nil || len(listing.Artifacts) != 1 || listing.Truncated {
		t.Fatalf("listing: %d %s", response.Code, response.Body.String())
	}
	artifact := listing.Artifacts[0]
	if !strings.HasPrefix(artifact.URL, tbImagePrefix) || artifact.Metadata["global_step"] != float64(5) || artifact.Metadata["tag"] != "val/sample" {
		t.Fatalf("unexpected metadata: %+v", artifact)
	}
	preview := do(t, server, http.MethodGet, artifact.URL+"?retry=3", nil)
	if preview.Code != http.StatusOK || preview.Header().Get("Content-Type") != "image/png" || preview.Header().Get("X-Content-Type-Options") != "nosniff" || !bytes.Equal(preview.Body.Bytes(), p) {
		t.Fatalf("preview: status %d, type %s, body %q", preview.Code, preview.Header().Get("Content-Type"), preview.Body.String())
	}
	for _, path := range []string{artifact.URL[:len(tbImagePrefix)] + "A" + artifact.URL[len(tbImagePrefix)+1:], tbImagePrefix + strings.Repeat("x", 8193), tbImagePrefix + "%2e%2e/out"} {
		if response := do(t, server, http.MethodGet, path, nil); response.Code != http.StatusNotFound {
			t.Fatalf("tampered URL returned %d", response.Code)
		}
	}
	blob[bytes.LastIndex(blob, p)+len(p)-1] ^= 0xff
	if err := os.WriteFile(file, blob, 0o644); err != nil {
		t.Fatal(err)
	}
	if response := do(t, server, http.MethodGet, artifact.URL, nil); response.Code != http.StatusNotFound {
		t.Fatalf("changed bytes served: %d", response.Code)
	}
	for _, check := range []struct {
		dir, run string
		status   int
	}{{filepath.Dir(root), run, http.StatusBadRequest}, {root, "../other", http.StatusBadRequest}, {root, "missing", http.StatusNotFound}} {
		if response := do(t, server, http.MethodGet, tbImagesPath(check.dir, check.run), nil); response.Code != check.status {
			t.Fatalf("wanted %d, got %d: %s", check.status, response.Code, response.Body.String())
		}
	}
}

func TestTBImageRoutesRejectSymlinkEscapes(t *testing.T) {
	root, outside := t.TempDir(), t.TempDir()
	server := &Server{cfg: config.Config{TBRoots: []string{root}}}
	file := "events.out.tfevents.1.host"
	outsideFile := filepath.Join(outside, file)
	if err := os.WriteFile(outsideFile, tbImageEvent(tbPNG(t)), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(root, "escape")
	if err := os.Symlink(outside, link); err != nil {
		t.Skipf("cannot create directory symlink: %v", err)
	}
	if err := os.Symlink(outsideFile, filepath.Join(root, file)); err != nil {
		t.Skipf("cannot create file symlink: %v", err)
	}
	for _, test := range []struct {
		path   string
		status int
	}{
		{tbImagesPath(link, filepath.Base(link)), http.StatusBadRequest},
		{tbImagesPath(root, filepath.Base(link)), http.StatusNotFound},
		{tbImagesPath(root, filepath.Base(root)), http.StatusNotFound},
		{"/api/tb/runs?" + (url.Values{"dir": {link}}).Encode(), http.StatusBadRequest},
	} {
		if response := do(t, server, http.MethodGet, test.path, nil); response.Code != test.status {
			t.Fatalf("escape: %s wanted %d, got %d: %s", test.path, test.status, response.Code, response.Body.String())
		}
	}
}
