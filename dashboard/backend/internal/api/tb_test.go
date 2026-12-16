package api

import (
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"github.com/xlong-c/xdl-dashboard/internal/runner"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func crc32c(b []byte) uint32 {
	return crc32.Checksum(b, crc32.MakeTable(crc32.Castagnoli))
}

func tbVarint(b []byte, v uint64) []byte {
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

func tbFrame(payload []byte) []byte {
	var header [8]byte
	binary.LittleEndian.PutUint64(header[:], uint64(len(payload)))
	crc := func(data []byte) uint32 {
		c := crc32c(data)
		return ((c >> 15) | (c << 17)) + 0xa282ead8
	}
	out := append([]byte{}, header[:]...)
	var c [4]byte
	binary.LittleEndian.PutUint32(c[:], crc(header[:]))
	out = append(out, c[:]...)
	out = append(out, payload...)
	binary.LittleEndian.PutUint32(c[:], crc(payload))
	return append(out, c[:]...)
}

func tbEvent(step int64, tag string, value float32) []byte {
	var v []byte
	v = tbVarint(v, 1<<3|2)
	v = tbVarint(v, uint64(len(tag)))
	v = append(v, tag...)
	v = tbVarint(v, 2<<3|5)
	v = binary.LittleEndian.AppendUint32(v, math.Float32bits(value))
	var summary []byte
	summary = tbVarint(summary, 1<<3|2)
	summary = tbVarint(summary, uint64(len(v)))
	summary = append(summary, v...)
	var b []byte
	b = tbVarint(b, 1<<3|1)
	b = binary.LittleEndian.AppendUint64(b, math.Float64bits(1000+float64(step)))
	b = tbVarint(b, 2<<3|0)
	b = tbVarint(b, uint64(step))
	b = tbVarint(b, 5<<3|2)
	b = tbVarint(b, uint64(len(summary)))
	return append(b, summary...)
}

func TestTBEndpointsWhitelistAndSnapshot(t *testing.T) {
	server, db, cfg := newTestServer(t, nil)
	root := t.TempDir()
	cfg.TBRoots = []string{root}
	hub := events.NewHub(64)
	workers := runner.New(cfg, db, hub)
	manager := queue.New(cfg, db, server.catalog, server.workflows, workers, hub, nil)
	replaced, serverErr := NewServer(cfg, db, manager, server.catalog, server.workflows, nil, hub)
	if serverErr != nil {
		t.Fatal(serverErr)
	}
	server = replaced
	runDir := filepath.Join(root, "run-x")
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	var blob []byte
	for step := int64(1); step <= 3; step++ {
		blob = append(blob, tbFrame(tbEvent(step, "loss", float32(step)))...)
	}
	if err := os.WriteFile(filepath.Join(runDir, "events.out.tfevents.1.host"), blob, 0o644); err != nil {
		t.Fatal(err)
	}
	if bad := do(t, server, http.MethodGet, "/api/tb/runs?dir="+filepath.Join(root, ".."), nil); bad.Code != http.StatusBadRequest {
		t.Fatalf("outside root: %d", bad.Code)
	}
	response := do(t, server, http.MethodGet, "/api/tb/runs?dir="+root, nil)
	var listing struct {
		Runs []struct {
			Name string   `json:"name"`
			Tags []string `json:"tags"`
		} `json:"runs"`
	}
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &listing) != nil || len(listing.Runs) != 1 || listing.Runs[0].Name != "run-x" {
		t.Fatalf("listing: %d %s", response.Code, response.Body.String())
	}
	snapshot := do(t, server, http.MethodGet, "/api/tb/snapshot?dir="+root+"&runs=run-x&tags=loss", nil)
	var parsed struct {
		Runs []struct {
			Name            string               `json:"name"`
			AvailableSeries []store.MetricSeries `json:"available_series"`
			Trends          []struct {
				SampleKind string              `json:"sample_kind"`
				Name       string              `json:"name"`
				Points     []store.MetricPoint `json:"points"`
			} `json:"trends"`
		} `json:"runs"`
	}
	if snapshot.Code != http.StatusOK || json.Unmarshal(snapshot.Body.Bytes(), &parsed) != nil || len(parsed.Runs) != 1 {
		t.Fatalf("snapshot: %d %s", snapshot.Code, snapshot.Body.String())
	}
	run := parsed.Runs[0]
	if len(run.Trends) != 1 || run.Trends[0].SampleKind != "legacy" || len(run.Trends[0].Points) != 3 {
		t.Fatalf("trends: %+v", run)
	}
	point := run.Trends[0].Points[0]
	if point.GlobalStep != 1 || point.Value == nil || *point.Value != 1 || point.CreatedAt.IsZero() {
		t.Fatalf("point: %+v", point)
	}
	empty := newTestServerNoRoots(t)
	if bad := do(t, empty, http.MethodGet, "/api/tb/runs?dir="+root, nil); bad.Code != http.StatusBadRequest {
		t.Fatalf("no roots configured: %d", bad.Code)
	}
}

func newTestServerNoRoots(t *testing.T) *Server {
	t.Helper()
	server, _, _ := newTestServer(t, nil)
	return server
}
