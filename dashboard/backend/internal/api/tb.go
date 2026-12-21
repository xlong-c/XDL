package api

import (
	"errors"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/tbreader"
)

// tbCacheEntry 缓存一个 logdir 的解析结果, 以最新 event 文件 mtime 失效.
type tbCacheEntry struct {
	mod  time.Time
	runs []tbreader.Run
}

var tbCache = struct {
	sync.Mutex
	entries map[string]tbCacheEntry
}{entries: make(map[string]tbCacheEntry)}

var errInvalidTBDir = errors.New("dir must be inside a configured tb_roots entry")

// tbOpenDir pins the requested logdir below a configured root. A lexical check
// alone would allow symlinks inside tb_roots to escape the whitelist.
func (s *Server) tbOpenDir(dir string) (string, *os.Root, error) {
	if dir == "" {
		return "", nil, errInvalidTBDir
	}
	clean, err := filepath.Abs(filepath.Clean(dir))
	if err != nil {
		return "", nil, errInvalidTBDir
	}
	var missing bool
	for _, root := range s.cfg.TBRoots {
		rootClean, err := filepath.Abs(filepath.Clean(root))
		if err != nil {
			continue
		}
		rel, err := filepath.Rel(rootClean, clean)
		if err != nil || !filepath.IsLocal(rel) {
			continue
		}
		base, err := os.OpenRoot(rootClean)
		if err != nil {
			missing = missing || errors.Is(err, fs.ErrNotExist)
			continue
		}
		dir, err := base.OpenRoot(rel)
		base.Close()
		if err == nil {
			return clean, dir, nil
		}
		missing = missing || errors.Is(err, fs.ErrNotExist)
	}
	if missing {
		return "", nil, fs.ErrNotExist
	}
	return "", nil, errInvalidTBDir
}

func (s *Server) tbRead(dir string) ([]tbreader.Run, error) {
	dir, root, err := s.tbOpenDir(dir)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	return s.tbReadRoot(dir, root)
}

func (s *Server) tbReadRoot(dir string, root *os.Root) ([]tbreader.Run, error) {
	mod := time.Time{}
	entries, err := fs.ReadDir(root.FS(), ".")
	if err != nil {
		return nil, err
	}
	for _, entry := range entries {
		info, err := entry.Info()
		if err == nil && info.ModTime().After(mod) {
			mod = info.ModTime()
		}
	}
	tbCache.Lock()
	cached, ok := tbCache.entries[dir]
	tbCache.Unlock()
	if ok && cached.mod.Equal(mod) {
		return cached.runs, nil
	}
	runs, err := tbreader.ReadRoot(root, filepath.Base(dir), 800)
	if err != nil {
		return nil, err
	}
	tbCache.Lock()
	tbCache.entries[dir] = tbCacheEntry{mod: mod, runs: runs}
	tbCache.Unlock()
	return runs, nil
}

func (s *Server) handleTBRuns(writer http.ResponseWriter, request *http.Request) {
	dir, root, ok := s.tbRequestDir(writer, request.URL.Query().Get("dir"))
	if !ok {
		return
	}
	defer root.Close()
	runs, err := s.tbReadRoot(dir, root)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "tb_read_failed", err.Error())
		return
	}
	type runInfo struct {
		Name     string   `json:"name"`
		Tags     []string `json:"tags"`
		RawCount int      `json:"raw_count"`
		Files    int      `json:"files"`
	}
	infos := make([]runInfo, 0, len(runs))
	for _, run := range runs {
		tags := make([]string, 0, len(run.Series))
		for _, series := range run.Series {
			tags = append(tags, series.Name)
		}
		infos = append(infos, runInfo{Name: run.Name, Tags: tags, RawCount: run.RawCount, Files: run.Files})
	}
	writeJSON(writer, http.StatusOK, map[string]any{"dir": dir, "runs": infos})
}

func (s *Server) handleTBSnapshot(writer http.ResponseWriter, request *http.Request) {
	dir, root, ok := s.tbRequestDir(writer, request.URL.Query().Get("dir"))
	if !ok {
		return
	}
	defer root.Close()
	runs, err := s.tbReadRoot(dir, root)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "tb_read_failed", err.Error())
		return
	}
	wantRuns := splitCSV(request.URL.Query().Get("runs"))
	wantTags := splitCSV(request.URL.Query().Get("tags"))
	type trendOut struct {
		SampleKind string              `json:"sample_kind"`
		Name       string              `json:"name"`
		Points     []store.MetricPoint `json:"points"`
	}
	type runOut struct {
		Name            string               `json:"name"`
		AvailableSeries []store.MetricSeries `json:"available_series"`
		Trends          []trendOut           `json:"trends"`
	}
	out := make([]runOut, 0, len(runs))
	for _, run := range runs {
		if len(wantRuns) > 0 && !contains(wantRuns, run.Name) {
			continue
		}
		item := runOut{Name: run.Name, AvailableSeries: []store.MetricSeries{}, Trends: []trendOut{}}
		for _, series := range run.Series {
			item.AvailableSeries = append(item.AvailableSeries, store.MetricSeries{Kind: store.LegacySample, Name: series.Name})
			if len(wantTags) > 0 && !contains(wantTags, series.Name) {
				continue
			}
			points := make([]store.MetricPoint, 0, len(series.Points))
			for _, point := range series.Points {
				value := point.Value
				points = append(points, store.MetricPoint{
					GlobalStep: int(point.Step),
					Value:      &value,
					CreatedAt:  time.UnixMilli(int64(point.WallTime * 1000)).UTC(),
				})
			}
			item.Trends = append(item.Trends, trendOut{SampleKind: string(store.LegacySample), Name: series.Name, Points: points})
		}
		out = append(out, item)
	}
	writeJSON(writer, http.StatusOK, map[string]any{"dir": dir, "runs": out})
}

func (s *Server) tbRequestDir(writer http.ResponseWriter, value string) (string, *os.Root, bool) {
	dir, root, err := s.tbOpenDir(value)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			writeError(writer, http.StatusNotFound, "tb_dir_not_found", "TensorBoard logdir not found")
		} else {
			writeError(writer, http.StatusBadRequest, "invalid_tb_dir", errInvalidTBDir.Error())
		}
		return "", nil, false
	}
	return dir, root, true
}

func splitCSV(value string) []string {
	if value == "" {
		return nil
	}
	parts := strings.Split(value, ",")
	out := make([]string, 0, len(parts))
	for _, part := range parts {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

func contains(list []string, value string) bool {
	for _, item := range list {
		if item == value {
			return true
		}
	}
	return false
}
