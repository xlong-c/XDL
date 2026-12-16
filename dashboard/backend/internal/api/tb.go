package api

import (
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

// tbResolve 校验 dir 落在 config tb_roots 白名单内, 返回清理后的绝对路径.
func (s *Server) tbResolve(dir string) (string, bool) {
	if dir == "" || len(s.cfg.TBRoots) == 0 {
		return "", false
	}
	clean, err := filepath.Abs(filepath.Clean(dir))
	if err != nil {
		return "", false
	}
	for _, root := range s.cfg.TBRoots {
		rootClean, err := filepath.Abs(filepath.Clean(root))
		if err != nil {
			continue
		}
		if clean == rootClean || strings.HasPrefix(clean+string(filepath.Separator), rootClean+string(filepath.Separator)) {
			return clean, true
		}
	}
	return "", false
}

func (s *Server) tbRead(dir string) ([]tbreader.Run, error) {
	mod := time.Time{}
	entries, err := os.ReadDir(dir)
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
	runs, err := tbreader.ReadDir(dir, 800)
	if err != nil {
		return nil, err
	}
	tbCache.Lock()
	tbCache.entries[dir] = tbCacheEntry{mod: mod, runs: runs}
	tbCache.Unlock()
	return runs, nil
}

func (s *Server) handleTBRuns(writer http.ResponseWriter, request *http.Request) {
	dir, ok := s.tbResolve(request.URL.Query().Get("dir"))
	if !ok {
		writeError(writer, http.StatusBadRequest, "invalid_tb_dir", "dir must be inside a configured tb_roots entry")
		return
	}
	runs, err := s.tbRead(dir)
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
	dir, ok := s.tbResolve(request.URL.Query().Get("dir"))
	if !ok {
		writeError(writer, http.StatusBadRequest, "invalid_tb_dir", "dir must be inside a configured tb_roots entry")
		return
	}
	runs, err := s.tbRead(dir)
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
