package api

import (
	"net/http"
	"sort"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

// gpuHistoryWindows 是 GPU 中长期历史允许的窗口, 与前端 segmented 控件一一对应.
var gpuHistoryWindows = map[string]time.Duration{
	"60s": time.Minute,
	"5m":  5 * time.Minute,
	"30m": 30 * time.Minute,
	"6h":  6 * time.Hour,
}

// gpuHistoryMaxPoints 是每卡降采样后的上限, 足够 sparkline 平滑且响应体小.
const gpuHistoryMaxPoints = 240

// gpuHistoryPoint 顺序: unix_ms, utilization, memory_used_mib, temperature_c, power_w.
type gpuHistoryPoint [5]float64

type gpuStat struct {
	Min float64 `json:"min"`
	Avg float64 `json:"avg"`
	Max float64 `json:"max"`
}

type gpuHistorySeries struct {
	Index  int                `json:"index"`
	Points []gpuHistoryPoint  `json:"points"`
	Stats  map[string]gpuStat `json:"stats"`
}

type gpuAccumulator struct {
	points []gpuHistoryPoint
	sums   map[string]float64
	mins   map[string]float64
	maxs   map[string]float64
	count  float64
}

var gpuStatFields = []string{"utilization", "memory_used_mib", "temperature_c", "power_w"}

func (s *Server) handleGPUHistory(writer http.ResponseWriter, request *http.Request) {
	window := request.URL.Query().Get("window")
	if window == "" {
		window = "5m"
	}
	span, ok := gpuHistoryWindows[window]
	if !ok {
		writeError(writer, http.StatusBadRequest, "invalid_window", "window must be one of 60s, 5m, 30m, 6h")
		return
	}
	now := time.Now().UTC()
	from := now.Add(-span)
	samples, err := s.database.ListSystemSamples(request.Context(), from, 20000)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "system_history_failed", err.Error())
		return
	}
	series := aggregateGPUHistory(samples, from, now)
	writeJSON(writer, http.StatusOK, map[string]any{
		"window":       window,
		"from":         from.Format(time.RFC3339Nano),
		"to":           now.Format(time.RFC3339Nano),
		"sample_count": len(samples),
		"gpus":         series,
	})
}

// aggregateGPUHistory 按卡聚合原始样本: 统计量用全量原始值, sparkline 用时间桶降采样.
func aggregateGPUHistory(samples []store.SystemSample, from, to time.Time) []gpuHistorySeries {
	byIndex := make(map[int]*gpuAccumulator)
	spanMS := float64(to.Sub(from).Milliseconds())
	if spanMS <= 0 {
		spanMS = 1
	}
	for _, sample := range samples {
		gpus, _ := sample.Payload["gpus"].([]any)
		at := float64(sample.CreatedAt.UnixMilli())
		for _, item := range gpus {
			fields, _ := item.(map[string]any)
			if fields == nil {
				continue
			}
			index, ok := fields["index"].(float64)
			if !ok {
				continue
			}
			acc := byIndex[int(index)]
			if acc == nil {
				acc = &gpuAccumulator{
					sums: make(map[string]float64),
					mins: make(map[string]float64),
					maxs: make(map[string]float64),
				}
				byIndex[int(index)] = acc
			}
			point := gpuHistoryPoint{at}
			for slot, field := range gpuStatFields {
				value, ok := fields[field].(float64)
				if !ok {
					continue
				}
				point[slot+1] = value
				acc.sums[field] += value
				if acc.count == 0 || value < acc.mins[field] {
					acc.mins[field] = value
				}
				if acc.count == 0 || value > acc.maxs[field] {
					acc.maxs[field] = value
				}
			}
			acc.count++
			acc.points = append(acc.points, point)
		}
	}
	indices := make([]int, 0, len(byIndex))
	for index := range byIndex {
		indices = append(indices, index)
	}
	sort.Ints(indices)
	result := make([]gpuHistorySeries, 0, len(indices))
	for _, index := range indices {
		acc := byIndex[index]
		stats := make(map[string]gpuStat, len(gpuStatFields))
		for _, field := range gpuStatFields {
			if acc.count == 0 {
				continue
			}
			stats[field] = gpuStat{Min: acc.mins[field], Avg: acc.sums[field] / acc.count, Max: acc.maxs[field]}
		}
		result = append(result, gpuHistorySeries{
			Index:  index,
			Points: downsampleGPUPoints(acc.points, float64(from.UnixMilli()), spanMS),
			Stats:  stats,
		})
	}
	return result
}

// downsampleGPUPoints 把原始点按时间均分桶取均值, 桶数不超过 gpuHistoryMaxPoints.
func downsampleGPUPoints(points []gpuHistoryPoint, fromMS, spanMS float64) []gpuHistoryPoint {
	if len(points) <= gpuHistoryMaxPoints {
		return points
	}
	type bucket struct {
		sum   gpuHistoryPoint
		count float64
	}
	buckets := make([]bucket, gpuHistoryMaxPoints)
	for _, point := range points {
		slot := int((point[0] - fromMS) / spanMS * gpuHistoryMaxPoints)
		if slot < 0 {
			slot = 0
		}
		if slot >= gpuHistoryMaxPoints {
			slot = gpuHistoryMaxPoints - 1
		}
		for slotIndex := range point {
			buckets[slot].sum[slotIndex] += point[slotIndex]
		}
		buckets[slot].count++
	}
	result := make([]gpuHistoryPoint, 0, gpuHistoryMaxPoints)
	for _, item := range buckets {
		if item.count == 0 {
			continue
		}
		var point gpuHistoryPoint
		for slotIndex := range point {
			point[slotIndex] = item.sum[slotIndex] / item.count
		}
		result = append(result, point)
	}
	return result
}