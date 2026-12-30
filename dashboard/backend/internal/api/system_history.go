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
	Index       int                `json:"index"`
	Accelerator string             `json:"accelerator,omitempty"`
	Points      []gpuHistoryPoint  `json:"points"`
	Stats       map[string]gpuStat `json:"stats"`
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
	type deviceKey struct {
		accelerator string
		index       int
	}
	byIndex := make(map[deviceKey]*gpuAccumulator)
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
			accelerator, _ := fields["accelerator"].(string)
			if accelerator == "" {
				accelerator = "cuda"
			}
			key := deviceKey{accelerator: accelerator, index: int(index)}
			acc := byIndex[key]
			if acc == nil {
				acc = &gpuAccumulator{
					sums: make(map[string]float64),
					mins: make(map[string]float64),
					maxs: make(map[string]float64),
				}
				byIndex[key] = acc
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
	indices := make([]deviceKey, 0, len(byIndex))
	for index := range byIndex {
		indices = append(indices, index)
	}
	sort.Slice(indices, func(i, j int) bool {
		if indices[i].accelerator == indices[j].accelerator {
			return indices[i].index < indices[j].index
		}
		return indices[i].accelerator < indices[j].accelerator
	})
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
			Index:       index.index,
			Accelerator: index.accelerator,
			Points:      downsampleGPUPoints(acc.points, float64(from.UnixMilli()), spanMS),
			Stats:       stats,
		})
	}
	return result
}

// hostField 描述一个主机历史字段如何从样本 payload 取值.
type hostField struct {
	name string
	path []string
}

var hostFields = []hostField{
	{"cpu_percent", []string{"cpu_percent"}},
	{"memory_percent", []string{"memory", "percent"}},
	{"disk_percent", []string{"disk", "percent"}},
	{"disk_read", []string{"disk_io", "read_bytes_per_sec"}},
	{"disk_write", []string{"disk_io", "write_bytes_per_sec"}},
	{"net_sent", []string{"network", "bytes_sent_per_sec"}},
	{"net_recv", []string{"network", "bytes_recv_per_sec"}},
}

func hostValue(payload map[string]any, path []string) (float64, bool) {
	var current any = payload
	for _, key := range path {
		object, ok := current.(map[string]any)
		if !ok {
			return 0, false
		}
		current, ok = object[key]
		if !ok {
			return 0, false
		}
	}
	value, ok := current.(float64)
	return value, ok
}

type hostSeries struct {
	Points [][2]float64 `json:"points"`
	Stats  gpuStat      `json:"stats"`
}

func (s *Server) handleHostHistory(writer http.ResponseWriter, request *http.Request) {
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
	spanMS := float64(now.Sub(from).Milliseconds())
	if spanMS <= 0 {
		spanMS = 1
	}
	fields := make(map[string]hostSeries, len(hostFields))
	for _, field := range hostFields {
		raw := make([][2]float64, 0, len(samples))
		for _, sample := range samples {
			if value, ok := hostValue(sample.Payload, field.path); ok {
				raw = append(raw, [2]float64{float64(sample.CreatedAt.UnixMilli()), value})
			}
		}
		if len(raw) == 0 {
			continue
		}
		stat := gpuStat{Min: raw[0][1], Max: raw[0][1]}
		sum := 0.0
		for _, point := range raw {
			sum += point[1]
			if point[1] < stat.Min {
				stat.Min = point[1]
			}
			if point[1] > stat.Max {
				stat.Max = point[1]
			}
		}
		stat.Avg = sum / float64(len(raw))
		fields[field.name] = hostSeries{Points: downsampleSeries(raw, float64(from.UnixMilli()), spanMS), Stats: stat}
	}
	writeJSON(writer, http.StatusOK, map[string]any{
		"window":       window,
		"from":         from.Format(time.RFC3339Nano),
		"to":           now.Format(time.RFC3339Nano),
		"sample_count": len(samples),
		"fields":       fields,
	})
}

// downsampleSeries 把 [t, v] 原始点按时间均分桶取均值, 桶数不超过 gpuHistoryMaxPoints.
func downsampleSeries(points [][2]float64, fromMS, spanMS float64) [][2]float64 {
	if len(points) <= gpuHistoryMaxPoints {
		return points
	}
	type bucket struct {
		sumT, sumV, count float64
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
		buckets[slot].sumT += point[0]
		buckets[slot].sumV += point[1]
		buckets[slot].count++
	}
	result := make([][2]float64, 0, gpuHistoryMaxPoints)
	for _, item := range buckets {
		if item.count == 0 {
			continue
		}
		result = append(result, [2]float64{item.sumT / item.count, item.sumV / item.count})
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
