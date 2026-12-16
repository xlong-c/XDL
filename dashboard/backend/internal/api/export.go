package api

import (
	"net/http"

	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/tbreader"
)

// handleRunExportTfevents 把 run 的标量记录导出为 tfevents (TFRecord 帧).
// 面板只读记录, 导出是记录 -> 外部工具 (TensorBoard 等) 的单向桥, 不反向写入.
func (s *Server) handleRunExportTfevents(writer http.ResponseWriter, request *http.Request, runID string) {
	if _, err := s.manager.Get(request.Context(), runID); err != nil {
		writeError(writer, http.StatusNotFound, "run_not_found", err.Error())
		return
	}
	writer.Header().Set("Content-Type", "application/octet-stream")
	writer.Header().Set("Content-Disposition", `attachment; filename="`+runID+`.tfevents"`)
	flusher, _ := writer.(http.Flusher)
	written := 0
	err := s.database.StreamMetricSamples(request.Context(), runID, func(sample store.MetricSample) error {
		wall := float64(sample.CreatedAt.UnixNano()) / 1e9
		for name, value := range sample.Metrics {
			if err := tbreader.WriteEvent(writer, wall, int64(sample.GlobalStep), name, value); err != nil {
				return err
			}
			written++
		}
		if written%4096 == 0 && flusher != nil {
			flusher.Flush()
		}
		return nil
	})
	if err != nil {
		// 头已发出, 只能断流; 客户端按帧 CRC 校验可发现截断.
		if flusher != nil {
			flusher.Flush()
		}
		return
	}
	if flusher != nil {
		flusher.Flush()
	}
}
