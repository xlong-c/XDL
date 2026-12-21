package api

import (
	"fmt"
	"net/http"
	"strconv"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const alertPageSize = 50

func (s *Server) handleAlerts(writer http.ResponseWriter, request *http.Request, stream bool) {
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	query := request.URL.Query()
	raw := query.Get("before")
	if stream {
		raw = request.Header.Get("Last-Event-ID")
		if raw == "" {
			raw = query.Get("after")
		}
	}
	var cursor int64
	if raw != "" {
		cursor, err = strconv.ParseInt(raw, 10, 64)
		if err != nil || cursor < 0 {
			writeError(writer, http.StatusBadRequest, "invalid_cursor", "alert cursor must be a non-negative integer")
			return
		}
	}
	if stream {
		s.streamAlerts(writer, request, scope, cursor)
		return
	}
	items, err := s.database.ListAlerts(request.Context(), scope.ProjectID, scope.ExperimentID, cursor, false, alertPageSize+1)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "alerts_failed", err.Error())
		return
	}
	var nextBefore int64
	if len(items) > alertPageSize {
		items = items[:alertPageSize]
		nextBefore = items[len(items)-1].ID
	}
	response := make([]eventResponse, 0, len(items))
	for _, item := range items {
		response = append(response, alertResponse(item))
	}
	writer.Header().Set("Cache-Control", "no-store")
	writeJSON(writer, http.StatusOK, map[string]any{"alerts": response, "next_before": nextBefore})
}

func alertResponse(event store.Event) eventResponse {
	return eventResponse{ID: event.ID, RunID: event.RunID, Type: event.Type, CreatedAt: event.CreatedAt.Format(time.RFC3339Nano), Payload: event.Payload, Reliable: event.Reliable}
}

func (s *Server) streamAlerts(writer http.ResponseWriter, request *http.Request, scope requestScope, cursor int64) {
	flusher, ok := writer.(http.Flusher)
	if !ok {
		writeError(writer, http.StatusInternalServerError, "sse_unavailable", "streaming is unavailable")
		return
	}
	writer.Header().Set("Content-Type", "text/event-stream")
	writer.Header().Set("Cache-Control", "no-cache")
	writer.Header().Set("X-Accel-Buffering", "no")
	if _, err := fmt.Fprint(writer, "retry: 750\n\n"); err != nil {
		return
	}
	flusher.Flush()
	ctx := request.Context()
	// Supervisors commit in separate processes; replay from SQLite in ID order.
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		items, err := s.database.ListAlerts(ctx, scope.ProjectID, scope.ExperimentID, cursor, true, alertPageSize)
		if err != nil {
			return
		}
		for _, item := range items {
			if err := writeSSE(writer, flusher, item); err != nil {
				return
			}
			cursor = item.ID
		}
		if len(items) == alertPageSize {
			continue
		}
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if _, err := fmt.Fprint(writer, ": keepalive\n\n"); err != nil {
				return
			}
			flusher.Flush()
		}
	}
}
