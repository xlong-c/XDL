package api

import (
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strconv"
)

const (
	logHistoryPageSize = 512
	rawLogBatchSize    = 64
)

func (s *Server) handleRunLogHistory(writer http.ResponseWriter, request *http.Request, runID string) {
	var before int64
	if query := request.URL.Query(); query.Has("before") {
		var err error
		before, err = strconv.ParseInt(query.Get("before"), 10, 64)
		if err != nil || before <= 0 {
			writeError(writer, http.StatusBadRequest, "invalid_log_cursor", "before must be a positive event ID")
			return
		}
	}
	events, more, err := s.database.RunLogHistory(request.Context(), runID, before, logHistoryPageSize)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "logs_failed", "could not read worker logs")
		return
	}
	var next int64
	if more {
		next = events[len(events)-1].ID
	}
	response := make([]eventResponse, 0, len(events))
	for _, event := range events {
		response = append(response, toEventResponse(event))
	}
	writer.Header().Set("Cache-Control", "no-store")
	writeJSON(writer, http.StatusOK, struct {
		Events []eventResponse `json:"events"`
		Before int64           `json:"next_before,omitempty"`
	}{response, next})
}

func (s *Server) handleRawRunLogs(writer http.ResponseWriter, request *http.Request, runID string) {
	ctx := request.Context()
	through, err := s.database.RunLogWatermark(ctx, runID)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "logs_failed", "could not read worker logs")
		return
	}
	httpResponse := http.NewResponseController(writer)
	var after int64
	started := false
	for {
		events, more, err := s.database.RunLogsThrough(ctx, runID, after, through, rawLogBatchSize)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			if started {
				// Do not report a partial download as complete.
				panic(http.ErrAbortHandler)
			}
			writeError(writer, http.StatusInternalServerError, "logs_failed", "could not read worker logs")
			return
		}
		if !started {
			filename := fmt.Sprintf("worker-%s.log", runID)
			writer.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": filename}))
			writer.Header().Set("Content-Type", "text/plain; charset=utf-8")
			writer.Header().Set("Cache-Control", "no-store")
			writer.WriteHeader(http.StatusOK)
			started = true
		}
		for _, event := range events {
			after = event.ID
			if message, ok := event.Payload["message"].(string); ok {
				if _, err := io.WriteString(writer, message+"\n"); err != nil {
					return
				}
			}
		}
		if !more {
			return
		}
		if err := httpResponse.Flush(); err != nil && !errors.Is(err, http.ErrNotSupported) {
			return
		}
	}
}
