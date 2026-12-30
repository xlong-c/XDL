package api

import (
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type runHistoryCursor struct {
	SubmittedAt string `json:"submitted_at"`
	ID          string `json:"id"`
}

func (s *Server) handleRunHistory(writer http.ResponseWriter, request *http.Request) {
	query := request.URL.Query()
	limit := 50
	if raw := query.Get("limit"); raw != "" {
		value, err := strconv.Atoi(raw)
		if err != nil || value < 1 || value > 100 {
			writeError(writer, http.StatusBadRequest, "invalid_limit", "limit must be between 1 and 100")
			return
		}
		limit = value
	}
	filter := store.RunHistoryFilter{
		Query: strings.TrimSpace(query.Get("q")), Status: query.Get("status"), Template: query.Get("template_id"),
		BeforeTime: query.Get("before_time"), BeforeID: query.Get("before_id"),
	}
	if filter.BeforeTime != "" || filter.BeforeID != "" {
		parsed, err := time.Parse(time.RFC3339Nano, filter.BeforeTime)
		if err != nil || filter.BeforeID == "" || parsed.UTC().Format(time.RFC3339Nano) != filter.BeforeTime {
			writeError(writer, http.StatusBadRequest, "invalid_cursor", "cursor requires a UTC submission time and run ID")
			return
		}
	}
	scope, err := s.requestScope(request)
	if err != nil {
		writeScopeError(writer, err)
		return
	}
	runs, more, err := s.database.RunHistoryPage(request.Context(), scope.ProjectID, scope.ExperimentID, filter, limit)
	if err != nil {
		writeError(writer, http.StatusInternalServerError, "list_failed", err.Error())
		return
	}
	items := make([]runResponse, 0, len(runs))
	for _, run := range runs {
		items = append(items, toRunResponse(run))
	}
	var next *runHistoryCursor
	if more {
		last := runs[len(runs)-1]
		next = &runHistoryCursor{SubmittedAt: last.SubmittedAt.UTC().Format(time.RFC3339Nano), ID: last.ID}
	}
	writeJSON(writer, http.StatusOK, map[string]any{"runs": items, "next": next})
}
