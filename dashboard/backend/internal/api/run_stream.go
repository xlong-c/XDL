package api

import (
	"fmt"
	"net/http"
	"strconv"
	"time"
)

const runReplayLimit = 1000

func (s *Server) handleSnapshotStream(writer http.ResponseWriter, request *http.Request, flusher http.Flusher, runID string) {
	raw := request.Header.Get("Last-Event-ID")
	if raw == "" {
		raw = request.URL.Query().Get("after")
	}
	if raw == "" {
		raw = "0"
	}
	after, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || after < 0 {
		writeError(writer, http.StatusBadRequest, "invalid_cursor", "event cursor must be a non-negative integer")
		return
	}
	ctx := request.Context()
	writer.Header().Set("Content-Type", "text/event-stream")
	writer.Header().Set("Cache-Control", "no-cache")
	writer.Header().Set("X-Accel-Buffering", "no")
	if _, err := fmt.Fprint(writer, "retry: 750\n\n"); err != nil {
		return
	}
	flusher.Flush()

	// The hub is a wake-up signal. SQLite orders committed events even when
	// stdout and stderr publish in a different order or a subscriber falls behind.
	subscription := s.hub.Subscribe(after, s.cfg.EventBuffer)
	defer subscription.Close()
	heartbeat := time.NewTicker(time.Second)
	defer heartbeat.Stop()
	for {
		history, err := s.database.ListEvents(ctx, runID, after, runReplayLimit+1)
		if err != nil {
			return
		}
		// 超出补读上限时交还游标, 由客户端用快照重同步; 不在此处静默丢弃事件.
		if len(history) > runReplayLimit {
			_, _ = fmt.Fprint(writer, "event: resync_required\ndata: {}\n\n")
			flusher.Flush()
			return
		}
		for _, event := range history {
			if err := writeSSE(writer, flusher, event); err != nil {
				return
			}
			after = event.ID
		}
		select {
		case <-ctx.Done():
			return
		case event, ok := <-subscription.C:
			if !ok {
				return
			}
			// Collapse queued notifications after a durable read. The periodic
			// read also catches events dropped by the hub's bounded channel.
			if event.RunID != runID || event.ID <= after {
				select {
				case <-ctx.Done():
					return
				case <-heartbeat.C:
				case _, ok := <-subscription.C:
					if !ok {
						return
					}
				}
			}
		case <-heartbeat.C:
			if _, err := fmt.Fprint(writer, ": keepalive\n\n"); err != nil {
				return
			}
			flusher.Flush()
		}
	}
}
