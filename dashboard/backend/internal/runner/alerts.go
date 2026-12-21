package runner

import (
	"context"

	"github.com/xlong-c/xdl-dashboard/internal/alerts"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

func (r *Runner) recordWithAlerts(event store.Event) (int64, []store.Event, error) {
	ctx := context.Background()
	candidate, ok := alerts.Candidate(r.cfg.Alerts, event)
	if !ok {
		id, err := r.store.RecordEvent(ctx, event)
		return id, nil, err
	}
	ids, committed, err := r.store.RecordEventBatchWithAlerts(ctx, []store.Event{event}, nil, []store.Event{candidate})
	if err != nil {
		return 0, nil, err
	}
	return ids[0], committed, nil
}
