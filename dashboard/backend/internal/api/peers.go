package api

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const (
	peerTimeout         = 2 * time.Second
	peerListBytes       = 1 << 20
	peerMetricsBytes    = 4 << 20
	peerRunLimit        = 100
	peerMetricNameLimit = 256
)

// The peer's ID must be a single safe path segment, not a URL or nested path.
var peerRunID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

type peerRegistry map[string]peerHTTP

type peerHTTP struct {
	origin url.URL
	client *http.Client
}

type peerRun struct {
	runResponse
	Source string `json:"source"`
}

func newPeerRegistry(cfg config.Config) (peerRegistry, error) {
	origins, err := cfg.PeerEndpoints()
	if err != nil || len(origins) == 0 {
		return nil, err
	}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	transport.MaxConnsPerHost = 4
	transport.MaxResponseHeaderBytes = 64 << 10
	client := &http.Client{
		Transport:     transport,
		Timeout:       peerTimeout,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	peers := make(peerRegistry, len(origins))
	for name, origin := range origins {
		peers[name] = peerHTTP{origin: origin, client: client}
	}
	return peers, nil
}

func (p peerHTTP) read(ctx context.Context, path string, params url.Values, maxBytes int64, result any) error {
	endpoint := p.origin
	endpoint.Path, endpoint.RawQuery = path, params.Encode()
	// Construct a fresh GET; never reuse inbound URL, credentials, cookies, or other headers.
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint.String(), nil)
	if err != nil {
		return err
	}
	request.Header.Set("Accept", "application/json")
	response, err := p.client.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK || response.ContentLength > maxBytes {
		return errors.New("peer response status or size rejected")
	}
	data, err := io.ReadAll(io.LimitReader(response.Body, maxBytes+1))
	if err != nil {
		return err
	}
	if int64(len(data)) > maxBytes {
		return errors.New("peer response too large")
	}
	return json.Unmarshal(data, result)
}

func (p peerHTTP) list(ctx context.Context, name string) ([]peerRun, error) {
	var response struct {
		Runs []runResponse `json:"runs"`
	}
	params := url.Values{"limit": {strconv.Itoa(peerRunLimit)}}
	if err := p.read(ctx, "/api/runs", params, peerListBytes, &response); err != nil {
		return nil, err
	}
	if response.Runs == nil || len(response.Runs) > peerRunLimit {
		return nil, errors.New("invalid peer run list")
	}
	runs := make([]peerRun, 0, len(response.Runs))
	seen := make(map[string]bool, len(response.Runs))
	for _, run := range response.Runs {
		if !peerRunID.MatchString(run.ID) || seen[run.ID] {
			continue
		}
		seen[run.ID] = true
		var parent string
		if peerRunID.MatchString(run.ParentRunID) {
			parent = "peer/" + name + "/" + run.ParentRunID
		}
		// Publish display fields only, not remote execution config, local paths, or permissions.
		labels := make(map[string]any)
		for _, key := range []string{"name", "workflow_name", "rerun_from_run_id"} {
			if value, ok := run.Config[key].(string); ok && value != "" {
				if key == "rerun_from_run_id" {
					if !peerRunID.MatchString(value) {
						continue
					}
					value = "peer/" + name + "/" + value
				}
				labels[key] = value
			}
		}
		runs = append(runs, peerRun{Source: name, runResponse: runResponse{
			ID: "peer/" + name + "/" + run.ID, ParentRunID: parent,
			TemplateID: run.TemplateID, Status: run.Status, Devices: run.Devices,
			SubmittedAt: run.SubmittedAt, UpdatedAt: run.UpdatedAt, StartedAt: run.StartedAt, FinishedAt: run.FinishedAt,
			LastStep: run.LastStep, LastEpoch: run.LastEpoch, TotalTrainSteps: run.TotalTrainSteps,
			ErrorMessage: run.ErrorMessage, Config: labels,
		}})
	}
	return runs, nil
}

func (p peerRegistry) handleList(w http.ResponseWriter, request *http.Request) {
	type result struct {
		name string
		runs []peerRun
		err  error
	}
	results := make(chan result, len(p))
	for name, peer := range p {
		go func() {
			runs, err := peer.list(request.Context(), name)
			results <- result{name: name, runs: runs, err: err}
		}()
	}
	ordered := make([]result, 0, len(p))
	for range p {
		ordered = append(ordered, <-results)
	}
	slices.SortFunc(ordered, func(a, b result) int { return strings.Compare(a.name, b.name) })
	runs, unavailable := []peerRun{}, []string{}
	for _, item := range ordered {
		if item.err != nil {
			unavailable = append(unavailable, item.name)
		} else {
			runs = append(runs, item.runs...)
		}
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, map[string]any{"runs": runs, "unavailable": unavailable})
}

// source implements the RecordSource contract using the same overview adapter as SQLite.
func (p peerHTTP) source(runID string) overviewRecordSource {
	return overviewRecordSource{snapshot: func(ctx context.Context, query store.MetricQuery) (store.MetricSnapshot, error) {
		var snapshot store.MetricSnapshot
		if !peerRunID.MatchString(runID) || !query.Overview || len(query.Series) > store.OverviewSeriesLimit {
			return snapshot, errors.New("invalid peer metric selection")
		}
		params := url.Values{"view": {"overview"}}
		if query.FromStep != nil {
			params.Set("from_step", strconv.Itoa(*query.FromStep))
		}
		if query.ToStep != nil {
			params.Set("to_step", strconv.Itoa(*query.ToStep))
		}
		for _, series := range query.Series {
			if len(series.Name) > peerMetricNameLimit {
				return snapshot, errors.New("peer metric name too long")
			}
			params.Add("series", series.Kind+":"+series.Name)
		}
		if err := p.read(ctx, "/api/runs/"+runID+"/metrics", params, peerMetricsBytes, &snapshot); err != nil {
			return snapshot, err
		}
		if snapshot.Series == nil || snapshot.Trends == nil || len(snapshot.Trends) > store.OverviewSeriesLimit {
			return snapshot, errors.New("invalid peer metric snapshot")
		}
		for _, trend := range snapshot.Trends {
			if len(trend.Points) > store.OverviewPointLimit || trend.Points == nil {
				return snapshot, errors.New("invalid peer metric trend")
			}
		}
		return snapshot, nil
	}}
}

func (p peerRegistry) handleMetrics(w http.ResponseWriter, request *http.Request, path string) {
	parts := strings.Split(path, "/")
	if len(parts) != 4 || parts[0] != "peer" || parts[3] != "metrics" || !peerRunID.MatchString(parts[2]) {
		writeError(w, http.StatusNotFound, "not_found", "peer metric endpoint not found")
		return
	}
	peer, ok := p[parts[1]]
	if !ok {
		writeError(w, http.StatusNotFound, "peer_not_found", "peer not found")
		return
	}
	if request.URL.Query().Get("view") != "overview" {
		writeError(w, http.StatusBadRequest, "invalid_view", "peer metrics require view=overview")
		return
	}
	query, ok := parseMetricSnapshotQuery(w, request)
	if !ok {
		return
	}
	for _, series := range query.Series {
		if len(series.Name) > peerMetricNameLimit {
			writeError(w, http.StatusBadRequest, "invalid_series", "peer metric name too long")
			return
		}
	}
	snapshot, err := peer.source(parts[2]).snapshot(request.Context(), query)
	if err != nil {
		writeError(w, http.StatusBadGateway, "peer_unavailable", "peer metrics unavailable")
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, snapshot)
}
