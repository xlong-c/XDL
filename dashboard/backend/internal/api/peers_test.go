package api

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const peerFixtureMetrics = `{"available_series":[{"sample_kind":"train_step","name":"loss"}],"trends":[{"sample_kind":"train_step","name":"loss","points":[{"global_step":4,"epoch":1,"value":0.5,"created_at":"2026-02-01T01:00:00Z"},{"global_step":5,"epoch":1,"value":0.4,"created_at":"2026-02-01T01:00:01Z"}]}]}`

func TestPeerReadOnlyRoutes(t *testing.T) {
	var outbound atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
		outbound.Add(1)
		if request.Method != http.MethodGet || request.Header.Get("Authorization") != "" || request.Header.Get("Cookie") != "" || request.Header.Get(projectHeader) != "" || request.Header.Get("X-Api-Key") != "" {
			t.Errorf("unexpected forwarded method or client headers: %s %v", request.Method, request.Header)
		}
		switch request.URL.Path {
		case "/api/runs":
			if request.URL.RawQuery != "limit=100" {
				t.Errorf("unexpected list query: %s", request.URL.RawQuery)
			}
			fmt.Fprint(w, `{"runs":[{"id":"same-id","parent_run_id":"old-id","config":{"name":"label","secret":"hidden"},"workflow_id":"not-a-permission","output_dir":"/remote/path","checkpoint_path":"/remote/checkpoint"},{"id":"same-id"},{"id":"bad/id"}]}`)
		case "/api/runs/same-id/metrics":
			query := request.URL.Query()
			if query.Get("view") != "overview" || query.Get("project_id") != "" || query.Get("url") != "" {
				t.Errorf("unexpected metrics query: %s", request.URL.RawQuery)
			}
			if query.Has("series") && (query.Get("series") != "train_step:loss" || query.Get("from_step") != "4" || query.Get("to_step") != "5") {
				t.Errorf("unexpected series parameters: %s", request.URL.RawQuery)
			}
			fmt.Fprint(w, peerFixtureMetrics)
		default:
			t.Errorf("unexpected outbound path: %s", request.URL.Path)
			http.NotFound(w, request)
		}
	}))
	defer upstream.Close()
	registry, err := newPeerRegistry(config.Config{Peers: []config.Peer{{Name: "a", URL: upstream.URL}, {Name: "b", URL: upstream.URL}}})
	if err != nil {
		t.Fatal(err)
	}
	server := &Server{peers: registry}
	check := func(method, path string, status int) string {
		t.Helper()
		request := httptest.NewRequest(method, path, nil)
		request.Header.Set("Authorization", "Basic private")
		request.Header.Set("Cookie", "session=private")
		request.Header.Set("X-Api-Key", "private")
		request.Header.Set(projectHeader, "private")
		response := httptest.NewRecorder()
		server.ServeHTTP(response, request)
		if response.Code != status {
			t.Fatalf("%s %s: status %d: %s", method, path, response.Code, response.Body)
		}
		return response.Body.String()
	}
	body := check(http.MethodGet, "/api/peers/runs?url=https://example.invalid&limit=999&project_id=other", 200)
	var list struct {
		Runs        []peerRun `json:"runs"`
		Unavailable []string  `json:"unavailable"`
	}
	if err := json.Unmarshal([]byte(body), &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Runs) != 2 || list.Runs[0].ID != "peer/a/same-id" || list.Runs[1].ID != "peer/b/same-id" || list.Runs[0].Source != "a" || list.Runs[0].ParentRunID != "peer/a/old-id" || len(list.Unavailable) != 0 {
		t.Fatalf("unexpected peer namespaces: %s", body)
	}
	if strings.Contains(body, "hidden") || strings.Contains(body, "not-a-permission") || strings.Contains(body, "/remote/") {
		t.Fatalf("remote config or paths leaked: %s", body)
	}
	metricsPath := "/api/peers/runs/" + url.PathEscape(list.Runs[0].ID) + "/metrics"
	if body := check(http.MethodGet, metricsPath+"?view=overview&from_step=4&to_step=5&series=train_step%3Aloss&project_id=other&url=thing", 200); !strings.Contains(body, `"value":0.4`) {
		t.Fatalf("missing typed metrics: %s", body)
	}
	var source RecordSource = registry["a"].source("same-id")
	if keys, err := source.Series(t.Context()); err != nil || !reflect.DeepEqual(keys, []string{"train_step:loss"}) {
		t.Fatalf("peer RecordSource series: %v, %v", keys, err)
	}
	if trends, err := source.Trends(t.Context(), []string{"train_step:loss"}, 4, 5, 1); err != nil || len(trends) != 1 || len(trends[0].Points) != 1 || trends[0].Points[0].Step != 5 {
		t.Fatalf("peer RecordSource trends: %v, %v", trends, err)
	}
	before := outbound.Load()
	check(http.MethodPost, metricsPath+"?view=overview", 404)
	check(http.MethodDelete, metricsPath+"?view=overview", 404)
	check(http.MethodGet, "/api/peers/runs/peer/a/same-id/actions/rerun", 404)
	check(http.MethodGet, "/api/peers/runs/peer/other/same-id/metrics?view=overview", 404)
	check(http.MethodGet, "/api/peers/runs/peer/a/%2e%2e/metrics?view=overview", 404)
	check(http.MethodGet, "/api/peers/runs/peer/a/x%2fy/metrics?view=overview", 404)
	check(http.MethodGet, metricsPath+"?view=recent", 400)
	check(http.MethodGet, metricsPath+"?view=overview&series=train_step:"+strings.Repeat("a", peerMetricNameLimit+1), 400)
	if after := outbound.Load(); after != before {
		t.Fatalf("rejected requests reached upstream: before %d, after %d", before, after)
	}
}

func TestPeerFailureIsolationAndLimits(t *testing.T) {
	var targetCalls atomic.Int32
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		targetCalls.Add(1)
		fmt.Fprint(w, `{"runs":[{"id":"redirect-target"}]}`)
	}))
	defer target.Close()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	defer upstream.Close()
	large := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Flush first so the size guard has to enforce its streaming limit.
		w.(http.Flusher).Flush()
		limit := peerListBytes
		if strings.HasSuffix(r.URL.Path, "/metrics") {
			limit = peerMetricsBytes
		}
		_, _ = io.WriteString(w, strings.Repeat(" ", limit+1)+`{"runs":[]}`)
	}))
	defer large.Close()
	ok := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"runs":[{"id":"good"}]}`)
	}))
	defer ok.Close()
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-r.Context().Done()
	}))
	defer slow.Close()
	peers, err := newPeerRegistry(config.Config{Peers: []config.Peer{
		{Name: "healthy", URL: ok.URL}, {Name: "redirect", URL: upstream.URL}, {Name: "large", URL: large.URL}, {Name: "slow", URL: slow.URL},
	}})
	if err != nil {
		t.Fatal(err)
	}
	server := &Server{peers: peers}
	list := do(t, server, http.MethodGet, "/api/peers/runs", nil)
	if list.Code != http.StatusOK || !strings.Contains(list.Body.String(), `"id":"peer/healthy/good"`) || !strings.Contains(list.Body.String(), `"unavailable":["large","redirect","slow"]`) {
		t.Fatalf("healthy peer was not isolated: %d %s", list.Code, list.Body)
	}
	for _, source := range []string{"redirect", "large"} {
		metrics := do(t, server, http.MethodGet, "/api/peers/runs/peer/"+source+"/good/metrics?view=overview", nil)
		if metrics.Code != http.StatusBadGateway {
			t.Errorf("expected isolated metrics failure for %s: %d %s", source, metrics.Code, metrics.Body)
		}
	}
	if targetCalls.Load() != 0 {
		t.Fatal("peer redirect was followed")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 25*time.Millisecond)
	defer cancel()
	if _, err := peers["slow"].list(ctx, "slow"); err == nil || ctx.Err() == nil {
		t.Fatalf("upstream read did not honor caller timeout: %v", err)
	}
}

func TestPeerReadsRealDashboardWithoutMergingLocalRunIDs(t *testing.T) {
	remote, remoteDB, _ := newTestServer(t, nil)
	local, localDB, cfg := newTestServer(t, nil)
	const runID = "same-id"
	fixtureRun(t, remoteDB, runID)
	fixtureRun(t, localDB, runID)
	putMetrics(t, remoteDB, runID, "metrics", 5, 0, map[string]float64{"loss": 42})
	putMetrics(t, localDB, runID, "metrics", 5, 0, map[string]float64{"loss": 7})
	remoteHTTP := httptest.NewServer(remote)
	defer remoteHTTP.Close()
	down := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer down.Close()
	cfg.Peers = []config.Peer{{Name: "lab", URL: remoteHTTP.URL}, {Name: "down", URL: down.URL}}
	server, err := NewServer(cfg, localDB, local.manager, local.catalog, local.workflows, local.checker, local.hub)
	if err != nil {
		t.Fatal(err)
	}
	remoteList := do(t, server, http.MethodGet, "/api/peers/runs", nil)
	if remoteList.Code != 200 || !strings.Contains(remoteList.Body.String(), `"id":"peer/lab/same-id"`) || !strings.Contains(remoteList.Body.String(), `"unavailable":["down"]`) {
		t.Fatalf("remote list: %d %s", remoteList.Code, remoteList.Body)
	}
	localList := do(t, server, http.MethodGet, "/api/runs", nil)
	if localList.Code != 200 || !strings.Contains(localList.Body.String(), `"id":"same-id"`) || strings.Contains(localList.Body.String(), `peer/lab`) {
		t.Fatalf("local list: %d %s", localList.Code, localList.Body)
	}
	query := "view=overview&series=train_step%3Aloss"
	remoteMetrics := do(t, server, http.MethodGet, "/api/peers/runs/peer/lab/same-id/metrics?"+query, nil)
	var got store.MetricSnapshot
	if remoteMetrics.Code != 200 || json.Unmarshal(remoteMetrics.Body.Bytes(), &got) != nil || len(got.Trends) != 1 || len(got.Trends[0].Points) != 1 || got.Trends[0].Points[0].Value == nil || *got.Trends[0].Points[0].Value != 42 {
		t.Fatalf("remote metrics: %d %s", remoteMetrics.Code, remoteMetrics.Body)
	}
	localMetrics := metricSnapshot(t, server, runID, query)
	if len(localMetrics.Trends) != 1 || len(localMetrics.Trends[0].Points) != 1 || localMetrics.Trends[0].Points[0].Value == nil || *localMetrics.Trends[0].Points[0].Value != 7 {
		t.Fatalf("wrong local metric snapshot: %+v", localMetrics)
	}
}
