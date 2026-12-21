package api

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

type summaryMetric struct {
	Latest    float64 `json:"latest"`
	Best      float64 `json:"best"`
	Direction string  `json:"direction"`
}

type parameterChange struct {
	Key      string          `json:"key"`
	Previous json.RawMessage `json:"previous,omitempty"`
	Current  json.RawMessage `json:"current,omitempty"`
}

type summaryRun struct {
	RunID               string                   `json:"run_id"`
	SubmittedAt         string                   `json:"submitted_at"`
	Revision            *int                     `json:"revision"`
	Metrics             map[string]summaryMetric `json:"metrics"`
	PreviousRunID       string                   `json:"previous_run_id,omitempty"`
	ParametersAvailable bool                     `json:"parameters_available"`
	ParameterDiff       []parameterChange        `json:"parameter_diff"`
}

type summaryManifest struct {
	Revision   *int                       `json:"experiment_revision"`
	Parameters map[string]json.RawMessage `json:"resolved_parameters"`
}

func (s *Server) handleExperimentSummary(w http.ResponseWriter, r *http.Request, project store.Project, experiment store.Experiment) {
	runs, err := s.database.ExperimentRuns(r.Context(), project.ID, experiment.ID)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "list_failed", err.Error())
		return
	}
	result := make([]summaryRun, 0, len(runs))
	var previous summaryManifest
	for i := len(runs) - 1; i >= 0; i-- {
		run := runs[i]
		manifest := readSummaryManifest(project, run)
		entry := summaryRun{RunID: run.ID, SubmittedAt: run.SubmittedAt.Format(time.RFC3339Nano), Revision: manifest.Revision, Metrics: map[string]summaryMetric{}, ParametersAvailable: manifest.Parameters != nil}
		if err := s.database.StreamMetricSamples(r.Context(), run.ID, func(sample store.MetricSample) error {
			for key, value := range sample.Metrics {
				metric, ok := entry.Metrics[key]
				if !ok {
					metric = summaryMetric{Best: value, Direction: "max"}
					if strings.Contains(strings.ToLower(key), "loss") {
						metric.Direction = "min"
					}
				}
				metric.Latest = value
				if metric.Direction == "min" && value < metric.Best || metric.Direction == "max" && value > metric.Best {
					metric.Best = value
				}
				entry.Metrics[key] = metric
			}
			return nil
		}); err != nil {
			writeError(w, http.StatusInternalServerError, "metrics_failed", err.Error())
			return
		}
		if i < len(runs)-1 {
			entry.PreviousRunID = runs[i+1].ID
			entry.ParameterDiff = diffParameters(previous.Parameters, manifest.Parameters)
		}
		previous = manifest
		result = append(result, entry)
	}
	writeJSON(w, http.StatusOK, map[string]any{"experiment_id": experiment.ID, "runs": result})
}

func readSummaryManifest(project store.Project, run store.Run) summaryManifest {
	var manifest summaryManifest
	root, err := filepath.EvalSymlinks(project.OutputRoot)
	if err != nil || run.ManifestPath == "" {
		return manifest
	}
	path, err := filepath.EvalSymlinks(run.ManifestPath)
	if err != nil {
		return manifest
	}
	rel, err := filepath.Rel(root, path)
	if err != nil || !filepath.IsLocal(rel) {
		return manifest
	}
	data, err := os.ReadFile(path)
	if err != nil || json.Unmarshal(data, &manifest) != nil {
		return summaryManifest{}
	}
	return manifest
}

// No comparison is possible if either parameter object is unavailable.
func diffParameters(previous, current map[string]json.RawMessage) []parameterChange {
	if previous == nil || current == nil {
		return nil
	}
	changes := make([]parameterChange, 0)
	keys := map[string]bool{}
	for key := range previous {
		keys[key] = true
	}
	for key := range current {
		keys[key] = true
	}
	for key := range keys {
		before, after := previous[key], current[key]
		if sameJSONValue(before, after) {
			continue
		}
		changes = append(changes, parameterChange{Key: key, Previous: before, Current: after})
	}
	sort.Slice(changes, func(i, j int) bool { return changes[i].Key < changes[j].Key })
	return changes
}

func sameJSONValue(a, b json.RawMessage) bool {
	if len(a) == 0 || len(b) == 0 {
		return len(a) == len(b)
	}
	var x, y any
	left, right := json.NewDecoder(bytes.NewReader(a)), json.NewDecoder(bytes.NewReader(b))
	left.UseNumber()
	right.UseNumber()
	return left.Decode(&x) == nil && right.Decode(&y) == nil && reflect.DeepEqual(x, y)
}
