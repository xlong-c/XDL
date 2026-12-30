package queue

import (
	"context"
	"encoding/json"
	"errors"
	"github.com/xlong-c/xdl-dashboard/internal/store"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type ScriptRequest struct {
	ProjectID, ExperimentID, Path, Source, Digest, YAMLSource, YAMLDigest string
	Overrides, YAMLOverrides                                              map[string]any
	Accelerator                                                           string
	Devices                                                               []int
	Epochs                                                                int
	ScriptArgs                                                            []string
}

func (m *Manager) SubmitScript(ctx context.Context, in ScriptRequest) (store.Run, error) {
	project, err := m.projectScope(ctx, in.ProjectID, in.ExperimentID)
	if err != nil {
		return store.Run{}, err
	}
	devices, err := normalizeDevices(in.Devices)
	if err != nil {
		return store.Run{}, err
	}
	accelerator, err := normalizeAccelerator(in.Accelerator, devices)
	if err != nil {
		return store.Run{}, err
	}
	if len(devices) > 1 {
		return store.Run{}, errors.New("脚本模式仅支持 CPU 或单卡")
	}
	for _, arg := range in.ScriptArgs {
		if strings.ContainsRune(arg, '\x00') {
			return store.Run{}, errors.New("脚本参数不能包含 NUL 字符")
		}
	}
	if err = m.validateDeviceIDs(ctx, accelerator, devices); err != nil {
		return store.Run{}, err
	}
	id, err := newID()
	if err != nil {
		return store.Run{}, err
	}
	dir := m.runDirectory(project, in.ExperimentID, id)
	if err = os.MkdirAll(filepath.Dir(dir), 0755); err != nil {
		return store.Run{}, err
	}
	if err = os.Mkdir(dir, 0700); err != nil {
		return store.Run{}, err
	}
	saved := false
	defer func() {
		if !saved {
			_ = os.RemoveAll(dir)
		}
	}()
	for _, sub := range []string{"logs", "checkpoints", "previews"} {
		if err = os.Mkdir(filepath.Join(dir, sub), 0700); err != nil {
			return store.Run{}, err
		}
	}
	now := time.Now().UTC()
	scriptArgs := append([]string{}, in.ScriptArgs...)
	cfg := map[string]any{"name": filepath.Base(in.Path), "execution_profile": "script", "script_path": in.Path, "script_sha256": in.Digest, "max_epochs": in.Epochs, "overrides": in.Overrides, "yaml_overrides": in.YAMLOverrides, "yaml_sha256": in.YAMLDigest, "accelerator": accelerator, "devices": devices, "script_args": scriptArgs, "project_root": project.ProjectRoot}
	run := store.Run{ID: id, ProjectID: project.ID, ExperimentID: in.ExperimentID, Status: store.StatusQueued, SubmittedAt: now, UpdatedAt: now, ConfigJSON: cfg, ConfigPath: filepath.Join(dir, "config.yaml"), ManifestPath: filepath.Join(dir, "manifest.json"), ControlPath: filepath.Join(dir, "control.json"), OutputDir: dir, Launcher: "none", Devices: devices}
	manifest := map[string]any{"kind": "script", "config_path": run.ConfigPath, "control_path": run.ControlPath, "project_root": project.ProjectRoot, "project_id": project.ID, "experiment_id": in.ExperimentID, "output_root": project.OutputRoot, "metrics_interval_s": m.cfg.MetricsInterval.Seconds(), "script": cfg}
	parameters := map[string]any{}
	for key, value := range in.Overrides {
		parameters["script."+key] = value
	}
	for key, value := range in.YAMLOverrides {
		parameters["yaml."+key] = value
	}
	manifest["resolved_parameters"] = parameters
	if experiment, err := m.database.GetExperiment(ctx, in.ExperimentID); err == nil {
		manifest["experiment_revision"] = experiment.Revision
	}
	for name, object := range map[string]any{"manifest.json": manifest, "config.yaml": cfg} {
		data, e := json.MarshalIndent(object, "", "  ")
		if e != nil {
			return store.Run{}, e
		}
		if err = os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			return store.Run{}, err
		}
	}
	if err = os.WriteFile(filepath.Join(dir, "entry.py"), []byte(in.Source), 0600); err != nil {
		return store.Run{}, err
	}
	if in.YAMLDigest != "" {
		if err = os.WriteFile(filepath.Join(dir, "input.yaml"), []byte(in.YAMLSource), 0600); err != nil {
			return store.Run{}, err
		}
	}
	run, err = m.enqueue(ctx, run, map[string]any{"state": store.StatusQueued, "execution_profile": "script"})
	saved = err == nil
	return run, err
}
