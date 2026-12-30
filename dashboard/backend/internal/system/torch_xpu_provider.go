package system

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"os/exec"
	"time"
)

//go:embed xpu_probe.py
var torchXPUProbe string

const torchXPUProbeInterval = 10 * time.Second

type torchXPUProvider struct {
	python string
	run    commandRunner
	gate   chan struct{}
	next   time.Time
	data   []map[string]any
	err    error
}

func newTorchXPUProvider(python string) *torchXPUProvider {
	return &torchXPUProvider{python: python, run: runTorchXPUProbe, gate: make(chan struct{}, 1)}
}

func (p *torchXPUProvider) Available() bool { return p.python != "" }

func (p *torchXPUProvider) Collect(ctx context.Context) ([]map[string]any, error) {
	select {
	case p.gate <- struct{}{}:
		defer func() { <-p.gate }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	if time.Now().Before(p.next) {
		return p.data, p.err
	}
	output, err := p.run(ctx, p.python, "-I", "-c", torchXPUProbe)
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	p.next = time.Now().Add(torchXPUProbeInterval)
	p.data = nil
	if err != nil {
		p.err = fmt.Errorf("query PyTorch XPU inventory: %w", err)
		return nil, p.err
	}
	var samples []struct {
		Index       int      `json:"index"`
		Name        string   `json:"name"`
		MemoryTotal *float64 `json:"memory_total_mib"`
		MemoryUsed  *float64 `json:"memory_used_mib"`
	}
	p.err = json.Unmarshal(output, &samples)
	if p.err != nil {
		p.err = fmt.Errorf("parse PyTorch XPU inventory: %w", p.err)
		return nil, p.err
	}
	p.data = make([]map[string]any, 0, len(samples))
	for _, sample := range samples {
		device := map[string]any{"index": sample.Index, "name": sample.Name, "accelerator": "xpu"}
		if sample.MemoryTotal != nil && sample.MemoryUsed != nil {
			device["memory_total_mib"] = *sample.MemoryTotal
			device["memory_used_mib"] = *sample.MemoryUsed
		}
		p.data = append(p.data, device)
	}
	return p.data, nil
}

func runTorchXPUProbe(ctx context.Context, python string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	return exec.CommandContext(ctx, python, args...).Output()
}
