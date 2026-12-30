package system

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"
)

type optionalGPUProvider interface {
	GPUProvider
	Available() bool
}

type multiGPUProvider struct {
	providers []optionalGPUProvider
}

func NewGPUProvider(pythonExecutable string) GPUProvider {
	var intel optionalGPUProvider = NewXPUProvider("")
	if !intel.Available() && runtime.GOOS == "windows" {
		intel = newTorchXPUProvider(pythonExecutable)
	}
	return multiGPUProvider{providers: []optionalGPUProvider{NewNVIDIAProvider(""), intel}}
}

func (p multiGPUProvider) Collect(ctx context.Context) ([]map[string]any, error) {
	devices := []map[string]any{}
	var failures []string
	available := 0
	for _, provider := range p.providers {
		if !provider.Available() {
			continue
		}
		available++
		collected, err := provider.Collect(ctx)
		if err != nil {
			failures = append(failures, err.Error())
			continue
		}
		devices = append(devices, collected...)
	}
	if available == 0 {
		return nil, errors.New("no supported GPU telemetry provider is installed")
	}
	if len(failures) < available {
		return devices, nil
	}
	return nil, fmt.Errorf("all GPU telemetry providers failed: %s", strings.Join(failures, "; "))
}
