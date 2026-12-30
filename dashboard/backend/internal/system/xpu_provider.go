package system

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

type commandRunner func(context.Context, string, ...string) ([]byte, error)

type XPUProvider struct {
	binary string
	run    commandRunner
}

type xpuDiscovery struct {
	Devices []xpuDevice `json:"device_list"`
}

type xpuDevice struct {
	Index      int             `json:"device_id"`
	Name       string          `json:"device_name"`
	MemoryMiB  json.RawMessage `json:"memory_physical_size"`
	MemorySize json.RawMessage `json:"memory_physical_size_mib"`
}

func NewXPUProvider(binary string) *XPUProvider {
	if binary == "" {
		binary, _ = exec.LookPath("xpu-smi")
		if binary == "" {
			binary, _ = exec.LookPath("xpumcli")
		}
	}
	return &XPUProvider{binary: binary, run: runXPUCommand}
}

func (p *XPUProvider) Available() bool { return p.binary != "" }

func (p *XPUProvider) Collect(ctx context.Context) ([]map[string]any, error) {
	if !p.Available() {
		return nil, errors.New("Intel XPU-SMI/xpumcli is unavailable")
	}
	discoveryOutput, err := p.run(ctx, p.binary, "discovery", "-j")
	if err != nil {
		return nil, fmt.Errorf("query Intel XPU inventory: %w", err)
	}
	var discovery xpuDiscovery
	if err := json.Unmarshal(discoveryOutput, &discovery); err != nil {
		return nil, fmt.Errorf("parse Intel XPU discovery JSON: %w", err)
	}
	if len(discovery.Devices) == 0 {
		return []map[string]any{}, nil
	}
	ids := make([]string, 0, len(discovery.Devices))
	byID := make(map[int]xpuDevice, len(discovery.Devices))
	for _, device := range discovery.Devices {
		ids = append(ids, strconv.Itoa(device.Index))
		byID[device.Index] = device
	}
	dumpOutput, err := p.run(
		ctx,
		p.binary,
		"dump",
		"-d", strings.Join(ids, ","),
		"-m", "0,1,3,5,18",
		"-i", "1",
		"-n", "1",
	)
	if err != nil {
		return nil, fmt.Errorf("query Intel XPU telemetry: %w", err)
	}
	return parseXPUDump(dumpOutput, byID)
}

func runXPUCommand(ctx context.Context, binary string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	return exec.CommandContext(ctx, binary, args...).CombinedOutput()
}

func parseXPUDump(output []byte, devices map[int]xpuDevice) ([]map[string]any, error) {
	reader := csv.NewReader(strings.NewReader(string(output)))
	reader.TrimLeadingSpace = true
	rows, err := reader.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("parse Intel XPU telemetry CSV: %w", err)
	}
	if len(rows) < 2 {
		return nil, errors.New("Intel XPU telemetry did not return data")
	}
	columns := make(map[string]int, len(rows[0]))
	for index, name := range rows[0] {
		columns[strings.ToLower(strings.TrimSpace(name))] = index
	}
	deviceColumn, ok := findXPUColumn(columns, "deviceid")
	if !ok {
		return nil, errors.New("Intel XPU telemetry is missing DeviceId")
	}
	result := make(map[int]map[string]any, len(devices))
	for id, device := range devices {
		entry := map[string]any{"index": id, "accelerator": "xpu"}
		if device.Name != "" {
			entry["name"] = device.Name
		}
		memoryTotal := parseXPUSize(device.MemoryMiB)
		if memoryTotal == 0 {
			memoryTotal = parseXPUSize(device.MemorySize)
		}
		if memoryTotal > 0 {
			entry["memory_total_mib"] = memoryTotal
		}
		result[id] = entry
	}
	for _, row := range rows[1:] {
		if deviceColumn >= len(row) {
			continue
		}
		id, err := strconv.Atoi(strings.TrimSpace(row[deviceColumn]))
		if err != nil || result[id] == nil {
			continue
		}
		entry := result[id]
		setXPUFloat(entry, row, columns, "utilization", "average % utilization of all gpu engines")
		setXPUFloat(entry, row, columns, "power_w", "gpu power")
		setXPUFloat(entry, row, columns, "temperature_c", "gpu core temperature")
		setXPUFloat(entry, row, columns, "memory_utilization", "gpu memory util")
		setXPUFloat(entry, row, columns, "memory_used_mib", "gpu memory used")
	}
	ordered := make([]map[string]any, 0, len(result))
	for _, device := range devices {
		ordered = append(ordered, result[device.Index])
	}
	return ordered, nil
}

func findXPUColumn(columns map[string]int, prefix string) (int, bool) {
	for name, index := range columns {
		if strings.HasPrefix(name, prefix) {
			return index, true
		}
	}
	return 0, false
}

func setXPUFloat(entry map[string]any, row []string, columns map[string]int, key, column string) {
	index, ok := findXPUColumn(columns, column)
	if !ok || index >= len(row) {
		return
	}
	value, err := strconv.ParseFloat(strings.TrimSpace(row[index]), 64)
	if err == nil {
		entry[key] = value
	}
}

func parseXPUSize(raw json.RawMessage) float64 {
	if len(raw) == 0 || string(raw) == "null" {
		return 0
	}
	var number float64
	if err := json.Unmarshal(raw, &number); err == nil {
		return number
	}
	var text string
	if err := json.Unmarshal(raw, &text); err != nil {
		return 0
	}
	number, err := strconv.ParseFloat(strings.TrimSpace(text), 64)
	if err != nil {
		return 0
	}
	return number
}

var _ GPUProvider = (*XPUProvider)(nil)
