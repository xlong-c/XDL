package config

import (
	"errors"
	"math"
	"time"
)

type Alerts struct {
	NonFiniteLoss   *bool   `json:"non_finite_loss,omitempty"`
	OOM             bool    `json:"oom,omitempty"`
	GPUTemperatureC float64 `json:"gpu_temperature_c,omitempty"` // Zero disables this rule.
	StallSeconds    int     `json:"stall_seconds,omitempty"`     // Zero disables this rule.
}

func (a Alerts) DetectNonFiniteLoss() bool {
	return a.NonFiniteLoss == nil || *a.NonFiniteLoss
}

func (a Alerts) validate() error {
	if math.IsNaN(a.GPUTemperatureC) || a.GPUTemperatureC < 0 || a.GPUTemperatureC > 150 {
		return errors.New("alerts.gpu_temperature_c must be between 0 and 150")
	}
	if a.StallSeconds < 0 || int64(a.StallSeconds) > math.MaxInt64/int64(time.Second) {
		return errors.New("alerts.stall_seconds is out of range")
	}
	return nil
}
