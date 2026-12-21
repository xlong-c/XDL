package api

import (
	"context"
	"fmt"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

// RecordSource 是面板读取记录的统一契约: 只读, 不管写入.
// native (SQLite), peer (HTTP) 和 tfevents (外部工具桥) 均提供实现,
// 上层视图 (对比工作区等) 只依赖本接口, 不关心记录来自哪里.
type RecordSource interface {
	// Series 返回可用序列键: native 为 "kind:name", tfevents 为 tag.
	Series(ctx context.Context) ([]string, error)
	// Trends 返回指定序列在 [from, to] 内的降采样点 (<=maxPoints/序列).
	Trends(ctx context.Context, keys []string, from, to int64, maxPoints int) ([]SourceTrend, error)
}

type SourcePoint struct {
	Step  int64   `json:"step"`
	Epoch int     `json:"epoch"`
	Value float64 `json:"value"`
	Wall  float64 `json:"wall"`
}

type SourceTrend struct {
	Key    string        `json:"key"`
	Points []SourcePoint `json:"points"`
}

// nativeSource 读 SQLite  canonical 存储 (overview 走 rollup, 常数级).
type nativeSource struct {
	db    *store.Store
	runID string
}

func (n nativeSource) Series(ctx context.Context) ([]string, error) {
	return overviewRecordSource{n.snapshot}.Series(ctx)
}

func (n nativeSource) Trends(ctx context.Context, keys []string, from, to int64, maxPoints int) ([]SourceTrend, error) {
	return overviewRecordSource{n.snapshot}.Trends(ctx, keys, from, to, maxPoints)
}

func (n nativeSource) snapshot(ctx context.Context, query store.MetricQuery) (store.MetricSnapshot, error) {
	return n.db.MetricSnapshot(ctx, n.runID, query)
}

// overviewRecordSource adapts native metric snapshots to the shared scalar interface.
type overviewRecordSource struct {
	snapshot func(context.Context, store.MetricQuery) (store.MetricSnapshot, error)
}

func (s overviewRecordSource) Series(ctx context.Context) ([]string, error) {
	snapshot, err := s.snapshot(ctx, store.MetricQuery{Overview: true})
	if err != nil {
		return nil, err
	}
	keys := make([]string, 0, len(snapshot.Series))
	for _, series := range snapshot.Series {
		keys = append(keys, series.Kind+":"+series.Name)
	}
	return keys, nil
}

func (s overviewRecordSource) Trends(ctx context.Context, keys []string, from, to int64, maxPoints int) ([]SourceTrend, error) {
	query := store.MetricQuery{Overview: true}
	if from >= 0 && to >= from {
		f, t := int(from), int(to)
		query.FromStep, query.ToStep = &f, &t
	}
	for _, key := range keys {
		kind, name, ok := splitSeriesKey(key)
		if !ok {
			return nil, fmt.Errorf("invalid series key %q", key)
		}
		query.Series = append(query.Series, store.MetricSeries{Kind: kind, Name: name})
	}
	snapshot, err := s.snapshot(ctx, query)
	if err != nil {
		return nil, err
	}
	trends := make([]SourceTrend, 0, len(snapshot.Trends))
	for _, trend := range snapshot.Trends {
		points := make([]SourcePoint, 0, len(trend.Points))
		for _, point := range trend.Points {
			if point.Value == nil {
				continue
			}
			points = append(points, SourcePoint{
				Step: int64(point.GlobalStep), Epoch: point.Epoch,
				Value: *point.Value, Wall: float64(point.CreatedAt.UnixNano()) / 1e9,
			})
		}
		if maxPoints > 0 && len(points) > maxPoints {
			bounded := make([]SourcePoint, 0, maxPoints)
			if maxPoints == 1 {
				bounded = append(bounded, points[len(points)-1])
			} else {
				for i := 0; i < maxPoints; i++ {
					bounded = append(bounded, points[i*(len(points)-1)/(maxPoints-1)])
				}
			}
			points = bounded
		}
		trends = append(trends, SourceTrend{Key: trend.Kind + ":" + trend.Name, Points: points})
	}
	return trends, nil
}

// tbSource 读 tfevents logdir 下的一个 run (白名单校验由调用方负责).
type tbSource struct {
	server *Server
	dir    string
	run    string
}

func (t tbSource) Series(ctx context.Context) ([]string, error) {
	runs, err := t.server.tbRead(t.dir)
	if err != nil {
		return nil, err
	}
	for _, run := range runs {
		if run.Name == t.run {
			keys := make([]string, 0, len(run.Series))
			for _, series := range run.Series {
				keys = append(keys, series.Name)
			}
			return keys, nil
		}
	}
	return nil, fmt.Errorf("run %q not found in %s", t.run, t.dir)
}

func (t tbSource) Trends(ctx context.Context, keys []string, from, to int64, maxPoints int) ([]SourceTrend, error) {
	runs, err := t.server.tbRead(t.dir)
	if err != nil {
		return nil, err
	}
	want := make(map[string]bool, len(keys))
	for _, key := range keys {
		want[key] = true
	}
	for _, run := range runs {
		if run.Name != t.run {
			continue
		}
		trends := make([]SourceTrend, 0, len(keys))
		for _, series := range run.Series {
			if len(keys) > 0 && !want[series.Name] {
				continue
			}
			points := make([]SourcePoint, 0, len(series.Points))
			for _, point := range series.Points {
				if point.Step < from || point.Step > to {
					continue
				}
				points = append(points, SourcePoint{Step: point.Step, Value: point.Value, Wall: point.WallTime})
			}
			if maxPoints > 0 && len(points) > maxPoints {
				stride := (len(points) + maxPoints - 1) / maxPoints
				down := make([]SourcePoint, 0, maxPoints+1)
				for i := 0; i < len(points); i += stride {
					down = append(down, points[i])
				}
				if down[len(down)-1] != points[len(points)-1] {
					down = append(down, points[len(points)-1])
				}
				points = down
			}
			trends = append(trends, SourceTrend{Key: series.Name, Points: points})
		}
		return trends, nil
	}
	return nil, fmt.Errorf("run %q not found in %s", t.run, t.dir)
}

func splitSeriesKey(key string) (string, string, bool) {
	for i := 0; i < len(key); i++ {
		if key[i] == ':' {
			return key[:i], key[i+1:], i > 0 && i+1 < len(key)
		}
	}
	return "", "", false
}

var (
	_ RecordSource = nativeSource{}
	_ RecordSource = overviewRecordSource{}
	_ RecordSource = tbSource{}
)
