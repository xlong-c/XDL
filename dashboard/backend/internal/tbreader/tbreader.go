// Package tbreader 只读解析 TensorBoard tfevents 文件 (TFRecord + protobuf Event),
// 不依赖 tensorboard 包; 供 dashboard 把 TB logdir 当作第二记录源.
package tbreader

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Point 是一个 scalar 采样: step + wall_time(秒) + 值.
type Point struct {
	Step     int64
	WallTime float64
	Value    float64
}

// Series 是一个 tag 的采样序列, 按 step 升序.
type Series struct {
	Name   string
	Points []Point
}

// Run 是 logdir 下的一个子目录 (或 logdir 自身).
type Run struct {
	Name     string
	Series   []Series
	Files    int
	RawCount int
}

var crcTable = crc32.MakeTable(crc32.Castagnoli)

func maskedCRC(data []byte) uint32 {
	c := crc32.Checksum(data, crcTable)
	return ((c >> 15) | (c << 17)) + 0xa282ead8
}

// readFrame 读一个 TFRecord 帧并校验两处 masked CRC32C.
func readFrame(r *bufio.Reader) ([]byte, error) {
	return readFrameInto(r, nil, maxFrameBytes)
}

const maxFrameBytes = 64 << 20

var errFrameLimit = errors.New("tfevents: frame too large for read budget")
var errReadBudget = errors.New("tfevents: scan budget exhausted")

func readFrameInto(r *bufio.Reader, reuse []byte, limit uint64) ([]byte, error) {
	var header [12]byte
	if _, err := io.ReadFull(r, header[:]); err != nil {
		return nil, err
	}
	length := binary.LittleEndian.Uint64(header[0:8])
	if binary.LittleEndian.Uint32(header[8:12]) != maskedCRC(header[0:8]) {
		return nil, fmt.Errorf("tfevents: length crc mismatch")
	}
	if length > maxFrameBytes {
		return nil, fmt.Errorf("%w (%d)", errFrameLimit, length)
	}
	if length > limit {
		return nil, errReadBudget
	}
	if cap(reuse) < int(length) {
		reuse = make([]byte, length)
	}
	payload := reuse[:length]
	if _, err := io.ReadFull(r, payload); err != nil {
		return nil, err
	}
	var footer [4]byte
	if _, err := io.ReadFull(r, footer[:]); err != nil {
		return nil, err
	}
	if binary.LittleEndian.Uint32(footer[:]) != maskedCRC(payload) {
		return nil, fmt.Errorf("tfevents: payload crc mismatch")
	}
	return payload, nil
}

// walk 遍历 protobuf wire 字段; wire0/1/5 的数值放在 num, wire2 的字节放在 data.
func walk(b []byte, visit func(field int, wire byte, data []byte, num uint64)) error {
	return walkOffsets(b, func(field int, wire byte, data []byte, num uint64, _ int) {
		visit(field, wire, data, num)
	})
}

func walkOffsets(b []byte, visit func(field int, wire byte, data []byte, num uint64, offset int)) error {
	size := len(b)
	for len(b) > 0 {
		key, n := binary.Uvarint(b)
		if n <= 0 {
			return fmt.Errorf("tfevents: bad varint key")
		}
		b = b[n:]
		field, wire := int(key>>3), byte(key&7)
		if key>>3 == 0 || key>>3 >= 1<<29 {
			return fmt.Errorf("tfevents: invalid protobuf field number")
		}
		switch wire {
		case 0:
			v, n := binary.Uvarint(b)
			if n <= 0 {
				return fmt.Errorf("tfevents: bad varint")
			}
			b = b[n:]
			visit(field, wire, nil, v, 0)
		case 1:
			if len(b) < 8 {
				return fmt.Errorf("tfevents: short fixed64")
			}
			visit(field, wire, nil, binary.LittleEndian.Uint64(b[:8]), 0)
			b = b[8:]
		case 2:
			l, n := binary.Uvarint(b)
			if n <= 0 || uint64(len(b[n:])) < l {
				return fmt.Errorf("tfevents: short length-delimited")
			}
			b = b[n:]
			visit(field, wire, b[:l], 0, size-len(b))
			b = b[l:]
		case 5:
			if len(b) < 4 {
				return fmt.Errorf("tfevents: short fixed32")
			}
			visit(field, wire, nil, uint64(binary.LittleEndian.Uint32(b[:4])), 0)
			b = b[4:]
		default:
			return fmt.Errorf("tfevents: unsupported wire type %d", wire)
		}
	}
	return nil
}

func tensorScalar(tensor []byte) (float64, bool) {
	var value float64
	var found bool
	_ = walk(tensor, func(field int, wire byte, data []byte, num uint64) {
		if found {
			return
		}
		switch field {
		case 4: // tensor_content
			if len(data) >= 4 {
				value, found = float64(math.Float32frombits(binary.LittleEndian.Uint32(data[:4]))), true
			}
		case 6: // float_val (packed)
			if len(data) >= 4 {
				value, found = float64(math.Float32frombits(binary.LittleEndian.Uint32(data[:4]))), true
			}
		case 7: // double_val (packed)
			if len(data) >= 8 {
				value, found = math.Float64frombits(binary.LittleEndian.Uint64(data[:8])), true
			}
		}
	})
	return value, found
}

func summaryScalars(summary []byte, emit func(tag string, value float64)) error {
	return walk(summary, func(field int, wire byte, data []byte, num uint64) {
		if field != 1 || wire != 2 {
			return
		}
		var tag string
		var simple float64
		var hasSimple bool
		var tensor []byte
		_ = walk(data, func(vf int, vw byte, vd []byte, vn uint64) {
			switch vf {
			case 1:
				if vw == 2 {
					tag = string(vd)
				}
			case 2:
				if vw == 5 {
					simple, hasSimple = float64(math.Float32frombits(uint32(vn))), true
				}
			case 8:
				if vw == 2 {
					tensor = vd
				}
			}
		})
		if tag == "" {
			return
		}
		if hasSimple {
			emit(tag, simple)
			return
		}
		if value, ok := tensorScalar(tensor); ok {
			emit(tag, value)
		}
	})
}

// parseFile 提取一个 tfevents 文件里的全部 scalar 采样.
func parseFile(root *os.Root, path string) (map[string][]Point, error) {
	file, err := openEventFile(root, path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	reader := bufio.NewReaderSize(file, 1<<20)
	series := make(map[string][]Point)
	for {
		payload, err := readFrame(reader)
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			break
		}
		if err != nil {
			return nil, err
		}
		var wall float64
		var step int64
		var summary []byte
		err = walk(payload, func(field int, wire byte, data []byte, num uint64) {
			switch field {
			case 1:
				if wire == 1 {
					wall = math.Float64frombits(num)
				}
			case 2:
				if wire == 0 {
					step = int64(num)
				}
			case 5:
				if wire == 2 {
					summary = data
				}
			}
		})
		if err != nil {
			return nil, err
		}
		if summary == nil {
			continue
		}
		if err := summaryScalars(summary, func(tag string, value float64) {
			series[tag] = append(series[tag], Point{Step: step, WallTime: wall, Value: value})
		}); err != nil {
			return nil, err
		}
	}
	return series, nil
}

// downsample 桶均值降采样到 max 点, 保留首尾桶.
func downsample(points []Point, max int) []Point {
	if len(points) <= max {
		return points
	}
	out := make([]Point, 0, max)
	for i := 0; i < max; i++ {
		from := i * len(points) / max
		to := (i + 1) * len(points) / max
		if to <= from {
			to = from + 1
		}
		var sum float64
		var wall float64
		for _, p := range points[from:to] {
			sum += p.Value
			wall += p.WallTime
		}
		n := float64(to - from)
		out = append(out, Point{Step: points[to-1].Step, WallTime: wall / n, Value: sum / n})
	}
	return out
}

func isEventFile(name string) bool {
	return strings.HasPrefix(name, "events.out.tfevents.")
}

func openEventFile(root *os.Root, path string) (*os.File, error) {
	if !filepath.IsLocal(path) || !isEventFile(filepath.Base(path)) {
		return nil, fs.ErrInvalid
	}
	info, err := root.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fs.ErrInvalid
	}
	file, err := root.Open(path)
	if err != nil {
		return nil, err
	}
	opened, err := file.Stat()
	if err != nil || !os.SameFile(info, opened) {
		file.Close()
		return nil, fs.ErrInvalid
	}
	return file, nil
}

// ReadDir 把 logdir 的子目录当 run (TB 惯例); logdir 自身含 event 文件时视为单 run.
// 每 tag 按 step 排序并降采样到 maxPoints.
func ReadDir(dir string, maxPoints int) ([]Run, error) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	return ReadRoot(root, filepath.Base(filepath.Clean(dir)), maxPoints)
}

func ReadRoot(root *os.Root, selfName string, maxPoints int) ([]Run, error) {
	entries, err := fs.ReadDir(root.FS(), ".")
	if err != nil {
		return nil, err
	}
	if maxPoints <= 0 {
		maxPoints = 800
	}
	var runs []Run
	var selfFiles bool
	for _, entry := range entries {
		if entry.IsDir() {
			run, err := readRun(root, entry.Name(), entry.Name(), maxPoints)
			if err != nil {
				return nil, err
			}
			if run.Files > 0 {
				runs = append(runs, run)
			}
			continue
		}
		if entry.Type().IsRegular() && isEventFile(entry.Name()) {
			selfFiles = true
		}
	}
	if selfFiles {
		run, err := readRun(root, ".", selfName, maxPoints)
		if err != nil {
			return nil, err
		}
		runs = append(runs, run)
	}
	sort.Slice(runs, func(i, j int) bool { return runs[i].Name < runs[j].Name })
	return runs, nil
}

func readRun(root *os.Root, dir, name string, maxPoints int) (Run, error) {
	entries, err := fs.ReadDir(root.FS(), filepath.ToSlash(dir))
	if err != nil {
		return Run{}, err
	}
	merged := make(map[string][]Point)
	run := Run{Name: name}
	for _, entry := range entries {
		if !entry.Type().IsRegular() || !isEventFile(entry.Name()) {
			continue
		}
		series, err := parseFile(root, filepath.Join(dir, entry.Name()))
		if err != nil {
			return Run{}, fmt.Errorf("run %s: %w", name, err)
		}
		run.Files++
		for tag, points := range series {
			run.RawCount += len(points)
			merged[tag] = append(merged[tag], points...)
		}
	}
	for tag, points := range merged {
		sort.Slice(points, func(i, j int) bool { return points[i].Step < points[j].Step })
		run.Series = append(run.Series, Series{Name: tag, Points: downsample(points, maxPoints)})
	}
	sort.Slice(run.Series, func(i, j int) bool { return run.Series[i].Name < run.Series[j].Name })
	return run, nil
}
