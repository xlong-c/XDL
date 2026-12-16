package tbreader

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func varint(b []byte, v uint64) []byte {
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

func key(b []byte, field int, wire byte) []byte {
	return varint(b, uint64(field)<<3|uint64(wire))
}

func lenField(b []byte, field int, payload []byte) []byte {
	b = key(b, field, 2)
	b = varint(b, uint64(len(payload)))
	return append(b, payload...)
}

func frame(payload []byte) []byte {
	var header [8]byte
	binary.LittleEndian.PutUint64(header[:], uint64(len(payload)))
	out := append([]byte{}, header[:]...)
	var crc [4]byte
	binary.LittleEndian.PutUint32(crc[:], maskedCRC(header[:]))
	out = append(out, crc[:]...)
	out = append(out, payload...)
	binary.LittleEndian.PutUint32(crc[:], maskedCRC(payload))
	return append(out, crc[:]...)
}

func event(wall float64, step int64, summary []byte) []byte {
	var b []byte
	b = key(b, 1, 1)
	b = binary.LittleEndian.AppendUint64(b, math.Float64bits(wall))
	b = key(b, 2, 0)
	b = varint(b, uint64(step))
	return lenField(b, 5, summary)
}

func simpleSummary(tag string, value float32) []byte {
	var v []byte
	v = lenField(v, 1, []byte(tag))
	v = key(v, 2, 5)
	v = binary.LittleEndian.AppendUint32(v, math.Float32bits(value))
	return lenField(nil, 1, v)
}

func tensorSummary(tag string, value float32) []byte {
	var tensor []byte
	tensor = key(tensor, 6, 2)
	tensor = varint(tensor, 4)
	tensor = binary.LittleEndian.AppendUint32(tensor, math.Float32bits(value))
	var plugin []byte
	plugin = lenField(plugin, 1, []byte("scalars"))
	var v []byte
	v = lenField(v, 1, []byte(tag))
	v = lenField(v, 8, tensor)
	v = lenField(v, 9, plugin)
	return lenField(nil, 1, v)
}

func writeEvents(t *testing.T, path string, payloads [][]byte) {
	t.Helper()
	var blob []byte
	for _, p := range payloads {
		blob = append(blob, frame(p)...)
	}
	if err := os.WriteFile(path, blob, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestReadDirParsesSimpleAndTensorScalars(t *testing.T) {
	root := t.TempDir()
	runA := filepath.Join(root, "run-a")
	runB := filepath.Join(root, "run-b")
	for _, dir := range []string{runA, runB} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	var a, b [][]byte
	for step := int64(1); step <= 5; step++ {
		a = append(a, event(1000+float64(step), step, simpleSummary("train_loss", float32(2.0/float64(step)))))
		b = append(b, event(2000+float64(step), step, tensorSummary("train_loss", float32(3.0/float64(step)))))
	}
	a = append(a, event(1006, 5, simpleSummary("val_loss", 0.5)))
	writeEvents(t, filepath.Join(runA, "events.out.tfevents.1.host"), a)
	writeEvents(t, filepath.Join(runB, "events.out.tfevents.2.host"), b)
	runs, err := ReadDir(root, 800)
	if err != nil || len(runs) != 2 {
		t.Fatalf("runs: %d %v", len(runs), err)
	}
	if runs[0].Name != "run-a" || runs[1].Name != "run-b" {
		t.Fatalf("names: %+v", runs)
	}
	lossA := runs[0].Series[0]
	if lossA.Name != "train_loss" || len(lossA.Points) != 5 || lossA.Points[0].Value != 2 || math.Abs(lossA.Points[4].Value-0.4) > 1e-6 {
		t.Fatalf("run-a train_loss: %+v", lossA)
	}
	if lossA.Points[0].WallTime != 1001 || lossA.Points[0].Step != 1 {
		t.Fatalf("wall/step: %+v", lossA.Points[0])
	}
	if len(runs[0].Series) != 2 || runs[0].Series[1].Name != "val_loss" {
		t.Fatalf("run-a tags: %+v", runs[0].Series)
	}
	lossB := runs[1].Series[0]
	if len(lossB.Points) != 5 || lossB.Points[0].Value != 3 || lossB.Points[2].Value != 1 {
		t.Fatalf("run-b tensor scalars: %+v", lossB)
	}
}

func TestReadDirRejectsCorruptCRC(t *testing.T) {
	root := t.TempDir()
	blob := frame(event(1, 1, simpleSummary("loss", 1)))
	blob[len(blob)-1] ^= 0xff
	if err := os.WriteFile(filepath.Join(root, "events.out.tfevents.1.host"), blob, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadDir(root, 800); err == nil {
		t.Fatal("expected crc error")
	}
}

func TestReadDirDownsamplesAndSelfRun(t *testing.T) {
	root := t.TempDir()
	var payloads [][]byte
	for step := int64(1); step <= 2000; step++ {
		payloads = append(payloads, event(float64(step), step, simpleSummary("loss", float32(step))))
	}
	writeEvents(t, filepath.Join(root, "events.out.tfevents.1.host"), payloads)
	runs, err := ReadDir(root, 800)
	if err != nil || len(runs) != 1 {
		t.Fatalf("self run: %d %v", len(runs), err)
	}
	if runs[0].Name != filepath.Base(root) {
		t.Fatalf("self name: %s", runs[0].Name)
	}
	points := runs[0].Series[0].Points
	if len(points) != 800 || points[0].Step != 2 || points[799].Step != 2000 {
		t.Fatalf("downsample: %d first %d last %d", len(points), points[0].Step, points[799].Step)
	}
}
