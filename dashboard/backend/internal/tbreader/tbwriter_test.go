package tbreader

import (
	"bufio"
	"bytes"
	"math"
	"testing"
)

func TestWriteEventFrameRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteEvent(&buf, 1000.5, 7, "loss", 0.25); err != nil {
		t.Fatal(err)
	}
	payload, err := readFrame(bufio.NewReader(&buf))
	if err != nil {
		t.Fatalf("readFrame: %v", err)
	}
	var gotTag string
	var gotValue float64
	var gotStep int64
	var gotWall float64
	err = walk(payload, func(field int, wire byte, data []byte, num uint64) {
		switch field {
		case 1:
			gotWall = math.Float64frombits(num)
		case 2:
			gotStep = int64(num)
		case 5:
			_ = walk(data, func(f2 int, w2 byte, d2 []byte, n2 uint64) {
				if f2 == 1 && w2 == 2 {
					_ = walk(d2, func(f3 int, w3 byte, d3 []byte, n3 uint64) {
						switch f3 {
						case 1:
							gotTag = string(d3)
						case 2:
							gotValue = float64(math.Float32frombits(uint32(n3)))
						}
					})
				}
			})
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if gotTag != "loss" || gotValue != 0.25 || gotStep != 7 || gotWall != 1000.5 {
		t.Fatalf("decoded: tag=%s value=%f step=%d wall=%f", gotTag, gotValue, gotStep, gotWall)
	}
}
