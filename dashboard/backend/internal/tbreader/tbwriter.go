package tbreader

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// WriteEvent 把一个标量采样写成 tfevents 的 TFRecord 帧 (Event protobuf).
// 字段约定与 tensorboard/event.proto 一致: wall_time=1(double), step=2(varint),
// summary=5(message); Summary.value=1(repeated message); Value.tag=1(string),
// simple_value=2(float). 读侧 readFrame/walk 可直接回读本函数产物.
func WriteEvent(w io.Writer, wallTime float64, step int64, tag string, value float64) error {
	payload := encodeEvent(wallTime, step, tag, value)
	var header [12]byte
	binary.LittleEndian.PutUint64(header[0:8], uint64(len(payload)))
	binary.LittleEndian.PutUint32(header[8:12], maskedCRC(header[0:8]))
	if _, err := w.Write(header[:]); err != nil {
		return err
	}
	if _, err := w.Write(payload); err != nil {
		return err
	}
	var footer [4]byte
	binary.LittleEndian.PutUint32(footer[:], maskedCRC(payload))
	_, err := w.Write(footer[:])
	return err
}

func encodeEvent(wallTime float64, step int64, tag string, value float64) []byte {
	valueMsg := pbBytes(1, []byte(tag))
	valueMsg = append(valueMsg, pbFloat(2, value)...)
	summary := pbBytes(1, valueMsg)
	event := pbDouble(1, wallTime)
	event = append(event, pbVarint(2, step)...)
	event = append(event, pbBytes(5, summary)...)
	return event
}

func pbKey(field int, wire byte) []byte {
	return appendVarint(nil, uint64(field)<<3|uint64(wire))
}

func appendVarint(b []byte, v uint64) []byte {
	for v >= 0x80 {
		b = append(b, byte(v)|0x80)
		v >>= 7
	}
	return append(b, byte(v))
}

func pbVarint(field int, v int64) []byte {
	if v < 0 {
		// int64 负数按 protobuf 约定以 10 字节补码 varint 编码.
		return append(pbKey(field, 0), appendVarint(nil, uint64(v))...)
	}
	return append(pbKey(field, 0), appendVarint(nil, uint64(v))...)
}

func pbBytes(field int, data []byte) []byte {
	b := pbKey(field, 2)
	b = appendVarint(b, uint64(len(data)))
	return append(b, data...)
}

func pbDouble(field int, v float64) []byte {
	b := pbKey(field, 1)
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], math.Float64bits(v))
	return append(b, buf[:]...)
}

func pbFloat(field int, v float64) []byte {
	b := pbKey(field, 5)
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], math.Float32bits(float32(v)))
	return append(b, buf[:]...)
}

var _ = fmt.Sprintf
