package tbreader

import (
	"bytes"
	"encoding/binary"
	"errors"
	"image"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

func testImage(t *testing.T, mime string) []byte {
	t.Helper()
	var b bytes.Buffer
	pixels := image.NewRGBA(image.Rect(0, 0, 2, 3))
	var err error
	if mime == "image/png" {
		err = png.Encode(&b, pixels)
	} else {
		err = jpeg.Encode(&b, pixels, nil)
	}
	if err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func wireInt(b []byte, field int, value uint64) []byte {
	return varint(key(b, field, 0), value)
}

func imageSummary(tag string, data []byte) []byte {
	value := lenField(nil, 1, []byte(tag))
	img := wireInt(nil, 1, 3) // height
	img = wireInt(img, 2, 2)  // width
	img = wireInt(img, 3, 4)  // colorspace
	img = lenField(img, 4, data)
	return lenField(nil, 1, lenField(value, 4, img))
}

func imageTensor(tag, plugin string, dtype, dim uint64, images ...[]byte) []byte {
	value := lenField(nil, 1, []byte(tag))
	shape := lenField(nil, 2, wireInt(nil, 1, dim)) // rank-1 TensorShapeProto.Dim.
	tensor := lenField(wireInt(nil, 1, dtype), 2, shape)
	for _, item := range append([][]byte{[]byte("2"), []byte("3")}, images...) {
		tensor = lenField(tensor, 8, item) // repeated bytes string_val.
	}
	value = lenField(value, 8, tensor)
	if plugin != "" {
		value = lenField(value, 9, lenField(nil, 1, lenField(nil, 1, []byte(plugin))))
	}
	return lenField(nil, 1, value)
}

func TestReadImagesLegacyAndTensorPluginAcrossFiles(t *testing.T) {
	dir := t.TempDir()
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	p, j := testImage(t, "image/png"), testImage(t, "image/jpeg")
	writeEvents(t, filepath.Join(dir, "events.out.tfevents.1.host"), [][]byte{
		event(20, 1, imageSummary("legacy/preview", p)),
		event(21, 2, imageTensor("modern", "images", 7, 4, j, p)),
	})
	tail := filepath.Join(dir, "events.out.tfevents.2.host")
	blob := frame(event(22, 3, imageTensor("modern", "", 7, 3, j)))
	blob = append(blob, frame(event(23, 4, imageSummary("incomplete", p)))[:20]...)
	if err := os.WriteFile(tail, blob, 0o644); err != nil {
		t.Fatal(err)
	}
	items, partial, err := ReadImages(t.Context(), root, filepath.Base(dir), filepath.Base(dir))
	if err != nil || partial || len(items) != 4 {
		t.Fatalf("items = %v; partial = %v; err = %v", items, partial, err)
	}
	for i, want := range []struct {
		tag, mime string
		step      int64
		index     int
		data      []byte
	}{{"modern", "image/jpeg", 3, 0, j}, {"modern", "image/jpeg", 2, 0, j},
		{"modern", "image/png", 2, 1, p}, {"legacy/preview", "image/png", 1, 0, p}} {
		item := items[i]
		if item.Tag != want.tag || item.Step != want.step || item.Index != want.index || item.MIME != want.mime || item.Width != 2 || item.Height != 3 {
			t.Fatalf("unexpected item at %d: %+v", i, item)
		}
		data, mime, err := ReadImage(root, item.Ref)
		if err != nil || mime != want.mime || !bytes.Equal(data, want.data) {
			t.Fatalf("read indexed bytes at %d: %v %v", i, mime, err)
		}
	}
}

func TestReadImagesRejectsUnsupportedSummariesAndMIME(t *testing.T) {
	dir := t.TempDir()
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	p := testImage(t, "image/png")
	writeEvents(t, filepath.Join(dir, "events.out.tfevents.1.host"), [][]byte{
		event(1, 1, imageSummary("svg", []byte(`<svg xmlns="http://www.w3.org/2000/svg"/>`))),
		event(2, 2, imageSummary("bad-png", p[:8])),
		event(3, 3, imageSummary("oversized", append(p, make([]byte, maxImageBytes)...))),
		event(4, 4, imageTensor("wrong-plugin", "histograms", 7, 3, p)),
		event(5, 5, imageTensor("missing-plugin", "", 7, 3, p)),
		event(6, 6, imageTensor("wrong-dtype", "images", 1, 3, p)),
		event(7, 7, imageTensor("wrong-shape", "images", 7, 4, p)),
		event(8, 8, lenField(nil, 1, lenField(lenField(nil, 1, []byte("histogram")), 5, lenField(nil, 4, p)))),
	})
	items, partial, err := ReadImages(t.Context(), root, filepath.Base(dir), filepath.Base(dir))
	if err != nil || partial || len(items) != 0 {
		t.Fatalf("non-image data indexed: %v %v %v", items, partial, err)
	}
}

func TestReadImagesCapsIndexAndRejectsCorruptFrames(t *testing.T) {
	dir := t.TempDir()
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	p := testImage(t, "image/png")
	payload := event(1, 1, imageSummary("tag", p))
	file := filepath.Join(dir, "events.out.tfevents.1.host")
	if err := os.WriteFile(file, bytes.Repeat(frame(payload), maxImageIndex+1), 0o644); err != nil {
		t.Fatal(err)
	}
	items, partial, err := ReadImages(t.Context(), root, filepath.Base(dir), filepath.Base(dir))
	if err != nil || !partial || len(items) != maxImageIndex {
		t.Fatalf("wanted capped index: %d, %v, %v", len(items), partial, err)
	}
	corrupt := frame(payload)
	corrupt[len(corrupt)-1] ^= 0xff
	if err := os.WriteFile(file, corrupt, 0o644); err != nil {
		t.Fatal(err)
	}
	_, _, err = ReadImages(t.Context(), root, filepath.Base(dir), filepath.Base(dir))
	if err == nil {
		t.Fatal("expected CRC error")
	}
	header := binary.LittleEndian.AppendUint64(nil, maxFrameBytes+1)
	header = binary.LittleEndian.AppendUint32(header, maskedCRC(header))
	if err := os.WriteFile(file, header, 0o644); err != nil {
		t.Fatal(err)
	}
	items, partial, err = ReadImages(t.Context(), root, filepath.Base(dir), filepath.Base(dir))
	if err != nil || !partial || len(items) != 0 {
		t.Fatalf("oversized frame: %d, %v, %v", len(items), partial, err)
	}
}

func TestReadImagesCountsPartialBytesAgainstScanBudget(t *testing.T) {
	dir := t.TempDir()
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	const name = "events.out.tfevents.1.host"
	partial := frame(make([]byte, 50))[:40]
	if err := os.WriteFile(filepath.Join(dir, name), partial, 0o644); err != nil {
		t.Fatal(err)
	}
	scan := imageScan{bytes: 100, frames: maxImageFrames}
	if err := scan.file(t.Context(), root, name); err != nil || scan.bytes != 60 {
		t.Fatalf("partial frame did not count against scan budget: %v, %d bytes remain", err, scan.bytes)
	}
	if err := scan.file(t.Context(), root, name); !errors.Is(err, errReadBudget) {
		t.Fatalf("expected read budget error, got %v", err)
	}
}
