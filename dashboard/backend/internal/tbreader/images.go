package tbreader

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"image/png"
	"io"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"sort"
	"time"
	"unicode/utf8"
)

const (
	maxImageBytes    = 4 << 20
	maxImageSide     = 8192
	maxImagePixels   = 16 << 20
	maxImageScan     = 128 << 20
	maxImageFrames   = 16384
	maxImageFiles    = 128
	maxImageDirItems = 4096
	maxImageIndex    = 128
	maxImageTagItems = 2048
	maxImageTagBytes = 512
)

// ImageRef points to bytes already validated inside a CRC-checked TFRecord.
// The hash prevents a later read from serving changed bytes at the same offset.
type ImageRef struct {
	Path   string            `json:"p"`
	Offset int64             `json:"o"`
	Size   int               `json:"n"`
	Hash   [sha256.Size]byte `json:"h"`
}

type Image struct {
	Tag       string
	Step      int64
	Index     int
	Width     int
	Height    int
	MIME      string
	CreatedAt time.Time
	Ref       ImageRef
}

// ReadImages scans one pseudo-run in file order. Only bounded metadata is
// retained; previews read the verified byte span instead of rescanning logs.
func ReadImages(ctx context.Context, root *os.Root, selfName, run string) ([]Image, bool, error) {
	if !filepath.IsLocal(run) || filepath.Base(run) != run || run == "." || !utf8.ValidString(run) {
		return nil, false, fs.ErrInvalid
	}
	dir := run
	var files []string
	var partial bool
	var err error
	if run == selfName {
		files, partial, err = imageFiles(root, ".")
		if err != nil {
			return nil, false, err
		}
		if len(files) > 0 || partial {
			dir = "."
		}
	}
	if dir != "." {
		files, partial, err = imageFiles(root, dir)
		if err != nil {
			return nil, false, err
		}
	}
	if len(files) == 0 && !partial {
		return nil, false, fs.ErrNotExist
	}

	scan := imageScan{bytes: maxImageScan, frames: maxImageFrames, plugins: make(map[string]struct{}), images: []Image{}}
	scan.partial = partial
	for _, name := range files {
		path := filepath.Join(dir, name)
		if err := scan.file(ctx, root, path); err != nil {
			if !errors.Is(err, errReadBudget) {
				return nil, false, err
			}
			scan.partial = true
			break
		}
	}
	sort.SliceStable(scan.images, func(i, j int) bool { return scan.images[i].Step > scan.images[j].Step })
	return scan.images, scan.partial, nil
}

func imageFiles(root *os.Root, name string) ([]string, bool, error) {
	info, err := root.Lstat(name)
	if err != nil {
		return nil, false, err
	}
	if !info.IsDir() {
		return nil, false, fs.ErrNotExist
	}
	dir, err := root.Open(name)
	if err != nil {
		return nil, false, err
	}
	defer dir.Close()
	opened, err := dir.Stat()
	if err != nil || !os.SameFile(info, opened) {
		return nil, false, fs.ErrInvalid
	}
	entries, err := dir.ReadDir(maxImageDirItems + 1)
	if err != nil && err != io.EOF {
		return nil, false, err
	}
	partial := len(entries) > maxImageDirItems
	if partial {
		entries = entries[:maxImageDirItems]
	}
	files := make([]string, 0, min(len(entries), maxImageFiles))
	for _, entry := range entries {
		if entry.Type().IsRegular() && isEventFile(entry.Name()) {
			files = append(files, entry.Name())
		}
	}
	sort.Strings(files)
	if len(files) > maxImageFiles {
		files, partial = files[:maxImageFiles], true
	}
	return files, partial, nil
}

type imageScan struct {
	bytes, frames int
	buffer        []byte
	plugins       map[string]struct{}
	images        []Image
	partial       bool
}

func (s *imageScan) file(ctx context.Context, root *os.Root, path string) error {
	file, err := openEventFile(root, path)
	if err != nil {
		return err
	}
	defer file.Close()
	budget := int64(s.bytes)
	limited := &io.LimitedReader{R: file, N: budget}
	defer func() { s.bytes -= int(budget - limited.N) }()
	reader := bufio.NewReader(limited)
	var offset int64
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		remaining := budget - offset
		if remaining < 16 || s.frames == 0 || len(s.images) >= maxImageIndex {
			return errReadBudget
		}
		payload, err := readFrameInto(reader, s.buffer, uint64(remaining-16))
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			// 活写文件的末帧可能尚未完成, 不索引这一帧.
			return nil
		}
		if errors.Is(err, errFrameLimit) {
			// 无法验证超限帧, 跳过这个文件的剩余部分.
			s.partial = true
			return nil
		}
		if err != nil {
			return err
		}
		s.buffer = payload
		s.frames--
		if err := s.event(payload, path, offset+12); err != nil {
			return err
		}
		offset += int64(len(payload)) + 16
	}
}

func (s *imageScan) event(event []byte, path string, payloadOffset int64) error {
	var step int64
	var created time.Time
	var summary []byte
	var offset int
	if err := walkOffsets(event, func(field int, wire byte, data []byte, num uint64, at int) {
		if field == 1 && wire == 1 {
			wall := math.Float64frombits(num)
			if wall > -62135596800 && wall < 253402300800 {
				created = time.UnixMilli(int64(wall * 1000)).UTC()
			}
		}
		if field == 2 && wire == 0 {
			step = int64(num)
		}
		if field == 5 && wire == 2 {
			summary, offset = data, at
		}
	}); err != nil {
		return err
	}
	return walkOffsets(summary, func(field int, wire byte, value []byte, _ uint64, at int) {
		if field != 1 || wire != 2 || len(s.images) >= maxImageIndex {
			return
		}
		base := payloadOffset + int64(offset+at)
		s.value(value, func(tag string, index int, data []byte, at int) {
			if len(s.images) >= maxImageIndex {
				return
			}
			mime, config, ok := imageConfig(data)
			if ok {
				s.images = append(s.images, Image{Tag: tag, Step: step, Index: index, CreatedAt: created,
					Width: config.Width, Height: config.Height, MIME: mime,
					Ref: ImageRef{Path: path, Offset: base + int64(at), Size: len(data), Hash: sha256.Sum256(data)},
				})
			}
		})
	})
}

func (s *imageScan) value(value []byte, emit func(tag string, index int, data []byte, at int)) {
	var name, metadata, payload []byte
	var kind, offset int
	err := walkOffsets(value, func(field int, wire byte, data []byte, _ uint64, at int) {
		switch {
		case field == 1 && wire == 2:
			name = data
		case field == 9 && wire == 2:
			metadata = data
		case (field == 3 || field == 4 || field == 5 || field == 6 || field == 8) && wire == 2, field == 2 && wire == 5:
			// Summary.Value.value is a protobuf oneof, so the last member wins.
			kind, payload, offset = field, data, at
		}
	})
	if err != nil || len(name) == 0 || len(name) > maxImageTagBytes || !utf8.Valid(name) {
		return
	}
	tag := string(name)
	if metadata != nil {
		isImage, hasPlugin := imagePlugin(metadata)
		if hasPlugin && !isImage {
			delete(s.plugins, tag)
		}
		if isImage {
			if _, seen := s.plugins[tag]; seen || len(s.plugins) < maxImageTagItems {
				s.plugins[tag] = struct{}{}
			} else {
				s.partial = true
			}
		}
	}
	switch kind {
	case 4: // Summary.Image.encoded_image_string = 4.
		var encoded []byte
		var start int
		if walkOffsets(payload, func(field int, wire byte, data []byte, _ uint64, at int) {
			if field == 4 && wire == 2 {
				encoded, start = data, at
			}
		}) == nil {
			emit(tag, 0, encoded, offset+start)
		}
	case 8: // Summary.Value.tensor = 8, only the images plugin's DT_STRING vectors.
		if _, found := s.plugins[tag]; found {
			tensorImages(payload, func(index int, data []byte, at int) { emit(tag, index, data, offset+at) })
		}
	}
}

func imagePlugin(metadata []byte) (isImage, present bool) {
	var plugin []byte
	if walk(metadata, func(field int, wire byte, data []byte, _ uint64) {
		if field == 1 && wire == 2 {
			plugin = data
		}
	}) != nil {
		return false, true
	}
	if plugin == nil {
		return false, false
	}
	var name []byte
	if walk(plugin, func(field int, wire byte, data []byte, _ uint64) {
		if field == 1 && wire == 2 {
			name = data
		}
	}) != nil {
		return false, true
	}
	return bytes.Equal(name, []byte("images")), true
}

func tensorImages(tensor []byte, emit func(index int, data []byte, at int)) {
	var dtype uint64
	var shape []byte
	var content bool
	var count int
	var dims [2][]byte
	if walk(tensor, func(field int, wire byte, data []byte, num uint64) {
		switch {
		case field == 1 && wire == 0:
			dtype = num
		case field == 2 && wire == 2:
			shape = data
		case field == 4 && wire == 2:
			content = content || len(data) != 0
		case field == 8 && wire == 2:
			if count < len(dims) {
				dims[count] = data
			}
			count++
		}
	}) != nil || dtype != 7 || content || count < 3 || !tensorVector(shape, count) ||
		!dimensionString(dims[0]) || !dimensionString(dims[1]) {
		return
	}
	index := -2
	_ = walkOffsets(tensor, func(field int, wire byte, data []byte, _ uint64, at int) {
		if field == 8 && wire == 2 {
			if index >= 0 {
				emit(index, data, at)
			}
			index++
		}
	})
}

func tensorVector(shape []byte, count int) bool {
	var rank int
	var size, unknown uint64
	var bad bool
	err := walk(shape, func(field int, wire byte, data []byte, num uint64) {
		if field == 2 && wire == 2 {
			rank++
			if rank == 1 && walk(data, func(field int, wire byte, _ []byte, num uint64) {
				if field == 1 && wire == 0 {
					size = num
				}
			}) != nil {
				bad = true
			}
		}
		if field == 3 && wire == 0 {
			unknown = num
		}
	})
	return err == nil && !bad && unknown == 0 && rank == 1 && size == uint64(count)
}

func dimensionString(data []byte) bool {
	if len(data) < 1 || len(data) > 4 {
		return false
	}
	n := 0
	for _, ch := range data {
		if ch < '0' || ch > '9' {
			return false
		}
		n = n*10 + int(ch-'0')
	}
	return n > 0 && n <= maxImageSide
}

func imageConfig(data []byte) (string, image.Config, bool) {
	var config image.Config
	var mime string
	var err error
	if len(data) == 0 || len(data) > maxImageBytes {
		return "", config, false
	}
	switch {
	case bytes.HasPrefix(data, []byte("\x89PNG\r\n\x1a\n")):
		mime = "image/png"
		config, err = png.DecodeConfig(bytes.NewReader(data))
	case bytes.HasPrefix(data, []byte("\xff\xd8\xff")):
		mime = "image/jpeg"
		config, err = jpeg.DecodeConfig(bytes.NewReader(data))
	default:
		return "", config, false
	}
	ok := err == nil && config.Width > 0 && config.Height > 0 && config.Width <= maxImageSide && config.Height <= maxImageSide &&
		config.Width*config.Height <= maxImagePixels
	return mime, config, ok
}

// ReadImage only serves intact PNG/JPEG data from a previously indexed span.
func ReadImage(root *os.Root, ref ImageRef) ([]byte, string, error) {
	if ref.Size <= 0 || ref.Size > maxImageBytes || ref.Offset < 12 || ref.Offset > maxImageScan-int64(ref.Size) {
		return nil, "", fs.ErrInvalid
	}
	file, err := openEventFile(root, ref.Path)
	if err != nil {
		return nil, "", err
	}
	defer file.Close()
	data := make([]byte, ref.Size)
	if _, err := file.ReadAt(data, ref.Offset); err != nil {
		return nil, "", err
	}
	if sha256.Sum256(data) != ref.Hash {
		return nil, "", fmt.Errorf("tfevents: image changed since indexing")
	}
	mime, _, ok := imageConfig(data)
	if !ok {
		return nil, "", fs.ErrInvalid
	}
	return data, mime, nil
}
