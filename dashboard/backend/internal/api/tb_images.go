package api

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io/fs"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/xlong-c/xdl-dashboard/internal/tbreader"
)

const tbImagePrefix = "/api/tb/image/"

type tbImageAccess struct {
	keyOnce sync.Once
	key     [32]byte
	scan    sync.Mutex
}

type tbImageToken struct {
	Dir string            `json:"d"`
	Ref tbreader.ImageRef `json:"r"`
}

func (a *tbImageAccess) mac(payload []byte) []byte {
	a.keyOnce.Do(func() { rand.Read(a.key[:]) })
	h := hmac.New(sha256.New, a.key[:])
	h.Write(payload)
	return h.Sum(nil)
}

func (a *tbImageAccess) url(token tbImageToken) string {
	payload, _ := json.Marshal(token) // Only strings, integers and a byte array.
	return tbImagePrefix + base64.RawURLEncoding.EncodeToString(append(payload, a.mac(payload)...))
}

func (a *tbImageAccess) decode(value string) (tbImageToken, bool) {
	var token tbImageToken
	if len(value) > 8192 {
		return token, false
	}
	blob, err := base64.RawURLEncoding.Strict().DecodeString(value)
	if err != nil || len(blob) <= sha256.Size {
		return token, false
	}
	payload, mac := blob[:len(blob)-sha256.Size], blob[len(blob)-sha256.Size:]
	if !hmac.Equal(mac, a.mac(payload)) {
		return token, false
	}
	err = json.Unmarshal(payload, &token)
	return token, err == nil
}

func (s *Server) handleTBImages(writer http.ResponseWriter, request *http.Request) {
	query := request.URL.Query()
	run := query.Get("run")
	if len(run) > 1024 || !filepath.IsLocal(run) || filepath.Base(run) != run || run == "." || !utf8.ValidString(run) || strings.ContainsRune(run, 0) {
		writeError(writer, http.StatusBadRequest, "invalid_tb_run", "run must name a TensorBoard pseudo-run")
		return
	}
	dir, root, ok := s.tbRequestDir(writer, query.Get("dir"))
	if !ok {
		return
	}
	defer root.Close()
	if !s.tbImages.scan.TryLock() {
		writer.Header().Set("Retry-After", "1")
		writeError(writer, http.StatusServiceUnavailable, "tb_images_busy", "Another TensorBoard image scan is in progress; retry shortly")
		return
	}
	images, truncated, err := tbreader.ReadImages(request.Context(), root, filepath.Base(dir), run)
	s.tbImages.scan.Unlock()
	if errors.Is(err, fs.ErrNotExist) {
		writeError(writer, http.StatusNotFound, "tb_run_not_found", "TensorBoard run not found")
		return
	}
	if err != nil {
		writeError(writer, http.StatusUnprocessableEntity, "tb_images_read_failed", "Unable to read TensorBoard image records")
		return
	}
	type artifact struct {
		Kind      string         `json:"kind"`
		Path      string         `json:"path"`
		CreatedAt string         `json:"created_at"`
		SizeBytes int            `json:"size_bytes"`
		URL       string         `json:"url"`
		Metadata  map[string]any `json:"metadata"`
	}
	artifacts := make([]artifact, 0, len(images))
	for i, image := range images {
		extension := ".png"
		if image.MIME == "image/jpeg" {
			extension = ".jpg"
		}
		// This is a unique gallery label, not a downloadable filesystem path.
		tag := strings.NewReplacer("/", " · ", "\\", " · ").Replace(image.Tag)
		label := strconv.Itoa(i+1) + " · " + tag + " · " + strconv.Itoa(image.Index+1) + extension
		url := s.tbImages.url(tbImageToken{Dir: dir, Ref: image.Ref})
		if len(url)-len(tbImagePrefix) > 8192 {
			truncated = true
			continue
		}
		created := ""
		if !image.CreatedAt.IsZero() {
			created = image.CreatedAt.Format(time.RFC3339Nano)
		}
		artifacts = append(artifacts, artifact{Kind: "image", Path: label, CreatedAt: created, SizeBytes: image.Ref.Size,
			URL: url, Metadata: map[string]any{"global_step": image.Step, "tag": image.Tag, "image_index": image.Index,
				"width": image.Width, "height": image.Height, "mime_type": image.MIME}})
	}
	writer.Header().Set("Cache-Control", "no-store")
	writeJSON(writer, http.StatusOK, map[string]any{"artifacts": artifacts, "truncated": truncated})
}

func (s *Server) handleTBImage(writer http.ResponseWriter, value string) {
	notFound := func() {
		writeError(writer, http.StatusNotFound, "tb_image_not_found", "TensorBoard image not found; reload its image list")
	}
	writer.Header().Set("Cache-Control", "no-store")
	token, ok := s.tbImages.decode(value)
	if !ok {
		notFound()
		return
	}
	_, root, err := s.tbOpenDir(token.Dir)
	if err != nil {
		notFound()
		return
	}
	defer root.Close()
	data, mime, err := tbreader.ReadImage(root, token.Ref)
	if err != nil {
		notFound()
		return
	}
	writer.Header().Set("Content-Type", mime)
	writer.Header().Set("Content-Length", strconv.Itoa(len(data)))
	_, _ = writer.Write(data)
}
