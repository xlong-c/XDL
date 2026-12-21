package api

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const deletionPrefix = ".dashboard-checkpoint-delete-"

var errDeletePath = errors.New("checkpoint must be a canonical relative path inside the run output")
var errDeleteLayout = errors.New("only regular files and standard XDL checkpoints without links or extra files can be deleted")
var errDeleteChanged = errors.New("checkpoint changed during deletion; refresh and try again")

func numericLoopback(address string) bool {
	host, _, err := net.SplitHostPort(address)
	return err == nil && net.ParseIP(host).IsLoopback()
}

func localAuthority(authority, defaultPort string) (string, string, bool) {
	host, port, err := net.SplitHostPort(authority)
	if err != nil {
		if strings.HasPrefix(authority, "[") && strings.HasSuffix(authority, "]") && net.ParseIP(authority[1:len(authority)-1]) != nil {
			host = authority[1 : len(authority)-1]
		} else if !strings.Contains(authority, ":") {
			host = authority
		} else {
			return "", "", false
		}
		port = defaultPort
	}
	if port == "" || strings.IndexFunc(port, func(r rune) bool { return r < '0' || r > '9' }) >= 0 {
		return "", "", false
	}
	number, err := strconv.ParseUint(port, 10, 16)
	if err != nil || !strings.EqualFold(host, "localhost") && !net.ParseIP(host).IsLoopback() {
		return "", "", false
	}
	return strings.ToLower(host), strconv.FormatUint(number, 10), true
}

func allowCheckpointDelete(request *http.Request, listenAddr string) bool {
	if _, _, ok := localAuthority(listenAddr, ""); !ok || !numericLoopback(request.RemoteAddr) {
		return false
	}
	if local, ok := request.Context().Value(http.LocalAddrContextKey).(net.Addr); ok && !numericLoopback(local.String()) {
		return false
	}
	origins := request.Header.Values("Origin")
	if len(origins) != 1 || strings.ContainsAny(origins[0], "?#%") {
		return false
	}
	origin, err := url.Parse(origins[0])
	scheme, defaultPort := "http", "80"
	if request.TLS != nil {
		scheme, defaultPort = "https", "443"
	}
	if err != nil || origin.Scheme != scheme || origin.User != nil || origin.Path != "" || origin.Host == "" {
		return false
	}
	host, port, ok := localAuthority(request.Host, defaultPort)
	originHost, originPort, originOK := localAuthority(origin.Host, defaultPort)
	return ok && originOK && port != "0" && host == originHost && port == originPort
}

func validCheckpointDeletePath(relative string) bool {
	if relative == "." || !fs.ValidPath(relative) || strings.ContainsAny(relative, "\\:\x00") || !filepath.IsLocal(filepath.FromSlash(relative)) {
		return false
	}
	for component := range strings.SplitSeq(relative, "/") {
		if strings.HasPrefix(strings.ToLower(component), deletionPrefix) || strings.TrimRight(component, ". ") != component {
			return false
		}
	}
	return true
}

// openPlainRoot rejects a replaced symlink or reparse point even in the run
// output path itself. Every directory is opened relative to a pinned parent;
// the Lstat/OpenRoot identity check rejects swaps rather than trusting a prior
// EvalSymlinks of an absolute path.
func openPlainRoot(directory string) (*os.Root, error) {
	if directory == "" {
		return nil, errDeletePath
	}
	abs, err := filepath.Abs(directory)
	if err != nil {
		return nil, err
	}
	volume := filepath.VolumeName(abs)
	base := volume + string(filepath.Separator)
	root, err := os.OpenRoot(base)
	if err != nil {
		return nil, err
	}
	trail := strings.TrimPrefix(abs, base)
	if trail == "" {
		root.Close()
		return nil, errDeletePath
	}
	for component := range strings.SplitSeq(filepath.ToSlash(trail), "/") {
		next, err := openPlainChild(root, component)
		root.Close()
		if err != nil {
			return nil, err
		}
		root = next
	}
	return root, nil
}

func openPlainChild(parent *os.Root, name string) (*os.Root, error) {
	info, err := parent.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() || !plainCheckpointEntry(info) {
		return nil, errDeleteLayout
	}
	child, err := parent.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	opened, err := child.Stat(".")
	if err != nil || !os.SameFile(info, opened) {
		child.Close()
		return nil, errDeleteChanged
	}
	return child, nil
}

// planCheckpointFiles enumerates only the flat layouts emitted by XDL's
// save_checkpoint. Unknown entries (including accelerator state), links, and
// ambiguous mixes of formats are not safe to delete automatically.
func planCheckpointFiles(parent *os.Root, name string) (fs.FileInfo, map[string]fs.FileInfo, error) {
	info, err := parent.Lstat(name)
	if err != nil {
		return nil, nil, err
	}
	if !plainCheckpointEntry(info) {
		return nil, nil, errDeleteLayout
	}
	if !os.SameFile(info, info) {
		return nil, nil, errDeleteChanged
	}
	if info.Mode().IsRegular() {
		return info, nil, nil
	}
	if !info.IsDir() {
		return nil, nil, errDeleteLayout
	}
	child, err := openPlainChild(parent, name)
	if err != nil {
		return nil, nil, err
	}
	defer child.Close()
	file, err := child.Open(".")
	if err != nil {
		return nil, nil, err
	}
	defer file.Close()
	entries, err := file.ReadDir(5)
	if err != nil || len(entries) == 0 || len(entries) > 3 {
		return nil, nil, errDeleteLayout
	}
	files := make(map[string]fs.FileInfo, len(entries))
	for _, entry := range entries {
		switch entry.Name() {
		case "checkpoint.pt", "model.safetensors", "meta.pt", "training-progress.json":
		default:
			return nil, nil, errDeleteLayout
		}
		entryInfo, err := child.Lstat(entry.Name())
		if err != nil || !entryInfo.Mode().IsRegular() || !plainCheckpointEntry(entryInfo) || !os.SameFile(entryInfo, entryInfo) {
			return nil, nil, errDeleteLayout
		}
		files[entry.Name()] = entryInfo
	}
	pt, st, meta := files["checkpoint.pt"] != nil, files["model.safetensors"] != nil, files["meta.pt"] != nil
	if !(pt && !st && !meta || !pt && st && meta) {
		return nil, nil, errDeleteLayout
	}
	return info, files, nil
}

func sameCheckpointInfo(a, b fs.FileInfo) bool {
	return os.SameFile(a, b) && a.Mode() == b.Mode() && a.Size() == b.Size() && a.ModTime().Equal(b.ModTime())
}

func (s *Server) deleteCheckpoint(ctx context.Context, run store.Run, relative string) (bool, error) {
	indexed, err := s.database.ArtifactCheckpointIndexed(ctx, run.ID, relative)
	if err != nil {
		return false, err
	}
	if !indexed {
		return false, store.ErrCheckpointNotIndexed
	}
	root, err := openPlainRoot(run.OutputDir)
	if err != nil {
		return false, err
	}
	defer root.Close()
	parent, err := checkpointParent(root, relative)
	if err != nil {
		return false, err
	}
	if parent != root {
		defer parent.Close()
	}
	name := path.Base(relative)
	info, files, err := planCheckpointFiles(parent, name)
	if err != nil {
		return false, err
	}
	selected := ""
	if sameOutputPath(run.OutputDir, run.CheckpointPath, relative) {
		selected = run.CheckpointPath
	}
	audit := store.Event{RunID: run.ID, Type: "artifact_deleted", CreatedAt: time.Now().UTC(), Reliable: true,
		Payload: map[string]any{"path": relative, "kind": "checkpoint"}}
	quarantine := deletionPrefix + rand.Text()
	staged := filepath.Join(quarantine, "artifact")
	moved := false
	stage := func() error {
		if err := parent.Mkdir(quarantine, 0o700); err != nil {
			return err
		}
		if err := parent.Rename(name, staged); err != nil {
			_ = parent.Remove(quarantine)
			return err
		}
		moved = true
		movedInfo, movedFiles, err := planCheckpointFiles(parent, staged)
		if err != nil || !sameCheckpointInfo(info, movedInfo) || len(files) != len(movedFiles) {
			return errDeleteChanged
		}
		for name, before := range files {
			if after := movedFiles[name]; after == nil || !sameCheckpointInfo(before, after) {
				return errDeleteChanged
			}
		}
		return nil
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	refersToCheckpoint := func(reference string) bool { return checkpointsOverlap(run.OutputDir, relative, reference) }
	id, err := s.database.DeleteCheckpoint(context.WithoutCancel(ctx), audit, relative, selected, refersToCheckpoint, stage)
	if err != nil {
		if moved {
			_, existsErr := parent.Lstat(name)
			if !errors.Is(existsErr, fs.ErrNotExist) {
				return false, fmt.Errorf("checkpoint transaction failed; original name is occupied, staged file retained in %s: %w", quarantine, err)
			}
			if restoreErr := parent.Rename(staged, name); restoreErr != nil {
				return false, fmt.Errorf("checkpoint transaction failed; staged file retained in %s: %w", quarantine, restoreErr)
			}
			_ = parent.Remove(quarantine)
		}
		return false, err
	}
	s.hub.Publish(events.Event{ID: id, RunID: audit.RunID, Type: audit.Type, CreatedAt: audit.CreatedAt, Payload: audit.Payload, Reliable: true})
	if err := purgeStagedCheckpoint(parent, staged, info, files); err != nil {
		log.Printf("delete checkpoint %s/%s: retained staged files in %s: %v", run.ID, relative, quarantine, err)
		return false, nil
	}
	if err := parent.Remove(quarantine); err != nil {
		log.Printf("delete checkpoint %s/%s: remove empty staging directory: %v", run.ID, relative, err)
	}
	return true, nil
}

func checkpointParent(root *os.Root, relative string) (*os.Root, error) {
	parent := root
	if directory := path.Dir(relative); directory != "." {
		for component := range strings.SplitSeq(directory, "/") {
			child, err := openPlainChild(parent, component)
			if parent != root {
				parent.Close()
			}
			if err != nil {
				return nil, err
			}
			parent = child
		}
	}
	return parent, nil
}

func purgeStagedCheckpoint(parent *os.Root, name string, info fs.FileInfo, files map[string]fs.FileInfo) error {
	if files != nil {
		root, err := openPlainChild(parent, name)
		if err != nil {
			return err
		}
		defer root.Close()
		opened, err := root.Stat(".")
		if err != nil || !sameCheckpointInfo(info, opened) {
			return errDeleteChanged
		}
		for name, before := range files {
			after, err := root.Lstat(name)
			if err != nil || !sameCheckpointInfo(before, after) {
				return errDeleteChanged
			}
			if err := root.Remove(name); err != nil {
				return err
			}
		}
		if err := root.Close(); err != nil {
			return err
		}
	}
	current, err := parent.Lstat(name)
	if err != nil || !os.SameFile(info, current) {
		return errDeleteChanged
	}
	return parent.Remove(name)
}

func sameOutputPath(output, checkpoint, relative string) bool {
	if checkpoint == "" {
		return false
	}
	if !filepath.IsAbs(checkpoint) {
		checkpoint = filepath.Join(output, checkpoint)
	}
	rel, err := filepath.Rel(filepath.Join(output, filepath.FromSlash(relative)), checkpoint)
	return err == nil && rel == "."
}

// A resume normally holds a checkpoint directory. Protect both that name and
// indexed files inside it; resolve aliases for comparison, never for removal.
func checkpointsOverlap(output, relative, reference string) bool {
	if reference == "" {
		return true // A legacy unfinished child without a usable source is ambiguous.
	}
	candidate := filepath.Join(output, filepath.FromSlash(relative))
	if !filepath.IsAbs(reference) {
		reference = filepath.Join(output, reference)
	}
	within := func(a, b string) bool {
		rel, err := filepath.Rel(a, b)
		return err == nil && filepath.IsLocal(rel)
	}
	if within(reference, candidate) || within(candidate, reference) {
		return true
	}
	refReal, refErr := filepath.EvalSymlinks(reference)
	candidateReal, candidateErr := filepath.EvalSymlinks(candidate)
	return refErr != nil || candidateErr != nil || within(refReal, candidateReal) || within(candidateReal, refReal)
}

func (s *Server) handleCheckpointDelete(writer http.ResponseWriter, request *http.Request, runID, relative string) {
	if !allowCheckpointDelete(request, s.cfg.ListenAddr) {
		writeCheckpointIssue(writer, http.StatusForbidden, "loopback_origin_required", "deletion requires a same-origin loopback request")
		return
	}
	if !validCheckpointDeletePath(relative) {
		writeCheckpointIssue(writer, http.StatusBadRequest, "invalid_artifact_path", errDeletePath.Error())
		return
	}
	purged := false
	err := s.manager.WithCheckpointLock(func() error {
		run, err := s.manager.Get(request.Context(), runID)
		if err != nil {
			return err
		}
		if !store.CheckpointTerminal(run.Status) {
			return store.ErrCheckpointRunActive
		}
		purged, err = s.deleteCheckpoint(request.Context(), run, relative)
		return err
	})
	switch {
	case err == nil:
		writeJSON(writer, http.StatusOK, map[string]any{"deleted": true, "disk_cleanup_complete": purged})
	case errors.Is(err, store.ErrCheckpointRunActive), errors.Is(err, store.ErrCheckpointInUse), errors.Is(err, errDeleteChanged):
		writeCheckpointIssue(writer, http.StatusConflict, "checkpoint_delete_conflict", err.Error())
	case errors.Is(err, errDeletePath), errors.Is(err, errDeleteLayout):
		writeCheckpointIssue(writer, http.StatusBadRequest, "checkpoint_delete_denied", err.Error())
	case errors.Is(err, store.ErrCheckpointNotIndexed), errors.Is(err, fs.ErrNotExist):
		writeCheckpointIssue(writer, http.StatusNotFound, "checkpoint_not_found", "indexed checkpoint was not found")
	default:
		log.Printf("delete checkpoint %s/%s: %v", runID, relative, err)
		writeCheckpointIssue(writer, http.StatusInternalServerError, "checkpoint_delete_failed", "unable to delete the indexed checkpoint")
	}
}

func writeCheckpointIssue(writer http.ResponseWriter, status int, code, message string) {
	issue := map[string]string{"code": code, "message": message, "path": "artifact"}
	writeJSON(writer, status, map[string]any{"error": issue, "issues": []any{issue}})
}
