package api

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/runartifact"
	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const runImageScanLimit = 1000

func indexRunArtifacts(ctx context.Context, database *store.Store, run store.Run) error {
	root, err := filepath.Abs(run.OutputDir)
	if err != nil {
		return err
	}
	directory, err := os.OpenRoot(root)
	if err != nil {
		return err
	}
	defer directory.Close()
	output := directory.FS()
	checkpoints, err := indexRunCheckpoints(ctx, database, run, root, output)
	if err != nil {
		return err
	}

	count := 0
	if err := fs.WalkDir(output, ".", func(relative string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if count >= runImageScanLimit {
			return fs.SkipAll
		}
		if entry.IsDir() {
			if strings.HasPrefix(entry.Name(), deletionPrefix) {
				return fs.SkipDir
			}
			if _, indexed := checkpoints[relative]; indexed {
				return fs.SkipDir
			}
			return nil
		}
		extension := runartifact.Extension(relative)
		if extension == "" || !entry.Type().IsRegular() {
			return nil
		}
		info, err := entry.Info()
		if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
			return nil
		}
		kind := "image"
		for _, component := range strings.Split(relative, "/") {
			if component == "previews" {
				kind = "preview"
				break
			}
		}
		count++
		size := info.Size()
		return database.RecordArtifact(ctx, store.Artifact{
			RunID: run.ID, Kind: kind, RelativePath: relative,
			CreatedAt: info.ModTime().UTC(), SizeBytes: &size,
			Metadata: map[string]any{"size_bytes": size, "extension": extension, "modified_at": info.ModTime().UTC().Format(time.RFC3339Nano)},
		})
	}); err != nil {
		return err
	}
	return indexRunReports(ctx, database, run, directory)
}

func indexRunCheckpoints(ctx context.Context, database *store.Store, run store.Run, root string, output fs.FS) (map[string]time.Time, error) {
	checkpoints := make(map[string]time.Time)
	index := func(relative string, info fs.FileInfo) (bool, error) {
		if _, indexed := checkpoints[relative]; indexed {
			return true, nil
		}
		entries, err := fs.ReadDir(output, relative)
		if err != nil {
			return false, err
		}
		for _, entry := range entries {
			name := strings.ToLower(entry.Name())
			if !entry.Type().IsRegular() || (name != "checkpoint.pt" && name != "model.safetensors") {
				continue
			}
			modified := info.ModTime().UTC()
			size := checkpointSize(output, relative)
			if err := database.RecordArtifact(ctx, store.Artifact{
				RunID: run.ID, Kind: "checkpoint", RelativePath: relative, CreatedAt: modified, SizeBytes: size,
				Metadata: map[string]any{"modified_at": modified.Format(time.RFC3339Nano), "size_bytes": size},
			}); err != nil {
				return false, err
			}
			checkpoints[relative] = modified
			return true, nil
		}
		return false, nil
	}

	// A worker-recorded checkpoint can live outside the default checkpoint directory.
	selected := ""
	if path := run.CheckpointPath; path != "" {
		if !filepath.IsAbs(path) {
			path = filepath.Join(root, path)
		}
		if relative, err := filepath.Rel(root, path); err == nil && relative != "." && filepath.IsLocal(relative) {
			relative = filepath.ToSlash(relative)
			if info, statErr := fs.Stat(output, relative); statErr == nil && info.IsDir() {
				valid, err := index(relative, info)
				if err != nil && !errors.Is(err, fs.ErrNotExist) {
					return nil, err
				}
				if valid {
					selected = run.CheckpointPath
				}
			} else if errors.Is(statErr, fs.ErrPermission) {
				return nil, statErr
			}
		}
	}

	latest, err := scanDefaultCheckpoints(ctx, output, root, checkpoints, index)
	if err != nil {
		return nil, err
	}
	if selected == "" {
		selected = latest
	}
	if selected != run.CheckpointPath {
		if err := database.RefreshCheckpointPath(ctx, run.ID, run.CheckpointPath, selected); err != nil {
			return nil, err
		}
	}
	return checkpoints, nil
}

func scanDefaultCheckpoints(ctx context.Context, output fs.FS, root string, checkpoints map[string]time.Time, index func(string, fs.FileInfo) (bool, error)) (string, error) {
	const defaultDir = "checkpoints"
	info, err := fs.Lstat(output, defaultDir)
	if errors.Is(err, fs.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", nil
	}
	var latest string
	var latestTime time.Time
	err = fs.WalkDir(output, defaultDir, func(relative string, entry fs.DirEntry, walkErr error) error {
		if errors.Is(walkErr, fs.ErrNotExist) {
			return nil
		}
		if walkErr != nil {
			return walkErr
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if relative == defaultDir || !entry.IsDir() {
			return nil
		}
		if strings.HasPrefix(entry.Name(), deletionPrefix) {
			return fs.SkipDir
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		valid, err := index(relative, info)
		if errors.Is(err, fs.ErrNotExist) {
			return fs.SkipDir
		}
		if err != nil || !valid {
			return err
		}
		if modified := checkpoints[relative]; latest == "" || modified.After(latestTime) {
			latest, latestTime = filepath.Join(root, filepath.FromSlash(relative)), modified
		}
		return fs.SkipDir
	})
	return latest, err
}

func checkpointSize(output fs.FS, directory string) *int64 {
	var size int64
	err := fs.WalkDir(output, directory, func(_ string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !entry.Type().IsRegular() {
			return nil
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		size += info.Size()
		return nil
	})
	if err != nil {
		return nil
	}
	return &size
}
