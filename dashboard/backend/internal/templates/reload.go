package templates

import (
	"path/filepath"
	"sync"
	"time"
)

const reloadInterval = time.Second

// Store publishes complete catalog snapshots. Failed reads keep the last good version.
type Store struct {
	mu          sync.Mutex
	catalog     *Catalog
	reloadErr   error
	nextCheck   time.Time
	load        func() (*Catalog, error)
	catalogPath string
	projectRoot string
	readOnly    bool
}

func Open(catalogPath, projectRoot, dataRoot string, dataRoots ...string) (*Store, error) {
	return open(catalogPath, projectRoot, dataRoot, false, dataRoots)
}

// OpenBuiltin reads template definitions and source configs shipped in the wheel.
func OpenBuiltin(catalogPath, sourceRoot, dataRoot string, dataRoots ...string) (*Store, error) {
	return open(catalogPath, sourceRoot, dataRoot, true, dataRoots)
}

func open(catalogPath, projectRoot, dataRoot string, readOnly bool, dataRoots []string) (*Store, error) {
	var err error
	if catalogPath, err = filepath.Abs(catalogPath); err != nil {
		return nil, err
	}
	if projectRoot, err = filepath.Abs(projectRoot); err != nil {
		return nil, err
	}
	roots := append([]string(nil), dataRoots...)
	read := func() (*Catalog, error) { return load(catalogPath, projectRoot, dataRoot, roots) }
	catalog, err := read()
	if err != nil {
		return nil, err
	}
	return &Store{catalog: catalog, load: read, nextCheck: time.Now().Add(reloadInterval), catalogPath: catalogPath, projectRoot: projectRoot, readOnly: readOnly}, nil
}

// Current checks for edits at most once a second across listing and submission.
// Reading the small files directly also detects replacements that preserve mtime.
func (s *Store) Current() (*Catalog, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !time.Now().Before(s.nextCheck) {
		s.reload()
	}
	return s.catalog, s.reloadErr
}

// reload requires mu and keeps the last valid snapshot on failure.
func (s *Store) reload() {
	catalog, err := s.load()
	s.nextCheck = time.Now().Add(reloadInterval)
	s.reloadErr = err
	if err == nil {
		s.catalog = catalog
	}
}
