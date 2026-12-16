package templates

import (
	"sync"
	"time"
)

const reloadInterval = time.Second

// Store publishes complete catalog snapshots. Failed reads keep the last good version.
type Store struct {
	mu        sync.Mutex
	catalog   *Catalog
	reloadErr error
	nextCheck time.Time
	load      func() (*Catalog, error)
}

func Open(catalogPath, projectRoot, dataRoot string, dataRoots ...string) (*Store, error) {
	roots := append([]string(nil), dataRoots...)
	read := func() (*Catalog, error) { return load(catalogPath, projectRoot, dataRoot, roots) }
	catalog, err := read()
	if err != nil {
		return nil, err
	}
	return &Store{catalog: catalog, load: read, nextCheck: time.Now().Add(reloadInterval)}, nil
}

// Current checks for edits at most once a second across listing and submission.
// Reading the small files directly also detects replacements that preserve mtime.
func (s *Store) Current() (*Catalog, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !time.Now().Before(s.nextCheck) {
		catalog, err := s.load()
		s.nextCheck = time.Now().Add(reloadInterval)
		s.reloadErr = err
		if err == nil {
			s.catalog = catalog
		}
	}
	return s.catalog, s.reloadErr
}
