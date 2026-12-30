//go:build cgo && !windows

package store

import _ "github.com/mattn/go-sqlite3"

// driverName is the CGO-backed SQLite driver used on non-Windows builds with a
// C compiler. Windows always uses the pure-Go driver so no C toolchain is
// needed there.
const driverName = "sqlite3"
