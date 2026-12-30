//go:build !cgo || windows

package store

import _ "modernc.org/sqlite"

// driverName is the pure-Go SQLite driver. It is the default on Windows and on
// any platform built with CGO_ENABLED=0.
const driverName = "sqlite"
