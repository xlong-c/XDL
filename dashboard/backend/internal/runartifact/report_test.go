package runartifact

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
)

func TestReportFormatAcceptsOnlyTopLevelReports(t *testing.T) {
	for _, tc := range []struct {
		name, path, want string
	}{
		{"markdown", "reports/eval.md", "markdown"},
		{"json", "reports/metrics.json", "json"},
		{"uppercase", "reports/METRICS.JSON", "json"},
		{"nested", "reports/deep/eval.md", ""},
		{"wrong_root", "other/eval.md", ""},
		{"dot", "reports/../reports/eval.md", ""},
		{"backslash", `reports\eval.md`, ""},
		{"hidden", "reports/.md", "markdown"},
		{"text", "reports/eval.txt", ""},
		{"outside", "eval.md", ""},
		{"empty", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := ReportFormat(tc.path); got != tc.want {
				t.Fatalf("ReportFormat(%q) = %q, want %q", tc.path, got, tc.want)
			}
		})
	}
}

func TestOpenReportValidatesRegularFileAndSize(t *testing.T) {
	dir := t.TempDir()
	reports := filepath.Join(dir, "reports")
	if err := os.MkdirAll(reports, 0o755); err != nil {
		t.Fatal(err)
	}
	writeReport := func(name string, size int) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(reports, name), make([]byte, size), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeReport("ok.md", 5)
	writeReport("empty.md", 0)
	writeReport("huge.json", int(MaxReportBytes+1))
	writeReport("exact.md", int(MaxReportBytes))
	writeReport("note.txt", 3)
	if err := os.Mkdir(filepath.Join(reports, "folder.md"), 0o755); err != nil {
		t.Fatal(err)
	}
	outside := filepath.Join(dir, "secret.md")
	if err := os.WriteFile(outside, []byte("secret"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(reports, "link.md")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if err := os.Symlink(reports, filepath.Join(dir, "alias")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}

	file, info, err := OpenReport(dir, "reports/ok.md")
	if err != nil || info.Size() != 5 || !info.Mode().IsRegular() {
		t.Fatalf("valid report: info=%+v err=%v", info, err)
	}
	file.Close()
	if _, _, err := OpenReport(dir, "reports/exact.md"); err != nil {
		t.Fatalf("exact limit rejected: %v", err)
	}
	for _, tc := range []struct {
		path string
		want error
	}{
		{"reports/empty.md", ErrReportType},
		{"reports/note.txt", ErrReportType},
		{"reports/folder.md", ErrReportType},
		{"reports/link.md", ErrReportType},
		{"reports/missing.md", fs.ErrNotExist},
		{"reports/huge.json", ErrReportTooLarge},
		{"../secret.md", ErrReportPath},
		{"reports/../secret.md", ErrReportPath},
		{"alias/ok.md", ErrReportPath},
		{"reports/sub/ev.md", ErrReportPath},
		{"/abs.md", ErrReportPath},
	} {
		if _, _, err := OpenReport(dir, tc.path); !errors.Is(err, tc.want) {
			t.Fatalf("OpenReport(%q) = %v, want %v", tc.path, err, tc.want)
		}
	}
}
