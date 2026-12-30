//go:build !windows

package config

import "os"

// DefaultAllowedRoots 返回 allowed_roots 为空时可浏览的候选根. 非 Windows
// 平台保持 HOME, /mnt 与 /tmp; 不存在的路径会在 projects.AllowedRoots 中被过滤.
func DefaultAllowedRoots() []string {
	candidates := make([]string, 0, 3)
	if home, err := os.UserHomeDir(); err == nil {
		candidates = append(candidates, home)
	}
	return append(candidates, "/mnt", "/tmp")
}
