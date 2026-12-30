//go:build windows

package config

import (
	"fmt"
	"os"

	"golang.org/x/sys/windows"
)

// DefaultAllowedRoots 返回 allowed_roots 为空时可浏览的候选根. Windows 下列出
// 本机固定磁盘和可移动磁盘的盘符根 (如 C:\, D:\), 并附带当前用户 HOME;
// 网络映射盘不默认开放, 需要时显式写入 allowed_roots.
func DefaultAllowedRoots() []string {
	candidates := make([]string, 0, 8)
	if home, err := os.UserHomeDir(); err == nil {
		candidates = append(candidates, home)
	}
	mask, err := windows.GetLogicalDrives()
	if err != nil {
		return candidates
	}
	for index := 0; index < 26; index++ {
		if mask&(1<<uint(index)) == 0 {
			continue
		}
		root := fmt.Sprintf("%c:\\", 'A'+index)
		pointer, err := windows.UTF16PtrFromString(root)
		if err != nil {
			continue
		}
		switch windows.GetDriveType(pointer) {
		case windows.DRIVE_FIXED, windows.DRIVE_REMOVABLE:
			candidates = append(candidates, root)
		}
	}
	return candidates
}
