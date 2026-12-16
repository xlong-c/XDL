package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"syscall"
	"time"

	"github.com/xlong-c/xdl-dashboard/internal/api"
	"github.com/xlong-c/xdl-dashboard/internal/config"
	"github.com/xlong-c/xdl-dashboard/internal/events"
	"github.com/xlong-c/xdl-dashboard/internal/queue"
	"github.com/xlong-c/xdl-dashboard/internal/runner"
	"github.com/xlong-c/xdl-dashboard/internal/service"
	"github.com/xlong-c/xdl-dashboard/internal/store"
	"github.com/xlong-c/xdl-dashboard/internal/supervisor"
	"github.com/xlong-c/xdl-dashboard/internal/system"
	"github.com/xlong-c/xdl-dashboard/internal/templates"
	"github.com/xlong-c/xdl-dashboard/internal/workflow"
)

const shutdownTimeout = 15 * time.Second

func main() {
	// supervise 由已运行的主服务派生, 继承 run 锁与独立会话; 不解析服务配置.
	if len(os.Args) > 2 && os.Args[1] == "supervise" {
		if err := supervisor.Serve(os.Args[2]); err != nil {
			log.Fatalf("run supervisor failed: %v", err)
		}
		return
	}
	command := "run"
	if len(os.Args) > 1 && (os.Args[1] == "start" || os.Args[1] == "status" || os.Args[1] == "stop" || os.Args[1] == "paths") {
		command = os.Args[1]
		os.Args = append(os.Args[:1], os.Args[2:]...)
	}
	configPath := flag.String("config", "./dashboard/config.json", "dashboard service JSON config")
	flag.Parse()

	cfg, err := config.Load(*configPath)
	if err != nil {
		log.Fatalf("load dashboard config: %v", err)
	}
	switch command {
	case "status":
		runStatus(cfg)
		return
	case "stop":
		runStop(cfg)
		return
	case "paths":
		fmt.Printf("listen_addr\t%s\nlog_path\t%s\ninstance\t%s\n", cfg.ListenAddr, runLogPath(cfg), service.Path(cfg.DatabasePath))
		return
	}
	instance, err := service.Acquire(cfg.DatabasePath, cfg.ListenAddr)
	if err != nil {
		log.Fatalf("acquire dashboard instance: %v", err)
	}
	defer instance.Release()

	database, err := store.Open(cfg.DatabasePath)
	if err != nil {
		log.Fatalf("open dashboard database: %v", err)
	}
	defer database.Close()
	catalog, err := templates.Open(cfg.TemplateCatalog, cfg.ProjectRoot, cfg.DataRoot, cfg.DataRoots...)
	if err != nil {
		log.Fatalf("load dashboard templates: %v", err)
	}
	workflowCatalog, err := workflow.LoadCatalog(cfg.WorkflowCatalog)
	if err != nil {
		log.Fatalf("load workflow node catalog: %v", err)
	}
	pythonExecutable, err := workflow.ResolvePythonExecutable(cfg.PythonExecutable)
	if err != nil {
		log.Fatalf("resolve python executable: %v", err)
	}
	cfg.PythonExecutable = pythonExecutable
	checker := workflow.NewCompilerChecker(workflow.CompilerConfig{
		PythonExecutable: pythonExecutable,
		ProjectRoot:      cfg.ProjectRoot,
		DataRoot:         cfg.DataRoot,
		CatalogPath:      cfg.WorkflowCatalog,
		Timeout:          cfg.CompilerTimeout,
	})
	hub := events.NewHub(cfg.EventBuffer)
	gpuProvider := system.NewNVIDIAProvider("")
	jobRunner := runner.New(cfg, database, hub)
	manager := queue.New(cfg, database, catalog, workflowCatalog, jobRunner, hub, gpuProvider)
	supervisors, err := supervisor.New(cfg, database)
	switch {
	case err == nil:
		manager.SetSupervisor(supervisors)
	case runtime.GOOS == "linux":
		log.Fatalf("initialise run supervisor: %v", err)
	default:
		// 非 Linux 没有 Linux 进程原语, 只提供非托管模式: Dashboard 可用, 训练不跨重启.
		log.Printf("WARNING: run supervision is unavailable on %s (%v); runs will not survive a dashboard restart", runtime.GOOS, err)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := manager.Recover(ctx); err != nil {
		log.Fatalf("recover dashboard runs: %v", err)
	}

	server, err := api.NewServer(cfg, database, manager, catalog, workflowCatalog, checker, hub)
	if err != nil {
		log.Fatalf("initialise dashboard server: %v", err)
	}
	collector := system.NewCollector(cfg.SystemInterval, gpuProvider)
	server.StartSystemStream(ctx, collector, manager.ActiveProcessIDs)
	go manager.Run(ctx)
	server.SetReady(true)

	httpServer := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           server,
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       65 * time.Second,
	}
	go func() {
		<-ctx.Done()
		// 先冻结调度, 不触碰已交给 supervisor 的训练进程.
		manager.Freeze()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
		defer cancel()
		_ = httpServer.Shutdown(shutdownCtx)
	}()

	log.Printf("XDL dashboard listening on http://%s (instance pid %d)", cfg.ListenAddr, instance.Self.PID)
	if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("dashboard server failed: %v", err)
	}
}

func runLogPath(cfg config.Config) string {
	return filepath.Join(filepath.Dir(cfg.DatabasePath), "dashboard.log")
}

func runStatus(cfg config.Config) {
	state := service.Inspect(cfg.DatabasePath)
	switch state.Status {
	case "running":
		fmt.Printf("dashboard running: pid=%d addr=%s database=%s\n", state.Identity.PID, state.Identity.ListenAddr, cfg.DatabasePath)
	case "stale":
		fmt.Printf("dashboard stopped: stale instance file for pid %d; database=%s\n", state.Identity.PID, cfg.DatabasePath)
	default:
		fmt.Printf("dashboard stopped: database=%s\n", cfg.DatabasePath)
	}
}

func runStop(cfg config.Config) {
	identity, err := service.Stop(cfg.DatabasePath, shutdownTimeout)
	if err != nil {
		log.Fatalf("stop dashboard: %v", err)
	}
	fmt.Printf("dashboard stopped: pid=%d addr=%s\n", identity.PID, identity.ListenAddr)
}
