package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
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
	configPath := flag.String("config", "", "dashboard service JSON config (checkout defaults to ./dashboard/config.json)")
	bundledAssets := flag.String("bundled-assets", "", "wheel runtime asset directory (set by the Python launcher)")
	requireFrontend := flag.Bool("require-frontend", false, "require a built dashboard frontend on startup")
	host := flag.String("host", "", "override the loopback host (e.g. 127.0.0.1 or ::1)")
	port := flag.String("port", "", "override the TCP port (1-65535)")
	projectRoot := flag.String("project-root", "", "override the project root (relative to the current directory)")
	pythonExecutable := flag.String("python-executable", "", "override the Python executable path or command name")
	databasePath := flag.String("database-path", "", "override the SQLite path (relative to the project root)")
	outputRoot := flag.String("output-root", "", "override the run output directory (relative to the project root)")
	frontendDir := flag.String("frontend-dir", "", "override the frontend build directory (relative to the project root)")
	templateCatalog := flag.String("template-catalog", "", "override the template catalog (relative to the project root)")
	workflowCatalog := flag.String("workflow-catalog", "", "override the workflow catalog (relative to the project root)")
	flag.Parse()
	if flag.NArg() != 0 {
		log.Fatalf("unexpected positional argument: %q", flag.Arg(0))
	}
	defaults := config.Default()
	if *bundledAssets != "" {
		root, err := filepath.Abs(*bundledAssets)
		if err != nil {
			log.Fatalf("resolve bundled assets: %v", err)
		}
		*bundledAssets = root
		defaults.FrontendDir = filepath.Join(root, "frontend")
		defaults.TemplateCatalog = filepath.Join(root, "templates", "catalog.json")
		defaults.WorkflowCatalog = filepath.Join(filepath.Dir(root), "workflow", "node_catalog.json")
		if python := os.Getenv("XDL_DASHBOARD_PYTHON"); python != "" {
			defaults.PythonExecutable = python
		}
	} else if *configPath == "" {
		*configPath = "./dashboard/config.json"
	}
	cfg, err := config.LoadWithDefaults(*configPath, defaults, func(cfg *config.Config) error {
		if *host != "" || *port != "" {
			address, err := overrideListenAddr(cfg.ListenAddr, *host, *port)
			if err != nil {
				return err
			}
			cfg.ListenAddr = address
		}
		if *projectRoot != "" {
			root, err := filepath.Abs(*projectRoot)
			if err != nil {
				return fmt.Errorf("project-root: %w", err)
			}
			cfg.ProjectRoot = root
		}
		for target, value := range map[*string]string{
			&cfg.PythonExecutable: *pythonExecutable,
			&cfg.DatabasePath:     *databasePath,
			&cfg.OutputRoot:       *outputRoot,
			&cfg.FrontendDir:      *frontendDir,
			&cfg.TemplateCatalog:  *templateCatalog,
			&cfg.WorkflowCatalog:  *workflowCatalog,
		} {
			if value != "" {
				*target = value
			}
		}
		return nil
	})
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
	if *requireFrontend {
		index := filepath.Join(cfg.FrontendDir, "index.html")
		if info, err := os.Stat(index); err != nil || !info.Mode().IsRegular() {
			log.Fatalf("missing dashboard frontend: %s\n  cd dashboard/frontend && pnpm install && pnpm run build\n  Or set --frontend-dir to an existing build.", index)
		}
	}
	builtinTemplateRoot := ""
	if *bundledAssets != "" && cfg.TemplateCatalog == defaults.TemplateCatalog {
		builtinTemplateRoot = *bundledAssets
	}
	if err := serve(cfg, builtinTemplateRoot); err != nil {
		log.Fatal(err)
	}
}

func overrideListenAddr(address, host, port string) (string, error) {
	if port != "" {
		number, err := strconv.Atoi(port)
		if err != nil || number < 1 || number > 65535 {
			return "", fmt.Errorf("port must be an integer from 1 to 65535, got %q", port)
		}
		port = strconv.Itoa(number)
	}
	if host == "" || port == "" {
		configuredHost, configuredPort, err := net.SplitHostPort(address)
		if err != nil {
			return "", fmt.Errorf("listen_addr: %w", err)
		}
		if host == "" {
			host = configuredHost
		}
		if port == "" {
			port = configuredPort
		}
	}
	return net.JoinHostPort(host, port), nil
}

func serve(cfg config.Config, builtinTemplateRoot string) error {
	if runtime.GOOS == "windows" && len(cfg.AllowedRoots) == 0 {
		log.Printf("allowed_roots is empty; directory picker uses Windows local drives and the user home: %s (set allowed_roots to change browsable folders)", strings.Join(config.DefaultAllowedRoots(), ", "))
	}
	instance, err := service.Acquire(cfg.DatabasePath, cfg.ListenAddr)
	if err != nil {
		return fmt.Errorf("acquire dashboard instance: %w", err)
	}
	defer instance.Release()

	listener, err := net.Listen("tcp", cfg.ListenAddr)
	if err != nil {
		return fmt.Errorf("listen on %s: %w", cfg.ListenAddr, err)
	}
	defer listener.Close()

	database, err := store.Open(cfg.DatabasePath)
	if err != nil {
		return fmt.Errorf("open dashboard database: %w", err)
	}
	defer database.Close()
	var catalog *templates.Store
	if builtinTemplateRoot == "" {
		catalog, err = templates.Open(cfg.TemplateCatalog, cfg.ProjectRoot, cfg.DataRoot, cfg.DataRoots...)
	} else {
		catalog, err = templates.OpenBuiltin(cfg.TemplateCatalog, builtinTemplateRoot, cfg.DataRoot, cfg.DataRoots...)
	}
	if err != nil {
		return fmt.Errorf("load dashboard templates: %w", err)
	}
	workflowCatalog, err := workflow.LoadCatalog(cfg.WorkflowCatalog)
	if err != nil {
		return fmt.Errorf("load workflow node catalog: %w", err)
	}
	pythonExecutable, err := workflow.ResolvePythonExecutable(cfg.PythonExecutable)
	if err != nil {
		return fmt.Errorf("resolve python executable: %w", err)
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
	gpuProvider := system.NewGPUProvider(pythonExecutable)
	jobRunner := runner.New(cfg, database, hub)
	manager := queue.New(cfg, database, catalog, workflowCatalog, jobRunner, hub, gpuProvider)
	supervisors, err := supervisor.New(cfg, database)
	switch {
	case err == nil:
		manager.SetSupervisor(supervisors)
	case runtime.GOOS == "linux":
		return fmt.Errorf("initialise run supervisor: %w", err)
	default:
		// 非 Linux 没有 Linux 进程原语, 只提供非托管模式: Dashboard 可用, 训练不跨重启.
		log.Printf("WARNING: run supervision is unavailable on %s (%v); runs will not survive a dashboard restart", runtime.GOOS, err)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := manager.Recover(ctx); err != nil {
		return fmt.Errorf("recover dashboard runs: %w", err)
	}

	server, err := api.NewServer(cfg, database, manager, catalog, workflowCatalog, checker, hub)
	if err != nil {
		return fmt.Errorf("initialise dashboard server: %w", err)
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
	if err := httpServer.Serve(listener); err != nil && err != http.ErrServerClosed {
		return fmt.Errorf("dashboard server failed: %w", err)
	}
	return nil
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
