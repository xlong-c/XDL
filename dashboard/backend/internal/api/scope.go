package api

import (
	"errors"
	"net/http"
	"strings"

	"github.com/xlong-c/xdl-dashboard/internal/store"
)

const projectHeader = "X-XDL-Project"
const experimentHeader = "X-XDL-Experiment"

type scopeError struct {
	status  int
	code    string
	message string
}

func (e *scopeError) Error() string { return e.message }

type requestScope struct {
	ProjectID    string
	ExperimentID string
}

func (scope requestScope) includesRun(run store.Run) bool {
	if run.ProjectID != scope.ProjectID {
		return false
	}
	return scope.ExperimentID == "" || run.ExperimentID == scope.ExperimentID
}

func (scope requestScope) includesWorkflow(item store.Workflow) bool {
	if item.ProjectID != scope.ProjectID {
		return false
	}
	return scope.ExperimentID == "" || item.ExperimentID == scope.ExperimentID
}

// requestScope 解析显式作用域; 缺省时只读写默认项目, 保持旧接口兼容.
func (s *Server) requestScope(request *http.Request) (requestScope, error) {
	projectID := strings.TrimSpace(request.URL.Query().Get("project_id"))
	if projectID == "" {
		projectID = strings.TrimSpace(request.Header.Get(projectHeader))
	}
	if projectID == "" {
		projectID = store.DefaultProjectID
	}
	if _, err := s.database.GetProject(request.Context(), projectID); err != nil {
		if errors.Is(err, store.ErrProjectNotFound) {
			return requestScope{}, &scopeError{status: http.StatusNotFound, code: "project_not_found", message: "project not found"}
		}
		return requestScope{}, err
	}
	experimentID := strings.TrimSpace(request.URL.Query().Get("experiment_id"))
	if experimentID == "" {
		experimentID = strings.TrimSpace(request.Header.Get(experimentHeader))
	}
	if experimentID != "" {
		experiment, err := s.database.GetExperiment(request.Context(), experimentID)
		if err != nil || experiment.ProjectID != projectID {
			return requestScope{}, &scopeError{status: http.StatusNotFound, code: "experiment_not_found", message: "experiment not found in the selected project"}
		}
	}
	return requestScope{ProjectID: projectID, ExperimentID: experimentID}, nil
}

func writeScopeError(writer http.ResponseWriter, err error) {
	var scoped *scopeError
	if errors.As(err, &scoped) {
		writeError(writer, scoped.status, scoped.code, scoped.message)
		return
	}
	writeError(writer, http.StatusInternalServerError, "scope_failed", err.Error())
}

// scopePath 为前端请求附加项目与实验查询参数.
func scopePath(path string, projectID, experimentID string) string {
	separator := "?"
	if strings.Contains(path, "?") {
		separator = "&"
	}
	values := make([]string, 0, 2)
	if projectID != "" {
		values = append(values, "project_id="+projectID)
	}
	if experimentID != "" {
		values = append(values, "experiment_id="+experimentID)
	}
	if len(values) == 0 {
		return path
	}
	return path + separator + strings.Join(values, "&")
}
