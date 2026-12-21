package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/xlong-c/xdl-dashboard/internal/templates"
)

const maxTemplateEditBody = 128 << 10

var errTemplateWorker = errors.New("template worker unavailable")

type templateEditRequest struct {
	Revision string `json:"revision"`
	YAML     string `json:"yaml"`
}

type templateListItem struct {
	templates.Definition
	EditableDefaultsYAML string `json:"editable_defaults_yaml,omitempty"`
}

func templateList(catalog *templates.Catalog) []templateListItem {
	definitions := catalog.List()
	items := make([]templateListItem, 0, len(definitions))
	for _, definition := range definitions {
		defaults, _ := definition.EditableDefaultsYAML()
		items = append(items, templateListItem{Definition: definition, EditableDefaultsYAML: defaults})
	}
	return items
}

func (s *Server) handleTemplateEdit(writer http.ResponseWriter, request *http.Request, path string) {
	id, action, hasAction := strings.Cut(path, "/")
	save := request.Method == http.MethodPut && !hasAction
	validate := request.Method == http.MethodPost && action == "validate"
	if id == "" || (!save && !validate) || strings.ContainsAny(id, "\\:") {
		writeError(writer, http.StatusNotFound, "not_found", "template edit endpoint not found")
		return
	}
	// Both local write features share the strict Origin, Host and actual peer
	// checks. A localhost-looking Origin alone does not authorize the request.
	if !allowCheckpointDelete(request, s.cfg.ListenAddr) {
		writeError(writer, http.StatusForbidden, "loopback_origin_required", "template editing requires a same-origin loopback request")
		return
	}
	var input templateEditRequest
	decoder := json.NewDecoder(http.MaxBytesReader(writer, request.Body, maxTemplateEditBody))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&input); err != nil {
		writeError(writer, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	if err := decoder.Decode(new(json.RawMessage)); err != io.EOF || strings.TrimSpace(input.Revision) == "" || strings.TrimSpace(input.YAML) == "" {
		writeError(writer, http.StatusBadRequest, "invalid_request", "expected one JSON object with revision and YAML defaults")
		return
	}
	result, err := s.catalog.Edit(request.Context(), id, input.Revision, input.YAML, save, s.validateTemplateSource)
	switch {
	case errors.Is(err, templates.ErrTemplateNotFound):
		writeError(writer, http.StatusNotFound, "template_not_found", err.Error())
	case errors.Is(err, templates.ErrTemplateChanged):
		writeError(writer, http.StatusConflict, "template_changed", err.Error())
	case errors.Is(err, templates.ErrTemplateNotEditable):
		writeError(writer, http.StatusForbidden, "template_not_editable", err.Error())
	case errors.Is(err, templates.ErrInvalidEdit):
		writeError(writer, http.StatusBadRequest, "template_invalid", err.Error())
	case errors.Is(err, errTemplateWorker):
		writeError(writer, http.StatusServiceUnavailable, "worker_unavailable", err.Error())
	case err != nil:
		writeError(writer, http.StatusInternalServerError, "template_edit_failed", "could not complete template edit")
	default:
		writer.Header().Set("Cache-Control", "no-store")
		writeJSON(writer, http.StatusOK, result)
	}
}

func (s *Server) validateTemplateSource(ctx context.Context, source string, parameters map[string]any, allowedPaths []string) error {
	raw, err := s.workerCall(ctx, map[string]any{
		"action": "validate_template", "source": source, "overrides": parameters, "allowed_paths": allowedPaths,
	})
	if err != nil {
		return fmt.Errorf("%w: %v", errTemplateWorker, err)
	}
	var result struct {
		OK      *bool  `json:"ok"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal(raw, &result); err != nil || result.OK == nil {
		return errTemplateWorker
	}
	if !*result.OK {
		if result.Message == "" {
			return errTemplateWorker
		}
		return fmt.Errorf("%w: %s", templates.ErrInvalidEdit, result.Message)
	}
	return nil
}
