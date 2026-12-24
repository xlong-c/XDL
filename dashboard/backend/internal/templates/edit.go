package templates

import (
	"bytes"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"strings"

	"gopkg.in/yaml.v3"
)

var (
	ErrTemplateChanged     = errors.New("template changed; reload the catalog before editing")
	ErrTemplateNotFound    = errors.New("template is not registered")
	ErrTemplateNotEditable = errors.New("template is not an editable YAML file in the configured catalog directory")
	ErrInvalidEdit         = errors.New("invalid template defaults")
)

type EditResult struct {
	Template Definition `json:"template"`
	YAML     string     `json:"yaml"`
}

type ValidateSource func(ctx context.Context, source string, parameters map[string]any, allowedPaths []string) error

// Edit changes only fields[].default in an existing registered definition.
// Validate-only and save run exactly the same preflight; only save can write.
func (s *Store) Edit(ctx context.Context, id, revision, input string, save bool, validate ValidateSource) (EditResult, error) {
	var result EditResult
	if s.readOnly {
		return result, ErrTemplateNotEditable
	}
	s.mu.Lock()
	_, _, previouslyRegistered := s.catalog.Get(id)
	s.reload()
	catalog, reloadErr := s.catalog, s.reloadErr
	s.mu.Unlock()
	definition, item, found := catalog.Get(id)
	if !found {
		if previouslyRegistered {
			return result, ErrTemplateChanged
		}
		return result, ErrTemplateNotFound
	}
	if reloadErr != nil || revision != definition.Revision {
		return result, ErrTemplateChanged
	}
	root, name, mode, err := s.editTarget(item, catalog.definitionYAML[id], catalog.sources[id])
	if err != nil {
		return result, err
	}
	defer root.Close()
	edits, err := parseDefaultEdits(input)
	if err != nil {
		return result, fmt.Errorf("%w: %v", ErrInvalidEdit, err)
	}
	fields := make(map[string]Field, len(definition.Fields))
	for _, field := range definition.Fields {
		fields[field.Path] = field
	}
	for path, value := range edits {
		field, present := fields[path]
		if !present || !contains(item.AllowedOverride, path) || !editableDefaultPath(path) {
			return result, fmt.Errorf("%w: field %q is not editable", ErrInvalidEdit, path)
		}
		if value != nil {
			if err := validateField(field, value); err != nil {
				return result, fmt.Errorf("%w: field %q: %v", ErrInvalidEdit, path, err)
			}
		}
		if reflect.DeepEqual(value, field.Default) {
			delete(edits, path)
		}
	}
	encoded := catalog.definitionYAML[id]
	if len(edits) > 0 {
		encoded, err = editDefinitionYAML(encoded, edits)
		if err != nil {
			return result, fmt.Errorf("%w: %v", ErrInvalidEdit, err)
		}
		var modified Definition
		if err := decodeYAML(encoded, &modified); err != nil {
			return result, fmt.Errorf("%w: %v", ErrInvalidEdit, err)
		}
		modified.SourceConfig = item.SourceConfig
		modified.RequiresGPU = item.RequiresGPU
		if err := validateDefinition(modified, item); err != nil {
			return result, fmt.Errorf("%w: %v", ErrInvalidEdit, err)
		}
		definition = modified
	}
	definition.Revision = definitionRevision(item, encoded, catalog.sources[id])
	candidate := *catalog
	candidate.definitions = maps.Clone(catalog.definitions)
	candidate.definitions[id] = definition
	parameters, err := candidate.ValidateParameters(id, nil)
	if err != nil {
		return result, fmt.Errorf("%w: %v", ErrInvalidEdit, err)
	}
	if err := validate(ctx, string(catalog.sources[id]), parameters, item.AllowedOverride); err != nil {
		return result, err
	}
	preview, err := definition.EditableDefaultsYAML()
	if err != nil {
		return result, err
	}
	if !save {
		definition.Revision = revision
		return EditResult{Template: definition, YAML: preview}, nil
	}

	// The Python worker runs without holding the catalog lock. Re-read from disk
	// before committing (even within the usual reload interval).
	s.mu.Lock()
	defer s.mu.Unlock()
	s.reload()
	current, _, found := s.catalog.Get(id)
	if !found || s.reloadErr != nil || current.Revision != revision {
		return result, ErrTemplateChanged
	}
	finalRoot, _, finalMode, err := s.editTarget(item, catalog.definitionYAML[id], catalog.sources[id])
	if err != nil {
		return result, ErrTemplateChanged
	}
	defer finalRoot.Close()
	before, err1 := root.Stat(".")
	after, err2 := finalRoot.Stat(".")
	if err1 != nil || err2 != nil || !os.SameFile(before, after) || mode != finalMode {
		return result, ErrTemplateChanged
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if len(edits) > 0 {
		if err := writeDefinition(finalRoot, name, mode, catalog.definitionYAML[id], encoded); err != nil {
			return result, err
		}
		// Publish from the last good read plus the exact committed bytes. Do not
		// lose concurrent changes to other templates or wait for a polling tick.
		latest := *s.catalog
		latest.definitionYAML = maps.Clone(latest.definitionYAML)
		latest.definitionYAML[id] = encoded
		latest.definitions = maps.Clone(latest.definitions)
		latest.definitions[id] = definition
		s.catalog = &latest
	}
	return EditResult{Template: definition, YAML: preview}, nil
}

// EditableDefaultsYAML renders only the scalar defaults accepted by Edit.
func (definition Definition) EditableDefaultsYAML() (string, error) {
	defaults := map[string]any{}
	for _, field := range definition.Fields {
		if editableDefaultPath(field.Path) {
			defaults[field.Path] = field.Default
		}
	}
	preview, err := yaml.Marshal(defaults)
	return string(preview), err
}

func parseDefaultEdits(input string) (map[string]any, error) {
	var node yaml.Node
	if err := decodeYAML([]byte(input), &node); err != nil {
		return nil, err
	}
	if len(node.Content) != 1 || node.Content[0].Kind != yaml.MappingNode || node.Content[0].ShortTag() != "!!map" || node.Content[0].Anchor != "" {
		return nil, errors.New("expected a YAML mapping of field paths to scalar defaults")
	}
	result := map[string]any{}
	entries := node.Content[0].Content
	for i := 0; i < len(entries); i += 2 {
		key, value := entries[i], entries[i+1]
		if key.Kind != yaml.ScalarNode || key.ShortTag() != "!!str" || key.Anchor != "" {
			return nil, errors.New("field paths must be literal strings")
		}
		if _, exists := result[key.Value]; exists {
			return nil, fmt.Errorf("duplicate field %q", key.Value)
		}
		if value.Kind != yaml.ScalarNode || value.Anchor != "" || value.Style&yaml.TaggedStyle != 0 {
			return nil, fmt.Errorf("field %q must have a literal scalar default", key.Value)
		}
		switch value.ShortTag() {
		case "!!str", "!!bool", "!!int", "!!float", "!!null":
		default:
			return nil, fmt.Errorf("field %q has an unsupported scalar type", key.Value)
		}
		var scalar any
		if err := value.Decode(&scalar); err != nil {
			return nil, err
		}
		if text, ok := scalar.(string); ok && (strings.Contains(text, "${") || text == "???" || strings.ContainsRune(text, 0)) {
			return nil, fmt.Errorf("field %q cannot contain interpolation, a missing value, or NUL", key.Value)
		}
		result[key.Value] = scalar
	}
	return result, nil
}

func editableDefaultPath(path string) bool {
	if strings.ContainsAny(path, "[]$\\/") {
		return false
	}
	for part := range strings.SplitSeq(strings.ToLower(path), ".") {
		switch part {
		case "", "target", "_target_", "module", "modules", "class_path", "ref", "refs", "reference", "references", "xdl", "config_version":
			return false
		}
	}
	return true
}

// editDefinitionYAML preserves the other YAML nodes, including trusted metadata
// unknown to the public Definition struct and comments on existing fields.
func editDefinitionYAML(original []byte, edits map[string]any) ([]byte, error) {
	var document yaml.Node
	if err := decodeYAML(original, &document); err != nil {
		return nil, err
	}
	if hasYAMLReferences(&document) {
		return nil, errors.New("definitions with YAML anchors or aliases are not editable")
	}
	fields := mappingValue(document.Content[0], "fields")
	if fields == nil || fields.Kind != yaml.SequenceNode {
		return nil, errors.New("definition has no editable fields list")
	}
	updated := 0
	for _, field := range fields.Content {
		key := mappingValue(field, "path")
		if key == nil || key.Kind != yaml.ScalarNode {
			continue
		}
		value, ok := edits[key.Value]
		if !ok {
			continue
		}
		var scalar yaml.Node
		if err := scalar.Encode(value); err != nil {
			return nil, err
		}
		if previous := mappingValue(field, "default"); previous != nil {
			if previous.Kind != yaml.ScalarNode || previous.Anchor != "" {
				return nil, fmt.Errorf("field %q has a non-literal default", key.Value)
			}
			previous.Tag, previous.Value, previous.Style = scalar.Tag, scalar.Value, scalar.Style
		} else {
			field.Content = append(field.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "default"}, &scalar)
		}
		updated++
	}
	if updated != len(edits) {
		return nil, errors.New("definition contains non-editable field entries")
	}
	var buf bytes.Buffer
	encoder := yaml.NewEncoder(&buf)
	encoder.SetIndent(2)
	if err := encoder.Encode(&document); err != nil {
		return nil, err
	}
	if err := encoder.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func mappingValue(node *yaml.Node, key string) *yaml.Node {
	if node.Kind == yaml.MappingNode {
		for i := 0; i < len(node.Content); i += 2 {
			if k := node.Content[i]; k.Kind == yaml.ScalarNode && k.ShortTag() == "!!str" && k.Value == key {
				return node.Content[i+1]
			}
		}
	}
	return nil
}

func hasYAMLReferences(node *yaml.Node) bool {
	if node.Kind == yaml.AliasNode || node.Anchor != "" {
		return true
	}
	for _, child := range node.Content {
		if hasYAMLReferences(child) {
			return true
		}
	}
	return false
}

func (s *Store) editTarget(item CatalogItem, expected, source []byte) (*os.Root, string, fs.FileMode, error) {
	if !filepath.IsLocal(item.SourceConfig) {
		return nil, "", 0, ErrTemplateNotEditable
	}
	project, err := os.OpenRoot(s.projectRoot)
	if err != nil {
		return nil, "", 0, ErrTemplateNotEditable
	}
	defer project.Close()
	sourceInfo, err := project.Stat(item.SourceConfig)
	if err != nil || !sourceInfo.Mode().IsRegular() {
		return nil, "", 0, ErrTemplateNotEditable
	}
	currentSource, err := project.ReadFile(item.SourceConfig)
	if err != nil || !bytes.Equal(currentSource, source) {
		return nil, "", 0, ErrTemplateChanged
	}

	catalogDir := filepath.Dir(s.catalogPath)
	path, err := safeProjectPath(filepath.Dir(catalogDir), item.Definition)
	if err != nil {
		return nil, "", 0, ErrTemplateNotEditable
	}
	name, err := filepath.Rel(catalogDir, path)
	ext := strings.ToLower(filepath.Ext(name))
	if err != nil || !filepath.IsLocal(name) || strings.Contains(name, ":") || (ext != ".yaml" && ext != ".yml") {
		return nil, "", 0, ErrTemplateNotEditable
	}
	// os.Root prevents filesystem links below the trusted catalog directory
	// from widening the write scope, including during temp-file replacement.
	trusted, err := os.OpenRoot(catalogDir)
	if err != nil {
		return nil, "", 0, ErrTemplateNotEditable
	}
	defer trusted.Close()
	root, err := trusted.OpenRoot(filepath.Dir(name))
	if err != nil {
		return nil, "", 0, ErrTemplateNotEditable
	}
	name = filepath.Base(name)
	info, err := root.Lstat(name)
	if err != nil || !info.Mode().IsRegular() || os.SameFile(sourceInfo, info) {
		root.Close()
		return nil, "", 0, ErrTemplateNotEditable
	}
	data, err := root.ReadFile(name)
	if err != nil || !bytes.Equal(data, expected) {
		root.Close()
		return nil, "", 0, ErrTemplateChanged
	}
	return root, name, info.Mode(), nil
}

func writeDefinition(root *os.Root, name string, mode fs.FileMode, expected, data []byte) error {
	temp := filepath.Join(filepath.Dir(name), ".dashboard-template-"+rand.Text()+".tmp")
	f, err := root.OpenFile(temp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode.Perm())
	if err != nil {
		return err
	}
	defer root.Remove(temp)
	err = f.Chmod(mode.Perm())
	if err == nil {
		_, err = f.Write(data)
	}
	if err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	info, err := root.Lstat(name)
	if err != nil || !info.Mode().IsRegular() || mode != info.Mode() {
		return ErrTemplateChanged
	}
	current, err := root.ReadFile(name)
	if err != nil || !bytes.Equal(current, expected) {
		return ErrTemplateChanged
	}
	return root.Rename(temp, name)
}
