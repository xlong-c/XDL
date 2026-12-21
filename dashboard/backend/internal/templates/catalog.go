package templates

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"
)

type Field struct {
	Path     string   `yaml:"path" json:"path"`
	Type     string   `yaml:"type" json:"type"`
	Label    string   `yaml:"label" json:"label"`
	Default  any      `yaml:"default,omitempty" json:"default,omitempty"`
	Min      any      `yaml:"min,omitempty" json:"min,omitempty"`
	Max      any      `yaml:"max,omitempty" json:"max,omitempty"`
	Required bool     `yaml:"required,omitempty" json:"required,omitempty"`
	Options  []string `yaml:"options,omitempty" json:"options,omitempty"`
}

type Definition struct {
	Version      int     `yaml:"version" json:"version"`
	ID           string  `yaml:"id" json:"id"`
	Label        string  `yaml:"label" json:"label"`
	Summary      string  `yaml:"summary" json:"summary"`
	Revision     string  `yaml:"-" json:"revision"`
	RequiresGPU  bool    `yaml:"-" json:"requires_gpu"`
	SourceConfig string  `yaml:"source_config" json:"-"`
	Fields       []Field `yaml:"fields" json:"fields"`
}

type CatalogItem struct {
	ID              string   `json:"id"`
	Definition      string   `json:"definition"`
	SourceConfig    string   `json:"source_config"`
	AllowedOverride []string `json:"allowed_overrides"`
	RequiresGPU     bool     `json:"requires_gpu"`
}

type Catalog struct {
	dataRoot       string
	dataRoots      []string
	sources        map[string][]byte
	definitionYAML map[string][]byte
	definitions    map[string]Definition
	items          map[string]CatalogItem
}

type catalogFile struct {
	Version   int           `json:"version"`
	Templates []CatalogItem `json:"templates"`
}

func load(catalogPath, projectRoot, dataRoot string, dataRoots []string) (*Catalog, error) {
	data, err := os.ReadFile(catalogPath)
	if err != nil {
		return nil, fmt.Errorf("read template catalog: %w", err)
	}
	var file catalogFile
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("decode template catalog: %w", err)
	}
	if file.Version < 1 || file.Templates == nil {
		return nil, errors.New("template catalog requires a positive version and a templates array")
	}
	catalog := &Catalog{
		dataRoots:      append([]string(nil), dataRoots...),
		sources:        make(map[string][]byte),
		definitionYAML: make(map[string][]byte),
		dataRoot:       dataRoot,
		definitions:    make(map[string]Definition),
		items:          make(map[string]CatalogItem),
	}
	for _, item := range file.Templates {
		if item.ID == "" || item.Definition == "" || item.SourceConfig == "" {
			return nil, errors.New("template catalog entries require id, definition, and source_config")
		}
		if _, exists := catalog.items[item.ID]; exists {
			return nil, fmt.Errorf("duplicate template id %q", item.ID)
		}
		definitionPath, err := safeProjectPath(filepath.Dir(filepath.Dir(catalogPath)), item.Definition)
		if err != nil {
			return nil, fmt.Errorf("template %s definition: %w", item.ID, err)
		}
		definitionData, err := os.ReadFile(definitionPath)
		if err != nil {
			return nil, fmt.Errorf("read template %s definition: %w", item.ID, err)
		}
		var definition Definition
		if err := decodeYAML(definitionData, &definition); err != nil {
			return nil, fmt.Errorf("decode template %s definition: %w", item.ID, err)
		}
		if definition.ID != item.ID || definition.Version != file.Version {
			return nil, fmt.Errorf("template definition %s id/version mismatch", item.ID)
		}
		definition.SourceConfig = item.SourceConfig
		definition.RequiresGPU = item.RequiresGPU
		sourcePath, err := safeProjectPath(projectRoot, item.SourceConfig)
		if err != nil {
			return nil, fmt.Errorf("template %s source config: %w", item.ID, err)
		}
		sourceData, err := os.ReadFile(sourcePath)
		if err != nil {
			return nil, fmt.Errorf("read template %s source config: %w", item.ID, err)
		}
		var source map[string]any
		if err := decodeYAML(sourceData, &source); err != nil {
			return nil, fmt.Errorf("decode template %s source config: %w", item.ID, err)
		}
		if source == nil {
			return nil, fmt.Errorf("template %s source config must be a YAML mapping", item.ID)
		}
		if err := validateDefinition(definition, item); err != nil {
			return nil, err
		}
		definition.Revision = definitionRevision(item, definitionData, sourceData)
		catalog.sources[item.ID] = sourceData
		catalog.definitionYAML[item.ID] = definitionData
		catalog.items[item.ID] = item
		catalog.definitions[item.ID] = definition
	}
	return catalog, nil
}

func definitionRevision(item CatalogItem, definitionData, sourceData []byte) string {
	// CatalogItem has only JSON-serializable fields.
	itemData, _ := json.Marshal(item)
	revision := sha256.New()
	for _, data := range [][]byte{itemData, definitionData, sourceData} {
		digest := sha256.Sum256(data)
		revision.Write(digest[:])
	}
	return fmt.Sprintf("%x", revision.Sum(nil))
}

func decodeYAML(data []byte, destination any) error {
	decoder := yaml.NewDecoder(bytes.NewReader(data))
	if err := decoder.Decode(destination); err != nil {
		return err
	}
	var extra yaml.Node
	if err := decoder.Decode(&extra); err != io.EOF {
		if err != nil {
			return err
		}
		return errors.New("expected a single YAML document")
	}
	return nil
}

func (c *Catalog) List() []Definition {
	result := make([]Definition, 0, len(c.definitions))
	for _, definition := range c.definitions {
		result = append(result, definition)
	}
	sort.Slice(result, func(i, j int) bool { return result[i].ID < result[j].ID })
	return result
}

func (c *Catalog) Get(id string) (Definition, CatalogItem, bool) {
	definition, ok := c.definitions[id]
	return definition, c.items[id], ok
}

func (c *Catalog) WriteSourceSnapshot(id, destination string) error {
	data, ok := c.sources[id]
	if !ok {
		return fmt.Errorf("unknown template %q", id)
	}
	return os.WriteFile(destination, data, 0o600)
}

func (c *Catalog) ValidateParameters(id string, submitted map[string]any) (map[string]any, error) {
	definition, item, ok := c.Get(id)
	if !ok {
		return nil, fmt.Errorf("unknown template %q", id)
	}
	fields := make(map[string]Field, len(definition.Fields))
	for _, field := range definition.Fields {
		fields[field.Path] = field
	}
	for path := range submitted {
		if _, allowed := fields[path]; !allowed || !contains(item.AllowedOverride, path) {
			return nil, fmt.Errorf("field %q is not allowed for template %s", path, id)
		}
	}
	result := make(map[string]any, len(fields))
	for _, field := range definition.Fields {
		value, provided := submitted[field.Path]
		if !provided {
			value = field.Default
		}
		if value == nil {
			if field.Required {
				return nil, fmt.Errorf("field %q is required", field.Path)
			}
			continue
		}
		if err := validateField(field, value); err != nil {
			return nil, fmt.Errorf("field %s: %w", field.Path, err)
		}
		if field.Type == "integer" {
			number, _ := numericValue(value)
			value = int(number)
		} else if field.Type == "number" {
			number, _ := numericValue(value)
			value = number
		}
		if field.Type == "data_directory" {
			path, err := c.resolveDataDirectory(value.(string))
			if err != nil {
				return nil, fmt.Errorf("field %s: %w", field.Path, err)
			}
			value = path
		}
		result[field.Path] = value
	}
	return result, nil
}

func (c *Catalog) resolveDataDirectory(value string) (string, error) {
	if !filepath.IsLocal(value) {
		return "", errors.New("path must be relative to the configured data root")
	}
	root, err := filepath.Abs(c.dataRoot)
	if err != nil {
		return "", err
	}
	resolvedRoot, err := resolveDirectory(root)
	if err != nil {
		return "", errors.New("cannot resolve the configured data root")
	}
	target, err := resolveDirectory(filepath.Join(resolvedRoot, value))
	if err != nil {
		return "", errors.New("cannot resolve the data directory")
	}
	if strings.Contains(target, "${") {
		return "", errors.New("interpolation is not allowed in data directory paths")
	}
	if inside(resolvedRoot, target) {
		return target, nil
	}
	for _, allowed := range c.dataRoots {
		resolved, err := filepath.EvalSymlinks(allowed)
		if err == nil && inside(resolved, target) {
			return target, nil
		}
	}
	return "", errors.New("symlink path escapes the configured data roots")
}

// Resolve an existing directory or a missing suffix under an existing directory.
// A dangling symlink exists according to Lstat and must still resolve successfully.
func resolveDirectory(path string) (string, error) {
	_, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) && filepath.Dir(path) != path {
		parent, err := resolveDirectory(filepath.Dir(path))
		if err != nil {
			return "", err
		}
		return filepath.Join(parent, filepath.Base(path)), nil
	}
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", errors.New("path is not a directory")
	}
	return resolved, nil
}

func inside(root, path string) bool {
	rel, err := filepath.Rel(root, path)
	return err == nil && filepath.IsLocal(rel)
}

func safeProjectPath(root, path string) (string, error) {
	if filepath.IsAbs(path) {
		return "", errors.New("absolute project paths are not allowed")
	}
	base, err := filepath.Abs(root)
	if err != nil {
		return "", err
	}
	full := filepath.Join(base, filepath.Clean(path))
	rel, err := filepath.Rel(base, full)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", errors.New("path escapes project root")
	}
	return full, nil
}

func validateDefinition(definition Definition, item CatalogItem) error {
	allowed := make(map[string]bool, len(item.AllowedOverride))
	for _, path := range item.AllowedOverride {
		allowed[path] = true
	}
	seen := make(map[string]bool, len(definition.Fields))
	for _, field := range definition.Fields {
		if field.Path == "" || !allowed[field.Path] {
			return fmt.Errorf("template %s has unapproved field %q", item.ID, field.Path)
		}
		if seen[field.Path] {
			return fmt.Errorf("template %s repeats field %q", item.ID, field.Path)
		}
		seen[field.Path] = true
		switch field.Type {
		case "string", "data_directory", "boolean", "integer", "number":
		default:
			return fmt.Errorf("template %s field %s has unsupported type %q", item.ID, field.Path, field.Type)
		}
		if field.Default != nil {
			if err := validateField(field, field.Default); err != nil {
				return fmt.Errorf("template %s field %s default: %w", item.ID, field.Path, err)
			}
		}
	}
	return nil
}

func validateField(field Field, value any) error {
	switch field.Type {
	case "string", "data_directory":
		text, ok := value.(string)
		if !ok {
			return errors.New("must be a string")
		}
		if len(field.Options) > 0 && !contains(field.Options, text) {
			return errors.New("must be a listed option")
		}
	case "boolean":
		if _, ok := value.(bool); !ok {
			return errors.New("must be a boolean")
		}
	case "integer":
		number, ok := numericValue(value)
		if !ok || math.Trunc(number) != number || number < float64(math.MinInt) || number >= -float64(math.MinInt) {
			return errors.New("must be an integer")
		}
		if err := validateRange(field, number); err != nil {
			return err
		}
	case "number":
		number, ok := numericValue(value)
		if !ok || math.IsNaN(number) || math.IsInf(number, 0) {
			return errors.New("must be a finite number")
		}
		if err := validateRange(field, number); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unsupported field type %q", field.Type)
	}
	return nil
}

func validateRange(field Field, value float64) error {
	if field.Min != nil {
		minimum, ok := numericValue(field.Min)
		if !ok || value < minimum {
			return fmt.Errorf("must be >= %v", field.Min)
		}
	}
	if field.Max != nil {
		maximum, ok := numericValue(field.Max)
		if !ok || value > maximum {
			return fmt.Errorf("must be <= %v", field.Max)
		}
	}
	return nil
}

func numericValue(value any) (float64, bool) {
	switch number := value.(type) {
	case int:
		return float64(number), true
	case int64:
		return float64(number), true
	case float64:
		return number, true
	default:
		return 0, false
	}
}

func contains(values []string, wanted string) bool {
	for _, value := range values {
		if value == wanted {
			return true
		}
	}
	return false
}
