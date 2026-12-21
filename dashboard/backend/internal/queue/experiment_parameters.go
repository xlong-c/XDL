package queue

import "github.com/xlong-c/xdl-dashboard/internal/workflow"

// snapshotParameters preserves frozen graph parameter values, including atomic
// field bindings, without interpreting them or including node layout.
func snapshotParameters(nodes []workflow.Node) map[string]any {
	parameters := map[string]any{}
	for _, node := range nodes {
		for key, value := range node.Params {
			parameters[node.ID+".params."+key] = value
		}
		for key, value := range node.Fields {
			parameters[node.ID+".fields."+key] = value
		}
	}
	return parameters
}
