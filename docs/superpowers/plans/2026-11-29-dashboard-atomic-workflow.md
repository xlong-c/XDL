# Dashboard Atomic Workflow Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make the atomic workflow graph the persisted and executable Dashboard contract, then verify it with a real CPU workflow run.

**Architecture:** Preserve `WorkflowSnapshot.version: 1` and introduce `node_graph_version: 2` for canonical atomic nodes. Go validates and persists the envelope without copying the component catalog. Python validates atomic fields and references, then explicitly lowers supported nodes into the existing XDL workflow runtime while preserving the `Trainer` lifecycle. The frontend edits and submits the atomic shape and displays validation and run events from the API.

**Tech Stack:** Go `encoding/json`, Python workflow IR/compiler/executor, TypeScript/Preact, Go/Python/Vitest test suites.

---

### Task 1: Freeze the atomic node contract

**Files:**
- Modify: `docs/md/architecture/dashboard-workflow-ir.md`
- Reference: `docs/md/architecture/dashboard-node-standard-proposal.md`
- Modify: `xdl/workflow/node_catalog.json`

**Steps:**
1. Specify canonical node identity, implementation binding, fields, mode, pins, ports, and version behavior.
2. Declare the supported first-phase node types and explicit lowering targets in the catalog.
3. State which field sources and execution modes are supported, and return structured errors for unsupported cases.
4. Run the punctuation checker on the edited documentation and JSON.

### Task 2: Add strict Go wire support

**Files:**
- Modify: `dashboard/backend/internal/workflow/model.go`
- Modify: `dashboard/backend/internal/workflow/validator.go`
- Test: `dashboard/backend/internal/workflow/*_test.go`

**Steps:**
1. Add tests that canonical v2 JSON decodes, round-trips without legacy `kind/target/params`, and rejects unknown fields.
2. Implement custom node wire decoding and encoding while keeping runtime-only compatibility values out of canonical JSON.
3. Validate graph IDs, references, limits, node versions, and declared modes in Go.
4. Run `go test ./internal/workflow ./internal/api` from `dashboard/backend`.

### Task 3: Validate and lower atomic nodes in Python

**Files:**
- Modify: `xdl/workflow/ir.py`
- Modify: `dashboard/worker/workflow_validator.py`
- Modify: `dashboard/worker/workflow_compiler.py`
- Test: `tests/workflow/test_ir.py`
- Test: `dashboard/worker/test_workflow_validator.py`
- Test: `dashboard/worker/test_workflow_compiler.py`

**Steps:**
1. Add failing tests for literal, port, and context field validation, unknown node types, unsupported modes, and type/version mismatch.
2. Lower supported atomic nodes and step nodes to the current executor graph using a declared binding table.
3. Reject unresolved field references or unsupported lowering with node-scoped issues.
4. Verify legacy snapshots remain executable and v2 compiler output is deterministic.
5. Run Ruff and the focused Python workflow tests.

### Task 4: Submit and edit canonical v2 from the frontend

**Files:**
- Modify: `dashboard/frontend/src/workflow/types.ts`
- Modify: `dashboard/frontend/src/workflow/catalog.ts`
- Modify: `dashboard/frontend/src/workflow/serialization.ts`
- Modify: `dashboard/frontend/src/workflow_editor.tsx`
- Modify: `dashboard/frontend/src/styles.css`
- Test: `dashboard/frontend/src/workflow/serialization.test.ts`
- Test: `dashboard/frontend/src/workflow/validation.test.ts`

**Steps:**
1. Add serialization tests proving v2 submissions contain no legacy node fields.
2. Populate implementation selections and literal/port/context field editors from the catalog.
3. Keep edge edits synchronized with port-sourced field references and show source-aware validation issues.
4. Run `pnpm run test && pnpm run build` from `dashboard/frontend`.

### Task 5: Expose useful validation and execution feedback

**Files:**
- Modify: `dashboard/backend/internal/api/workflows.go`
- Modify: `dashboard/worker/workflow_cli.py`
- Modify: `dashboard/worker/workflow_compiler.py`
- Modify: `dashboard/frontend/src/api.ts`
- Modify: `dashboard/frontend/src/workflow_editor.tsx`
- Test: Go API tests, worker compiler tests, frontend tests.

**Steps:**
1. Return node-scoped validation and lowering errors from the existing validation endpoint.
2. Connect saved workflow execution to run events and render actual API status, timestamps, and failure location.
3. Ensure draft-derived display state is never presented as runtime state.
4. Verify validate, save, queue, run-complete, and run-failed responses.

### Task 6: Run instance acceptance and review changes

**Files:**
- Modify: `dashboard/backend/internal/api/workflow_e2e_test.go`
- Modify: `docs/md/architecture/dashboard-workflow-ir.md`
- Modify: `docs/md/usage/dashboard-workflow-callback-acceptance.md` if the workflow fixture changes.

**Steps:**
1. Add an atomic v2 CPU fixture based on the existing synthetic workflow.
2. Exercise validate, persist, queue, worker compile, and successful completion.
3. Run `python -m pytest tests/workflow dashboard/worker/test_workflow_validator.py dashboard/worker/test_workflow_compiler.py`, `go test ./...`, and frontend tests/build.
4. Review the final diff and leave unrelated existing worktree modifications untouched.
