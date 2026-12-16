"""Trainer 回调节点的绑定规则, 供语义预检和直接执行共用."""

from .errors import (
    DUPLICATE_ROLE,
    MISSING_PORT,
    PORT_CONFLICT,
    UNSUPPORTED_GRAPH,
    Issue,
    error_issue,
)
from .ir import PortRef, WorkflowNode, WorkflowSnapshot


def callback_nodes(snapshot: WorkflowSnapshot) -> list[WorkflowNode]:
    """返回按 ID 排序的装配图回调节点."""
    return sorted(snapshot.nodes_of_kind("callback"), key=lambda node: node.id)


def validate_callback_bindings(snapshot: WorkflowSnapshot) -> list[Issue]:
    """检查目录端口类型之外的 Trainer 直连和 target 唯一性约束."""
    issues: list[Issue] = []
    targets: set[str] = set()
    trainers = snapshot.nodes_of_kind("trainer")
    source = PortRef(trainers[0].id, "run") if len(trainers) == 1 else None
    for node in callback_nodes(snapshot):
        if node.target in targets:
            issues.append(
                error_issue(
                    DUPLICATE_ROLE,
                    f"训练回调 {node.target!r} 最多允许一个",
                    node_id=node.id,
                    path=f"nodes/{node.id}/target",
                )
            )
        targets.add(node.target)
        for edge in snapshot.incoming(node.id, "run"):
            if edge.source != source:
                issues.append(
                    error_issue(
                        UNSUPPORTED_GRAPH,
                        "训练回调必须直接连接唯一训练循环的 run 输出",
                        node_id=node.id,
                        edge_id=edge.id,
                        path=f"edges/{edge.id}/from",
                    )
                )
    return issues


def validate_callback_ports(snapshot: WorkflowSnapshot) -> list[Issue]:
    """直接执行时也检查回调端口的结构, 不依赖 Dashboard 预检."""
    issues: list[Issue] = []
    for node in callback_nodes(snapshot):
        incoming = snapshot.incoming(node.id)
        run_edges = snapshot.incoming(node.id, "run")
        if not run_edges:
            issues.append(
                error_issue(
                    MISSING_PORT,
                    "训练回调缺少 run 输入",
                    node_id=node.id,
                    path=f"nodes/{node.id}/inputs/run",
                )
            )
        if len(run_edges) > 1:
            issues.append(
                error_issue(
                    PORT_CONFLICT,
                    "训练回调的 run 输入只能连接一次",
                    node_id=node.id,
                    path=f"nodes/{node.id}/inputs/run",
                )
            )
        if len(incoming) != len(run_edges) or snapshot.outgoing(node.id):
            issues.append(
                error_issue(
                    UNSUPPORTED_GRAPH,
                    "训练回调只有 run 输入, 没有输出",
                    node_id=node.id,
                )
            )
    return issues
