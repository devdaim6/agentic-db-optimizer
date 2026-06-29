"""
plan_visualizer.py
==================
Renders PostgreSQL EXPLAIN (JSON format) plans as a beautiful rich.tree visualization.
"""
from rich.tree import Tree
from rich.text import Text

def render_plan_tree(plan_node: dict, title: str = "EXPLAIN Plan") -> Tree:
    tree = Tree(f"[bold magenta]{title}[/bold magenta]")
    _build_tree(plan_node, tree)
    return tree

def _build_tree(node: dict, tree: Tree):
    if isinstance(node, list) and len(node) > 0:
        node = node[0]
        
    if not isinstance(node, dict):
        return

    # In EXPLAIN JSON, the root node might be wrapped in a list or have a top level "Plan" key
    if "Plan" in node:
        node = node["Plan"]

    node_type = node.get("Node Type", "Unknown Node")
    relation_name = node.get("Relation Name", "")
    cost = node.get("Total Cost", 0.0)
    actual_time = node.get("Actual Total Time", 0.0)

    # Style the node text based on type and cost
    style = "cyan"
    if "Seq Scan" in node_type:
        style = "bold red"
    elif "Index Scan" in node_type or "Index Only Scan" in node_type:
        style = "bold green"

    label = Text(node_type, style=style)
    if relation_name:
        label.append(f" on {relation_name}", style="bold white")
    
    # Add metrics
    metrics = []
    if actual_time > 0:
        metrics.append(f"time={actual_time:.2f}ms")
    elif cost > 0:
        metrics.append(f"cost={cost:.2f}")

    if metrics:
        label.append(f" ({', '.join(metrics)})", style="dim")

    # Add child to the tree
    child_tree = tree.add(label)

    # Recursively build for sub-plans
    if "Plans" in node:
        for sub_plan in node["Plans"]:
            _build_tree(sub_plan, child_tree)
