import networkx as nx
from knowledge import fetch_edges, build_graph

# Relationships that can be inherited
INHERIT = {
    "CapableOf",
    "HasProperty",
    "Desires"
}

def conf(weight):
    """
    Convert ConceptNet weight into a
    simple 0-to-1 evidence score.
    """
    return round(min(float(weight) / 3.0, 1.0), 2)

def edge_text(graph, a, b):
    """
    Return an edge description and confidence.

    The graph is undirected for path discovery,
    but we preserve the original relationship direction.
    """
    if graph.has_edge(a, b):
        source, target = a, b
    elif graph.has_edge(b, a):
        source, target = b, a
    else:
        return None, 0.0

    data = graph[source][target]
    relation = data["rel"]
    weight = data["w"]

    description = f"{source} -{relation}-> {target}"
    return description, conf(weight)

def reason(entities):
    """
    Apply symbolic reasoning rules
    to retrieved commonsense knowledge.
    """
    graph = build_graph(entities)

    facts = []
    inferences = []
    paths = []

    # Rule 1: Direct facts
    for entity in entities:
        if entity not in graph:
            continue

        outgoing = sorted(
            graph.out_edges(entity, data=True),
            key=lambda edge: -edge[2]["w"]
        )

        for source, target, data in outgoing[:3]:
            relation = data["rel"]
            facts.append({
                "type": "fact",
                "text": f"{source} -{relation}-> {target}",
                "conf": conf(data["w"])
            })

    # Rule 2: Inheritance
    # A IsA B + B CapableOf C => A CapableOf C
    for entity in entities:
        if entity not in graph:
            continue

        parents = [
            (target, data["w"])
            for _, target, data
            in graph.out_edges(entity, data=True)
            if data["rel"] == "IsA"
        ]
        parents.sort(key=lambda item: -item[1])

        for parent, parent_weight in parents[:2]:
            parent_edges = fetch_edges(parent)
            for edge in parent_edges:
                if (
                    edge["s"] == parent
                    and edge["rel"] in INHERIT
                ):
                    relation = edge["rel"]
                    concept = edge["t"]
                    
                    explanation = (
                        f"{entity} IsA {parent}, and "
                        f"{parent} {relation} {concept} "
                        f"=> {entity} {relation} {concept}"
                    )
                    
                    inferences.append({
                        "type": "inference",
                        "text": explanation,
                        "conf": conf(min(parent_weight, edge["w"]))
                    })

    # Rule 3: Find short paths between entities
    undirected_graph = graph.to_undirected()

    for i, first in enumerate(entities):
        for second in entities[i + 1:]:
            if (
                first not in undirected_graph
                or second not in undirected_graph
            ):
                continue

            if nx.has_path(undirected_graph, first, second):
                path = nx.shortest_path(undirected_graph, first, second)
                
                if len(path) <= 4:
                    steps = []
                    for index in range(len(path) - 1):
                        description, confidence = edge_text(
                            graph,
                            path[index],
                            path[index + 1]
                        )
                        if description is not None:
                            steps.append((description, confidence))

                    if steps:
                        paths.append({
                            "type": "path",
                            "text": " ; ".join(step[0] for step in steps),
                            "conf": min(step[1] for step in steps)
                        })

    # Combine evidence, limiting output size
    evidence = paths[:3] + inferences[:5] + facts[:8]

    # Remove duplicate evidence
    unique = []
    seen = set()

    for item in evidence:
        key = (item["type"], item["text"])
        if key not in seen:
            seen.add(key)
            unique.append(item)

    evidence = unique

    # Overall heuristic confidence
    overall = (
        round(sum(item["conf"] for item in evidence) / len(evidence), 2)
        if evidence
        else 0.0
    )

    return {
        "evidence": evidence,
        "confidence": overall
    }
