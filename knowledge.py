import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import networkx as nx

# ConceptNet public API
API = "https://api.conceptnet.io/query"

# Cache file lives next to this script, whatever folder you start uvicorn from
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache.json")

# Seconds to wait for ConceptNet (the old value of 15 made failures feel like a freeze)
TIMEOUT = 6

# After a network failure, skip ConceptNet for this many seconds so that
# every question is not delayed while the service is down.
COOLDOWN = 60

# Relationships we want to use
RELS = {
    "IsA",
    "UsedFor",
    "CapableOf",
    "AtLocation",
    "Causes",
    "HasPrerequisite",
    "PartOf",
    "HasProperty",
    "MotivatedByGoal",
    "Desires",
    "CausesDesire",
    "HasSubevent",
}

_lock = threading.Lock()
_down_until = 0.0

# Load cached data if available
try:
    with open(CACHE_FILE, "r", encoding="utf-8") as file:
        _cache = json.load(file)
except (FileNotFoundError, json.JSONDecodeError, OSError):
    _cache = {}


def _save():
    """Save retrieved knowledge locally (call while holding _lock)."""
    try:
        tmp = CACHE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as file:
            json.dump(_cache, file)
        os.replace(tmp, CACHE_FILE)  # atomic: never leaves a half-written cache
    except OSError:
        pass


def fetch_edges(concept, limit=50):
    """
    Retrieve ConceptNet relationships for one concept.

    Each edge has:
    s = starting concept
    rel = relationship
    t = ending concept
    w = relationship weight
    """
    global _down_until

    key = concept.lower().strip().replace(" ", "_")
    if not key:
        return []

    with _lock:
        if key in _cache:
            return _cache[key]

    if time.time() < _down_until:
        return []

    edges = []

    try:
        response = requests.get(
            API,
            params={"node": "/c/en/" + key, "limit": limit},
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()

        for edge in data.get("edges", []):
            relation = edge.get("rel", {}).get("label")
            start = edge.get("start", {})
            end = edge.get("end", {})

            if (
                relation in RELS
                and start.get("language") == "en"
                and end.get("language") == "en"
            ):
                edges.append({
                    "s": start["label"].lower(),
                    "rel": relation,
                    "t": end["label"].lower(),
                    "w": edge.get("weight", 1.0),
                })

    except requests.RequestException as error:
        print("ConceptNet connection error:", error)
        _down_until = time.time() + COOLDOWN
        return []
    except (ValueError, KeyError, TypeError) as error:
        print("ConceptNet response error:", error)
        return []

    # Cache successful retrievals only
    with _lock:
        _cache[key] = edges
        _save()

    return edges


def prefetch(concepts, workers=6):
    """Fetch several concepts at the same time (fills the cache)."""
    todo = [c for c in dict.fromkeys(concepts) if c]
    if not todo:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch_edges, todo))


def build_graph(entities):
    """
    Create a directed NetworkX graph
    using retrieved ConceptNet relationships.
    """
    prefetch(entities)

    graph = nx.DiGraph()
    for entity in entities:
        for edge in fetch_edges(entity):
            graph.add_edge(
                edge["s"],
                edge["t"],
                rel=edge["rel"],
                w=edge["w"],
            )

    # reasoning.py (inheritance rule) looks up the top 2 IsA parents of each
    # entity. Fetch them now, in parallel, so that rule is instant.
    parents = []
    for entity in entities:
        if entity not in graph:
            continue
        isa = sorted(
            (
                (target, data["w"])
                for _, target, data in graph.out_edges(entity, data=True)
                if data["rel"] == "IsA"
            ),
            key=lambda item: -item[1],
        )
        parents.extend(parent for parent, _ in isa[:2])
    prefetch(parents)

    return graph