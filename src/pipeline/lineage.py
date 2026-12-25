"""Record which tables feed which, so a fault can be traced to its source.

Each name is the table's folder under data/, such as "silver/trips".
"""

import networkx as nx

# table: the tables or raw sources it is built from
INPUTS = {
    "bronze/trips": ["raw/trips"],
    "bronze/zones": ["raw/zones"],
    "bronze/weather": ["raw/weather"],
    "silver/trips": ["bronze/trips", "bronze/zones", "bronze/weather"],
    "silver/trips_rejected": ["bronze/trips"],
    "gold/daily_zones": ["silver/trips"],
    "gold/hourly_demand": ["silver/trips"],
}


def build_graph():
    """Return a graph whose edges point the way the data flows."""
    return nx.DiGraph(
        (source, table) for table, sources in INPUTS.items() for source in sources
    )


def upstream_sources(graph, table):
    """Return every raw source that feeds a table, directly or not."""
    return {name for name in nx.ancestors(graph, table) if graph.in_degree(name) == 0}
