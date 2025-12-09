import networkx as nx
import spacy
from typing import List

# Assuming the same model is used as in nlp_pipeline.py
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    nlp = None

def run_semantic_search(G: nx.DiGraph, query: str) -> nx.DiGraph:
    """
    Finds and returns a relevant subgraph based on a user's semantic query.
    """
    if G.number_of_nodes() == 0:
        return nx.DiGraph()

    # Identify potential entities in the query
    query_doc = nlp(query)
    query_entities = [ent.text for ent in query_doc.ents]

    target_nodes = set()
    
    # 1. Check for direct substring matches in the graph nodes
    for node in G.nodes():
        if query.lower() in node.lower() or any(e.lower() in node.lower() for e in query_entities):
            target_nodes.add(node)
    
    # 2. Expand 1 hop (neighbors) from the identified target nodes
    if target_nodes:
        all_relevant_nodes = set()
        for node in target_nodes:
            all_relevant_nodes.add(node)
            # Add successors and predecessors (in and out)
            for neighbor in nx.neighbors(G, node):
                all_relevant_nodes.add(neighbor)
            for neighbor in nx.predecessors(G, node):
                all_relevant_nodes.add(neighbor)
        
        # Return the induced subgraph
        subgraph = G.subgraph(all_relevant_nodes)
        return subgraph
    
    return nx.DiGraph()