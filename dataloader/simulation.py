import copy
import torch
import numpy as np
from torch_geometric.utils import to_scipy_sparse_matrix, to_networkx
from torch_geometric.data import Data
from sknetwork.clustering import Louvain
import sys
from sklearn.cluster import KMeans
import pymetis as metis
import torch_geometric.utils
from tqdm import tqdm
import torch_geometric

def get_subgraph_pyg_data(global_dataset, node_list):
    """
    Extract a subgraph from the global dataset given a list of node indices.

    Args:
        global_dataset (Data): The global graph dataset.
        node_list (list): List of node indices to include in the subgraph.

    Returns:
        Data: The subgraph containing the specified nodes and their edges.
    """
    global_edge_index = global_dataset.edge_index
    node_id_set = set(node_list)
    global_id_to_local_id = {}
    local_id_to_global_id = {}
    local_edge_list = []
    for local_id, global_id in enumerate(node_list):
        global_id_to_local_id[global_id] = local_id
        local_id_to_global_id[local_id] = global_id
        
    for edge_id in tqdm(range(global_edge_index.shape[1]), desc="Processing Edge Mapping"):
        src = global_edge_index[0, edge_id].item()
        tgt = global_edge_index[1, edge_id].item()
        if src in node_id_set and tgt in node_id_set:
            local_id_src = global_id_to_local_id[src]
            local_id_tgt = global_id_to_local_id[tgt]
            local_edge_list.append((local_id_src, local_id_tgt))
            
    local_edge_index = torch.tensor(local_edge_list).T
    
    
    local_subgraph = Data(x=global_dataset.x[node_list], edge_index=local_edge_index, y=global_dataset.y[node_list])
    local_subgraph.global_map = local_id_to_global_id

    if hasattr(global_dataset, "num_classes"):
        local_subgraph.num_global_classes = global_dataset.num_classes
    else:
        local_subgraph.num_global_classes = global_dataset.num_global_classes
    return local_subgraph


def subgraph_fl_metis_plus(args, global_dataset):
    """
    Simulate federated learning using METIS graph partitioning with additional constraints.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (Data): The global graph dataset.

    Returns:
        list: List of local graph datasets for each client.
    """
    print("Conducting subgraph-fl metis plus simulation...")
    
    # Convert to NetworkX for METIS
    G = to_networkx(global_dataset, to_undirected=True)
    adj_matrix = to_scipy_sparse_matrix(global_dataset.edge_index, num_nodes=global_dataset.num_nodes)
    
    # METIS partitioning
    num_clients = args.num_clients
    metis_num_coms = args.metis_num_coms
    
    # Convert to METIS format
    n_vertices = G.number_of_nodes()
    n_edges = G.number_of_edges()
    
    # Create adjacency list for METIS
    adj_list = []
    for i in range(n_vertices):
        neighbors = list(G.neighbors(i))
        adj_list.append(neighbors)
    
    # Run METIS
    try:
        _, parts = metis.part_graph(adj_list, nparts=metis_num_coms)
    except:
        # Fallback to random partitioning if METIS fails
        parts = np.random.randint(0, metis_num_coms, n_vertices)
    
    # Group nodes by partition
    partition_nodes = {}
    for node_id, part_id in enumerate(parts):
        if part_id not in partition_nodes:
            partition_nodes[part_id] = []
        partition_nodes[part_id].append(node_id)
    
    # Assign partitions to clients
    partition_ids = list(partition_nodes.keys())
    np.random.shuffle(partition_ids)
    
    local_data = []
    for client_id in range(num_clients):
        # Assign partitions to this client
        client_nodes = []
        partitions_per_client = metis_num_coms // num_clients
        start_partition = client_id * partitions_per_client
        end_partition = start_partition + partitions_per_client
        
        for part_id in range(start_partition, min(end_partition, metis_num_coms)):
            if part_id in partition_nodes:
                client_nodes.extend(partition_nodes[part_id])
        
        # If we have extra partitions, distribute them
        if client_id == num_clients - 1:  # Last client gets remaining partitions
            for part_id in range(end_partition, metis_num_coms):
                if part_id in partition_nodes:
                    client_nodes.extend(partition_nodes[part_id])
        
        if len(client_nodes) == 0:
            # Fallback: assign random nodes if no nodes assigned
            client_nodes = np.random.choice(n_vertices, size=max(1, n_vertices // num_clients), replace=False).tolist()
        
        # Create subgraph for this client
        local_subgraph = get_subgraph_pyg_data(global_dataset, client_nodes)
        local_subgraph.num_global_classes = global_dataset.num_classes
        local_data.append(local_subgraph)
    
    return local_data


def subgraph_fl_louvain(args, global_dataset):
    """
    Simulate federated learning using Louvain community detection.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (Data): The global graph dataset.

    Returns:
        list: List of local graph datasets for each client.
    """
    print("Conducting subgraph-fl louvain simulation...")
    
    # Convert to NetworkX for Louvain
    G = to_networkx(global_dataset, to_undirected=True)
    
    # Run Louvain clustering
    louvain = Louvain(resolution=args.louvain_resolution)
    louvain.fit(G)
    communities = louvain.labels_
    
    # Group nodes by community
    community_nodes = {}
    for node_id, community_id in enumerate(communities):
        if community_id not in community_nodes:
            community_nodes[community_id] = []
        community_nodes[community_id].append(node_id)
    
    # Assign communities to clients
    num_clients = args.num_clients
    community_ids = list(community_nodes.keys())
    np.random.shuffle(community_ids)
    
    local_data = []
    for client_id in range(num_clients):
        # Assign communities to this client
        client_nodes = []
        communities_per_client = len(community_ids) // num_clients
        start_community = client_id * communities_per_client
        end_community = start_community + communities_per_client
        
        for comm_id in range(start_community, min(end_community, len(community_ids))):
            if comm_id < len(community_ids):
                actual_comm_id = community_ids[comm_id]
                client_nodes.extend(community_nodes[actual_comm_id])
        
        # If we have extra communities, distribute them
        if client_id == num_clients - 1:  # Last client gets remaining communities
            for comm_id in range(end_community, len(community_ids)):
                actual_comm_id = community_ids[comm_id]
                client_nodes.extend(community_nodes[actual_comm_id])
        
        if len(client_nodes) == 0:
            # Fallback: assign random nodes if no nodes assigned
            client_nodes = np.random.choice(len(communities), size=max(1, len(communities) // num_clients), replace=False).tolist()
        
        # Create subgraph for this client
        local_subgraph = get_subgraph_pyg_data(global_dataset, client_nodes)
        local_subgraph.num_global_classes = global_dataset.num_classes
        local_data.append(local_subgraph)
    
    return local_data