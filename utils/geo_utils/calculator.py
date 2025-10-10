#Calculate Hyperbolic Embedding
# from GraphRicciCurvature.OllivierRicci import OllivierRicci

import os
import argparse
import torch
import numpy as np
from torch_geometric.utils import degree, to_networkx
from torch_geometric.utils import add_self_loops, remove_self_loops
# from utils.geo_utils.GraphRicciCurvature.OllivierRicci import OllivierRicci
# from utils.geo_utils.Poincare import PoincareModel

def num(strings):
    try:
        return int(strings)
    except ValueError:
        return float(strings)

def calculate_hyperbolic_embedding(client_id, data, data_dir, device):
    hyperemb_dir = './'+ data_dir + '/hyperemb/'
    ricci_filename = f'/ricci_{client_id}'+'.edge_list'
    poinc_filename = f'/poinc_{client_id}_values.npy'
    if os.path.exists(hyperemb_dir) and os.path.exists(hyperemb_dir + ricci_filename):
        cur_list=list(open(hyperemb_dir + ricci_filename))
        ricci_cur=[[] for i in range(len(cur_list))]
        for i in range(len(cur_list)):
            ricci_cur[i]=[num(s) for s in cur_list[i].split(' ',2)]
        ricci_cur=sorted(ricci_cur)
        k_ricci=[i[2] for i in ricci_cur]
        k_ricci=k_ricci+[0 for i in range(data.x.size(0))]
        k_ricci=torch.tensor(k_ricci, dtype=torch.float).to(device)
        ricci_weights=k_ricci.view(-1,1)

        if os.path.exists(hyperemb_dir + poinc_filename):
            data.edge_index, _ = remove_self_loops(data.edge_index)
            
            values = np.load(hyperemb_dir + poinc_filename)
            e_poinc = dict(zip(range(len(values)), values))
            n_components_p = values.shape[1]
            alls = dict(enumerate(np.ones((data.x.shape[0],n_components_p)), 0))
            alls.update(e_poinc)
            poinc_values = torch.tensor(np.array([alls[i] for i in alls])).to(torch.float32).to(device)
            data.edge_index, _ = add_self_loops(data.edge_index, num_nodes=data.x.size(0))
        else:
            poinc_values = computer_poinc(data, hyperemb_dir, poinc_filename, device)
            poinc_values = torch.tensor(poinc_values).to(device)
        return ricci_weights, poinc_values
    else:
        os.makedirs(hyperemb_dir, exist_ok=True)
        ricci_weights = computer_ricci(data, hyperemb_dir, ricci_filename)
        poinc_values = computer_poinc(data, hyperemb_dir, poinc_filename, device)
        return ricci_weights, poinc_values

def computer_ricci(data, hyperemb_dir, ricci_filename):
    G = to_networkx(data)
    orc = OllivierRicci(G, alpha=0.5, verbose="TRACE")
    orc.compute_ricci_curvature()
    G_orc = orc.G.copy()  # save an intermediate result
    curvature="ricciCurvature"
    ricci = {}
    for i,(n1,n2) in enumerate(list(G_orc.edges()),0):
        ricci[i] = [int(n1),int(n2),G_orc[n1][n2][curvature]]

    ricci_weights = [ricci[i] for i in ricci.keys()]
    np.savetxt(hyperemb_dir + ricci_filename,ricci_weights,fmt="%d %d %.16f")
    print("done1")
    return ricci_weights

def computer_poinc(data, hyperemb_dir, poinc_filename, device):
    degrees = np.array(degree(data.edge_index[0],num_nodes=data.num_nodes)+degree(data.edge_index[1],num_nodes=data.num_nodes))
    edges_list = list(data.edge_index.t().numpy())
    labels = dict(enumerate(data.y.numpy()+1, 0))
    dim = 2
    model = PoincareModel(edges_list,node_weights=degrees*0.2,node_labels=labels, n_components=dim,eta=0.01,n_negative=10, name="hierarchy", device=device)
    model.init_embeddings()
    model.train(1)
    poinc_values = np.array([item for item in model.emb_dict.values()])
    np.save(hyperemb_dir + poinc_filename, poinc_values)

    print("done2")
    return poinc_values
