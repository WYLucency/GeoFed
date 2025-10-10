import argparse


supported_scenario = ["subgraph_fl"]

supported_subgraph_fl_datasets = [
"Cora", "CiteSeer", "PubMed", "CS", "Physics", "Computers", "Photo", "ogbn-arxiv", "sbm"]

supported_subgraph_fl_simulations = ["subgraph_fl_louvain", "subgraph_fl_metis_plus"]

supported_subgraph_fl_task = ["node_cls"]

supported_fl_algorithm = ["geofed"]


supported_metrics = ["accuracy", "f1"]

supported_evaluation_modes = ["local_model_on_local_data"]

supported_data_processing = ["raw"]




parser = argparse.ArgumentParser()

# environment settings
parser.add_argument("--use_cuda", type=bool, default=True)
parser.add_argument("--gpuid", type=int, default=0)
parser.add_argument("--seed", type=int, default=2024)

# global dataset settings 
parser.add_argument("--root", type=str, default="change_to_your_root_path")
parser.add_argument("--scenario", type=str, default="subgraph_fl", choices=supported_scenario)
parser.add_argument("--dataset", type=str, default=[], action='append')
parser.add_argument("--processing", type=str, default="raw", choices=supported_data_processing)

# fl settings
parser.add_argument("--num_clients", type=int, default=10)
parser.add_argument("--num_rounds", type=int, default=100)
parser.add_argument("--fl_algorithm", type=str, default="geofed", choices=supported_fl_algorithm)
parser.add_argument("--client_frac", type=float, default=1.0)


# simulation settings
parser.add_argument("--simulation_mode", type=str, default="subgraph_fl_louvain", choices=supported_subgraph_fl_simulations)
parser.add_argument("--dirichlet_alpha", type=float, default=10)
parser.add_argument("--dirichlet_try_cnt", type=int, default=100)
parser.add_argument("--least_samples", type=int, default=5)
parser.add_argument("--louvain_resolution", type=float, default=1)
parser.add_argument("--louvain_delta", type=float, default=20, help="Maximum allowable difference in node counts between any two clients in the graph_fl_louvain simulation.")
parser.add_argument("--metis_num_coms", type=int, default=100)

# task settings
parser.add_argument("--task", type=str, default="node_cls", choices=supported_subgraph_fl_task)
# training settings
parser.add_argument("--train_val_test", type=str, default="default_split") # e.g., 0.2-0.4-0.4
parser.add_argument("--num_epochs", type=int, default=3)
parser.add_argument("--dropout", type=float, default=0.5)
parser.add_argument("--lr", type=float, default=1e-2) #default 1e-2
parser.add_argument("--optim", type=str, default="adam")
parser.add_argument("--weight_decay", type=float, default=5e-4)
parser.add_argument("--batch_size", type=int, default=128)

# model settings
parser.add_argument("--model", type=str, default=[], action='append')
parser.add_argument("--num_layers", type=int, default=2)
parser.add_argument("--hid_dim", type=int, default=128)

# evaluation settings
parser.add_argument("--metrics", type=str, default=[], action='append')
parser.add_argument("--evaluation_mode", type=str, default="local_model_on_local_data", choices=supported_evaluation_modes)

# GeoFed specific parameters
parser.add_argument("--tau_p", type=float, default=0.6)# Cora: 0.1, CiteSeer: 1.2, PubMed: 0.7, ogbn-arxiv: 0.6, Photo: 0.4, Computers: 0.9, CS: 1.4, Physics: 0.7
parser.add_argument("--tau_r", type=float, default=0.3)# Cora: 0.7, CiteSeer: 1.3, PubMed: 1.3, ogbn-arxiv: 0.3, Photo: 1.4, Computers: 1.8, CS: 1.3, Physics: 1.3
parser.add_argument("--ricci_dim", type=int, default=16)

# debug
parser.add_argument("--debug", type=bool, default=True)
parser.add_argument("--log_root", type=str, default=None)
parser.add_argument("--log_name", type=str, default=None)
parser.add_argument("--comm_cost", type=bool, default=True)
parser.add_argument("--model_param", type=bool, default=False)



args, unknown = parser.parse_known_args()