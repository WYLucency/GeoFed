from ast import arg
import config

from geofed.trainer import FGLTrainer
args = config.args


args.root = "./dataset"


args.dataset = ["sbm"] 
args.simulation_mode = "subgraph_fl_louvain"
args.num_clients = 10

args.fl_algorithm = "geofed" 
args.model = ["g2cn"] 

args.metrics = ["accuracy", "f1"] 

if __name__ == "__main__":
    # Determine dataset name
    if isinstance(args.dataset, list) and len(args.dataset) > 0:
        dataset_name = args.dataset[0]
    elif isinstance(args.dataset, str) and len(args.dataset) > 0:
        dataset_name = args.dataset
    print(f"args: {args}")
    if dataset_name == "sbm":
        args.simulation_mode = "subgraph_fl_metis_plus"
        args.metis_num_coms = 70
        args.num_clients = 3

    trainer = FGLTrainer(args)
    trainer.train()

