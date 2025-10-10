from torch_geometric.nn.pool import *




def load_node_edge_level_default_model(args, input_dim, output_dim, client_id=None, pre_w = None):
    """
    Load the default model for node and edge level tasks.

    Args:
        args (Namespace): Arguments containing model configurations.
        input_dim (int): Dimension of the input features.
        output_dim (int): Dimension of the output features.
        client_id (int, optional): ID of the client in federated learning. Defaults to None.

    Returns:
        torch.nn.Module: The initialized model.
    """
    if client_id is None: # server
        model_name = args.model[0]
    else: # client
        if len(args.model) > 1:
            model_id = int(len(args.model) * client_id / args.num_clients)
            model_name = args.model[model_id]
        else:
            model_name = args.model[0]
    
    if model_name == "g2cn":
        from geofed.g2cn import G2CN
        return G2CN(input_dim=input_dim, hid_dim=args.hid_dim, output_dim=output_dim, pre_w=pre_w)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

