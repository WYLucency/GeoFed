import copy
import torch
import torch.nn.functional as F
from geofed.base import BaseServer

class GeoFedServer(BaseServer):

    
    def __init__(self, args, global_data, data_dir, message_pool, device):

        super(GeoFedServer, self).__init__(args, global_data, data_dir, message_pool, device, personalized=True)
        self.aggregated_models = [copy.deepcopy(self.task.model) for _ in range(self.args.num_clients)]
    
    
    def switch_personalized_global_model(self, client_id):
        """
        Switches between the personalized and global models for a specific client. If the 
        server has a personalized model for the client, it loads it into the global model; 
        otherwise, it loads the general global model.

        Args:
            client_id (int): The ID of the client for which the model switch is being performed.
        """
        if f"personalized_{client_id}" in self.message_pool["server"]:
            with torch.no_grad():
                for (local_param, global_param) in zip(self.task.model.parameters(), self.message_pool["server"][f"personalized_{client_id}"] ):
                    local_param.data.copy_(global_param)
        else:            
            with torch.no_grad():
                for (local_param, global_param) in zip(self.task.model.parameters(), self.message_pool["server"]["weight"] ):
                    local_param.data.copy_(global_param)
        
        
    def execute(self):
        """
        Executes the server-side operations for aggregating model parameters. The method 
        computes the similarity between clients based on their label propagation moments 
        and aggregates the models from similar clients to create personalized models.
        """
 
        client_ids = self.message_pool["sampled_clients"]

        # 1) compute Poincaré- and Ricci-based weights from uploaded embeddings
        w_p, centers = self._compute_poincare_weights(client_ids)
        w_r, stats = self._compute_ricci_weights(client_ids)
        

        # 2) Build personalization matrix based on geometric similarity and aggregate personalized models
        G = self._build_personalization_matrix(client_ids, centers, stats)  # [m, m]
        id_to_pos = {cid: i for i, cid in enumerate(client_ids)}
        for src in client_ids:
            src_pos = id_to_pos[src]
            with torch.no_grad():
                for p in self.aggregated_models[src].parameters():
                    p.data.zero_()
                for tgt in client_ids:
                    w_ij = G[src_pos, id_to_pos[tgt]]
                    for local_param, agg_param in zip(self.message_pool[f"client_{tgt}"]["weight"], self.aggregated_models[src].parameters()):
                        agg_param.data += (w_ij) * local_param

        # Keep for send_message
        # self.server_agg_weights = fused_w

        
    def send_message(self):
        """
        Sends a message to the clients. In the initial round, only the global model parameters 
        are sent. In subsequent rounds, the server also sends personalized models to each client 
        based on the results of the aggregation process.
        """
        if self.message_pool["round"] == 0:
            self.message_pool["server"] = {
                "weight": list(self.task.model.parameters())
            }
        else:
            # self.message_pool["server"] = {"server_agg_weights": self.server_agg_weights}
            for client_id in self.message_pool["sampled_clients"]:
                self.message_pool["server"][f'personalized_{client_id}'] = list(self.aggregated_models[client_id].parameters())

    # ===================== Utility methods for geometric weighting =====================
    def _log_map_at_origin(self, z, eps=1e-7):
        # z: (..., d), ||z|| < 1
        norm = torch.norm(z, dim=-1, keepdim=True).clamp(max=1 - 1e-6)
        scale = 2.0 * torch.atanh(norm + eps) / (norm + eps)
        return scale * z

    def _compute_poincare_weights(self, client_ids):
        tau_p = getattr(self.args, "tau_p", 0.5)
        device = self.device
        centers = []
        for cid in client_ids:
            # expected keys: 'poinc_emb' (Tensor [N_i, d])
            Z = self.message_pool[f"client_{cid}"].get("poinc_emb", None)
            if Z is None:
                # fallback: zero center if missing
                centers.append(torch.zeros((1, getattr(self.args, "emb_dim", 16)), device=device))
                continue
            Z = Z.to(device)
            V = self._log_map_at_origin(Z)
            centers.append(V.mean(dim=0, keepdim=True))
        C = torch.cat(centers, dim=0)  # [m, d]
        c_global = C.mean(dim=0, keepdim=True)
        d = torch.norm(C - c_global, dim=-1)  # [m]
        w = F.softmax(-d / max(tau_p, 1e-6), dim=0)
        return {cid: w[i] for i, cid in enumerate(client_ids)}, w.reshape(-1,1) * C

    def _compute_ricci_weights(self, client_ids):
        tau_r = getattr(self.args, "tau_r", 0.5)
        device = self.device
        stats = []
        for cid in client_ids:
            H = self.message_pool[f"client_{cid}"].get("ricci_emb", None)
            if H is None:
                stats.append(torch.zeros((1, getattr(self.args, "ricci_dim", 16)), device=device))
                continue
            H = H.to(device)
            if H.dim() == 2:
                h = H.mean(dim=0, keepdim=True)
            else:
                h = H.view(1, -1)
            stats.append(h)
        S = torch.cat(stats, dim=0)  # [m, q]
        h_global = S.mean(dim=0, keepdim=True)
        cos = F.cosine_similarity(S, h_global, dim=-1)  # [m]
        w = F.softmax(cos / max(tau_r, 1e-6), dim=0)
        return {cid: w[i] for i, cid in enumerate(client_ids)}, w.reshape(-1,1) * S

    def _build_personalization_matrix(self, client_ids, centers, stats):
        tau_p = getattr(self.args, "tau_p", 0.5)
        tau_r = getattr(self.args, "tau_r", 0.5)
        # centers: [m, d] (tangent means), stats: [m, q]
        Cp = centers
        dists = torch.cdist(Cp, Cp, p=2)
        Kp = torch.exp(- dists / max(tau_p, 1e-6))

        Sr = F.normalize(stats, dim=-1)
        Kr = torch.matmul(Sr, Sr.t()).clamp(min=-1.0, max=1.0)
        Kr = torch.exp(Kr / max(tau_r, 1e-6))

        A = Kp * Kr
        G = F.softmax(A, dim=-1)  # row-normalized
        return G