import torch
from geofed.base import BaseClient

class GeoFedClient(BaseClient):
    
    
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(GeoFedClient, self).__init__(args, client_id, data, data_dir, message_pool, device, personalized=True)

        
    def execute(self):
        if f"personalized_{self.client_id}" in self.message_pool["server"]:
            with torch.no_grad():
                for (local_param, global_param) in zip(self.task.model.parameters(), self.message_pool["server"][f"personalized_{self.client_id}"] ):
                    local_param.data.copy_(global_param)
        else:            
            with torch.no_grad():
                for (local_param, global_param) in zip(self.task.model.parameters(), self.message_pool["server"]["weight"] ):
                    local_param.data.copy_(global_param)

        self.task.train()
        self.ricci_emb, self.poinc_emb = self.task.model.get_w(self.task.data)
        
        
        
    def send_message(self):
        """
        Sends a message to the server containing the local model parameters, 
        the computed moment vectors, and the aggregation weights after post-processing.
        """
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.parameters()),
                "ricci_emb" : self.ricci_emb,
                "poinc_emb" : self.poinc_emb
            }
        

