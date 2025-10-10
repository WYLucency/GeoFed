import os
import copy
import json
import datetime
import time
import torch
from collections.abc import Iterable
from utils.basic_utils import total_size

class Logger:
    """Logger class for tracking and saving evaluation results and communication costs.

    Args:
        args (Namespace): Arguments specifying logging and evaluation parameters.
        message_pool (dict): A pool of messages exchanged during the evaluation.
        task_path (str): Path to the task directory.
        personalized (bool): Whether to log personalized communication costs.

    Attributes:
        log_path (str): Path to the log file.
        start_time (float): Start time of the evaluation.
        comm_cost (list): List of communication costs per round.
        metrics_list (list): List of evaluation metrics.
    """
    def __init__(self, args, message_pool, task_path, personalized=False):
        self.args = args
        self.message_pool = message_pool
        self.debug = self.args.debug
        self.task_path = task_path
        self.metrics_list = []
        self.personalized = personalized
        
        # Track best results
        self.best_val_accuracy = 0.0
        self.best_test_accuracy = 0.0
        self.best_val_round = 0
        self.best_test_round = 0
        
        
        if args.log_root is None:
            log_root = os.path.join(self.task_path, "debug")
        else:
            log_root = args.log_root
            
        if args.log_name is None:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")    
            log_name = f"{self.args.fl_algorithm}_{current_time}.txt"
        else:
            log_name = args.log_name + ".txt"
             
        
        self.log_path = os.path.join(log_root, log_name)
        self.start_time = time.time()
        self.comm_cost = []
    
    def add_log(self, evaluation_result):
        """Add an evaluation result to the log.
        Args:
            evaluation_result (dict): The evaluation result to be logged.
        """
        if not self.debug:
            return
        self.metrics_list.append(copy.deepcopy(evaluation_result))
        
        # Update best results tracking
        current_round = evaluation_result.get('current_round', len(self.metrics_list) - 1)
        val_accuracy = evaluation_result.get('current_val_accuracy', 0.0)
        test_accuracy = evaluation_result.get('current_test_accuracy', 0.0)
        
        
        
        if val_accuracy > self.best_val_accuracy:
            self.best_val_accuracy = val_accuracy
            self.best_val_round = current_round
            for client_id in range(self.args.num_clients):  
                embedding = evaluation_result.get(f'current_embedding_client_{client_id}', None)
                torch.save(embedding, f"{self.task_path}/embedding_{self.args.fl_algorithm}_client_{client_id}.pt")
            
        if test_accuracy > self.best_test_accuracy:
            self.best_test_accuracy = test_accuracy
            self.best_test_round = current_round
            for client_id in range(self.args.num_clients):  
                embedding = evaluation_result.get(f'current_embedding_client_{client_id}', None)
                torch.save(embedding, f"{self.task_path}/embedding_{self.args.fl_algorithm}_client_{client_id}.pt")
        
        # cost
        if self.args.comm_cost:
            comm_cost = 0
            for client_id in self.message_pool["sampled_clients"]:
                comm_cost += total_size(self.message_pool[f'client_{client_id}'])
            
            if self.personalized:
                comm_cost += total_size(self.message_pool[f'server'])
            else:
                comm_cost += len(self.message_pool['sampled_clients']) * total_size(self.message_pool[f'server'])
            
            self.comm_cost.append(comm_cost)
    
    def save(self):
        """Save the log to a file."""
        if not self.debug:
            return
        
        if not os.path.exists(os.path.dirname(self.log_path)):
            os.makedirs(os.path.dirname(self.log_path))
            
        log = {
            "args": vars(self.args),
            "time": time.time() - self.start_time,
            "metric": self.metrics_list,
        }
        
        if self.args.comm_cost:
            log["avg_cost_per_round"] = sum(self.comm_cost) / len(self.comm_cost) / 1024 # KB
        
        # Save as readable text format
        with open(self.log_path, 'w', encoding='utf-8') as file:
            file.write("=" * 80 + "\n")
            file.write("FEDERATED LEARNING LOG\n")
            file.write("=" * 80 + "\n\n")
            
            # Write configuration
            file.write("CONFIGURATION:\n")
            file.write("-" * 40 + "\n")
            for key, value in log["args"].items():
                file.write(f"{key}: {value}\n")
            file.write("\n")
            
            # Write execution time
            file.write(f"EXECUTION TIME: {log['time']:.2f} seconds\n\n")
            
            # Write communication cost if available
            if self.args.comm_cost and 'avg_cost_per_round' in log:
                file.write(f"AVERAGE COMMUNICATION COST PER ROUND: {log['avg_cost_per_round']:.2f} KB\n\n")
            
            # Write best results
            file.write("BEST RESULTS:\n")
            file.write("-" * 40 + "\n")
            file.write(f"best_round: {self.best_val_round}\n")
            file.write(f"best_val_accuracy: {self.best_val_accuracy:.4f}\n")
            file.write(f"best_test_accuracy: {self.best_test_accuracy:.4f}\n")
            file.write(f"best_test_round: {self.best_test_round}\n\n")
            
            # Write metrics for each round
            file.write("EVALUATION METRICS:\n")
            file.write("-" * 40 + "\n")
            for i, metric in enumerate(log["metric"]):
                file.write(f"Round {i + 1}:\n")
                for key, value in metric.items():
                    if isinstance(value, (int, float)):
                        file.write(f"  {key}: {value:.6f}\n")
                    else:
                        file.write(f"  {key}: {value}\n")
                file.write("\n")
            
