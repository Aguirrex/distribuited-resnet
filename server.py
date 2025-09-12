import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import socket
import threading
import pickle
import time
import json
from typing import Dict, List, Any
import argparse
import logging

from resnet import Resnet
from basic_block import BasicBlock

from utils import MessageType, DistributedMessage
from utils.messaging import send_message, receive_message


class ParameterServer:
    def __init__(self, host="localhost", port=8888, num_workers=2):
        self.host = host
        self.port = port
        self.num_workers = num_workers
        self.registered_workers = set()
        self.worker_sockets = {}
        self.worker_threads = []
        self.workers_finished = 0
        self.should_shutdown = False  # New flag to indicate server shutdown

        # Global model state
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.global_model = Resnet(block=BasicBlock, layers=[5, 5, 5])
        self.global_model.to(self.device)
        self.model_version = 0
        self.optimizer = optim.SGD(
            self.global_model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
        )

        total_epochs = 5
        batch_size = 128
        dataset_size = 50000
        updates_per_epoch = (dataset_size // num_workers) // batch_size
        total_updates = total_epochs * updates_per_epoch

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_updates
        )

        # Synchronization state
        self.lock = threading.Lock()
        self.gradients_received = {}
        self.batch_sizes_received = {}
        self.batchnorm_buffers_received = {}
        self.waiting_for_workers = set()

        # Performance tracking
        self.round_times = []
        self.communication_times = []
        self.eval_history = []

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("ParameterServer")

        self.logger.info(
            f"Parameter server initialized with {self.num_workers} expected workers"
        )
        self.test_loader = self._load_test_data()

    def _load_test_data(self):
        """Load CIFAR-10 test dataset for evaluation"""
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean, std)]
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root="./data", train=False, download=True, transform=transform
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=128, shuffle=False, num_workers=2
        )
        self.logger.info("Test dataset loaded for evaluation.")
        return test_loader

    def start_server(self):
        """Start the parameter server and wait for worker connections"""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(self.num_workers)

        self.logger.info(f"Parameter server listening on {self.host}:{self.port}")

        # Accept worker connections
        while len(self.registered_workers) < self.num_workers:
            try:
                client_socket, address = self.server_socket.accept()
                self.logger.info(f"A new worker was connected on {address}")

                # Handle each worker in separate thread
                worker_thread = threading.Thread(
                    target=self.handle_worker, args=(client_socket, address)
                )
                worker_thread.start()
                self.worker_threads.append(worker_thread)
            except Exception as e:
                self.logger.error(f"Error accepting connection: {e}")
                break

        try:
            # Wait for all workers to complete their training
            self.logger.info("Waiting for all workers to complete training...")
            while not self.should_shutdown:
                with self.lock:
                    if self.workers_finished >= self.num_workers:
                        self.should_shutdown = True
                        self.logger.info("All workers have completed their training, shutting down server.")
                        break

            # Close the server socket to stop accepting new connections
            self.logger.info("Closing server socket...")
            self.server_socket.close()
            
            # Join worker threads
            self.logger.info("Joining worker threads...")
            for t in self.worker_threads:
                t.join()  # Reduce timeout to avoid long waits

        finally:
            self.logger.info("Running final model evaluation...")
            self.evaluate_model()
            self.print_performance_summary()
            self.logger.info("Server shutdown complete.")

    def handle_worker(self, client_socket, address):
        """Handle communication with a specific worker"""
        worker_id = None
        try:
            while not self.should_shutdown:
                # Receive message
                message_data = receive_message(client_socket, self.logger)
                if not message_data:
                    break

                message = pickle.loads(message_data)

                if message.msg_type == MessageType.WORKER_REGISTER:
                    worker_id = message.worker_id
                    self.registered_workers.add(worker_id)
                    self.worker_sockets[worker_id] = client_socket
                    self.logger.info(f"Worker {worker_id} registered")

                    # Send initial model parameters
                    self.send_parameters_to_worker(client_socket)

                elif message.msg_type == MessageType.GRADIENT_PUSH:
                    self.handle_gradient_push(message)

                elif message.msg_type == MessageType.PARAMETER_PULL:
                    self.send_parameters_to_worker(client_socket)

                elif message.msg_type == MessageType.TRAINING_COMPLETE:
                    self.logger.info(f"Worker {worker_id} completed training")
                    with self.lock:
                        self.workers_finished += 1
                        if self.workers_finished >= self.num_workers:
                            self.should_shutdown = True
                    break

        except Exception as e:
            self.logger.error(f"Error handling worker {worker_id}: {e}")
        finally:
            if worker_id is not None and worker_id in self.registered_workers:
                self.registered_workers.remove(worker_id)
                if worker_id in self.worker_sockets:
                    del self.worker_sockets[worker_id]
            client_socket.close()
            self.logger.info(f"Worker handler thread for worker {worker_id} exiting")

    def handle_gradient_push(self, message):
        """Handle gradient updates from workers (synchronous approach)"""
        with self.lock:
            worker_id = message.worker_id
            gradients = message.data["gradients"]
            batch_size = message.data["batch_size"]
            batchnorm_buffers = message.data["batchnorm_buffers"]

            # Store gradients and batch size
            self.gradients_received[worker_id] = gradients
            self.batch_sizes_received[worker_id] = batch_size if batch_size else 0
            self.batchnorm_buffers_received[worker_id] = (
                batchnorm_buffers if batchnorm_buffers else {}
            )

            # Check if we've received gradients from all workers
            if len(self.gradients_received) == self.num_workers:
                round_start_time = time.time()

                # Aggregate gradients (weighted by batch size)
                self.aggregate_and_update_model()

                # Clear for next round
                self.gradients_received.clear()
                self.batch_sizes_received.clear()
                self.batchnorm_buffers_received.clear()
                self.model_version += 1

                # Send updated parameters to all workers
                self.broadcast_updated_parameters()

                round_time = time.time() - round_start_time
                self.round_times.append(round_time)

                if self.model_version % 50 == 0:
                    self.evaluate_model()

    @torch.no_grad()
    def _aggregate_and_apply_bn_buffers(self) -> None:
        if not self.batchnorm_buffers_received:
            return

        # Compute total samples for weighting
        total_batch_samples = sum(int(bs) for bs in self.batch_sizes_received.values())
        if total_batch_samples <= 0:
            return

        # Iterate over BN buffers in the model
        for buffer_name, global_buffer in self.global_model.named_buffers():
            is_running_mean = buffer_name.endswith("running_mean")
            is_running_var = buffer_name.endswith("running_var")
            is_batches_tracked = buffer_name.endswith("num_batches_tracked")

            if not (is_running_mean or is_running_var or is_batches_tracked):
                continue  # skip non-BN buffers

            if is_batches_tracked:
                # Use the maximum counter among workers
                max_counter = None
                for _, worker_buffers in self.batchnorm_buffers_received.items():
                    local_val = worker_buffers.get(buffer_name)
                    if local_val is None:
                        continue
                    local_val = local_val.to(self.device)
                    if max_counter is None or local_val.item() > max_counter.item():
                        max_counter = local_val
                if max_counter is not None:
                    global_buffer.copy_(max_counter.to(dtype=global_buffer.dtype))
                continue

            # Weighted average for running_mean / running_var
            weighted_sum = None
            for worker_id, worker_buffers in self.batchnorm_buffers_received.items():
                local_val = worker_buffers.get(buffer_name)
                if local_val is None:
                    continue
                weight = float(self.batch_sizes_received.get(worker_id, 0)) / float(
                    total_batch_samples
                )
                contribution = (
                    local_val.to(self.device).to(dtype=global_buffer.dtype) * weight
                )
                weighted_sum = (
                    contribution
                    if weighted_sum is None
                    else weighted_sum + contribution
                )

            if weighted_sum is not None:
                if weighted_sum.shape != global_buffer.shape:
                    raise RuntimeError(
                        f"[BN aggregation] Shape mismatch for buffer '{buffer_name}': "
                        f"got {tuple(weighted_sum.shape)} vs model {tuple(global_buffer.shape)}"
                    )
                global_buffer.copy_(weighted_sum)

    def aggregate_and_update_model(self):
        """Aggregate gradients from all workers and update global model"""
        total_samples = sum(self.batch_sizes_received.values())

        # Initialize aggregated gradients
        aggregated_gradients = {}

        # Get parameter names from the first worker's gradients
        first_worker_id = next(iter(self.gradients_received.keys()))
        param_names = list(self.gradients_received[first_worker_id].keys())

        # Aggregate gradients (weighted average by batch size)
        for param_name in param_names:
            weighted_sum = torch.zeros_like(
                self.gradients_received[first_worker_id][param_name]
            )

            for worker_id, gradients in list(self.gradients_received.items()):
                weight = self.batch_sizes_received[worker_id] / total_samples
                weighted_sum += gradients[param_name] * weight

            aggregated_gradients[param_name] = weighted_sum

        # Apply aggregated gradients to global model
        self.optimizer.zero_grad()

        # Set gradients manually
        for name, param in self.global_model.named_parameters():
            if name in aggregated_gradients:
                param.grad = aggregated_gradients[name].to(self.device)

        # Update model parameters
        self.optimizer.step()
        self.scheduler.step()

        # Update BatchNorm running stats with averaged buffers
        self._aggregate_and_apply_bn_buffers()

        if self.model_version % 100 == 0:
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(f"Update #{self.model_version}: LR = {current_lr:.6f}")

    def broadcast_updated_parameters(self):
        """Send updated model parameters to all registered workers"""
        param_state = {
            k: v
            for k, v in self.global_model.state_dict().items()
            if not (
                k.endswith("num_batches_tracked")
                or k.endswith("running_mean")
                or k.endswith("running_var")
            )
        }
        message = DistributedMessage(
            MessageType.PARAMETER_PULL,
            worker_id=-1,  # Server message
            data={"model_state": param_state, "version": self.model_version},
        )

        message_data = pickle.dumps(message)

        for worker_id, worker_socket in list(self.worker_sockets.items()):
            try:
                send_message(worker_socket, message_data)
            except Exception as e:
                self.logger.error(
                    f"Failed to send parameters to worker {worker_id}: {e}"
                )

    def send_parameters_to_worker(self, client_socket):
        """Send current model parameters to a specific worker"""
        param_state = {
            k: v
            for k, v in self.global_model.state_dict().items()
            if not (
                k.endswith("num_batches_tracked")
                or k.endswith("running_mean")
                or k.endswith("running_var")
            )
        }

        message = DistributedMessage(
            MessageType.PARAMETER_PULL,
            worker_id=-1,
            data={"model_state": param_state, "version": self.model_version},
        )

        message_data = pickle.dumps(message)
        send_message(client_socket, message_data)

    def evaluate_model(self):
        """Evaluate the global model on the test set"""
        self.global_model.eval()
        test_loss = 0
        correct = 0
        total = 0
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.global_model(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        avg_loss = test_loss / len(self.test_loader)
        accuracy = 100.0 * correct / total

        self.eval_history.append(
            {"version": self.model_version, "loss": avg_loss, "accuracy": accuracy}
        )

        self.logger.info(
            f"EVAL (Update #{self.model_version}): "
            f"Test Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%"
        )
        self.global_model.train()

    def print_performance_summary(self):
        """Print server performance statistics"""
        if self.round_times:
            avg_round_time = sum(self.round_times) / len(self.round_times)
            print(f"\nParameter Server Performance:")
            print(f"  Total rounds: {len(self.round_times)}")
            print(f"  Average round time: {avg_round_time:.3f}s")
            print(f"  Min round time: {min(self.round_times):.3f}s")
            print(f"  Max round time: {max(self.round_times):.3f}s")

        if self.eval_history:
            print("\nEvaluation History:")
            for eval_point in self.eval_history:
                print(
                    f"  Update {eval_point['version']}: Loss={eval_point['loss']:.4f}, Accuracy={eval_point['accuracy']:.2f}%"
                )


# Utility functions for running distributed training
def start_parameter_server(num_workers=2, port=8888):
    """Start parameter server"""
    server = ParameterServer(port=port, num_workers=num_workers)
    try:
        server.start_server()
    except KeyboardInterrupt:
        print("\nShutting down parameter server...")
    finally:
        server.print_performance_summary()
