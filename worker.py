import time
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import logging
import socket
import pickle
import numpy as np

from utils import DistributedMessage, MessageType
from utils.messaging import send_message, receive_message
from resnet import Resnet
from basic_block import BasicBlock


class DistributedWorker:
    def __init__(
        self,
        worker_id: int,
        server_host: str = "localhost",
        server_port: int = 8888,
        batch_size: int = 128,
        data_partition_start: int = 0,
        data_partition_end: int = None,
    ):
        self.worker_id = worker_id
        self.server_host = server_host
        self.server_port = server_port
        self.batch_size = batch_size

        # Data partitioning
        self.data_partition_start = data_partition_start
        self.data_partition_end = data_partition_end

        # Model and training components
        # self.device = torch.device(
        #     "cuda"
        #     if torch.cuda.is_available()
        #     else "mps" if torch.backends.mps.is_available() else "cpu"
        # )
        self.device = "cpu"
        self.local_model = Resnet(BasicBlock, [5, 5, 5])
        self.local_model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()

        # Performance tracking
        self.communication_times = []
        self.computation_times = []
        self.epoch_times = []
        
        # Detailed profiling
        self.profiling = {
            'data_loading': [],
            'forward_pass': [],
            'backward_pass': [],
            'flatten_gradients': [],
            'batchnorm_extraction': [],
            'send_gradient_message': [],
            'receive_parameters': [],
            'deserialize_parameters': [],
            'update_model_params': [],
        }

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(f"Worker-{self.worker_id}")

        self.logger.info(f"Worker {self.worker_id} initialized.")

    def connect_to_server(self):
        max_retries = 10
        retry_delay = 2  # Seconds

        for attempt in range(max_retries):
            try:
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect((self.server_host, self.server_port))
                self.logger.info(
                    f"Successfully connected to server {self.server_host}:{self.server_port}"
                )
                break

            except Exception as e:
                self.logger.warning(
                    f"Connection refused. Retrying in {retry_delay}s... (Attempt {attempt + 1}/{max_retries})"
                )
                time.sleep(retry_delay)
        else:
            self.logger.error("Failed to connect to the server after multiple retries.")
            raise ConnectionRefusedError("Could not connect to the parameter server.")

        # Register with server
        register_message = DistributedMessage(
            MessageType.WORKER_REGISTER, self.worker_id
        )

        send_message(self.socket, pickle.dumps(register_message))

        self.receive_parameters()

        self.logger.info(
            f"Worker {self.worker_id} connected to parameter server at {self.server_host}:{self.server_port}"
        )

    def load_data_partition(self):
        start_time = time.time()
        
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)

        # Data preprocessing
        transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

        # Load full dataset
        full_dataset = torchvision.datasets.CIFAR10(
            root="./data", train=True, download=True, transform=transform
        )

        # Create partition
        if self.data_partition_end is None:
            self.data_partition_end = len(full_dataset)

        partition_indices = list(
            range(self.data_partition_start, self.data_partition_end)
        )
        self.dataset = torch.utils.data.Subset(full_dataset, partition_indices)

        self.data_loader = torch.utils.data.DataLoader(
            self.dataset, batch_size=self.batch_size, shuffle=True, num_workers=2
        )

        load_time = time.time() - start_time
        self.logger.info(f"Worker {self.worker_id} loaded {len(self.dataset)} samples in {load_time:.3f}s")
        self.logger.info(
            f"Data partition: [{self.data_partition_start}:{self.data_partition_end}]"
        )

    def train_epoch(self):
        self.local_model.train()
        epoch_start_time = time.time()

        total_loss = 0.0
        num_batches = 0.0
        
        batch_load_start = time.time()
        
        for batch_idx, (inputs, targets) in enumerate(self.data_loader):
            # Measure data loading time
            data_load_time = time.time() - batch_load_start
            self.profiling['data_loading'].append(data_load_time)
            
            batch_start_time = time.time()

            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            # Forward pass timing
            forward_start = time.time()
            outputs = self.local_model(inputs)
            loss = self.criterion(outputs, targets)
            forward_time = time.time() - forward_start
            self.profiling['forward_pass'].append(forward_time)

            # Backward pass timing
            backward_start = time.time()
            self.local_model.zero_grad()
            loss.backward()
            backward_time = time.time() - backward_start
            self.profiling['backward_pass'].append(backward_time)

            batch_computation_time = time.time() - batch_start_time

            # Send gradients to parameter server
            comm_start_time = time.time()
            self.send_gradients(len(inputs))

            # Receive updated parameters
            self.receive_parameters()

            comm_time = time.time() - comm_start_time

            # Track performance
            self.communication_times.append(comm_time)
            self.computation_times.append(batch_computation_time)

            total_loss += loss.item()
            num_batches += 1

            if batch_idx % 50 == 49:
                self.logger.info(
                    f"Batch [{batch_idx+1}/{len(self.data_loader)}] | "
                    f"Loss: {loss.item():.3f} | "
                    f"Forward: {forward_time:.3f}s | "
                    f"Backward: {backward_time:.3f}s | "
                    f"Compute: {batch_computation_time:.3f}s | "
                    f"Comm: {comm_time:.3f}s"
                )
                
            # Start timing for next batch loading
            batch_load_start = time.time()
            
        epoch_time = time.time() - epoch_start_time
        self.epoch_times.append(epoch_time)

        avg_loss = total_loss / num_batches
        return avg_loss, epoch_time

    @torch.no_grad()
    def get_batchnorm_buffers(self):
        """Extract batchnorm running mean and var"""
        bn_start = time.time()

        if not hasattr(self, "_bn_buffer_map"):
            self._bn_buffer_map = {
                name: buf
                for name, buf in self.local_model.named_buffers()
                if name.endswith("running_mean")
                or name.endswith("running_var")
                or name.endswith("num_batches_tracked")
            }
        
        out = {}
        for name, buffer in self._bn_buffer_map.items():
            buffer = buffer.detach()
            if buffer.device.type != 'cpu':
                buffer = buffer.to("cpu")
            out[name] = buffer.contiguous()
                
        bn_time = time.time() - bn_start
        self.profiling['batchnorm_extraction'].append(bn_time)
        return out

    @torch.no_grad()
    def _flatten_grads_cpu(self) -> torch.Tensor:
        """Returns all gradients as a single 1D tensor on CPU (float32)"""
        flatten_start = time.time()
        
        grads = [
            (p.grad.detach().to(self.device, dtype=torch.float32, non_blocking=True).contiguous()
            if p.grad is not None
            else torch.zeros_like(p, dtype=torch.float32, device=self.device))
            for p in self.local_model.parameters()
        ]

        flat_cpu = torch.nn.utils.parameters_to_vector(grads).to("cpu", non_blocking=True).contiguous() 
        self.profiling['flatten_gradients'].append(
            time.time() - flatten_start
        )
        return flat_cpu

    def send_gradients(
        self,
        batch_size: int,
    ):
        flat = self._flatten_grads_cpu()
        bn_buffers = self.get_batchnorm_buffers()

        send_start = time.time()
        message = DistributedMessage(
            MessageType.GRADIENT_PUSH,
            self.worker_id,
            data={
                "grad_flat": flat.numpy().tobytes(),
                "numel": int(flat.numel()),
                "dtype": "float32",
                "batch_size": int(batch_size),
                "batchnorm_buffers": bn_buffers,
            },
        )
        send_message(self.socket, pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))
        send_time = time.time() - send_start
        self.profiling['send_gradient_message'].append(send_time)

    def receive_parameters(self):
        """Receive updated parameters from parameter server"""
        receive_start = time.time()
        message_data = receive_message(self.socket, self.logger)
        if not message_data:
            self.logger.error("No data received from server.")
            return
            
        deserialize_start = time.time()
        message = pickle.loads(message_data)
        deserialize_time = time.time() - deserialize_start
        self.profiling['deserialize_parameters'].append(deserialize_time)
        
        receive_time = time.time() - receive_start - deserialize_time
        self.profiling['receive_parameters'].append(receive_time)

        update_start = time.time()
        if "params_flat" in message.data:
            numel = int(message.data["numel"])
            arr = np.frombuffer(message.data["params_flat"], dtype=np.float32, count=numel).copy()
            flat = torch.from_numpy(arr)

            offset = 0
            for param in self.local_model.parameters():
                n = param.numel()
                param.data.copy_(flat[offset : offset + n].view_as(param)).to(self.device)
                offset += n
        else:
            # last version (without flat params)
            model_state = message.data["model_state"]
            self.local_model.load_state_dict(model_state, strict=False)
            
        update_time = time.time() - update_start
        self.profiling['update_model_params'].append(update_time)

    def train(self, num_epochs=5):
        """Main training loop"""
        self.logger.info(f"Starting training for {num_epochs} epochs...")

        for epoch in range(num_epochs):
            self.logger.info(f"Epoch [{epoch+1}/{num_epochs}]")

            avg_loss, epoch_time = self.train_epoch()

            self.logger.info(
                f"Epoch {epoch+1} completed - Loss: {avg_loss:.4f}, Time: {epoch_time:.2f}s"
            )

        # Notify server of completion
        complete_message = DistributedMessage(
            MessageType.TRAINING_COMPLETE, self.worker_id
        )
        send_message(self.socket, pickle.dumps(complete_message))

        self.print_performance_summary()

    def print_performance_summary(self):
        """Print worker performance statistics"""
        if self.communication_times and self.computation_times:
            avg_comm_time = sum(self.communication_times) / len(
                self.communication_times
            )
            avg_comp_time = sum(self.computation_times) / len(self.computation_times)
            avg_epoch_time = sum(self.epoch_times) / len(self.epoch_times)

            comm_percentage = (avg_comm_time / (avg_comm_time + avg_comp_time)) * 100

            print(f"\nWorker {self.worker_id} Performance Summary:")
            print(f"  Data partition size: {len(self.dataset)} samples")
            print(f"  Average epoch time: {avg_epoch_time:.2f}s")
            print(f"  Average computation time per batch: {avg_comp_time:.3f}s")
            print(f"  Average communication time per batch: {avg_comm_time:.3f}s")
            print(f"  Communication overhead: {comm_percentage:.1f}%")
            print(f"  Total batches processed: {len(self.computation_times)}")
            
            # Print detailed profiling information
            print("\nDetailed Profiling Breakdown:")
            
            # Process profiling data
            profile_summary = {}
            for category, times in self.profiling.items():
                if times:
                    avg = sum(times) / len(times)
                    total = sum(times)
                    percentage = (total / sum(self.epoch_times)) * 100 if self.epoch_times else 0
                    profile_summary[category] = (avg, total, percentage)
            
            # Sort by total time (descending)
            sorted_profile = sorted(profile_summary.items(), key=lambda x: x[1][1], reverse=True)
            
            # Print the results
            print(f"{'Operation':<25} {'Avg Time/Batch':<15} {'Total Time':<15} {'% of Total':<10}")
            print("-" * 65)
            for op, (avg, total, pct) in sorted_profile:
                print(f"{op.replace('_', ' ').title():<25} {avg:.4f}s {total:.2f}s {pct:.2f}%")


def start_worker(
    worker_id,
    server_host="localhost",
    server_port=8888,
    data_partition_start=0,
    data_partition_end=None,
):
    """Start a worker node"""
    worker = DistributedWorker(
        worker_id=worker_id,
        server_host=server_host,
        server_port=server_port,
        data_partition_start=data_partition_start,
        data_partition_end=data_partition_end,
    )

    try:
        worker.connect_to_server()
        worker.load_data_partition()
        worker.train(num_epochs=5)
    except KeyboardInterrupt:
        print(f"\nShutting down worker {worker_id}...")
    except Exception as e:
        print(f"Worker {worker_id} error: {e}")
