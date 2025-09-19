import time
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import logging
import socket
import pickle
import numpy as np
import os
import threading
from collections import Counter

try:
    import psutil
except ImportError:
    psutil = None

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
        num_epochs: int = 5,
        device: str = None,
    ):
        self.worker_id = worker_id
        self.server_host = server_host
        self.server_port = server_port
        self.batch_size = batch_size
        self.num_epochs = num_epochs

        # Data partitioning
        self.data_partition_start = data_partition_start
        self.data_partition_end = data_partition_end

        # Model and training components
        if device == "cpu":
            self.device = torch.device("cpu")
        elif device == "gpu":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            )
        else:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            )
        # self.device = "cpu"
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

        # Network and system profiling
        self.net_bytes_sent = 0
        self.net_bytes_received = 0
        self._cpu_samples = []
        self._mem_samples = []
        self._monitor_stop = threading.Event()
        if psutil is None:
            logging.getLogger(f"Worker-{worker_id}").warning("psutil not installed; CPU/memory profiling disabled.")
        else:
            self._monitor_thread = threading.Thread(target=self._resource_monitor_loop, daemon=True)
            self._monitor_thread.start()

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(f"Worker-{self.worker_id}")

        self.logger.info(f"Worker {self.worker_id} initialized.")

    def _resource_monitor_loop(self):
        if psutil is None:
            return
        proc = psutil.Process(os.getpid())
        try:
            proc.cpu_percent(None)  # prime
        except Exception:
            pass
        interval = 1.0
        while not self._monitor_stop.is_set():
            try:
                cpu = proc.cpu_percent(None)
                mem = proc.memory_info().rss
                self._cpu_samples.append(cpu)
                self._mem_samples.append(mem)
            except Exception:
                pass
            self._monitor_stop.wait(interval)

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
        msg_data = pickle.dumps(register_message)
        send_message(self.socket, msg_data)
        self.net_bytes_sent += len(msg_data)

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
        # bn_buffers = self.get_batchnorm_buffers()

        send_start = time.time()
        message = DistributedMessage(
            MessageType.GRADIENT_PUSH,
            self.worker_id,
            data={
                "grad_flat": flat.numpy().tobytes(),
                "numel": int(flat.numel()),
                "dtype": "float32",
                "batch_size": int(batch_size),
                # "batchnorm_buffers": bn_buffers,
            },
        )
        msg_data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
        send_message(self.socket, msg_data)
        self.net_bytes_sent += len(msg_data)
        send_time = time.time() - send_start
        self.profiling['send_gradient_message'].append(send_time)

    def receive_parameters(self):
        """Receive updated parameters from parameter server"""
        receive_start = time.time()
        message_data = receive_message(self.socket, self.logger)
        if not message_data:
            self.logger.error("No data received from server.")
            return
        self.net_bytes_received += len(message_data)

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

    def train(self):
        """Main training loop"""
        self.logger.info(f"Starting training for {self.num_epochs} epochs...")

        for epoch in range(self.num_epochs):
            self.logger.info(f"Epoch [{epoch+1}/{self.num_epochs}]")

            avg_loss, epoch_time = self.train_epoch()

            self.logger.info(
                f"Epoch {epoch+1} completed - Loss: {avg_loss:.4f}, Time: {epoch_time:.2f}s"
            )

        # Notify server of completion
        complete_message = DistributedMessage(
            MessageType.TRAINING_COMPLETE, self.worker_id
        )
        msg_data = pickle.dumps(complete_message)
        send_message(self.socket, msg_data)
        self.net_bytes_sent += len(msg_data)

        self.print_performance_summary()
        # stop monitor
        if psutil is not None:
            self._monitor_stop.set()
            if hasattr(self, "_monitor_thread"):
                self._monitor_thread.join(timeout=1.0)

    def _human_bytes(self, num_bytes: int) -> str:
        units = ["B", "KB", "MB", "GB", "TB"]
        s = float(num_bytes)
        i = 0
        while s >= 1024.0 and i < len(units) - 1:
            s /= 1024.0
            i += 1
        return f"{s:.2f}{units[i]}"

    def _summarize_cpu_mem(self):
        # CPU summary
        cpu_mode = None
        cpu_min = cpu_max = None
        if self._cpu_samples:
            cpu_min = min(self._cpu_samples)
            cpu_max = max(self._cpu_samples)
            # mode by integer bucket
            buckets = Counter(int(round(v)) for v in self._cpu_samples)
            cpu_mode = buckets.most_common(1)[0][0]

        # Memory summary + "mode" in MB (binned)
        mem_min = mem_max = mem_peak = None
        mem_mode_mib = None
        if self._mem_samples:
            mem_min = min(self._mem_samples)
            mem_max = max(self._mem_samples)
            mem_peak = mem_max
            # bin memory (MB) to nearest 10MB and take most common
            bin_size_mb = 10
            mem_mib_samples = [int(round(b / (1024 * 1024))) for b in self._mem_samples]
            mem_buckets = Counter((m // bin_size_mb) * bin_size_mb for m in mem_mib_samples)
            if mem_buckets:
                mem_mode_mib = mem_buckets.most_common(1)[0][0]

        return {
            "cpu_mode": cpu_mode,
            "cpu_min": cpu_min,
            "cpu_max": cpu_max,
            "mem_min": mem_min,
            "mem_max": mem_max,
            "mem_peak": mem_peak,
            "mem_mode_mib": mem_mode_mib,
        }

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
        
        # Add system/network summary
        sys_sum = self._summarize_cpu_mem()
        print("\nSystem/Network Summary (Worker):")
        if sys_sum["cpu_mode"] is not None:
            print(f"  CPU usage: mode {sys_sum['cpu_mode']}% | range {sys_sum['cpu_min']:.0f}-{sys_sum['cpu_max']:.0f}%")
        else:
            print("  CPU usage: N/A (psutil not installed)")
        if sys_sum["mem_min"] is not None:
            mem_mode_str = f"{sys_sum['mem_mode_mib']}MB" if sys_sum.get("mem_mode_mib") is not None else "N/A"
            print(
                f"  Memory RSS: mode {mem_mode_str} | "
                f"range {self._human_bytes(sys_sum['mem_min'])} - {self._human_bytes(sys_sum['mem_max'])} | "
                f"peak {self._human_bytes(sys_sum['mem_peak'])}"
            )
        else:
            print("  Memory RSS: N/A (psutil not installed)")
        total_net = self.net_bytes_sent + self.net_bytes_received
        print(f"  Network: sent {self._human_bytes(self.net_bytes_sent)}, received {self._human_bytes(self.net_bytes_received)}, total {self._human_bytes(total_net)}")


def start_worker(
    worker_id,
    server_host="localhost",
    server_port=8888,
    data_partition_start=0,
    data_partition_end=None,
    batch_size=128,
    num_epochs=5,
    device=None,
):
    """Start a worker node"""
    worker = DistributedWorker(
        worker_id=worker_id,
        server_host=server_host,
        server_port=server_port,
        data_partition_start=data_partition_start,
        data_partition_end=data_partition_end,
        batch_size=batch_size,
        num_epochs=num_epochs,
        device=device,
    )

    try:
        worker.connect_to_server()
        worker.load_data_partition()
        worker.train()
    except KeyboardInterrupt:
        print(f"\nShutting down worker {worker_id}...")
    except Exception as e:
        print(f"Worker {worker_id} error: {e}")
