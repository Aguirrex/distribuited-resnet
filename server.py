import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import socket
import threading
import pickle
import time
import logging
import numpy as np
import os
from collections import Counter
try:
    import psutil
except ImportError:
    psutil = None

from resnet import Resnet
from basic_block import BasicBlock

from utils import MessageType, DistributedMessage
from utils.messaging import send_message, receive_message


class ParameterServer:
    def __init__(self, host="localhost", port=8888, num_workers=2, batch_size=None, total_epochs=None, device=None):

        self.start_time = None
        self.end_time = None
        self.host = host
        self.port = port
        self.num_workers = num_workers
        self.registered_workers = set()
        self.worker_sockets = {}
        self.worker_threads = []
        self.workers_finished = 0
        self.should_shutdown = False 
        self.all_workers_done = threading.Event()


        # Global model state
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
        self.global_model = Resnet(block=BasicBlock, layers=[5, 5, 5])
        self.global_model.to(self.device)
        self.model_version = 0
        self.optimizer = optim.SGD(
            self.global_model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
        )

        self.total_epochs = total_epochs if total_epochs is not None else 5
        self.batch_size = batch_size if batch_size is not None else 128
        self.val_size = 5000  # validation set size
        dataset_size = 50000 - self.val_size
        updates_per_epoch = (dataset_size // num_workers) // self.batch_size
        total_updates = self.total_epochs * updates_per_epoch
        
        # Add tracking for updates within the current epoch
        self.updates_per_epoch = updates_per_epoch
        self.current_epoch_updates = 0
        self.current_epoch = 0

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_updates
        )

        # Synchronization state
        self.lock = threading.Lock()
        self.batch_sizes_received = {}
        self.batchnorm_buffers_received = {}

        self.gradients_received = {}

        # Performance tracking
        self.round_times = []
        self.eval_history = []
        
        # Detailed profiling metrics
        self.profiling = {
            'gradient_processing': [],
            'gradient_aggregation': [],
            'optimizer_step': [],
            'scheduler_step': [],
            'bn_buffer_aggregation': [],
            'parameter_flattening': [],
            'parameter_broadcasting': [],
            'model_evaluation': [],
            'parameter_serialization': [],
            'round_total': [],
        }
        
        self.round_wait_start = None

        # Network and system profiling
        self.net_bytes_sent = 0
        self.net_bytes_received = 0
        self._cpu_samples = []
        self._mem_samples = []
        self._monitor_stop = threading.Event()
        if psutil is None:
            logging.getLogger("ParameterServer").warning("psutil not installed; CPU/memory profiling disabled.")
        else:
            self._monitor_thread = threading.Thread(target=self._resource_monitor_loop, daemon=True)
            self._monitor_thread.start()

        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("ParameterServer")

        self.logger.info(
            f"Server initialized, {self.num_workers} expected workers"
        )

        self.val_size = 5000  # validation set size
        self.val_loader = self._load_validation_data(self.val_size)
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
            test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2
        )
        self.logger.info("Test dataset loaded for evaluation.")
        return test_loader
    
    def _load_validation_data(self, val_size=5000):
        """Create a validation loader from the first `val_size` samples of CIFAR-10 training set."""
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean, std)]
        )
        train_dataset = torchvision.datasets.CIFAR10(
            root="./data", train=True, download=True, transform=transform
        )
        # Deterministic validation slice: [0:val_size)
        val_indices = list(range(0, val_size))
        val_dataset = torch.utils.data.Subset(train_dataset, val_indices)
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2
        )
        self.logger.info(f"Validation dataset loaded with {val_size} samples.")
        return val_loader


    def _resource_monitor_loop(self):
        if psutil is None:
            return
        proc = psutil.Process(os.getpid())
        try:
            # prime parent and children
            proc.cpu_percent(None)
            for c in proc.children(recursive=True):
                try:
                    c.cpu_percent(None)
                except Exception:
                    pass
        except Exception:
            pass
        interval = 1  # puedes subir a 1.0 para más estabilidad
        while not self._monitor_stop.is_set():
            try:
                # bloquea 'interval' para el padre
                cpu = proc.cpu_percent(interval=interval)
                mem = proc.memory_info().rss
                # suma el uso de los hijos
                for c in proc.children(recursive=True):
                    try:
                        cpu += c.cpu_percent(None)
                        mem += c.memory_info().rss
                    except Exception:
                        pass
                self._cpu_samples.append(cpu)
                self._mem_samples.append(mem)
            except Exception:
                pass
            self._monitor_stop.wait(interval)

    # --- Added helpers for bytes formatting and CPU/memory summary ---
    def _human_bytes(self, num_bytes: int) -> str:
        units = ["B", "KB", "MB", "GB", "TB"]
        s = float(num_bytes)
        i = 0
        while s >= 1024.0 and i < len(units) - 1:
            s /= 1024.0
            i += 1
        return f"{s:.2f}{units[i]}"

    def _summarize_cpu_mem(self):
        cpu_mode = None
        cpu_min = cpu_max = None
        if self._cpu_samples:
            cpu_min = min(self._cpu_samples)
            cpu_max = max(self._cpu_samples)
            bin_size = 5.0  # % por bin
            # centro del bin: 154.7 -> 155, 151.9 -> 150
            buckets = Counter(int(round(v / bin_size)) * int(bin_size) for v in self._cpu_samples)
            cpu_mode = buckets.most_common(1)[0][0]
        mem_min = mem_max = mem_peak = None
        mem_mode_mib = None
        if self._mem_samples:
            mem_min = min(self._mem_samples)
            mem_max = max(self._mem_samples)
            mem_peak = mem_max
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
    # --- end helpers ---

    def start_server(self):
        """Start the parameter server and wait for worker connections"""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(self.num_workers)

        self.logger.info(f"Server listening on {self.host}:{self.port}")

        # Accept worker connections
        self.server_socket.settimeout(0.5) 
        while True:
            with self.lock:
                if len(self.registered_workers) >= self.num_workers:
                    self.start_time = time.time()
                    break

            try:
                client_socket, address = self.server_socket.accept()
                client_socket.settimeout(None)
                self.logger.info(f"Received worker on {address}")
                
                # Handle each worker in separate thread
                worker_thread = threading.Thread(
                    target=self.handle_worker, args=(client_socket, address)
                )
                worker_thread.start()
                self.worker_threads.append(worker_thread)
            except socket.timeout:
                continue  # Retry accepting connections

        self.logger.info("All workers connected, training started.")
        try:
            # Wait for all workers to complete their training
            self.all_workers_done.wait()
            # Capture total training time -------
            self.end_time = time.time()
            self.total_training_time = self.end_time - self.start_time
            self.logger.info(f"Total training time: {self.total_training_time}s")
            # -----------------------------------

            # Close the server socket to stop accepting new connections
            self.logger.info("Closing server socket...")
            self.server_socket.close()
            
            # Join worker threads
            self.logger.info("Joining worker threads...")
            for t in self.worker_threads:
                t.join()  # Reduce timeout to avoid long waits

        finally:
            # stop monitor before final evaluation/summary
            if psutil is not None:
                self._monitor_stop.set()
                if hasattr(self, "_monitor_thread"):
                    self._monitor_thread.join(timeout=1.0)
            self.logger.info("Running final model evaluation...")
            # self.evaluate_model(dataset='test')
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
                with self.lock:
                    self.net_bytes_received += len(message_data)
                message = pickle.loads(message_data)

                # self.logger.info(f"haciendo algo: {message.msg_type}, {message.worker_id}")

                if message.msg_type == MessageType.WORKER_REGISTER:
                    worker_id = message.worker_id
                    with self.lock:
                        self.registered_workers.add(worker_id)
                        self.worker_sockets[worker_id] = client_socket
                        
                    # Send initial model parameters
                    self.send_parameters_to_worker(client_socket)

                elif message.msg_type == MessageType.GRADIENT_PUSH:
                    self._handle_gradient_push(message)

                elif message.msg_type == MessageType.PARAMETER_PULL:
                    self.send_parameters_to_worker(client_socket)

                elif message.msg_type == MessageType.TRAINING_COMPLETE:
                    self.logger.info(f"Worker {worker_id} completed training")
                    with self.lock:
                        self.workers_finished += 1
                        if self.workers_finished >= self.num_workers:
                            self.logger.info("All workers have completed training, preparing to shut down server.")
                            self.should_shutdown = True
                            self.all_workers_done.set()
                    break

        except Exception as e:
            self.logger.error(f"Error handling worker {worker_id}: {e}")
        finally:
            with self.lock:
                if worker_id in self.registered_workers:
                    self.registered_workers.remove(worker_id)
                self.worker_sockets.pop(worker_id, None)
            client_socket.close()
            self.logger.info(f"Worker handler thread for worker {worker_id} exiting")
    
    @torch.no_grad() 
    def _flatten_model_parameters_cpu(self) -> torch.Tensor:
        start_time = time.time()

        flats = torch.nn.utils.parameters_to_vector(self.global_model.parameters())
        flats = flats.to("cpu").contiguous()

        flatten_time = time.time() - start_time
        self.profiling['parameter_flattening'].append(flatten_time)
        return flats
    
    def _broadcast_updated_parameters_flat(self):
        
        flat = self._flatten_model_parameters_cpu()
        broadcast_start = time.time()

        payload_bytes = flat.numpy().tobytes()
        message = DistributedMessage(
            MessageType.PARAMETER_PULL,
            worker_id=-1,
            data={
                "params_flat": payload_bytes,
                "numel": int(flat.numel()),
                "dtype": "float32",
                "version": self.model_version,
            },
        )
        message_data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)

        # Send in parallel to all workers
        threads = []
        for _, worker_socket in list(self.worker_sockets.items()):
            with self.lock:
                self.net_bytes_sent += len(message_data)
            t = threading.Thread(target=send_message, args=(worker_socket, message_data))
            t.daemon = True
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
            
        broadcast_time = time.time() - broadcast_start
        self.profiling['parameter_broadcasting'].append(broadcast_time)

    def _handle_gradient_push(self, message):
        # Start timing the full round
        round_start = time.time()
        
        """Fast path: gradients in a single binary buffer (flat)"""
        worker_id = message.worker_id
        grad_bytes = message.data["grad_flat"]
        numel = int(message.data["numel"])
        batch_size = int(message.data.get("batch_size", 0))
        batch_norm_buffers = message.data.get("batchnorm_buffers", None)
        
        # Initial processing of gradient message
        proc_start = time.time()
        # Store under lock as little as possible
        with self.lock:
            self.gradients_received[worker_id] = grad_bytes
            self.batch_sizes_received[worker_id] = batch_size if batch_size else 0
            if batch_norm_buffers is not None:
                self.batchnorm_buffers_received[worker_id] = batch_norm_buffers

            ready = (len(self.gradients_received) >= self.num_workers)
            
            # Capture snapshots and clear for next round
            if ready:
                flat_snapshot = dict(self.gradients_received)
                batch_size_snapshot = dict(self.batch_sizes_received)
                self.gradients_received.clear()
                self.batch_sizes_received.clear()
            else:
                self.profiling['gradient_processing'].append(time.time() - proc_start)
                return  # wait for more workers
        
        # Aggregation outside of lock
        agg_start = time.time()
        total_samples = max(1, sum(batch_size_snapshot.values()))
        agg = torch.zeros(numel, dtype=torch.float32)
        for current_worker_id, gradient_buffer in flat_snapshot.items():
            arr = np.frombuffer(gradient_buffer, dtype=np.float32, count=numel).copy()
            t = torch.from_numpy(arr)  # CPU
            w = float(batch_size_snapshot.get(current_worker_id, 0)) / float(total_samples)
            agg.add_(t, alpha=w)
        agg_time = time.time() - agg_start
        self.profiling['gradient_aggregation'].append(agg_time)

        # Apply aggregated gradient
        opt_start = time.time()
        self.optimizer.zero_grad(set_to_none=True)

        agg_dev = agg.to(self.device, non_blocking=True)

        offset = 0
        for p in self.global_model.parameters():
            n = p.numel()
            p.grad = agg_dev[offset:offset+n].view_as(p)
            offset += n

        self.optimizer.step()
        opt_time = time.time() - opt_start
        self.profiling['optimizer_step'].append(opt_time)
        
        scheduler_start = time.time()
        self.scheduler.step()
        scheduler_time = time.time() - scheduler_start
        self.profiling['scheduler_step'].append(scheduler_time)
        
        bn_start = time.time()
        # self._aggregate_and_apply_bn_buffers(batch_size_snapshot) 
        bn_time = time.time() - bn_start
        self.profiling['bn_buffer_aggregation'].append(bn_time)
        
        self.model_version += 1
        
        # Update the epoch counter and evaluate at the end of each epoch
        self.current_epoch_updates += 1
        if self.current_epoch_updates >= self.updates_per_epoch:
            self.logger.info(f"Epoch {self.current_epoch + 1} completed. Evaluating model...")
            eval_start = time.time()
            # self.evaluate_model(dataset='val')
            eval_time = time.time() - eval_start
            self.profiling['model_evaluation'].append(eval_time)
            self.current_epoch += 1
            self.current_epoch_updates = 0

        # Broadcast new parameters (flat + parallel)
        self._broadcast_updated_parameters_flat()
        
        # Complete round timing
        round_time = time.time() - round_start
        self.round_times.append(round_time)
        self.profiling['round_total'].append(round_time)

    @torch.no_grad()
    def _aggregate_and_apply_bn_buffers(self, batch_sizes=None) -> None:
        if not self.batchnorm_buffers_received:
            # self.logger.warning("[BN aggregation] No BN buffers received from workers")
            return

        bs = batch_sizes or getattr(self, "batch_sizes_received", {}) or {}
        total = int(sum(int(x) for x in bs.values()))
        if total <= 0:
            self.logger.warning("[BN aggregation] Total batch samples is zero or negative")
            return

        # Cache metadata BN (and total numel) only once
        if not hasattr(self, "_bn_float_meta"):
            bn_float, bn_count = [], []
            for name, buf in self.global_model.named_buffers():
                if name.endswith(("running_mean", "running_var")):
                    bn_float.append((name, tuple(buf.shape), buf.numel(), buf))
                elif name.endswith("num_batches_tracked"):
                    bn_count.append((name, buf))
            self._bn_float_meta = bn_float
            self._bn_counter_meta = bn_count
            self._bn_total_numel = sum(n for _, _, n, _ in bn_float)

        bn_float = self._bn_float_meta
        bn_count = self._bn_counter_meta
        total_float_numel = getattr(self, "_bn_total_numel", sum(n for _, _, n, _ in bn_float))

        if total_float_numel == 0 and not bn_count:
            self.logger.warning("[BN aggregation] No BN buffers found in model")
            return

        snap = dict(self.batchnorm_buffers_received)

        # --- running_mean/var aggregation (if applicable) ---
        if total_float_numel > 0:
            agg = torch.zeros(total_float_numel, dtype=torch.float32)  # CPU
            for wid, wbufs in snap.items():
                w = float(bs.get(wid, 0)) / float(total)
                if w <= 0.0:
                    continue
                pos = 0
                for name, shape, numel, _ in bn_float:
                    t = wbufs.get(name)
                    if t is None:
                        pos += numel
                        continue
                    tv = t.to(dtype=torch.float32, device="cpu").contiguous().view(-1)
                    if tv.numel() != numel:
                        self.logger.warning(f"[BN aggregation] Size mismatch for '{name}' from worker {wid}: "
                                            f"got {tv.numel()} vs expected {numel}. Skipping this buffer.")
                        pos += numel
                        continue
                    agg[pos:pos + numel].add_(tv, alpha=w)
                    pos += numel

            # apply to model
            agg_dev = agg.to(self.device, non_blocking=True)
            pos = 0
            for name, shape, numel, dst in bn_float:
                sl = agg_dev[pos:pos + numel].view(shape)
                if tuple(dst.shape) != shape:
                    self.logger.warning(f"[BN aggregation] Shape mismatch for '{name}': {tuple(dst.shape)} vs {shape}. Skipping.")
                else:
                    dst.copy_(sl)
                pos += numel

        # --- num_batches_tracked: max per layer (vectorized) ---
        for name, dst in bn_count:
            vals = [wb[name].to("cpu") for wb in snap.values() if name in wb]
            if vals:
                dst.copy_(torch.stack(vals).max(dim=0).values.to(device=self.device, dtype=dst.dtype))
    
                    
    def send_parameters_to_worker(self, client_socket):
        """Send current model parameters to a specific worker"""
        serial_start = time.time()
        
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
        with self.lock:
            self.net_bytes_sent += len(message_data)
        serial_time = time.time() - serial_start
        self.profiling['parameter_serialization'].append(serial_time)

    def evaluate_model(self, dataset='test'):
        """Evaluate the global model on the specified dataset"""
        
        self.global_model.eval()
        if dataset == 'test':
            data_loader = self.test_loader
        elif dataset == 'val':
            data_loader = self.val_loader
        else:
            raise ValueError("Unknown dataset")

        test_loss = 0
        correct = 0
        total = 0
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.global_model(inputs)
                loss = criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        avg_loss = test_loss / len(data_loader)
        accuracy = 100.0 * correct / total

        self.global_model.train()
        
        if dataset == 'val':
            self.logger.info(
                f"EVAL (Update #{self.model_version}): "
                f"Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%"
        )
            self.eval_history.append(
                {"version": self.model_version, "loss": avg_loss, "accuracy": accuracy}
            )

        else:
            self.logger.info(
                f"FINAL TEST EVAL (Update #{self.model_version}): "
                f"Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%"
        )

    def print_performance_summary(self):
        """Print server performance statistics with accurate hierarchical profiling"""
        if not self.round_times:
            return
            
        # Basic round statistics
        avg_round_time = sum(self.round_times) / len(self.round_times)
        print(f"\nParameter Server Performance:")
        print(f"  Total rounds: {len(self.round_times)}")
        print(f"  Average round time: {avg_round_time:.3f}s")
        print(f"  Min round time: {min(self.round_times):.3f}s")
        print(f"  Max round time: {max(self.round_times):.3f}s")
        
        # Process profiling data
        total_rounds = len(self.round_times)
        total_time = sum(self.round_times)
        
        # Define operation hierarchy and relationships
        # Format: operation_name: (parent_operation, description)
        operation_hierarchy = {
            'round_total': (None, "Complete round processing time"),
            'gradient_processing': ('round_total', "Processing incoming gradients"),
            'gradient_aggregation': ('round_total', "Aggregating gradients from workers"),
            'optimizer_step': ('round_total', "Applying optimizer step"),
            'scheduler_step': ('round_total', "Updating learning rate scheduler"),
            'bn_buffer_aggregation': ('round_total', "Aggregating batch normalization buffers"),
            'parameter_flattening': ('round_total', "Flattening model parameters to tensor"),
            'parameter_broadcasting': ('round_total', "Broadcasting updated parameters to workers"),
            'parameter_serialization': (None, "Serializing parameters for worker requests"),
            'model_evaluation': ('round_total', "Evaluating model performance (periodic)"),
        }
        
        # Calculate statistics
        operation_stats = {}
        for op_name, times in self.profiling.items():
            if not times:
                continue
                
            avg_time = sum(times) / max(1, len(times))
            total_op_time = sum(times)
            
            # Calculate percentage based on parent operation
            parent = operation_hierarchy.get(op_name, (None, ""))[0]
            
            if parent is None:
                # Top-level operation - percentage of total time
                percentage = (total_op_time / total_time) * 100 if total_time else 0
                parent_percentage = 100.0
            else:
                # Child operation - percentage of parent time
                parent_time = sum(self.profiling.get(parent, [0]))
                percentage = (total_op_time / parent_time) * 100 if parent_time else 0
                
                # Also calculate percentage of total round time for reference
                parent_percentage = (total_op_time / total_time) * 100 if total_time else 0
                
            operation_stats[op_name] = {
                'avg': avg_time,
                'total': total_op_time,
                'pct_of_parent': percentage,
                'pct_of_total': parent_percentage,
                'count': len(times),
                'parent': parent,
                'description': operation_hierarchy.get(op_name, (None, "Unknown operation"))[1]
            }
        
        # Print hierarchical breakdown
        print("\nHierarchical Profiling Breakdown:")
        print("-" * 100)
        print(f"{'Operation':<25} {'Avg Time':<12} {'Total Time':<12} {'% of Parent':<12} {'% of Total':<12} {'Count':<8} {'Description'}")
        print("-" * 100)
        
        # First print top-level operations
        for op, stats in sorted(operation_stats.items(), key=lambda x: (x[1]['parent'] is not None, -x[1]['total'])):
            if stats['parent'] is None:
                op_name = op.replace('_', ' ').title()
                print(f"{op_name:<25} {stats['avg']:.4f}s {stats['total']:.2f}s {'100.00%':<12} {stats['pct_of_total']:.2f}% {stats['count']:<8} {stats['description']}")
                
                # Then print its children (if any)
                for child_op, child_stats in sorted(operation_stats.items(), key=lambda x: -x[1]['total']):
                    if child_stats['parent'] == op:
                        child_name = f"  └─ {child_op.replace('_', ' ').title()}"
                        print(f"{child_name:<25} {child_stats['avg']:.4f}s {child_stats['total']:.2f}s {child_stats['pct_of_parent']:.2f}%{' ':<7} {child_stats['pct_of_total']:.2f}% {child_stats['count']:<8} {child_stats['description']}")
        
        # Print total training time if available
        if hasattr(self, 'total_training_time'):
            print(f"\nTotal Training Time: {self.total_training_time:.2f}s")
            
        # Print evaluation history summary
        if self.eval_history:
            print("\nEvaluation History Summary:")
            latest = self.eval_history[-1]
            first = self.eval_history[0]
            print(f"  Initial accuracy: {first['accuracy']:.2f}% (update {first['version']})")
            print(f"  Final accuracy: {latest['accuracy']:.2f}% (update {latest['version']})")
            print(f"  Accuracy improvement: {latest['accuracy'] - first['accuracy']:.2f}%")
        
        # System/Network Summary
        sys_sum = self._summarize_cpu_mem()
        print("\nSystem/Network Summary (Server):")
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


def start_server(num_workers=2, port=8888, batch_size=None, total_epochs=None, device=None):
    """Start parameter server"""
    server = ParameterServer(port=port, num_workers=num_workers, batch_size=batch_size, total_epochs=total_epochs, device=device)
    try:
        server.start_server()
    except KeyboardInterrupt:
        print("\nShutting down parameter server...")
    finally:
        server.print_performance_summary()
