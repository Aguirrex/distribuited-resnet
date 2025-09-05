import argparse

from worker import start_worker
from server import start_parameter_server

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Distributed Training Phase 2')
    parser.add_argument('--role', choices=['server', 'worker'], required=True,
                       help='Run as parameter server or worker')
    parser.add_argument('--worker-id', type=int, default=0,
                       help='Worker ID (for worker role)')
    parser.add_argument('--num-workers', type=int, default=2,
                       help='Total number of workers (for server role)')
    parser.add_argument('--server-host', default='localhost',
                       help='Parameter server host')
    parser.add_argument('--server-port', type=int, default=8888,
                       help='Parameter server port')
    
    args = parser.parse_args()
    
    if args.role == 'server':
        start_parameter_server(args.num_workers, args.server_port)
    else:
        dataset_size = 50000  # CIFAR-10 training set size
        partition_size = dataset_size // args.num_workers
        start_idx = args.worker_id * partition_size
        end_idx = (args.worker_id + 1) * partition_size if args.worker_id < args.num_workers - 1 else dataset_size
        
        start_worker(
            worker_id=args.worker_id,
            server_host=args.server_host,
            server_port=args.server_port,
            data_partition_start=start_idx,
            data_partition_end=end_idx
        )