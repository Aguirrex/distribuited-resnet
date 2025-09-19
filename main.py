import argparse

from worker import start_worker
from server import start_server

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
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='gpu', help='Device selection')
    
    args = parser.parse_args()
    
    if args.role == 'server':
        start_server(
            num_workers=args.num_workers,
            port=args.server_port,
            batch_size=args.batch_size,
            total_epochs=args.epochs,
            device=args.device
        )
    else:
        
        val_size = 5000  # number of samples reserved for validation
        dataset_size = 50000 - val_size  # available training samples
        partition_size = dataset_size // args.num_workers

        # Shift worker partitions forward by val_size so validation samples are excluded from training
        start_idx = val_size + args.worker_id * partition_size
        if args.worker_id < args.num_workers - 1:
            end_idx = val_size + (args.worker_id + 1) * partition_size
        else:
            # Last worker takes any remainder
            end_idx = val_size + dataset_size

        start_worker(
            worker_id=args.worker_id,
            server_host=args.server_host,
            server_port=args.server_port,
            data_partition_start=start_idx,
            data_partition_end=end_idx,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            device=args.device
        )