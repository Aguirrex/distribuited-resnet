# Distributed Training of ResNet on CIFAR-10

This project implements a distributed training system for a ResNet model on the CIFAR-10 dataset using a parameter server architecture.

## Overview

The system is designed to distribute the training process across multiple worker nodes, coordinated by a central parameter server. This approach allows for scaling the training of deep learning models by parallelizing the computation of gradients. The communication between nodes is handled using TCP sockets.

## Architecture

The project follows a classic **Parameter Server** architecture:

-   **Parameter Server (`server.py`)**:
    -   Initializes the global model.
    -   Listens for connections from workers.
    -   In a synchronous process, it waits to receive gradients from all workers after each training batch.
    -   Aggregates the gradients (using a weighted average based on batch size).
    -   Updates the global model parameters using the aggregated gradients.
    -   Broadcasts the updated model parameters back to all workers.

-   **Workers (`worker.py`)**:
    -   Each worker is assigned a unique partition of the training dataset (CIFAR-10).
    -   Connects to the parameter server and receives the initial model.
    -   For each training batch:
        1.  Performs a forward and backward pass to compute gradients on its local data.
        2.  Sends the computed gradients to the parameter server.
        3.  Waits for and receives the updated global model parameters from the server.
        4.  Updates its local model with the new parameters and proceeds to the next batch.

## How to Run

You can run the distributed system using Docker (recommended) or by running the Python scripts directly.

### Using Docker Compose (Recommended)

This method will start one parameter server and two workers, as defined in `docker-compose.yml`.

```bash
docker compose up --build
```

This command builds the Docker images for the server and worker and starts the containers. The workers will automatically connect to the server.

### Using Individual Docker Commands

You can also build and run the server and worker containers individually.

1.  **Build the images:**

    ```bash
    # Build the server image
    docker build -t dist-training-server -f Dockerfile.server .

    # Build the worker image
    docker build -t dist-training-worker -f Dockerfile.worker .
    ```

2.  **Run the containers:**
    You will need to create a Docker network first to allow containers to communicate.

    ```bash
    # Create a network
    docker network create dist-net

    # Run the parameter server
    docker run --rm --name server --network dist-net -p 8888:8888 dist-training-server

    # Run worker 0
    docker run --rm --name worker-0 --network dist-net -e WORKER_ID=0 -e SERVER_HOST=server dist-training-worker

    # Run worker 1
    docker run --rm --name worker-1 --network dist-net -e WORKER_ID=1 -e SERVER_HOST=server dist-training-worker
    ```

### Using Python Locally

You can run the server and workers as separate Python processes. Open a new terminal for each command.

1.  **Start the Parameter Server:**

    ```bash
    uv run main.py --role server --num-workers 2 --server-port 8888 --batch-size 128 --epochs 5 --device gpu
    ```

2.  **Start the Workers:**
    Open two separate terminals and run the following commands, one for each worker.

    *   **Worker 0:**
        ```bash
        uv run main.py --role worker --worker-id 0 --num-workers 2 --server-host localhost --server-port 8888 --batch-size 128 --epochs 5 --device gpu
        ```

    *   **Worker 1:**
        ```bash
        uv run main.py --role worker --worker-id 1 --num-workers 2 --server-host localhost --server-port 8888 --batch-size 128 --epochs 5 --device gpu
        ```

