import time
import socket
import logging
from typing import Any, Dict

class MessageType:
    """Message types for worker-server communication"""
    WORKER_REGISTER = "worker_register"
    GRADIENT_PUSH = "gradient_push"
    PARAMETER_PULL = "parameter_pull"
    TRAINING_COMPLETE = "training_complete"
    SHUTDOWN = "shutdown"

class DistributedMessage:
    """Standard message format for distributed communication"""
    def __init__(self, msg_type: str, worker_id: int, data: Any = None, metadata: Dict = None):
        self.msg_type = msg_type
        self.worker_id = worker_id
        self.data = data
        self.metadata = metadata or {}
        self.timestamp = time.time()

def send_message(socket_conn: socket.socket, message_data: bytes):
    """Send message with length prefix"""
    message_length = len(message_data)
    socket_conn.sendall(message_length.to_bytes(4, byteorder='big'))
    socket_conn.sendall(message_data)

def receive_message(socket_conn: socket.socket, logger: logging.Logger):
    """Receive message with length prefix"""
    try:
        # Receive message length
        length_data = socket_conn.recv(4)
        if not length_data:
            return None
        
        message_length = int.from_bytes(length_data, byteorder='big')
        
        # Receive message data
        message_data = b''
        while len(message_data) < message_length:
            chunk = socket_conn.recv(message_length - len(message_data))
            if not chunk:
                return None
            message_data += chunk
        
        return message_data
    except Exception as e:
        logger.error(f"Error receiving message: {e}")
        return None