from abc import ABC, abstractmethod
import torch

class transformer_block(ABC):
    @abstractmethod
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def backward(self):
        pass

def layer_norm(X):
    pass

def self_attention(Q, K, d_k):
    pass

class classic_transformer_block(transformer_block):
    def __init__(self) -> None:
        LN = layer_norm
        A = 
    
