"""
HDC Encoders for MNIST
Different encoding strategies for hyperdimensional computing
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional


class BaseEncoder(ABC):
    """Abstract base class for HDC encoders"""
    
    def __init__(self, dimension: int, seed: int = 42):
        """
        Initialize the encoder
        
        Args:
            dimension: Dimensionality of hypervectors
            seed: Random seed for reproducibility
        """
        self.dimension = dimension
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self._initialize()
    
    @abstractmethod
    def _initialize(self):
        """Initialize encoder-specific parameters"""
        pass
    
    @abstractmethod
    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Encode input data into hypervectors
        
        Args:
            data: Input data to encode
            
        Returns:
            Encoded hypervector(s)
        """
        pass
    
    def reset_seed(self, seed: int):
        """Reset the random seed"""
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self._initialize()


class RandomProjectionEncoder(BaseEncoder):
    """
    Random Projection Encoder
    Projects input onto random hyperplanes
    """
    
    def __init__(self, dimension: int, input_size: int, seed: int = 42):
        self.input_size = input_size
        super().__init__(dimension, seed)
    
    def _initialize(self):
        """Initialize random projection matrix"""
        # Create random projection matrix with entries from {-1, +1}
        self.projection_matrix = self.rng.choice(
            [-1, 1], 
            size=(self.input_size, self.dimension)
        ).astype(np.float32)
        # Normalize for better numerical stability
        self.projection_matrix /= np.sqrt(self.input_size)
    
    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Encode data using random projection
        
        Args:
            data: Input data of shape (n_samples, input_size) or (input_size,)
            
        Returns:
            Binary hypervector(s) of shape (n_samples, dimension) or (dimension,)
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        # Project onto random hyperplanes
        projection = np.dot(data, self.projection_matrix)
        
        # Binarize using sign function
        hv = np.sign(projection)
        hv[hv == 0] = 1  # Handle zeros
        
        if squeeze:
            hv = hv.squeeze(0)
        
        return hv.astype(np.int8)


class LevelEncoder(BaseEncoder):
    """
    Level-based Encoder with ID vectors
    Uses quantization levels and position encoding
    """
    
    def __init__(self, dimension: int, input_size: int, num_levels: int = 256, seed: int = 42):
        self.input_size = input_size
        self.num_levels = num_levels
        super().__init__(dimension, seed)
    
    def _initialize(self):
        """Initialize level hypervectors and position/ID vectors"""
        # Create level hypervectors using thermometer encoding
        base_hv = self.rng.choice([-1, 1], size=self.dimension).astype(np.int8)
        
        # Number of bits to flip between adjacent levels
        flip_bits = self.dimension // (self.num_levels - 1) if self.num_levels > 1 else 0
        
        self.level_hvs = np.zeros((self.num_levels, self.dimension), dtype=np.int8)
        self.level_hvs[0] = base_hv.copy()
        
        flip_indices = self.rng.permutation(self.dimension)
        
        for level in range(1, self.num_levels):
            self.level_hvs[level] = self.level_hvs[level - 1].copy()
            start_idx = (level - 1) * flip_bits
            end_idx = min(level * flip_bits, self.dimension)
            self.level_hvs[level, flip_indices[start_idx:end_idx]] *= -1
        
        # Create position/ID hypervectors (one for each input position)
        self.position_hvs = self.rng.choice(
            [-1, 1], 
            size=(self.input_size, self.dimension)
        ).astype(np.int8)
    
    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Encode data using level and position binding
        
        Args:
            data: Input data of shape (n_samples, input_size) or (input_size,)
                  Values should be in range [0, 1]
            
        Returns:
            Hypervector(s)
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        n_samples = data.shape[0]
        hvs = np.zeros((n_samples, self.dimension), dtype=np.float32)
        
        # Quantize to levels
        levels = np.clip((data * (self.num_levels - 1)).astype(int), 0, self.num_levels - 1)
        
        for i in range(n_samples):
            for pos in range(self.input_size):
                level = levels[i, pos]
                # Bind level HV with position HV using multiplication (XOR for bipolar)
                bound_hv = self.level_hvs[level] * self.position_hvs[pos]
                hvs[i] += bound_hv
        
        # Binarize the bundled result
        result = np.sign(hvs)
        result[result == 0] = 1
        
        if squeeze:
            result = result.squeeze(0)
        
        return result.astype(np.int8)


class SparseDistributedEncoder(BaseEncoder):
    """
    Sparse Distributed Representation Encoder
    Uses sparse binary vectors with specific activation patterns
    """
    
    def __init__(self, dimension: int, input_size: int, sparsity: float = 0.1, seed: int = 42):
        self.input_size = input_size
        self.sparsity = sparsity
        super().__init__(dimension, seed)
    
    def _initialize(self):
        """Initialize SDR patterns"""
        self.n_active = int(self.dimension * self.sparsity)
        
        # Create basis patterns for each input dimension
        self.basis_patterns = []
        for _ in range(self.input_size):
            pattern = np.zeros(self.dimension, dtype=np.int8)
            active_indices = self.rng.choice(self.dimension, self.n_active, replace=False)
            pattern[active_indices] = 1
            self.basis_patterns.append(pattern)
        self.basis_patterns = np.array(self.basis_patterns)
    
    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Encode data using sparse distributed representation
        
        Args:
            data: Input data of shape (n_samples, input_size) or (input_size,)
            
        Returns:
            Sparse hypervector(s)
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        # Weight each basis pattern by input value
        weighted = np.einsum('ij,jk->ik', data, self.basis_patterns)
        
        # Apply threshold to maintain sparsity
        threshold = np.percentile(weighted, 100 * (1 - self.sparsity), axis=1, keepdims=True)
        result = (weighted >= threshold).astype(np.int8)
        
        # Convert to bipolar
        result = result * 2 - 1
        
        if squeeze:
            result = result.squeeze(0)
        
        return result


class PatchEncoder(BaseEncoder):
    """
    Patch-based Encoder for images
    Divides image into patches and encodes each patch separately
    """
    
    def __init__(self, dimension: int, image_size: Tuple[int, int], 
                 patch_size: int, stride: Optional[int] = None, seed: int = 42):
        self.image_size = image_size
        self.patch_size = patch_size
        self.stride = stride if stride is not None else patch_size
        
        # Calculate number of patches
        self.n_patches_h = (image_size[0] - patch_size) // self.stride + 1
        self.n_patches_w = (image_size[1] - patch_size) // self.stride + 1
        self.n_patches = self.n_patches_h * self.n_patches_w
        self.patch_dim = patch_size * patch_size
        
        super().__init__(dimension, seed)
    
    def _initialize(self):
        """Initialize patch projection matrices and position vectors"""
        # Projection matrix for each patch
        self.patch_projection = self.rng.choice(
            [-1, 1], 
            size=(self.patch_dim, self.dimension)
        ).astype(np.float32)
        self.patch_projection /= np.sqrt(self.patch_dim)
        
        # Position vectors for each patch location
        self.position_hvs = self.rng.choice(
            [-1, 1], 
            size=(self.n_patches, self.dimension)
        ).astype(np.int8)
    
    def extract_patches(self, image: np.ndarray) -> np.ndarray:
        """Extract patches from image"""
        if image.ndim == 1:
            image = image.reshape(self.image_size)
        
        patches = []
        for i in range(self.n_patches_h):
            for j in range(self.n_patches_w):
                y = i * self.stride
                x = j * self.stride
                patch = image[y:y+self.patch_size, x:x+self.patch_size].flatten()
                patches.append(patch)
        
        return np.array(patches)
    
    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Encode image using patch-based encoding
        
        Args:
            data: Input image(s) of shape (n_samples, height*width) or (height*width,)
            
        Returns:
            Hypervector(s)
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        n_samples = data.shape[0]
        hvs = np.zeros((n_samples, self.dimension), dtype=np.float32)
        
        for i in range(n_samples):
            patches = self.extract_patches(data[i])
            
            # Encode each patch and bind with position
            for p_idx, patch in enumerate(patches):
                # Project patch
                patch_hv = np.sign(np.dot(patch, self.patch_projection))
                patch_hv[patch_hv == 0] = 1
                
                # Bind with position
                bound_hv = patch_hv * self.position_hvs[p_idx]
                hvs[i] += bound_hv
        
        # Binarize
        result = np.sign(hvs)
        result[result == 0] = 1
        
        if squeeze:
            result = result.squeeze(0)
        
        return result.astype(np.int8)


class NGramEncoder(BaseEncoder):
    """
    N-gram based encoder
    Encodes spatial relationships using n-gram patterns
    """
    
    def __init__(self, dimension: int, input_size: int, n: int = 3, seed: int = 42):
        self.input_size = input_size
        self.n = n
        super().__init__(dimension, seed)
    
    def _initialize(self):
        """Initialize n-gram encoding components"""
        # Create item memory for quantized values
        self.num_levels = 16  # Quantization levels
        self.level_hvs = self.rng.choice(
            [-1, 1], 
            size=(self.num_levels, self.dimension)
        ).astype(np.int8)
        
        # Permutation for position encoding
        self.perm_indices = self.rng.permutation(self.dimension)
    
    def permute(self, hv: np.ndarray, times: int = 1) -> np.ndarray:
        """Permute hypervector"""
        result = hv.copy()
        for _ in range(times):
            result = result[self.perm_indices]
        return result
    
    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Encode data using n-gram encoding
        
        Args:
            data: Input data of shape (n_samples, input_size) or (input_size,)
            
        Returns:
            Hypervector(s)
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        n_samples = data.shape[0]
        hvs = np.zeros((n_samples, self.dimension), dtype=np.float32)
        
        # Quantize input
        levels = np.clip((data * (self.num_levels - 1)).astype(int), 0, self.num_levels - 1)
        
        for i in range(n_samples):
            # Create n-grams
            for pos in range(self.input_size - self.n + 1):
                ngram_hv = np.ones(self.dimension, dtype=np.int8)
                
                for j in range(self.n):
                    level = levels[i, pos + j]
                    level_hv = self.permute(self.level_hvs[level], j)
                    ngram_hv = ngram_hv * level_hv
                
                hvs[i] += ngram_hv
        
        # Binarize
        result = np.sign(hvs)
        result[result == 0] = 1
        
        if squeeze:
            result = result.squeeze(0)
        
        return result.astype(np.int8)


def get_encoder(encoder_type: str, dimension: int, **kwargs) -> BaseEncoder:
    """
    Factory function to create encoders
    
    Args:
        encoder_type: Type of encoder ('random', 'level', 'sparse', 'patch', 'ngram')
        dimension: Dimensionality of hypervectors
        **kwargs: Additional encoder-specific parameters
        
    Returns:
        Encoder instance
    """
    encoders = {
        'random': RandomProjectionEncoder,
        'level': LevelEncoder,
        'sparse': SparseDistributedEncoder,
        'patch': PatchEncoder,
        'ngram': NGramEncoder
    }
    
    if encoder_type not in encoders:
        raise ValueError(f"Unknown encoder type: {encoder_type}. Available: {list(encoders.keys())}")
    
    return encoders[encoder_type](dimension=dimension, **kwargs)
