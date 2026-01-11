"""
model.py - Omni-Embed model wrapper

Simple wrapper for encoding text and images with Omni-Embed.
"""

import tempfile
import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model configuration."""
    model_name: str = "nvidia/omni-embed-nemotron-3b"
    max_pixels: int = 256 * 28 * 28  # ~200K
    min_pixels: int = 64 * 14 * 14   # ~12.5K
    dtype: torch.dtype = torch.bfloat16
    max_length: int = 32768


class OmniEmbedModel:
    """
    Omni-Embed model wrapper.
    
    Handles:
    - Model loading with flash attention
    - Building conversations in expected format
    - Encoding batches of text+images
    - Mean pooling and normalization
    
    Attributes:
        embedding_dim: Output embedding dimension (determined from model config)
    """
    
    def __init__(self, config: ModelConfig, device: torch.device):
        self.config = config
        self.device = device
        self.dtype = config.dtype
        
        from transformers import AutoModel, AutoProcessor
        
        print(f"[{device}] Loading model: {config.model_name}")
        
        self.model = AutoModel.from_pretrained(
            config.model_name,
            trust_remote_code=True,
            torch_dtype=config.dtype,
            attn_implementation="flash_attention_2",
        ).to(device)
        self.model.eval()
        
        self.processor = AutoProcessor.from_pretrained(
            config.model_name,
            trust_remote_code=True,
        )
        
        # Get embedding dimension from model config
        self.embedding_dim = self.model.config.hidden_size
        
        print(f"[{device}] Model loaded: embedding_dim={self.embedding_dim}")
    
    def _build_conversation(
        self,
        text: str,
        images: Optional[List[Image.Image]] = None
    ) -> List[dict]:
        """
        Build conversation in Omni-Embed format.
        
        Format:
        [{"role": "user", "content": [
            {"type": "text", "text": "..."},
            {"type": "image", "image": "file://..."},
        ]}]
        """
        content = [{"type": "text", "text": text if text else ""}]
        
        if images:
            for img in images:
                if img is not None:
                    # Save to temp file (Omni-Embed expects file URIs)
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                        img.save(f.name)
                        content.append({"type": "image", "image": f"file://{f.name}"})
        
        return [{"role": "user", "content": content}]
    
    @torch.no_grad()
    def encode(
        self,
        texts: List[str],
        images_list: List[Optional[List[Image.Image]]],
    ) -> torch.Tensor:
        """
        Encode a batch of text+image inputs.
        
        Args:
            texts: List of text strings
            images_list: List of image lists (each can be None or [PIL.Image, ...])
        
        Returns:
            embeddings: [batch_size, hidden_dim] normalized embeddings
        """
        from qwen_omni_utils import process_mm_info
        
        # Build conversations
        conversations = []
        for text, images in zip(texts, images_list):
            conv = self._build_conversation(text, images)
            conversations.append(conv)
        
        # Apply chat template
        prompts = self.processor.apply_chat_template(
            conversations,
            add_generation_prompt=False,
            tokenize=False,
        )
        if isinstance(prompts, str):
            prompts = [prompts]
        
        # Extract multimodal info
        audio, mm_images, videos = process_mm_info(conversations, use_audio_in_video=False)
        
        # Process inputs
        inputs = self.processor(
            text=prompts,
            images=mm_images,
            videos=videos,
            audio=audio,
            return_tensors="pt",
            text_kwargs=dict(
                truncation=True,
                padding=True,
                max_length=self.config.max_length
            ),
            images_kwargs=dict(
                min_pixels=self.config.min_pixels,
                max_pixels=self.config.max_pixels,
            ),
        )
        
        # Move to device
        inputs = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }
        
        # Forward pass
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            outputs = self.model(**inputs)
        
        # Mean pooling
        hidden_states = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"]
        
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        embeddings = summed / counts
        
        # L2 normalize
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        
        return embeddings
    
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        """Encode text-only inputs."""
        images_list = [None] * len(texts)
        return self.encode(texts, images_list)
    
    def encode_images(
        self,
        images: List[Image.Image],
        text: str = ""
    ) -> torch.Tensor:
        """Encode image inputs with optional shared text."""
        texts = [text] * len(images)
        images_list = [[img] for img in images]
        return self.encode(texts, images_list)
