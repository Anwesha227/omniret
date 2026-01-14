import tempfile
import torch
import torch.nn.functional as F
from PIL import Image
from typing import List, Optional, Union
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model configuration."""
    model_name: str = "nvidia/omni-embed-nemotron-3b"
    max_pixels: int = 256 * 28 * 28  
    min_pixels: int = 64 * 14 * 14   
    # Video settings 
    video_max_pixels: int = 64 * 28 * 28  
    video_min_pixels: int = 32 * 14 * 14  
    dtype: torch.dtype = torch.bfloat16
    max_length: int = 32768


class OmniEmbedModel:
    """
    Omni-Embed model wrapper.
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
        
        # Get embedding dimension from model
        self.embedding_dim = None
        # Try config attributes
        for attr_path in [
            ('hidden_size',),
            ('text_config', 'hidden_size'),
            ('d_model',),
            ('embed_dim',),
        ]:
            obj = self.model.config
            try:
                for attr in attr_path:
                    obj = getattr(obj, attr)
                self.embedding_dim = obj
                break
            except AttributeError:
                continue
        
        # If not found in config, probe the model with a dummy forward pass
        if self.embedding_dim is None:
            print(f"[{device}] Probing model for embedding dimension...")
            with torch.no_grad():
                dummy_conv = [{"role": "user", "content": [{"type": "text", "text": "test"}]}]
                prompt = self.processor.apply_chat_template(dummy_conv, add_generation_prompt=False, tokenize=False)
                inputs = self.processor(text=[prompt], return_tensors="pt", padding=True)
                inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                outputs = self.model(**inputs, return_dict=True, output_hidden_states=True)
                self.embedding_dim = outputs.hidden_states[-1].shape[-1]
        
        print(f"[{device}] Model loaded: embedding_dim={self.embedding_dim}")
        self._debug_printed = False
    
    def _build_conversation(
        self,
        text: str,
        images: Optional[List[Image.Image]] = None,
        video_frames: Optional[List[Image.Image]] = None,
    ) -> List[dict]:
        """
        Build conversation in Omni-Embed format.
        
        Format:
        [{"role": "user", "content": [
            {"type": "text", "text": "..."},
            {"type": "image", "image": "file://..."},
            {"type": "video", "video": ["file://frame1.png", "file://frame2.png", ...]},
        ]}]
        
        Args:
            text: Text input
            images: List of single images (each treated as separate image)
            video_frames: List of frames that together form a video
        """
        content = [{"type": "text", "text": text if text else ""}]
        
        # Add images (each as separate image entry)
        if images:
            for img in images:
                if img is not None:
                    # Save to temp file (Omni-Embed expects file URIs)
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                        img.save(f.name)
                        content.append({"type": "image", "image": f"file://{f.name}"})
        
        # Add video (multiple frames as one video entry)
        if video_frames and len(video_frames) > 0:
            frame_uris = []
            for frame in video_frames:
                if frame is not None:
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                        frame.save(f.name)
                        frame_uris.append(f"file://{f.name}")
            if frame_uris:
                content.append({"type": "video", "video": frame_uris})
        
        return [{"role": "user", "content": content}]
    
    @torch.no_grad()
    def encode(
        self,
        texts: List[str],
        images_list: List[Optional[List[Image.Image]]],
        videos_list: Optional[List[Optional[List[Image.Image]]]] = None,
    ) -> torch.Tensor:
        """
        Encode a batch of text+image+video inputs.
        
        Args:
            texts: List of text strings
            images_list: List of image lists (each can be None or [PIL.Image, ...])
            videos_list: List of video frame lists (each can be None or [PIL.Image, ...])
                        If a sample has video_frames, they are treated as one video.
        
        Returns:
            embeddings: [batch_size, hidden_dim] normalized embeddings
        """
        from qwen_omni_utils import process_mm_info
        
        if videos_list is None:
            videos_list = [None] * len(texts)
        
        # Build conversations
        conversations = []
        for text, images, video_frames in zip(texts, images_list, videos_list):
            conv = self._build_conversation(text, images, video_frames)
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
        
        # Determine if we have video content
        has_video = videos is not None and any(v is not None for v in videos) if isinstance(videos, list) else videos is not None
        
        # Process inputs with appropriate pixel settings
        processor_kwargs = dict(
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
        
        # Add video kwargs if we have video content
        if has_video:
            processor_kwargs["videos_kwargs"] = dict(
                min_pixels=self.config.video_min_pixels,
                max_pixels=self.config.video_max_pixels,
            )
        
        inputs = self.processor(**processor_kwargs)
        
        # Debug: print actual pixel values being used
        if not self._debug_printed:
            print(f"[DEBUG] Processor config: min_pixels={self.config.min_pixels}, max_pixels={self.config.max_pixels}")
            if has_video:
                print(f"[DEBUG] Video config: video_min_pixels={self.config.video_min_pixels}, video_max_pixels={self.config.video_max_pixels}")
            if 'pixel_values' in inputs:
                print(f"[DEBUG] pixel_values shape: {inputs['pixel_values'].shape}")
            if 'pixel_values_videos' in inputs:
                print(f"[DEBUG] pixel_values_videos shape: {inputs['pixel_values_videos'].shape}")
            self._debug_printed = True
        
        # Move to device
        inputs = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }
        
        # Forward pass with hidden states output
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            outputs = self.model(**inputs, return_dict=True, output_hidden_states=True)
        
        # Get hidden states from last layer 
        hidden_states = outputs.hidden_states[-1]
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
    
    def encode_videos(
        self,
        video_frames_list: List[List[Image.Image]],
        text: str = ""
    ) -> torch.Tensor:
        """Encode video inputs (as frame sequences) with optional shared text."""
        texts = [text] * len(video_frames_list)
        images_list = [None] * len(video_frames_list)
        return self.encode(texts, images_list, videos_list=video_frames_list)