from .lora import apply_lora
from .quantization import quantize_model

def apply_optimizations(model):
    """Apply all available optimizations to the model."""

    model = apply_lora(model)
    
    model = quantize_model(model)
    
    return model