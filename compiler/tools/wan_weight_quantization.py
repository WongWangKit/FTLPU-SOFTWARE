"""Backward-compatible imports for the existing Wan and H3 fixtures."""
from block_weight_quantization import dequantized_nk, quantize, scale_attributes
from import_hf_decoder_layer import quantize_linear

__all__ = ["dequantized_nk", "quantize", "quantize_linear", "scale_attributes"]
