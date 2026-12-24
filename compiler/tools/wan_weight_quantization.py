"""Legacy checkpoint readers share the public W8 weight conversion."""
from ftlpu_frontend.quantized import dequantized_nk, quantize_blocks, scale_attributes
from import_hf_decoder_layer import quantize_linear


def quantize(weight, block):
    if not block:
        return quantize_linear(weight)
    return quantize_blocks(weight, block)
